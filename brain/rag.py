"""Local-only per-world SQLite RAG engine for Willow.

Stores chunk text and float32 embedding vectors directly inside the existing
per-world `brain.sqlite3` database (no second database). Embeddings are fetched
exclusively from local Ollama (`127.0.0.1` / `localhost` `/api/embed`) using an
already-installed local embedding model, with lexical BM25 fallback when no
embedding model is available.

Retrieved snippets are strictly advisory context injected inside Willow's
existing prompt byte budget; measured outcomes and live observation checks
remain the sole source of truth for action validation.
"""

from __future__ import annotations

from array import array
import hashlib
import json
import logging
import math
import operator
from pathlib import Path
import re
import sqlite3
import threading
import time
from urllib.parse import urlparse
import urllib.error
import urllib.request

from experience import inventory

LOG = logging.getLogger("localai.rag")

# Prefer smaller VRAM footprint embedding models on 12 GB GPUs.
DEFAULT_EMBED_MODELS = (
    "nomic-embed-text-v2-moe:latest",
    "nomic-embed-text",
    "all-minilm",
    "mxbai-embed-large",
    "qwen3-embedding:0.6b",
)

MAX_RAG_CHUNKS = 4000
MAX_CHUNK_CHARS = 480
EMBED_BATCH_SIZE = 8
EMBED_PROBE_TTL_S = 600.0
EMBED_BACKOFF_S = 60.0
QUERY_CACHE_MAX = 128
MIN_COSINE_SCORE = 0.22
MIN_BM25_SCORE = 0.50

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def is_loopback_url(url: str) -> bool:
    """Return True iff url targets loopback (127.0.0.1, localhost, or ::1) over http."""
    if not isinstance(url, str) or not url.strip():
        return False
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _pack_vector(vec: list[float]) -> tuple[bytes, int, float]:
    """L2-normalize and pack a float vector to little-endian float32 bytes."""
    if not vec:
        return b"", 0, 0.0
    norm = math.sqrt(math.fsum(x * x for x in vec))
    if norm <= 0.0 or not math.isfinite(norm):
        return b"", 0, 0.0
    inv = 1.0 / norm
    arr = array("f", (float(x) * inv for x in vec))
    if arr.itemsize != 4:
        # Fallback if platform float != 4 bytes (extremely rare on Linux x86_64)
        import struct
        return struct.pack(f"<{len(vec)}f", *(float(x) * inv for x in vec)), len(vec), norm
    return arr.tobytes(), len(vec), norm


def _unpack_vector(blob: bytes, dim: int) -> array | None:
    if not blob or dim <= 0:
        return None
    arr = array("f")
    arr.frombytes(blob)
    if len(arr) != dim:
        return None
    return arr


def _dot_unit(a: array, b: array) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    return float(sum(map(operator.mul, a, b)))


def _tokenize(text: str) -> list[str]:
    return [w.lower() for w in _TOKEN_RE.findall(text or "") if len(w) > 2]


def _bm25_score(query_tokens: list[str], doc_tokens: list[str], avg_doc_len: float = 28.0) -> float:
    if not query_tokens or not doc_tokens:
        return 0.0
    k1 = 1.2
    b = 0.75
    doc_len = len(doc_tokens)
    counts: dict[str, int] = {}
    for tok in doc_tokens:
        counts[tok] = counts.get(tok, 0) + 1
    score = 0.0
    for q in set(query_tokens):
        tf = counts.get(q)
        if tf:
            score += (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (doc_len / max(1.0, avg_doc_len))))
    return score


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _chunk_markdown(text: str, filename: str, max_chars: int = MAX_CHUNK_CHARS) -> list[tuple[str, str]]:
    """Split a markdown/text knowledge file into bounded section chunks: [(chunk_key, content)]."""
    lines = text.replace("\r\n", "\n").splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_heading = Path(filename).stem
    current_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            if current_lines:
                sections.append((current_heading, current_lines))
                current_lines = []
            heading = stripped.lstrip("#").strip()
            if heading:
                current_heading = heading[:80]
        elif stripped:
            current_lines.append(stripped)
    if current_lines:
        sections.append((current_heading, current_lines))

    chunks: list[tuple[str, str]] = []
    for sec_idx, (heading, sec_lines) in enumerate(sections):
        prefix = f"[{Path(filename).stem} / {heading}] "
        body_budget = max(80, max_chars - len(prefix))
        buf = ""
        part = 0
        for line in sec_lines:
            candidate = (buf + " " + line).strip() if buf else line
            if len(candidate) <= body_budget:
                buf = candidate
            else:
                if buf:
                    chunks.append((f"{filename}#{sec_idx}.{part}", prefix + buf))
                    part += 1
                # Handle single very long line
                while len(line) > body_budget:
                    chunks.append((f"{filename}#{sec_idx}.{part}", prefix + line[:body_budget]))
                    part += 1
                    line = line[body_budget:].strip()
                buf = line
        if buf:
            chunks.append((f"{filename}#{sec_idx}.{part}", prefix + buf))
    return chunks


def _chunk_json_knowledge(text: str, filename: str, max_chars: int = MAX_CHUNK_CHARS) -> list[tuple[str, str]]:
    """Parse JSON list/dict knowledge files into chunks."""
    try:
        data = json.loads(text)
    except ValueError:
        return _chunk_markdown(text, filename, max_chars=max_chars)
    chunks: list[tuple[str, str]] = []
    stem = Path(filename).stem
    if isinstance(data, list):
        for idx, item in enumerate(data):
            if isinstance(item, dict):
                title = str(item.get("title") or item.get("topic") or item.get("id") or f"entry_{idx}")[:60]
                body = str(item.get("text") or item.get("content") or item.get("tip") or json.dumps(item, ensure_ascii=True))
                chunks.append((f"{filename}#{idx}", f"[{stem} / {title}] {body}"[:max_chars]))
            elif isinstance(item, str) and item.strip():
                chunks.append((f"{filename}#{idx}", f"[{stem}] {item.strip()}"[:max_chars]))
    elif isinstance(data, dict):
        for k, v in data.items():
            body = v if isinstance(v, str) else json.dumps(v, ensure_ascii=True)
            chunks.append((f"{filename}#{k}", f"[{stem} / {k}] {body}"[:max_chars]))
    return chunks


def build_situation_query(observation: dict, goal: str = "") -> str:
    """Build a compact natural-language retrieval query describing Willow's current situation."""
    parts: list[str] = []
    if goal:
        parts.append(f"goal: {goal[:140]}")
    chat = observation.get("chat") or []
    if isinstance(chat, list) and chat:
        parts.append("chat: " + " ".join(str(c)[:100] for c in chat[:3]))
    dim = observation.get("dimension")
    biome = observation.get("biome")
    if dim or biome:
        parts.append(f"place: {dim or ''} {biome or ''}".strip())
    tod = observation.get("time")
    if isinstance(tod, (int, float)):
        phase = "night" if 12500 <= (int(tod) % 24000) <= 23500 else "day"
        parts.append(f"time: {phase}")
    health = observation.get("health")
    food = observation.get("food")
    if isinstance(health, (int, float)) and health < 14:
        parts.append(f"low health {health}")
    if isinstance(food, (int, float)) and food < 14:
        parts.append(f"hungry food {food}")
    diag = observation.get("diagnosis") or {}
    if isinstance(diag, dict) and diag.get("stuck"):
        parts.append(f"stuck: {diag.get('reason', 'trapped')}")
    last = observation.get("last_result") or {}
    if isinstance(last, dict) and last.get("status") == "failed":
        parts.append(
            f"failed {last.get('action', '')} {last.get('target', '')}: {str(last.get('detail', ''))[:80]}"
        )
    inv = inventory(observation)
    if inv:
        top_items = [k.split(":")[-1] for k, v in sorted(inv.items(), key=lambda kv: -kv[1])[:8] if v > 0]
        parts.append("inventory: " + " ".join(top_items))
    blocks = []
    for b in observation.get("nearby_blocks", []):
        if isinstance(b, dict) and isinstance(b.get("id"), str):
            short = b["id"].split(":")[-1]
            if short not in blocks:
                blocks.append(short)
            if len(blocks) >= 8:
                break
    if blocks:
        parts.append("nearby blocks: " + " ".join(blocks))
    entities = []
    for e in observation.get("entities", []):
        if isinstance(e, dict):
            et = str(e.get("item") or e.get("type") or "").split(":")[-1]
            if et and et not in entities:
                entities.append(("hostile " if e.get("hostile") else "") + et)
            if len(entities) >= 6:
                break
    if entities:
        parts.append("entities: " + " ".join(entities))
    craftable = observation.get("craftable") or []
    if isinstance(craftable, list) and craftable:
        parts.append("craftable: " + " ".join(str(c).split(":")[-1] for c in craftable[:6]))
    return " | ".join(parts) if parts else "minecraft survival gather craft mine"


class LocalEmbedder:
    """Strictly localhost-only Ollama /api/embed client with local-availability verification."""

    def __init__(
        self,
        ollama: str = "http://127.0.0.1:11434",
        preferred_model: str = "",
        keep_alive: str = "2m",
        timeout: float = 15.0,
        cpu_only: bool = True,
        embed_num_ctx: int = 512,
    ):
        if not is_loopback_url(ollama):
            raise ValueError(f"RAG embedder requires a loopback Ollama URL (127.0.0.1/localhost), got: {ollama!r}")
        self.ollama = ollama.rstrip("/")
        self.preferred_model = (preferred_model or "").strip()
        self.keep_alive = keep_alive
        self.timeout = float(timeout)
        self.cpu_only = bool(cpu_only)
        self.embed_num_ctx = max(256, int(embed_num_ctx))
        self._lock = threading.Lock()
        self._resolved_model: str | None = None
        self._checked_at: float = 0.0
        self._backoff_until: float = 0.0
        self._query_cache: dict[tuple[str, str], tuple[bytes, int, float]] = {}

    def resolve_model(self, force: bool = False) -> str | None:
        """Verify an embedding model exists locally via /api/tags before ever calling /api/embed."""
        now = time.monotonic()
        with self._lock:
            if not force and (now - self._checked_at) < EMBED_PROBE_TTL_S:
                return self._resolved_model
            self._checked_at = now

        found = None
        try:
            with urllib.request.urlopen(f"{self.ollama}/api/tags", timeout=min(self.timeout, 3.0)) as resp:
                data = json.loads(resp.read(1_048_576))
            installed: list[dict] = [m for m in data.get("models", []) if isinstance(m, dict)]
            by_lower: dict[str, str] = {}
            embed_capable: list[str] = []
            for m in installed:
                if m.get("remote_host") or m.get("remote_model"):
                    continue
                name = str(m.get("name") or m.get("model") or "").strip()
                if not name or "cloud" in name.lower():
                    continue
                by_lower[name.lower()] = name
                caps = m.get("capabilities") or []
                if isinstance(caps, list) and "embedding" in caps:
                    embed_capable.append(name)

            candidates = []
            if self.preferred_model:
                candidates.append(self.preferred_model)
            candidates.extend(DEFAULT_EMBED_MODELS)

            for cand in candidates:
                c_low = cand.lower()
                if c_low in by_lower:
                    found = by_lower[c_low]
                    break
                base = c_low.split(":")[0]
                match = next((orig for low, orig in by_lower.items() if low == base or low.startswith(base + ":")), None)
                if match:
                    found = match
                    break

            if found is None and not self.preferred_model and embed_capable:
                found = embed_capable[0]
        except Exception as exc:
            LOG.debug("RAG embedding model probe failed: %s", exc)
            found = None

        with self._lock:
            self._resolved_model = found
        if found:
            LOG.info("RAG local embedding model verified: %s", found)
        return found

    def _post_embed(self, body: dict) -> list[list[float] | None] | None:
        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.ollama}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read(4_194_304))
        vectors = data.get("embeddings")
        inputs = body.get("input") or []
        if isinstance(vectors, list) and len(vectors) == len(inputs):
            return [v if isinstance(v, list) and v else None for v in vectors]
        return None

    def embed_batch(self, texts: list[str]) -> tuple[str | None, list[list[float] | None]]:
        """Embed a batch of strings via local Ollama /api/embed. Returns (model_used, vectors)."""
        if not texts:
            return None, []
        now = time.monotonic()
        with self._lock:
            if now < self._backoff_until:
                return self._resolved_model, [None] * len(texts)
        model = self.resolve_model()
        if not model:
            return None, [None] * len(texts)

        clipped = [t[:MAX_CHUNK_CHARS] for t in texts]
        body: dict = {
            "model": model,
            "input": clipped,
            "keep_alive": self.keep_alive,
            "truncate": True,
        }
        if self.cpu_only:
            # Keep embedding model off GPU VRAM so it never evicts or contends with the main LLM.
            body["options"] = {"num_gpu": 0, "num_ctx": self.embed_num_ctx}
        try:
            out = self._post_embed(body)
            if out is not None:
                return model, out
        except urllib.error.HTTPError as exc:
            err_detail = ""
            try:
                err_detail = exc.read(1024).decode("utf-8", "replace").strip()
            except Exception:
                pass
            if exc.code in (400, 500):
                # Retry once with shorter slices and without options if the runner rejected options or batch length.
                try:
                    fallback_body = {
                        "model": model,
                        "input": [t[:320] for t in clipped],
                        "keep_alive": self.keep_alive,
                        "truncate": True,
                    }
                    out = self._post_embed(fallback_body)
                    if out is not None:
                        return model, out
                except Exception as retry_exc:
                    err_detail = f"{err_detail}; retry={retry_exc}"
            LOG.warning(
                "RAG /api/embed HTTP %s for model=%s (%s); falling back to BM25 for %.0fs",
                exc.code, model, err_detail[:180], EMBED_BACKOFF_S,
            )
            with self._lock:
                self._backoff_until = time.monotonic() + EMBED_BACKOFF_S
        except Exception as exc:
            LOG.warning(
                "RAG /api/embed failed for model=%s (%s); falling back to BM25 for %.0fs",
                model, exc, EMBED_BACKOFF_S,
            )
            with self._lock:
                self._backoff_until = time.monotonic() + EMBED_BACKOFF_S
        return model, [None] * len(texts)

    def embed_query(self, query: str) -> tuple[str | None, array | None]:
        """Embed a single query string, memoized by (model, clipped_query)."""
        model = self.resolve_model()
        if not model:
            return None, None
        clipped = query[:MAX_CHUNK_CHARS]
        key = (model, clipped)
        with self._lock:
            cached = self._query_cache.get(key)
        if cached is not None:
            return model, _unpack_vector(cached[0], cached[1])

        used, vecs = self.embed_batch([clipped])
        vec = vecs[0] if vecs else None
        if not vec or not used:
            return used, None
        blob, dim, norm = _pack_vector(vec)
        if not blob:
            return used, None
        with self._lock:
            if len(self._query_cache) >= QUERY_CACHE_MAX:
                self._query_cache.clear()
            self._query_cache[key] = (blob, dim, norm)
        return used, _unpack_vector(blob, dim)


class WorldRAG:
    """Per-world vector index stored inside the existing `brain.sqlite3` database."""

    def __init__(
        self,
        db: sqlite3.Connection,
        ollama: str = "http://127.0.0.1:11434",
        embed_model: str = "",
        knowledge_dirs: list[Path | str] | None = None,
        embed_keep_alive: str = "2m",
        embed_timeout: float = 15.0,
        cpu_only: bool = True,
    ):
        if not is_loopback_url(ollama):
            raise ValueError(f"RAG requires a loopback Ollama URL, got: {ollama!r}")
        self.db = db
        self.ollama = ollama.rstrip("/")
        self.embedder = LocalEmbedder(
            ollama=self.ollama,
            preferred_model=embed_model,
            keep_alive=embed_keep_alive,
            timeout=embed_timeout,
            cpu_only=cpu_only,
        )
        self.knowledge_dirs: list[Path] = [Path(d) for d in (knowledge_dirs or []) if d]
        self._last_sync_at = 0.0
        self._init_schema()

    def _init_schema(self) -> None:
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS rag_chunks (
                id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                source_key TEXT NOT NULL,
                content TEXT NOT NULL,
                dimension TEXT DEFAULT '',
                metadata TEXT DEFAULT '{}',
                content_hash TEXT NOT NULL,
                embed_model TEXT DEFAULT '',
                dim INTEGER DEFAULT 0,
                vector BLOB,
                norm REAL DEFAULT 0.0,
                updated REAL NOT NULL,
                stale INTEGER DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_rag_source_stale ON rag_chunks(source, stale);
            CREATE INDEX IF NOT EXISTS idx_rag_source_key ON rag_chunks(source, source_key);
        """)
        self.db.commit()

    def set_embed_model(self, model: str) -> None:
        clean = (model or "").strip()
        if clean != self.embedder.preferred_model:
            self.embedder.preferred_model = clean
            with self.embedder._lock:
                self.embedder._checked_at = 0.0
                self.embedder._resolved_model = None
                self.embedder._backoff_until = 0.0

    # ---- indexing & staleness sync -------------------------------------------------------

    def _collect_live_documents(self) -> list[dict]:
        """Collect all currently valid, non-stale documents from brain.sqlite3 and curated folders."""
        docs: list[dict] = []

        # 1. Lessons (measured outcomes)
        try:
            for row_id, text, used in self.db.execute(
                "SELECT id, text, used FROM lessons ORDER BY used DESC LIMIT 500"
            ):
                if text and str(text).strip():
                    docs.append({
                        "source": "lesson",
                        "source_key": str(row_id),
                        "content": str(text).strip()[:MAX_CHUNK_CHARS],
                        "dimension": "",
                        "updated": float(used or 0.0),
                        "metadata": {},
                    })
        except sqlite3.Error:
            pass

        # 2. action_lookup (measured per-situation outcomes)
        try:
            for sit, act, tgt, att, succ, fail, dmg, detail, delta_json, upd in self.db.execute(
                "SELECT situation, action, target, attempts, successes, failures, damage, "
                "last_detail, last_delta, updated FROM action_lookup ORDER BY updated DESC LIMIT 500"
            ):
                dim = ""
                try:
                    parsed_sit = json.loads(sit)
                    if isinstance(parsed_sit, list) and parsed_sit:
                        dim = str(parsed_sit[0])
                except Exception:
                    pass
                delta_str = ""
                try:
                    delta = {k.split(":")[-1]: v for k, v in json.loads(delta_json or "{}").items() if v}
                    if delta:
                        delta_str = " gains=" + ",".join(f"{k}:{v:+d}" for k, v in sorted(delta.items()))
                except Exception:
                    pass
                target_part = f" {tgt}" if tgt else ""
                dmg_part = f" dmg={dmg:.1f}" if dmg else ""
                detail_part = f" ({str(detail)[:90]})" if detail else ""
                text = f"Outcome {act}{target_part}: {succ}/{att} ok ({fail} fail){delta_str}{dmg_part}{detail_part}"
                docs.append({
                    "source": "action_lookup",
                    "source_key": f"{sit}|{act}|{tgt}",
                    "content": text[:MAX_CHUNK_CHARS],
                    "dimension": dim,
                    "updated": float(upd or 0.0),
                    "metadata": {"attempts": att, "successes": succ, "failures": fail},
                })
        except sqlite3.Error:
            pass

        # 3. Notes
        try:
            for row_id, text, used, times in self.db.execute(
                "SELECT id, text, used, times FROM notes ORDER BY used DESC LIMIT 500"
            ):
                if text and str(text).strip():
                    docs.append({
                        "source": "note",
                        "source_key": str(row_id),
                        "content": str(text).strip()[:MAX_CHUNK_CHARS],
                        "dimension": "",
                        "updated": float(used or 0.0),
                        "metadata": {"times": int(times or 1)},
                    })
        except sqlite3.Error:
            pass

        # 4. Discoveries (discovered items + waypoint/discovery events)
        try:
            for item, first, dim, x, y, z in self.db.execute(
                "SELECT item, first, dimension, x, y, z FROM discovered_items ORDER BY first DESC LIMIT 300"
            ):
                docs.append({
                    "source": "discovery",
                    "source_key": f"item:{item}",
                    "content": f"Discovered {item} in {dim} at [{x},{y},{z}]"[:MAX_CHUNK_CHARS],
                    "dimension": str(dim or ""),
                    "updated": float(first or 0.0),
                    "metadata": {"item": item},
                })
        except sqlite3.Error:
            pass

        try:
            for name, dim, x, y, z, note, upd in self.db.execute(
                "SELECT name, dimension, x, y, z, note, updated FROM waypoints "
                "WHERE name NOT IN ('last_position', 'first_spawn') ORDER BY updated DESC LIMIT 128"
            ):
                note_part = f": {note}" if note else ""
                docs.append({
                    "source": "discovery",
                    "source_key": f"waypoint:{name}",
                    "content": f"Waypoint '{name}' in {dim} at [{x},{y},{z}]{note_part}"[:MAX_CHUNK_CHARS],
                    "dimension": str(dim or ""),
                    "updated": float(upd or 0.0),
                    "metadata": {"waypoint": name},
                })
        except sqlite3.Error:
            pass

        # 5. Saved skills (ONLY active/probation non-disabled generated skills; never disabled/stale!)
        try:
            for sid, desc, code, succ, fail, created in self.db.execute(
                "SELECT id, description, code, successes, failures, created FROM skills "
                "WHERE disabled=0 AND created>0 ORDER BY successes DESC, created DESC LIMIT 64"
            ):
                summary = (desc or "").strip()
                if not summary and code:
                    summary = " ".join(str(code).split())[:180]
                if summary:
                    text = f"Saved skill ({succ} ok, {fail} fail): {summary}"
                    docs.append({
                        "source": "skill",
                        "source_key": str(sid),
                        "content": text[:MAX_CHUNK_CHARS],
                        "dimension": "",
                        "updated": float(created or 0.0),
                        "metadata": {"skill_id": sid, "successes": succ, "failures": fail},
                    })
        except sqlite3.Error:
            pass

        # 6. Optional curated Minecraft knowledge folders (user-extensible .md / .txt / .json)
        seen_files: set[str] = set()
        for folder in self.knowledge_dirs:
            if not folder or not folder.is_dir():
                continue
            try:
                entries = sorted(folder.rglob("*"))
            except OSError:
                continue
            for path in entries:
                if not path.is_file() or path.suffix.lower() not in (".md", ".txt", ".json"):
                    continue
                try:
                    resolved = str(path.resolve())
                    if resolved in seen_files:
                        continue
                    seen_files.add(resolved)
                    stat = path.stat()
                    if stat.st_size > 262_144:  # Cap individual files at 256 KiB
                        continue
                    raw = path.read_text(encoding="utf-8", errors="replace")
                    rel = str(path.relative_to(folder))
                    if path.suffix.lower() == ".json":
                        chunks = _chunk_json_knowledge(raw, rel)
                    else:
                        chunks = _chunk_markdown(raw, rel)
                    for chunk_key, content in chunks:
                        if not content.strip():
                            continue
                        docs.append({
                            "source": "knowledge",
                            "source_key": f"{resolved}::{chunk_key}",
                            "content": content.strip()[:MAX_CHUNK_CHARS],
                            "dimension": "",
                            "updated": float(stat.st_mtime),
                            "metadata": {"file": rel},
                        })
                except OSError:
                    continue

        return docs

    def sync(self, embed: bool = True, max_new_embeds: int = 32) -> dict:
        """Synchronize rag_chunks with live DB tables & knowledge folders; purge stale entries."""
        docs = self._collect_live_documents()
        live_ids: set[str] = set()
        existing = {
            row[0]: (row[1], row[2], row[3])
            for row in self.db.execute("SELECT id, content_hash, embed_model, dim FROM rag_chunks")
        }

        to_upsert: list[tuple[str, dict, str]] = []
        needs_embed: list[tuple[str, str]] = []
        for doc in docs:
            cid = _hash_text(f"{doc['source']}|{doc['source_key']}")[:32]
            live_ids.add(cid)
            chash = _hash_text(doc["content"])
            prev = existing.get(cid)
            if prev is None or prev[0] != chash:
                to_upsert.append((cid, doc, chash))
                needs_embed.append((cid, doc["content"]))
            elif embed and (not prev[1] or prev[2] <= 0):
                needs_embed.append((cid, doc["content"]))

        # Purge any chunks whose backing record/file was deleted, disabled, or replaced.
        stale_ids = [cid for cid in existing if cid not in live_ids]
        now = time.time()

        with self.db:
            if stale_ids:
                for i in range(0, len(stale_ids), 200):
                    batch = stale_ids[i : i + 200]
                    placeholders = ",".join("?" for _ in batch)
                    self.db.execute(f"DELETE FROM rag_chunks WHERE id IN ({placeholders})", batch)
            for cid, doc, chash in to_upsert:
                self.db.execute(
                    """
                    INSERT INTO rag_chunks
                        (id, source, source_key, content, dimension, metadata, content_hash,
                         embed_model, dim, vector, norm, updated, stale)
                    VALUES (?,?,?,?,?,?,?, '', 0, NULL, 0.0, ?, 0)
                    ON CONFLICT(id) DO UPDATE SET
                        content=excluded.content,
                        dimension=excluded.dimension,
                        metadata=excluded.metadata,
                        content_hash=excluded.content_hash,
                        embed_model='',
                        dim=0,
                        vector=NULL,
                        norm=0.0,
                        updated=excluded.updated,
                        stale=0
                    """,
                    (
                        cid,
                        doc["source"],
                        doc["source_key"],
                        doc["content"],
                        doc["dimension"],
                        json.dumps(doc["metadata"], separators=(",", ":")),
                        chash,
                        doc["updated"] or now,
                    ),
                )
            # Enforce hard storage cap
            total = self.db.execute("SELECT COUNT(*) FROM rag_chunks").fetchone()[0]
            if total > MAX_RAG_CHUNKS:
                self.db.execute(
                    "DELETE FROM rag_chunks WHERE id IN "
                    "(SELECT id FROM rag_chunks ORDER BY CASE WHEN source='knowledge' THEN 1 ELSE 0 END, "
                    "updated ASC LIMIT ?)",
                    (total - MAX_RAG_CHUNKS,),
                )

        embedded_count = 0
        used_model = None
        if embed and needs_embed:
            pending = needs_embed[:max_new_embeds] if max_new_embeds > 0 else needs_embed
            for i in range(0, len(pending), EMBED_BATCH_SIZE):
                chunk_slice = pending[i : i + EMBED_BATCH_SIZE]
                model_name, vecs = self.embedder.embed_batch([c[1] for c in chunk_slice])
                if not model_name:
                    break
                used_model = model_name
                updates = []
                for (cid, _), vec in zip(chunk_slice, vecs):
                    if vec:
                        blob, dim, norm = _pack_vector(vec)
                        if blob:
                            updates.append((model_name, dim, blob, norm, cid))
                if updates:
                    with self.db:
                        self.db.executemany(
                            "UPDATE rag_chunks SET embed_model=?, dim=?, vector=?, norm=? WHERE id=?",
                            updates,
                        )
                    embedded_count += len(updates)
                else:
                    break

        self._last_sync_at = time.monotonic()
        return {
            "live": len(live_ids),
            "upserted": len(to_upsert),
            "purged": len(stale_ids),
            "embedded": embedded_count,
            "embed_model": used_model or self.embedder._resolved_model,
        }

    def mark_stale(self, source: str, source_key: str) -> None:
        """Explicitly mark a chunk stale (so it is immediately excluded even before next sync)."""
        with self.db:
            self.db.execute(
                "UPDATE rag_chunks SET stale=1 WHERE source=? AND source_key=?",
                (source, source_key),
            )

    def retrieve(
        self,
        observation: dict,
        goal: str = "",
        top_k: int = 5,
        max_bytes: int = 3000,
        embed: bool = True,
        sync_first: bool = True,
    ) -> list[dict]:
        """Retrieve up to top_k relevant non-stale advisory chunks fitting within max_bytes."""
        if top_k <= 0 or max_bytes <= 64:
            return []

        if sync_first:
            self.sync(embed=embed, max_new_embeds=32)

        rows = self.db.execute(
            "SELECT id, source, content, dimension, embed_model, dim, vector, updated "
            "FROM rag_chunks WHERE stale=0"
        ).fetchall()
        if not rows:
            return []

        query_text = build_situation_query(observation, goal=goal)
        q_tokens = _tokenize(query_text)
        cur_dim = str(observation.get("dimension") or "")

        q_model: str | None = None
        q_vec: array | None = None
        if embed:
            q_model, q_vec = self.embedder.embed_query(query_text)

        scored: list[tuple[float, str, str]] = []
        now = time.time()

        for cid, source, content, chunk_dim, chunk_model, dim, blob, updated in rows:
            # Skip mismatched dimension entries when dimension is explicitly scoped (e.g. Nether vs Overworld)
            if cur_dim and chunk_dim and chunk_dim != cur_dim:
                continue

            vec_score = None
            if q_vec is not None and q_model and chunk_model == q_model and blob and dim == len(q_vec):
                c_vec = _unpack_vector(blob, dim)
                if c_vec is not None:
                    vec_score = _dot_unit(q_vec, c_vec)

            lex_score = _bm25_score(q_tokens, _tokenize(content))

            if vec_score is not None:
                # Primary cosine similarity + light normalized lexical boost for exact item/block IDs
                combined = vec_score + min(0.15, lex_score * 0.03)
                if combined < MIN_COSINE_SCORE:
                    continue
            else:
                if lex_score < MIN_BM25_SCORE:
                    continue
                # Normalize BM25 roughly into [0, 1] for consistent ranking/reporting
                combined = min(0.95, lex_score / (lex_score + 2.5))

            # Mild recency bonus for world-local measured outcomes/notes
            if source in ("lesson", "action_lookup", "note") and updated and now - updated < 3600:
                combined += 0.02

            scored.append((round(combined, 3), source, content))

        if not scored:
            return []

        scored.sort(key=lambda item: item[0], reverse=True)

        # Pack top-k inside strict UTF-8 byte budget (including JSON envelope overhead)
        selected: list[dict] = []
        seen_content: set[str] = set()
        used_bytes = 2  # "[]"
        for score, source, content in scored:
            if len(selected) >= top_k:
                break
            norm_key = content.strip().lower()
            if norm_key in seen_content:
                continue
            entry = {"source": source, "score": score, "text": content}
            encoded = json.dumps(entry, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            sep = 1 if selected else 0
            if used_bytes + sep + len(encoded) > max_bytes:
                # Try fitting a trimmed snippet if there is meaningful room left
                remaining = max_bytes - used_bytes - sep - 48
                if remaining >= 64:
                    trimmed_entry = {"source": source, "score": score, "text": content[:remaining].rstrip()}
                    encoded = json.dumps(trimmed_entry, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
                    if used_bytes + sep + len(encoded) <= max_bytes:
                        selected.append(trimmed_entry)
                        seen_content.add(norm_key)
                        used_bytes += sep + len(encoded)
                continue
            selected.append(entry)
            seen_content.add(norm_key)
            used_bytes += sep + len(encoded)

        return selected

    def stats(self) -> dict:
        rows = self.db.execute(
            "SELECT source, COUNT(*), SUM(CASE WHEN vector IS NOT NULL THEN 1 ELSE 0 END) "
            "FROM rag_chunks WHERE stale=0 GROUP BY source"
        ).fetchall()
        by_source = {r[0]: {"chunks": r[1], "embedded": int(r[2] or 0)} for r in rows}
        return {
            "total_chunks": sum(v["chunks"] for v in by_source.values()),
            "total_embedded": sum(v["embedded"] for v in by_source.values()),
            "embed_model": self.embedder._resolved_model,
            "by_source": by_source,
        }
