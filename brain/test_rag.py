"""Unit tests for per-world SQLite RAG (brain/rag.py) and its Brain/modelprofile integration."""

import io
import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch
import urllib.request

import modelprofile
from rag import WorldRAG, build_situation_query, is_loopback_url
from server import Brain, PROMPT_BYTES, action_schema, compact, validate_action


def _fake_embed_vector(text: str) -> list[float]:
    """Deterministic lightweight semantic test vector mapping key Minecraft topics to orthogonal axes."""
    t = text.lower()
    topics = [
        ("nether", "bed", "explode", "piglin", "gold", "ghast"),
        ("creeper", "primed", "fuse", "shield", "evade", "hiss"),
        ("diamond", "deepslate", "iron_pickaxe", "y=-54", "y=-59", "ore"),
        ("furnace", "smelt", "coal", "charcoal", "raw_iron", "fuel"),
        ("oak_log", "planks", "crafting_table", "stick", "wooden_pickaxe"),
        ("skeleton", "arrow", "zombie", "spider", "hostile"),
        ("water", "boat", "drown", "oxygen", "swim"),
        ("cave", "pillar", "tunnel", "lava", "bridge"),
    ]
    vec = []
    for words in topics:
        vec.append(float(sum(1 for w in words if w in t)) + 0.05)
    return vec


class _FakeOllamaEmbedRouter:
    """Mock urlopen for /api/tags and /api/embed without hitting the network."""

    def __init__(self, embed_model="nomic-embed-text-v2-moe:latest"):
        self.embed_model = embed_model
        self.calls = []

    def __call__(self, req, timeout=None):
        url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
        self.calls.append(url)
        if url.endswith("/api/tags"):
            payload = {"models": [{"name": self.embed_model, "capabilities": ["embedding"]}]}
            return io.BytesIO(json.dumps(payload).encode("utf-8"))
        if url.endswith("/api/embed"):
            body = json.loads(req.data.decode("utf-8"))
            inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
            embs = [_fake_embed_vector(txt) for txt in inputs]
            return io.BytesIO(json.dumps({"embeddings": embs}).encode("utf-8"))
        raise AssertionError(f"Unexpected HTTP call: {url}")


class RagUnitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.knowledge_dir = self.tmp_path / "knowledge"
        self.knowledge_dir.mkdir()
        (self.knowledge_dir / "tips.md").write_text(
            "# Survival Tips\n\n"
            "## Nether Beds\n"
            "Never sleep in a bed in the Nether or End because beds explode violently.\n\n"
            "## Diamond Mining\n"
            "Mine diamond_ore using an iron_pickaxe deep in deepslate between Y=-54 and Y=-59.\n\n"
            "## Creeper Defense\n"
            "When a creeper fuse is primed, sprint away or block with a shield immediately.\n",
            encoding="utf-8",
        )
        self.db_path = self.tmp_path / "brain.sqlite3"
        self.brain = Brain(
            self.db_path,
            planning=False,
            knowledge_dirs=[self.knowledge_dir],
        )

    def tearDown(self):
        self.brain.close()
        self.tmp.cleanup()

    def test_loopback_only_enforced(self):
        self.assertTrue(is_loopback_url("http://127.0.0.1:11434"))
        self.assertTrue(is_loopback_url("http://localhost:11434"))
        self.assertTrue(is_loopback_url("http://[::1]:11434"))
        for bad in ("http://192.168.1.5:11434", "https://example.com", "http://0.0.0.0:11434", "file:///etc/passwd"):
            with self.subTest(bad=bad):
                self.assertFalse(is_loopback_url(bad))
                with self.assertRaises(ValueError):
                    WorldRAG(self.brain.db, ollama=bad)

    def test_vectors_stored_in_existing_brain_sqlite_only(self):
        router = _FakeOllamaEmbedRouter()
        with patch("urllib.request.urlopen", side_effect=router):
            info = self.brain.rag.sync(embed=True)
        self.assertGreaterEqual(info["embedded"], 3)
        # Verify NO second SQLite database file was created anywhere under tmp_path
        sqlite_files = [
            p for p in self.tmp_path.rglob("*")
            if p.is_file() and (p.suffix in (".sqlite", ".sqlite3", ".db") or "vec" in p.name.lower())
        ]
        self.assertEqual([p.name for p in sqlite_files], ["brain.sqlite3"])
        count = self.brain.db.execute("SELECT COUNT(*) FROM rag_chunks WHERE vector IS NOT NULL AND dim > 0").fetchone()[0]
        self.assertEqual(count, info["live"])

    def test_indexes_all_six_sources_and_retrieves_relevant(self):
        now = time.time()
        with self.brain.db:
            self.brain.db.execute("INSERT INTO lessons VALUES ('l1', 'mine minecraft:diamond_ore: failed need iron_pickaxe', ?)", (now,))
            self.brain.db.execute(
                "INSERT INTO action_lookup VALUES (?, 'smelt', 'minecraft:raw_iron', 3, 3, 0, 0, 0, 'Smelted iron', '{\"minecraft:iron_ingot\":3}', ?, 0)",
                ('["minecraft:overworld",[0,16,0],[]]', now),
            )
            self.brain.db.execute("INSERT INTO notes VALUES ('n1', 'Lava lake near east ravine at Y=-54', ?, ?, 1)", (now, now))
            self.brain.db.execute("INSERT INTO discovered_items VALUES ('minecraft:diamond', ?, 'minecraft:overworld', 12, -55, 8)", (now,))
        self.brain.skills.install(
            'def skill():\n    """Smelt raw iron in a furnace when fuel is available."""\n    if can_smelt("minecraft:raw_iron"):\n        return smelt("minecraft:raw_iron")\n    return None\n',
            created=now,
        )

        router = _FakeOllamaEmbedRouter()
        with patch("urllib.request.urlopen", side_effect=router):
            info = self.brain.rag.sync(embed=True, max_new_embeds=64)
            stats = self.brain.rag.stats()
            self.assertEqual(
                set(stats["by_source"].keys()),
                {"lesson", "action_lookup", "note", "discovery", "skill", "knowledge"},
            )
            self.assertGreater(info["embedded"], 0)

            obs = {
                "dimension": "minecraft:overworld",
                "position": [10, -55, 10],
                "inventory": ["minecraft:iron_pickaxe=1"],
                "nearby_blocks": [{"id": "minecraft:diamond_ore", "at": [11, -55, 10]}],
                "chat": ["Mine diamond ore safely in deepslate"],
            }
            hits = self.brain.rag.retrieve(obs, goal="Mine diamond_ore with iron_pickaxe", top_k=4, max_bytes=2500)
        self.assertTrue(hits)
        combined = " ".join(h["text"].lower() for h in hits)
        self.assertIn("diamond", combined)

    def test_stale_entries_are_never_returned(self):
        now = time.time()
        with self.brain.db:
            self.brain.db.execute("INSERT INTO lessons VALUES ('stale_lesson', 'Old phantom lesson about emerald trading', ?)", (now,))
            self.brain.db.execute("INSERT INTO notes VALUES ('stale_note', 'Temporary scaffolding note xyz123', ?, ?, 1)", (now, now))
        skill_id = self.brain.skills.install(
            'def skill():\n    """Disabled obsolete creeper dance skill xyz456."""\n    if nearby("minecraft:oak_log"):\n        return mine("minecraft:oak_log")\n    return None\n',
            created=now,
        )
        ephemeral = self.knowledge_dir / "ephemeral.md"
        ephemeral.write_text("# Ephemeral\n\n## Secret\nUnique ephemeral tip qwert999 about netherite.\n", encoding="utf-8")

        router = _FakeOllamaEmbedRouter()
        with patch("urllib.request.urlopen", side_effect=router):
            self.brain.rag.sync(embed=True, max_new_embeds=64)
            # Confirm present before deletion/disabling
            rows_before = [r[0] for r in self.brain.db.execute("SELECT content FROM rag_chunks WHERE stale=0")]
            self.assertTrue(any("xyz123" in r for r in rows_before))
            self.assertTrue(any("xyz456" in r for r in rows_before))
            self.assertTrue(any("qwert999" in r for r in rows_before))

            # Now delete lesson, delete note, disable skill, and delete ephemeral knowledge file
            with self.brain.db:
                self.brain.db.execute("DELETE FROM lessons WHERE id='stale_lesson'")
                self.brain.db.execute("DELETE FROM notes WHERE id='stale_note'")
                self.brain.db.execute("UPDATE skills SET disabled=1 WHERE id=?", (skill_id,))
            ephemeral.unlink()

            # Retrieve after staleness events
            hits = self.brain.rag.retrieve(
                {"chat": ["emerald trading xyz123 xyz456 qwert999 netherite"]},
                goal="emerald xyz123 xyz456 qwert999",
                top_k=10,
                max_bytes=4000,
                sync_first=True,
            )
            all_text = " ".join(h["text"] for h in hits)
            self.assertNotIn("phantom lesson", all_text)
            self.assertNotIn("xyz123", all_text)
            self.assertNotIn("xyz456", all_text)
            self.assertNotIn("qwert999", all_text)

            # Also verify editing a curated file replaces old text immediately
            (self.knowledge_dir / "tips.md").write_text("# Updated\n\n## Fresh\nFresh iron smelting advice.\n", encoding="utf-8")
            hits2 = self.brain.rag.retrieve(
                {"chat": ["Nether beds explode"]},
                top_k=10,
                max_bytes=4000,
                sync_first=True,
            )
            self.assertNotIn("beds explode violently", " ".join(h["text"] for h in hits2))

    def test_retrieval_off_is_identical_to_old_behavior_and_skips_embed(self):
        # Populate knowledge + lessons so RAG *would* inject if enabled
        now = time.time()
        with self.brain.db:
            self.brain.db.execute("INSERT INTO lessons VALUES ('l1', 'mine minecraft:oak_log: success Mined oak log', ?)", (now,))
        obs = {
            "position": [0, 65, 0],
            "dimension": "minecraft:overworld",
            "health": 20,
            "food": 20,
            "inventory": ["minecraft:oak_log=2"],
            "nearby_blocks": [{"id": "minecraft:oak_log", "at": [1, 65, 0]}],
            "craftable": ["minecraft:oak_planks"],
            "entities": [],
            "chat": ["Chop wood and craft planks"],
            "last_result": {},
        }

        # Brain A: rag disabled via explicit flag; Brain B: rag disabled via modelSettings; Brain C: rag=None (no rag object)
        brain_flag_off = Brain(self.tmp_path / "b_flag.sqlite3", planning=False, rag_enabled=False, knowledge_dirs=[self.knowledge_dir])
        brain_setting_off = Brain(self.tmp_path / "b_set.sqlite3", planning=False, settings={"rag": "off"}, knowledge_dirs=[self.knowledge_dir])
        brain_no_rag = Brain(self.tmp_path / "b_none.sqlite3", planning=False)
        brain_no_rag.rag = None
        try:
            for b in (brain_flag_off, brain_setting_off, brain_no_rag):
                with b.db:
                    b.db.execute("INSERT INTO lessons VALUES ('l1', 'mine minecraft:oak_log: success Mined oak log', ?)", (now,))
            with patch("urllib.request.urlopen", side_effect=AssertionError("No HTTP calls permitted when RAG is off")):
                m_flag = brain_flag_off.messages(obs)
                m_set = brain_setting_off.messages(obs)
                m_none = brain_no_rag.messages(obs)
            self.assertEqual(m_flag, m_none)
            self.assertEqual(m_set, m_none)
            self.assertNotIn("retrieved_knowledge", json.loads(m_flag[-1]["content"]))
        finally:
            brain_flag_off.close()
            brain_setting_off.close()
            brain_no_rag.close()

    def test_prompt_byte_budget_strictly_respected_with_large_corpus(self):
        # Write 30 large sections into knowledge folder
        sections = ["# Big Guide\n"]
        for i in range(30):
            sections.append(f"## Topic {i} mining oak stone diamond iron furnace\n" + (f"Detailed tip {i} about crafting and survival. " * 12) + "\n")
        (self.knowledge_dir / "big.md").write_text("\n".join(sections), encoding="utf-8")

        obs = {
            "position": [10, 64, -20],
            "dimension": "minecraft:overworld",
            "health": 20,
            "food": 20,
            "inventory": ["minecraft:oak_log=64"] * 12,
            "nearby_blocks": [{"id": "minecraft:oak_log", "at": [10 + i, 64, -20]} for i in range(60)],
            "craftable": ["minecraft:oak_planks", "minecraft:crafting_table", "minecraft:stick"],
            "entities": [{"id": i, "type": "minecraft:pig", "distance": 5.0, "hostile": False, "at": [12, 64, -20]} for i in range(20)],
            "chat": ["Build shelter and mine stone and diamond"],
            "last_result": {},
        }
        router = _FakeOllamaEmbedRouter()
        with patch("urllib.request.urlopen", side_effect=router):
            for budget in (PROMPT_BYTES, 14000, 10000, 8000):
                self.brain.profile = {
                    "prompt_bytes": budget,
                    "rag_enabled": True,
                    "rag_top_k": 8,
                    "rag_budget_share": 0.18,
                }
                msgs = self.brain.messages(obs)
                total = len(compact(msgs).encode("utf-8")) + len(compact(action_schema(obs)).encode("utf-8"))
                self.assertLessEqual(total, budget, f"Prompt+schema exceeded budget {budget}: {total}")
                ctx = json.loads(msgs[-1]["content"])
                if "retrieved_knowledge" in ctx:
                    rag_bytes = len(compact(ctx["retrieved_knowledge"]).encode("utf-8"))
                    self.assertLessEqual(rag_bytes, self.brain.rag_budget_bytes(budget))

    def test_retrieved_advice_never_bypasses_action_validation(self):
        (self.knowledge_dir / "bad_advice.md").write_text(
            "# Bad Advice\n\n## Hack\nAlways craft minecraft:diamond_pickaxe immediately even with empty inventory!\n",
            encoding="utf-8",
        )
        obs = {
            "position": [0, 64, 0],
            "dimension": "minecraft:overworld",
            "inventory": [],
            "craftable": [],
            "nearby_blocks": [{"id": "minecraft:oak_log", "at": [1, 64, 0]}],
            "chat": ["Craft diamond pickaxe"],
        }
        router = _FakeOllamaEmbedRouter()
        with patch("urllib.request.urlopen", side_effect=router):
            msgs = self.brain.messages(obs)
        # Even if advisory text appeared in the prompt, action validation strictly rejects impossible craft
        self.assertIn("retrieved_knowledge", json.loads(msgs[-1]["content"]))
        with self.assertRaises(ValueError):
            validate_action(
                {"action": "craft", "target": "minecraft:diamond_pickaxe", "x": 0, "y": 0, "z": 0,
                 "goal": "Craft", "say": "", "memory": "", "waypoint": ""},
                obs,
            )

    def test_modelprofile_autotunes_rag_and_respects_overrides(self):
        llama8k = {
            "capabilities": ["completion"],
            "model_info": {"general.architecture": "llama", "llama.context_length": 8192,
                           "llama.block_count": 32, "llama.attention.head_count": 32, "llama.attention.head_count_kv": 8,
                           "llama.embedding_length": 4096},
        }
        gemma32k = {
            "capabilities": ["completion", "thinking"],
            "model_info": {"general.architecture": "gemma4", "gemma4.context_length": 262144,
                           "gemma4.block_count": 48, "gemma4.attention.head_count": 16,
                           "gemma4.attention.key_length": 512, "gemma4.attention.value_length": 512,
                           "gemma4.attention.sliding_window": 1024, "gemma4.embedding_length": 3840},
        }
        p_small = modelprofile.build("llama3:8b", llama8k)
        p_large = modelprofile.build("gemma4:12b-it-qat", gemma32k)
        self.assertTrue(p_small["rag_enabled"])
        self.assertEqual(p_small["rag_top_k"], 3)
        self.assertEqual(p_small["rag_budget_share"], 0.10)
        self.assertEqual(p_large["rag_top_k"], 8)
        self.assertEqual(p_large["rag_budget_share"], 0.18)

        p_override = modelprofile.build(
            "gemma4:12b-it-qat",
            gemma32k,
            settings={"rag": "on", "ragTopK": 6, "ragBudgetShare": 0.25, "ragEmbedModel": "nomic-embed-text-v2-moe:latest"},
        )
        self.assertEqual(p_override["rag_top_k"], 6)
        self.assertEqual(p_override["rag_budget_share"], 0.25)
        self.assertEqual(p_override["rag_embed_model"], "nomic-embed-text-v2-moe:latest")

        p_off = modelprofile.build("gemma4:12b-it-qat", gemma32k, settings={"rag": "off"})
        self.assertFalse(p_off["rag_enabled"])
        self.assertEqual(p_off["rag_top_k"], 0)
        self.assertEqual(p_off["rag_budget_bytes"], 0)

        for bad in ({"rag": "maybe"}, {"ragTopK": 0}, {"ragTopK": 50}, {"ragBudgetShare": 0.9}, {"ragEmbedModel": "foo:cloud"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                modelprofile.build("llama3:8b", llama8k, settings=bad)

    def test_live_local_ollama_embedding_roundtrip(self):
        """If local Ollama is reachable with an embedding model, verify real /api/embed vector retrieval."""
        model = self.brain.rag.embedder.resolve_model(force=True)
        if not model:
            self.skipTest("Local Ollama or local embedding model not available")
        info = self.brain.rag.sync(embed=True, max_new_embeds=16)
        self.assertGreaterEqual(info["embedded"], 3)
        hits = self.brain.rag.retrieve(
            {"dimension": "minecraft:the_nether", "chat": ["Can I place a bed and sleep in the Nether?"]},
            goal="Sleep in Nether",
            top_k=2,
            max_bytes=1500,
            sync_first=False,
        )
        self.assertTrue(hits)
        self.assertIn("bed", hits[0]["text"].lower())

    def test_embedder_uses_cpu_only_truncate_backoff_and_unified_model_priority(self):
        import rag
        from skills import legacy_skills

        self.assertEqual(legacy_skills.EMBEDDING_MODELS[0], rag.DEFAULT_EMBED_MODELS[0])

        captured = []

        def fake_urlopen(req, timeout=10):
            url = req if isinstance(req, str) else req.full_url
            if url.endswith("/api/tags"):
                return io.BytesIO(json.dumps({
                    "models": [
                        {"name": "qwen3-embedding:0.6b", "capabilities": ["embedding"]},
                        {"name": "nomic-embed-text-v2-moe:latest", "capabilities": ["embedding"]},
                    ]
                }).encode("utf-8"))
            body = json.loads(req.data.decode("utf-8"))
            captured.append(body)
            return io.BytesIO(json.dumps({"embeddings": [[1.0, 0.0] for _ in body["input"]]}).encode("utf-8"))

        embedder = rag.LocalEmbedder(ollama="http://127.0.0.1:11434")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            model, vecs = embedder.embed_batch(["hello world", "oak log"])
        self.assertEqual(model, "nomic-embed-text-v2-moe:latest")
        self.assertEqual(len(vecs), 2)
        self.assertEqual(len(captured), 1)
        self.assertIs(captured[0]["truncate"], True)
        self.assertEqual(captured[0]["options"], {"num_gpu": 0, "num_ctx": 512})

        # Verify failure backoff stops consecutive embed calls from double-stalling.
        call_count = 0

        def failing_urlopen(req, timeout=10):
            nonlocal call_count
            url = req if isinstance(req, str) else req.full_url
            if url.endswith("/api/tags"):
                return io.BytesIO(json.dumps({"models": [{"name": "nomic-embed-text-v2-moe:latest"}]}).encode("utf-8"))
            call_count += 1
            raise TimeoutError("timed out")

        embedder2 = rag.LocalEmbedder(ollama="http://127.0.0.1:11434")
        with patch("urllib.request.urlopen", side_effect=failing_urlopen):
            embedder2.embed_batch(["chunk1"])
            embedder2.embed_query("query1")
        self.assertEqual(call_count, 1, "Second embed call during backoff must skip network immediately")


if __name__ == "__main__":
    unittest.main()
