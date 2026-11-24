#!/usr/bin/env python3
"""Fetch pinned mod dependencies and verify upstream SHA-512 digests."""
import hashlib
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MINECRAFT_VERSION = "26.2"
FABRIC_LOADER_VERSION = "0.20.1"
LAUNCHER_PROFILE = f"fabric-loader-{FABRIC_LOADER_VERSION}-{MINECRAFT_VERSION}"
FILES = [
    ("fabric-carpet-26.2+v260616.jar",
     "https://cdn.modrinth.com/data/TQTTVgYE/versions/bGrLxJ8v/fabric-carpet-26.2%2Bv260616.jar",
     "8b8fac6979bd3153f5cfb4faa6bab52e1357eab814492a6658f3c0e1ac2856ad37a626c0a03a0839c39abb7bf56661f77b09d05d10ac01173bcdd373a33c6265"),
    ("fabric-api-0.161.0+26.2.jar",
     "https://cdn.modrinth.com/data/P7dR8mSH/versions/ewUK83HI/fabric-api-0.161.0%2B26.2.jar",
     "2502fa5ade78e9a120b3747bc1a9a2167d6671743bea45bf115d3174c94121aeda87c549446d1a604a9c11fb828de17a551e3514ce42f3e93069dd14bdaee55b"),
]


def main():
    directory = ROOT / "libs"
    directory.mkdir(exist_ok=True)
    for name, url, digest in FILES:
        destination = directory / name
        if destination.exists() and hashlib.sha512(destination.read_bytes()).hexdigest() == digest:
            continue
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read(10_000_001)
        if len(data) > 10_000_000 or hashlib.sha512(data).hexdigest() != digest:
            raise RuntimeError(f"Dependency checksum mismatch: {name}")
        temporary = destination.with_suffix(".part")
        temporary.write_bytes(data)
        temporary.replace(destination)
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
