"""Dataset provenance manifests.

Every prepared dataset writes a small JSON manifest recording where it came from,
its license/version, content hashes, preprocessing parameters, and split statistics.
Manifests are committed (they are tiny); the payloads they describe are not.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """Streaming SHA-256 of a file's contents."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def find_manifest(data_path: str | Path) -> Path | None:
    """Locate the standard manifest sidecar for a processed JSONL payload."""
    data_path = Path(data_path)
    candidates = [
        data_path.with_suffix(".manifest.json"),
        data_path.parent.parent / "manifests" / f"{data_path.stem}.json",
    ]
    return next((path for path in candidates if path.is_file()), None)


def data_provenance_hashes(
    data_path: str | Path,
    manifest_path: str | Path | None = None,
    *,
    require_manifest: bool = False,
) -> dict[str, str]:
    """Hash a payload and its manifest, and verify the manifest describes the payload."""
    data_path = Path(data_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    data_hash = sha256_file(data_path)
    resolved_manifest = Path(manifest_path) if manifest_path else find_manifest(data_path)
    if resolved_manifest is None:
        if require_manifest:
            raise FileNotFoundError(
                f"No provenance manifest found for {data_path}. Expected a sidecar "
                "or data/manifests/<processed-stem>.json."
            )
        return {"data_jsonl": data_hash}
    manifest = Manifest.read(resolved_manifest)
    if manifest.content_sha256 != data_hash:
        raise ValueError(
            f"Manifest content hash mismatch for {data_path}: "
            f"manifest={manifest.content_sha256}, actual={data_hash}"
        )
    return {
        "data_jsonl": data_hash,
        "manifest": sha256_file(resolved_manifest),
    }


def records_sha256(records: Any) -> str:
    """Stable hash for in-memory records used by tests and programmatic training."""
    return sha256_text("\n".join(record.to_json() for record in records) + "\n")


@dataclass
class Manifest:
    name: str
    source_url: str | None = None
    license: str | None = None
    version: str | None = None
    description: str = ""
    n_records: int = 0
    content_sha256: str | None = None
    preprocessing: dict[str, Any] = field(default_factory=dict)
    split_stats: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # "\n" line endings on every OS keep manifest hashes platform-independent.
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(self.to_dict(), fh, indent=2, sort_keys=False)
        return path

    @classmethod
    def read(cls, path: str | Path) -> Manifest:
        with open(path, encoding="utf-8") as fh:
            return cls(**json.load(fh))
