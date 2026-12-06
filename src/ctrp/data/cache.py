"""On-disk cache for raw ClinicalTrials.gov API pages.

Layout::

    <root>/<snapshot_date>/<query_hash>/page_0001.json
    <root>/<snapshot_date>/<query_hash>/manifest.json

The snapshot date is part of the path because study statuses change over time; without it a
dataset could not be reproduced. Writes are atomic (temp file + rename), and unreadable or
malformed pages are treated as cache misses.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def query_hash(params: dict[str, Any]) -> str:
    """Stable short hash of query parameters (key order does not matter)."""
    canonical = json.dumps(params, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class PageCache:
    """Cache of API result pages for one (snapshot date, query) pair."""

    def __init__(self, root: Path | str, snapshot_date: str, params: dict[str, Any]) -> None:
        self.params = params
        self.dir = Path(root) / snapshot_date / query_hash(params)
        self.snapshot_date = snapshot_date

    def page_path(self, page_number: int) -> Path:
        return self.dir / f"page_{page_number:04d}.json"

    @property
    def manifest_path(self) -> Path:
        return self.dir / "manifest.json"

    def read_page(self, page_number: int) -> dict[str, Any] | None:
        """Return the cached page, or None if absent or corrupt (corrupt files are removed)."""
        path = self.page_path(page_number)
        if not path.exists():
            return None
        try:
            page = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            path.unlink(missing_ok=True)
            return None
        if not isinstance(page, dict) or not isinstance(page.get("studies"), list):
            path.unlink(missing_ok=True)
            return None
        return page

    def write_page(self, page_number: int, page: dict[str, Any]) -> None:
        _atomic_write_json(self.page_path(page_number), page)

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        _atomic_write_json(self.manifest_path, manifest)

    def read_manifest(self) -> dict[str, Any] | None:
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def read_all_studies(self) -> list[dict[str, Any]]:
        """All studies of a *complete* snapshot (raises if the download was not finished)."""
        manifest = self.read_manifest()
        if not manifest or not manifest.get("complete"):
            raise FileNotFoundError(f"No complete snapshot in {self.dir}; run `ctrp fetch` first")
        studies: list[dict[str, Any]] = []
        for number in range(1, int(manifest["n_pages"]) + 1):
            page = self.read_page(number)
            if page is None:
                raise FileNotFoundError(f"Missing or corrupt cached page {number} in {self.dir}")
            studies.extend(page["studies"])
        if len(studies) != manifest["n_records"]:
            raise ValueError("Cached record count does not match the manifest")
        return studies
