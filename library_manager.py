"""
VibeCode Desktop — Library Manager (V4).

Persistent local song library stored in:
  ~/Library/Application Support/VibeCode/Library/

Each processed song gets a subfolder (keyed by file hash) containing:
  • vocals.wav       — isolated vocal stem
  • no_vocals.wav    — backing track (everything minus vocals)
  • guide.npy        — pre-computed melody guide (N×2: time_s, midi)

A root metadata.json maps hashes → song metadata for fast listing.
"""

import hashlib
import json
import os
import shutil
from datetime import datetime

import numpy as np


def _library_root() -> str:
    """Return the canonical library path, creating it if needed."""
    base = os.path.expanduser("~/Library/Application Support/VibeCode/Library")
    os.makedirs(base, exist_ok=True)
    return base


def _meta_path() -> str:
    return os.path.join(_library_root(), "metadata.json")


def _file_hash(path: str) -> str:
    """Quick hash of the first 4 MB + file size for identity."""
    h = hashlib.sha256()
    h.update(str(os.path.getsize(path)).encode())
    with open(path, "rb") as f:
        h.update(f.read(4 * 1024 * 1024))
    return h.hexdigest()[:16]


# ═══════════════════════════════════════════════════════════════════════
#  Library Manager
# ═══════════════════════════════════════════════════════════════════════

class LibraryManager:
    """CRUD for the local song library."""

    def __init__(self):
        self._meta: dict = {}
        self._load_meta()

    # ── Public API ─────────────────────────────────────────────────

    def list_songs(self) -> list[dict]:
        """Return list of song metadata dicts, newest first."""
        songs = list(self._meta.values())
        songs.sort(key=lambda s: s.get("added", ""), reverse=True)
        return songs

    def has_song(self, original_path: str) -> bool:
        """Check if a song has already been processed (by file hash)."""
        if not os.path.exists(original_path):
            return False
        h = _file_hash(original_path)
        return h in self._meta and self._verify_files(h)

    def get_song(self, original_path: str) -> dict | None:
        """Return cached song metadata, or None."""
        if not os.path.exists(original_path):
            return None
        h = _file_hash(original_path)
        if h in self._meta and self._verify_files(h):
            return self._meta[h]
        return None

    def get_song_by_id(self, song_id: str) -> dict | None:
        """Return cached song metadata by its hash id."""
        if song_id in self._meta and self._verify_files(song_id):
            return self._meta[song_id]
        return None

    def add_song(
        self,
        original_path: str,
        vocals_path: str,
        no_vocals_path: str,
        guide_melody: np.ndarray,
    ) -> dict:
        """Copy stems + guide into the library and return the metadata entry."""
        h = _file_hash(original_path)
        song_dir = os.path.join(_library_root(), h)
        os.makedirs(song_dir, exist_ok=True)

        # Copy stems
        dst_vocals = os.path.join(song_dir, "vocals.wav")
        dst_backing = os.path.join(song_dir, "no_vocals.wav")
        dst_guide = os.path.join(song_dir, "guide.npy")

        shutil.copy2(vocals_path, dst_vocals)
        shutil.copy2(no_vocals_path, dst_backing)
        np.save(dst_guide, guide_melody)

        entry = {
            "id": h,
            "title": os.path.splitext(os.path.basename(original_path))[0],
            "original_path": original_path,
            "vocals_path": dst_vocals,
            "backing_path": dst_backing,
            "guide_path": dst_guide,
            "added": datetime.now().isoformat(timespec="seconds"),
        }
        self._meta[h] = entry
        self._save_meta()
        return entry

    def remove_song(self, song_id: str):
        """Delete a song from the library."""
        if song_id in self._meta:
            song_dir = os.path.join(_library_root(), song_id)
            if os.path.isdir(song_dir):
                shutil.rmtree(song_dir, ignore_errors=True)
            del self._meta[song_id]
            self._save_meta()

    # ── Internal ───────────────────────────────────────────────────

    def _verify_files(self, song_id: str) -> bool:
        """Check that the cached files still exist on disk."""
        entry = self._meta.get(song_id)
        if not entry:
            return False
        return (
            os.path.isfile(entry.get("vocals_path", ""))
            and os.path.isfile(entry.get("backing_path", ""))
            and os.path.isfile(entry.get("guide_path", ""))
        )

    def _load_meta(self):
        path = _meta_path()
        if os.path.isfile(path):
            try:
                with open(path, "r") as f:
                    self._meta = json.load(f)
            except (json.JSONDecodeError, OSError):
                self._meta = {}
        else:
            self._meta = {}

    def _save_meta(self):
        path = _meta_path()
        with open(path, "w") as f:
            json.dump(self._meta, f, indent=2)
