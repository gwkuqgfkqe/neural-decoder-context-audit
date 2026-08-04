"""Local integrity tests for the public-data downloader."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from scripts.download_public_data import _verify_asset


class DownloadManifestTests(unittest.TestCase):
    def _asset(self, payload: bytes) -> dict[str, object]:
        return {
            "size_bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    def test_valid_asset_passes_integrity_check(self) -> None:
        payload = b"small test asset"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "asset.bin"
            path.write_bytes(payload)
            _verify_asset(path, self._asset(payload))

    def test_size_mismatch_is_rejected(self) -> None:
        payload = b"small test asset"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "asset.bin"
            path.write_bytes(payload)
            asset = self._asset(payload)
            asset["size_bytes"] = len(payload) + 1
            with self.assertRaisesRegex(ValueError, "Size mismatch"):
                _verify_asset(path, asset)

    def test_digest_mismatch_is_rejected(self) -> None:
        payload = b"small test asset"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "asset.bin"
            path.write_bytes(payload)
            asset = self._asset(payload)
            asset["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                _verify_asset(path, asset)


if __name__ == "__main__":
    unittest.main()
