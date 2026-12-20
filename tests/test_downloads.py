import hashlib
from io import BytesIO
from unittest.mock import Mock

import pytest

from gesture_control import downloads


def test_verified_download_saves_file(tmp_path, monkeypatch):
    data = b"example model"
    response = Mock(return_value=BytesIO(data))
    monkeypatch.setattr(downloads, "urlopen", response)
    target = tmp_path / "models" / "test.task"
    downloads.download_verified("test-url", target, hashlib.sha256(data).hexdigest(), 30)
    response.assert_called_once_with("test-url", timeout=30)
    assert target.read_bytes() == data


def test_bad_download_preserves_existing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "urlopen", Mock(return_value=BytesIO(b"incomplete")))
    target = tmp_path / "hagrid.zip"
    target.write_bytes(b"existing data")
    with pytest.raises(ValueError, match="checksum mismatch"):
        downloads.download_verified("test-url", target, hashlib.sha256(b"complete").hexdigest(), 90)
    assert target.read_bytes() == b"existing data"
    assert list(tmp_path.iterdir()) == [target]
