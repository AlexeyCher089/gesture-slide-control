import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

DOWNLOAD_CHUNK_BYTES = 1024 * 1024


def download_verified(url: str, target: Path, expected_sha256: str, timeout: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        downloaded = Path(temp) / target.name
        with urlopen(url, timeout=timeout) as response, downloaded.open("wb") as file:
            shutil.copyfileobj(response, file, length=DOWNLOAD_CHUNK_BYTES)
        with downloaded.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"{target.name} checksum mismatch: {digest}")
        downloaded.replace(target)
