"""Select and verify a matched model for one sequencing configuration."""

import hashlib
import json
import shlex
import tempfile
from http.client import HTTPException, IncompleteRead
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("manifest.json")
BUNDLED = MANIFEST.is_file()
if BUNDLED:
    # Wheels bundle the manifest and native executable, but weights are user data.
    DEFAULT_DIR = Path.home() / ".cache/alicia/models"
    TENSOR = MANIFEST.with_name("alicia_tensor")
else:
    DEFAULT_DIR = ROOT / "models"
    MANIFEST = DEFAULT_DIR / "manifest.json"
    TENSOR = ROOT / "build/alicia_tensor"
MODELS = json.loads(MANIFEST.read_text())
PLATFORMS = tuple(dict.fromkeys(item["platform"] for item in MODELS))


def identify(platform, mode):
    for m in MODELS:
        if m["platform"] == platform and m["mode"] == mode:
            return m
    raise ValueError(f"No such model for {platform}, mode {mode}")


def _matches(path, info):
    return (
        path.stat().st_size == info["bytes"]
        and hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
    )


def verify(path, info):
    """Check local weights before inference without downloading anything."""
    command = ["alicia", "download", "--platform", info["platform"]]
    if path.parent != DEFAULT_DIR:
        command.extend(["--models", str(path.parent)])
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run {shlex.join(command)}")
    if not _matches(path, info):
        raise ValueError(f"Checksum mismatch for {path}. Run {shlex.join(command)}")


def download(directory, info):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / info["file"]
    if target.exists():
        if not target.is_file():
            raise ValueError(f"Expected a model file at {target}")
        if _matches(target, info):
            return target
    release = info["release_tag"]
    url = f"https://github.com/yanny-zhang/Alicia/releases/download/{release}/{target.name}"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / target.name
        try:
            with urlopen(url, timeout=90) as src, path.open("wb") as dest:
                copyfileobj(src, dest)
        except IncompleteRead as exc:
            raise OSError(f"Download interrupted for {target.name}. Please retry.") from exc
        except (OSError, HTTPException) as exc:
            raise OSError(f"Could not download {target.name} ({exc})") from exc
        if not _matches(path, info):
            raise ValueError(f"Checksum mismatch for downloaded {target.name}. Please retry.")
        path.replace(target)
    return target
