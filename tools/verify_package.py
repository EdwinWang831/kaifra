"""Build a local sdist and wheel, then run the packaged tests outside the checkout."""

import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def verify(tmp):
    dist = tmp / "dist"
    subprocess.run(
        ["uv", "build", "--python", sys.executable, "--out-dir", dist, ROOT], check=True
    )
    (archive,) = dist.glob("*.tar.gz")
    (wheel,) = dist.glob("*.whl")
    with tarfile.open(archive) as package:
        package.extractall(tmp / "source", filter="data")
    (source,) = (tmp / "source").iterdir()

    # Check against the checkout so an omitted fixture or test cannot silently disappear.
    for pattern in (
        "README*.md",
        "docs/*.md",
        "examples/*.py",
        "benchmarks/*.py",
        "benchmarks/README.md",
        "tests/*.py",
        "tools/verify_package.py",
    ):
        for path in ROOT.glob(pattern):
            relative = path.relative_to(ROOT)
            packed = source / relative
            if not packed.is_file() or packed.read_bytes() != path.read_bytes():
                raise SystemExit(f"Missing or stale file in sdist: {relative}")

    with ZipFile(wheel) as package:
        members = set(package.namelist())
        for path in (ROOT / "kaifra").rglob("*"):
            if path.suffix in {".py", ".metal"}:
                name = path.relative_to(ROOT).as_posix()
                if name not in members or package.read(name) != path.read_bytes():
                    raise SystemExit(f"Missing or stale file in wheel: {name}")

    env = tmp / "venv"
    subprocess.run(["uv", "venv", "--python", sys.executable, env], check=True)
    binary = env / ("Scripts" if os.name == "nt" else "bin")
    python = binary / "python"
    subprocess.run(["uv", "pip", "install", "--python", python, wheel], check=True)
    subprocess.run(["uv", "pip", "check", "--python", python], check=True)

    # Only the tests are on the search path here. Both CLI entry points must load the wheel.
    shutil.copytree(source / "tests", tmp / "tests")
    offline = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONPATH="")
    for name in ("KAIFRA_TEST_CHECKPOINT", "KAIFRA_TEST_DEEPINFER_SOURCE",
                 "KAIFRA_TEST_DEEPINFER_EXTENSION"):
        if offline.get(name):
            offline[name] = str(Path(offline[name]).resolve())
    for args in (
        [binary / "kaifra", "--help"],
        [python, "-m", "kaifra", "--help"],
        [python, "-m", "unittest", "-v"],
    ):
        subprocess.run(args, check=True, cwd=tmp, env=offline)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="kaifra-check-") as directory:
        verify(Path(directory))
