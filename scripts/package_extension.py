"""Build the ZIP files of a release: python scripts/package_extension.py [--out FOLDER]

Three files with the same extension inside, for the version in extension.toml:

- orlandodorival.lm_chat-vX.Y.Z.zip has the folder orlandodorival.lm_chat at its root. It is
  the one that people download and extract into a folder of extensions.
- <owner>-<repo>-windows-x86_64-vX.Y.Z.zip and <owner>-<repo>-linux-x86_64-vX.Y.Z.zip have it
  under exts/. NVIDIA's community registry asks for one of these per platform, with these names
  and this layout, in the release when it is published: a ZIP added later can be ignored.
  https://docs.omniverse.nvidia.com/kit/docs/kit-manual/latest/guide/publishing_exts.html
  The extension is only Python, so both have the same files.

.github/workflows/release.yml runs it. It needs nothing but Python 3.11 or later.
"""

import argparse
import tomllib
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTENSION_ID = "orlandodorival.lm_chat"
EXTENSION_DIR = REPO_ROOT / "exts" / EXTENSION_ID
REGISTRY_PLATFORMS = ("windows-x86_64", "linux-x86_64")


def write_zip(path: Path, root: str) -> None:
    """Write the extension folder and the license to ``path``, under the folder ``root``."""
    files = [
        (file, file.relative_to(EXTENSION_DIR))
        for file in sorted(EXTENSION_DIR.rglob("*"))
        if file.is_file() and "__pycache__" not in file.parts
    ]
    files.append((REPO_ROOT / "LICENSE", Path("LICENSE")))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for file, name in files:
            archive.write(file, f"{root}/{name.as_posix()}")


def build(out: Path) -> list[Path]:
    """Build every ZIP in ``out`` and return their paths, the one for people first."""
    with (EXTENSION_DIR / "config" / "extension.toml").open("rb") as handle:
        package = tomllib.load(handle)["package"]
    tag = f"v{package['version']}"
    repository = urlsplit(package["repository"]).path.strip("/").replace("/", "-")
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{EXTENSION_ID}-{tag}.zip"]
    write_zip(paths[0], EXTENSION_ID)
    for platform in REGISTRY_PLATFORMS:
        paths.append(out / f"{repository}-{platform}-{tag}.zip")
        write_zip(paths[-1], f"exts/{EXTENSION_ID}")
    return paths


def main() -> None:
    """Build the files and print their paths."""
    parser = argparse.ArgumentParser(description="Build the ZIP files of a release.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "dist", help="folder for the files (default: dist)")
    for path in build(parser.parse_args().out):
        print(path)


if __name__ == "__main__":
    main()
