# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The Python package of the command line and the MCP server: built, installed in a folder and used.

The wheel comes from this checkout and is installed without its dependencies, which are those of the
tests, so nothing is downloaded. CI installs it on a clean Ubuntu too, with its dependencies
(``package`` in ``.github/workflows/test.yml``).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from email import message_from_bytes
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXT_DIR = REPO_ROOT / "exts" / "orlandodorival.lm_chat"
KIT_DIR = EXT_DIR / "orlandodorival" / "lm_chat" / "kit"
EXAMPLE_STAGE = REPO_ROOT / "examples" / "stages" / "gemini_industrial_cell.usda"
MCP_MODULE = "orlandodorival.lm_chat.mcp_server"

BUILD = """
import sys
from hatchling import build
print(getattr(build, sys.argv[1])(sys.argv[2]))
"""
IMPORT_ALL = """
import importlib, sys
for name in sys.argv[1:]:
    importlib.import_module(name)
print([name for name in sys.modules if name.split(".")[0] in ("omni", "carb") or ".lm_chat.kit" in name])
print(sys.modules["orlandodorival.lm_chat"].__file__)
"""


def run(*command: str | Path, **options: Any) -> subprocess.CompletedProcess[str]:  # noqa: ANN401
    done = subprocess.run(
        [*map(str, command)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
        check=False,
        **options,
    )
    print(done.stdout, done.stderr)  # pytest shows it when the test fails
    return done


def build(hook: str, folder: Path, source: Path = REPO_ROOT) -> Path:
    """The file that a hook of the build backend makes. ``pip`` calls the same hooks."""
    done = run(sys.executable, "-c", BUILD, hook, folder, cwd=source)
    assert done.returncode == 0, done.stderr
    return folder / done.stdout.split()[-1]


@pytest.fixture(scope="module")
def wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if find_spec("hatchling") is None and "CI" not in os.environ:
        pytest.skip("hatchling is not installed: pip install -r requirements-test.txt")
    return build("build_wheel", tmp_path_factory.mktemp("wheel"))


@pytest.fixture(scope="module")
def installed(wheel: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder with the package and its two commands."""
    folder = tmp_path_factory.mktemp("installed")
    # --isolated: not with the settings of the developer's pip.
    pip = ("-m", "pip", "--isolated", "--disable-pip-version-check", "install", "--no-cache-dir")
    done = run(sys.executable, *pip, "--no-index", "--no-deps", "--target", folder, wheel)
    assert done.returncode == 0, done.stderr
    return folder


def environment(installed: Path) -> dict[str, str]:
    """Where the commands are in ``PATH``, and the clone is not in ``PYTHONPATH``."""
    path = os.pathsep.join([str(installed / "bin"), os.environ["PATH"]])
    return {**os.environ, "PATH": path, "PYTHONPATH": str(installed), "PYTHONIOENCODING": "utf-8"}


def project() -> dict[str, Any]:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def modules(wheel: Path) -> list[str]:
    with zipfile.ZipFile(wheel) as archive:
        files = [Path(name) for name in archive.namelist() if name.endswith(".py")]
    return [".".join(file.with_suffix("").parts) for file in files if file.name != "__main__.py"]


def test_the_wheel_has_every_module_except_those_of_kit(wheel: Path) -> None:
    sources = [path for path in (EXT_DIR / "orlandodorival").rglob("*.py") if KIT_DIR not in path.parents]
    expected = {path.relative_to(EXT_DIR).as_posix(): path.read_bytes() for path in sources}
    with zipfile.ZipFile(wheel) as archive:
        content = {name: archive.read(name) for name in archive.namelist()}
    metadata = {name: content.pop(name) for name in list(content) if ".dist-info/" in name}
    assert content == expected
    licenses = [text for name, text in metadata.items() if name.endswith("/LICENSE")]
    assert licenses == [(REPO_ROOT / "LICENSE").read_bytes()]


def test_the_wheel_has_the_version_of_the_extension(wheel: Path) -> None:
    """``release.yml`` compares the tag with extension.toml and expects a wheel with this name."""
    with (EXT_DIR / "config" / "extension.toml").open("rb") as handle:
        version = tomllib.load(handle)["package"]["version"]
    with zipfile.ZipFile(wheel) as archive:
        name = next(name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
        metadata = message_from_bytes(archive.read(name))
        source = archive.read("orlandodorival/lm_chat/__init__.py").decode()
    assert metadata["Version"] == version
    assert f'__version__ = "{version}"' in source
    assert wheel.name == f"omni_lm_chat-{version}-py3-none-any.whl"


def test_the_source_package_builds_the_same_wheel(wheel: Path, tmp_path: Path) -> None:
    source = build("build_sdist", tmp_path)
    with zipfile.ZipFile(wheel) as archive:
        expected = {name: archive.read(name) for name in archive.namelist()}
    run(sys.executable, "-m", "tarfile", "-e", source, tmp_path / "source")
    (folder,) = (tmp_path / "source").iterdir()
    with zipfile.ZipFile(build("build_wheel", tmp_path, folder)) as archive:
        assert {name: archive.read(name) for name in archive.namelist()} == expected


def test_the_package_needs_what_the_tests_run_with() -> None:
    settings = project()
    tested = set((REPO_ROOT / "requirements-test.txt").read_text(encoding="utf-8").splitlines())
    needs = set(settings["project"]["dependencies"])
    assert {pin.split("==")[0] for pin in needs} == {"aiohttp", "mcp", "usd-core"}
    assert needs <= tested
    assert set(settings["build-system"]["requires"]) <= tested


def test_every_module_works_without_those_of_kit(wheel: Path, installed: Path, tmp_path: Path) -> None:
    done = run(sys.executable, "-c", IMPORT_ALL, *modules(wheel), cwd=tmp_path, env=environment(installed))
    assert done.returncode == 0, done.stderr
    of_kit, origin = done.stdout.splitlines()
    assert of_kit == "[]"
    assert Path(origin).is_relative_to(installed)


@pytest.mark.parametrize(
    ("command", "name", "no_such_file"),
    [
        (["lmchat"], "lmchat", 2),
        (["lmchat-mcp"], "lmchat-mcp", 1),
        ([sys.executable, "-m", MCP_MODULE], f"python -m {MCP_MODULE}", 1),
    ],
    ids=["lmchat", "lmchat-mcp", "python -m"],
)
def test_a_command_names_itself_as_the_user_typed_it(
    installed: Path, tmp_path: Path, command: list[str], name: str, no_such_file: int
) -> None:
    program, *rest = command
    if not rest:
        program = shutil.which(program, path=installed / "bin") or ""  # with .exe on Windows
    options: dict[str, Any] = {"cwd": tmp_path, "env": environment(installed)}
    assert run(program, *rest, "--help", **options).stdout.startswith(f"usage: {name} ")
    usage = run(program, *rest, **options)
    assert usage.returncode == 2
    assert f"\n{name}: error: the following arguments are required: --stage" in usage.stderr
    missing = run(program, *rest, "--stage", "missing.usda", **options)
    assert missing.returncode == no_such_file
    assert f"{name}: error: " in missing.stderr


def test_the_commands_read_and_change_a_scene(installed: Path, tmp_path: Path) -> None:
    saved = tmp_path / "out.usda"
    check = [REPO_ROOT / "tests" / "check_commands.py", "--stage", EXAMPLE_STAGE, "--save-to", saved]
    done = run(sys.executable, *check, cwd=tmp_path, env=environment(installed))
    assert done.returncode == 0, done.stderr
    assert 'def Cube "Crate"' in saved.read_text(encoding="utf-8")
