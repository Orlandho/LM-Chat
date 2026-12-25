# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Orlando Dorival
"""Repository layout, extension metadata and version synchronisation.

These checks need no Kit: they read files and import the plain-Python package.
"""

from __future__ import annotations

import importlib
import re
import struct
import tomllib
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXT_DIR = REPO_ROOT / "exts" / "orlandodorival.lm_chat"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
SEMVER = re.compile(r"^\d+\.\d+\.\d+")


def test_layout_has_the_required_folders_and_files() -> None:
    required = [
        EXT_DIR / "README.md",
        EXT_DIR / "config" / "extension.toml",
        EXT_DIR / "data" / "icon.png",
        EXT_DIR / "data" / "preview.png",
        EXT_DIR / "docs" / "CHANGELOG.md",
        EXT_DIR / "orlandodorival" / "__init__.py",
        EXT_DIR / "orlandodorival" / "lm_chat" / "__init__.py",
        EXT_DIR / "orlandodorival" / "lm_chat" / "kit" / "extension.py",
    ]
    missing = [str(path.relative_to(REPO_ROOT)) for path in required if not path.is_file()]
    assert not missing, f"Missing required files: {missing}"


def test_v1_code_is_gone() -> None:
    removed = [
        EXT_DIR / "core",
        EXT_DIR / "logic",
        EXT_DIR / "mcp",
        EXT_DIR / "ui",
        EXT_DIR / "extension.py",
        REPO_ROOT / "cli",
    ]
    present = [str(path.relative_to(REPO_ROOT)) for path in removed if path.exists()]
    assert not present, f"v1 paths came back: {present}"


def test_extension_toml_metadata() -> None:
    with (EXT_DIR / "config" / "extension.toml").open("rb") as handle:
        data = tomllib.load(handle)

    package = data["package"]
    assert package["title"] == "LM Chat"
    assert package["repository"] == "https://github.com/Orlandho/LM-Chat"
    assert package["changelog"] == "docs/CHANGELOG.md"
    assert package["readme"] == "README.md"
    assert package["preview_image"] == "data/preview.png"
    assert package["icon"] == "data/icon.png"
    assert SEMVER.match(package["version"])

    # Kit loads the single IExt; every module stays under the extension's own namespace.
    names = [module["name"] for module in data["python"]["module"]]
    assert names == ["orlandodorival.lm_chat.kit.extension", "orlandodorival.lm_chat.kit"]
    assert all(name.startswith("orlandodorival.lm_chat") for name in names)


def test_no_dependency_or_target_ties_the_extension_to_a_kit_version() -> None:
    """A version would hide the extension in a newer Kit, which may have the next major version of it."""
    with (EXT_DIR / "config" / "extension.toml").open("rb") as handle:
        data = tomllib.load(handle)
    pinned = {name: d for name, d in data["dependencies"].items() if d.keys() - {"optional"}}
    assert not pinned
    assert "target" not in data["package"]
    assert set(data["package"]["writeTarget"].values()) == {False}


def test_an_app_without_an_interface_can_load_the_extension() -> None:
    """Kit does not bring what only the window needs, and the Kit tests ask for it (LMCHAT-104)."""
    with (EXT_DIR / "config" / "extension.toml").open("rb") as handle:
        data = tomllib.load(handle)
    optional = {name for name, options in data["dependencies"].items() if options.get("optional")}
    interface = {"omni.ui", "omni.kit.uiapp", "omni.kit.mainwindow"}
    interface |= {"omni.kit.menu.utils", "omni.kit.actions.core"}  # an app with a window can lack them too
    # The physics engine is not here: LM Chat looks for it each time that a scene plays.
    assert optional == interface | {"omni.client", "omni.timeline"}
    (with_window,) = (test for test in data["test"] if test.get("name") != "startup")
    assert "omni.kit.uiapp" in with_window["dependencies"]
    # With it, no Kit test would start where Kit has no copy of that menu. The test of it asks for it itself.
    assert "omni.kit.menu.utils" not in with_window["dependencies"]


def test_every_kit_test_process_runs_without_a_window() -> None:
    """A server has no display. Kit adds a ``startup`` process by itself, and only on CI without a window."""
    with (EXT_DIR / "config" / "extension.toml").open("rb") as handle:
        processes = tomllib.load(handle)["test"]
    assert "startup" in [process.get("name") for process in processes]
    assert all("--no-window" in process["args"] for process in processes)


def test_release_has_a_zip_for_people_and_one_per_platform_for_the_registry(tmp_path: Path) -> None:
    from scripts.package_extension import build  # noqa: PLC0415

    with (EXT_DIR / "config" / "extension.toml").open("rb") as handle:
        tag = "v" + tomllib.load(handle)["package"]["version"]
    paths = build(tmp_path / "dist")
    # https://docs.omniverse.nvidia.com/kit/docs/kit-manual/latest/guide/publishing_exts.html
    assert [path.name for path in paths] == [
        f"orlandodorival.lm_chat-{tag}.zip",
        f"Orlandho-LM-Chat-windows-x86_64-{tag}.zip",
        f"Orlandho-LM-Chat-linux-x86_64-{tag}.zip",
    ]
    on_disk = {p.relative_to(EXT_DIR).as_posix() for p in EXT_DIR.rglob("*") if p.is_file()}
    expected = {name for name in on_disk if "__pycache__" not in name} | {"LICENSE"}
    for path, root in zip(paths, ("", "exts/", "exts/"), strict=True):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            assert archive.testzip() is None
        assert {name.removeprefix(f"{root}orlandodorival.lm_chat/") for name in names} == expected
        assert len(names) == len(expected)


def test_extension_changelog_has_the_current_version() -> None:
    """The Extensions window shows this short file, not ``docs/CHANGELOG.md`` of the repository."""
    with (EXT_DIR / "config" / "extension.toml").open("rb") as handle:
        version = tomllib.load(handle)["package"]["version"]
    text = (EXT_DIR / "docs" / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## {re.escape(version)}$", text, re.MULTILINE)


@pytest.mark.parametrize(
    ("name", "size"),
    [("icon.png", (256, 256)), ("preview.png", (800, 450))],
)
def test_visual_assets_are_valid_pngs(name: str, size: tuple[int, int]) -> None:
    content = (EXT_DIR / "data" / name).read_bytes()
    assert content.startswith(PNG_MAGIC), f"{name} is not a PNG"
    width, height = struct.unpack(">II", content[16:24])
    assert (width, height) == size


def test_package_imports_from_the_extension_folder() -> None:
    module = importlib.import_module("orlandodorival.lm_chat")
    assert module.__file__ is not None
    assert Path(module.__file__).resolve().is_relative_to(EXT_DIR)
    assert SEMVER.match(module.__version__)


def test_versions_are_synchronised_across_targets() -> None:
    from scripts.release import check_version_sanity  # noqa: PLC0415

    assert SEMVER.match(check_version_sanity())


def test_mcp_servers_are_told_the_version_of_the_package() -> None:
    package = importlib.import_module("orlandodorival.lm_chat")
    session = importlib.import_module("orlandodorival.lm_chat.tools._mcp_session")
    assert session.CLIENT_INFO["version"] == package.__version__


@pytest.mark.parametrize(
    ("current", "bump", "expected"),
    [
        ("1.2.0", "patch", "1.2.1"),
        ("1.2.0", "minor", "1.3.0"),
        ("1.2.0", "major", "2.0.0"),
        ("v1.2.3", "patch", "1.2.4"),
    ],
)
def test_release_bump_arithmetic(current: str, bump: str, expected: str) -> None:
    from scripts.release import calculate_bump  # noqa: PLC0415

    assert calculate_bump(current, bump) == expected


@pytest.mark.parametrize("create_tag", [True, False])
def test_release_prints_the_steps_of_agents_md(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], create_tag: bool
) -> None:
    from scripts import release  # noqa: PLC0415

    commands: list[list[str]] = []

    def record(command: list[str], **_options: object) -> None:
        commands.append(command)

    monkeypatch.setattr(release.subprocess, "run", record)
    release.run_git_operations("9.8.7", create_tag=create_tag)

    assert [command[1] for command in commands] == ["add", "commit", "tag"][: 3 if create_tag else 2]
    printed = capsys.readouterr().out
    assert "push origin main" not in printed  # main only changes through a pull request
    steps = ["PR de esta rama a develop", "QA final", "PR de develop a main", "git tag -a v9.8.7 <sha>"]
    steps += ["git push origin v9.8.7", "Fusiona main en develop"]
    positions = [printed.find(step) for step in steps]
    assert -1 not in positions
    assert positions == sorted(positions)
    # The tag of the script is on the bump commit, not on the commit main will have.
    assert ("git tag -d v9.8.7" in printed) == create_tag


def test_v1_documents_are_gone() -> None:
    assert not (REPO_ROOT / "docs" / "LM_Chat_Product_Specification.docx").exists()


def test_citation_metadata() -> None:
    text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "Orlando Jesús" in text
    assert "Dorival Castañeda" in text
