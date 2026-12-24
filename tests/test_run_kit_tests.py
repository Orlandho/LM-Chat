# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""The scripts that run the Kit tests, with a simulated Kit (``simulated_kit.py``).

Kit cannot run in CI. These tests check what the scripts do around it: the arguments it gets, the folders
that a run may not use, and above all that a run with missing tests is never good. ``run_kit_tests.sh`` is
for Linux. ``run_kit_tests.ps1`` is for Windows, and runs here on each PowerShell that the machine has.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = REPO_ROOT / "scripts"
KIT_TESTS = REPO_ROOT / "exts" / "orlandodorival.lm_chat" / "orlandodorival" / "lm_chat" / "kit" / "tests"
SIMULATED_KIT = REPO_ROOT / "tests" / "simulated_kit.py"
TEST_CASE = "omni.kit.test.AsyncTestCase"
WINDOWS = sys.platform == "win32"
OPTIONS = {
    "bash": {"kit": "--kit", "root": "--portable-root", "log": "--log", "filter": "--filter"},
    "powershell": {"kit": "-KitExe", "root": "-PortableRoot", "log": "-LogFile", "filter": "-TestFilter"},
}
MISSING_TESTS = 3
TIME_LIMIT = 124

# Kit has no version for macOS.
pytestmark = pytest.mark.skipif(sys.platform == "darwin", reason="Kit does not run on macOS")
linux_only = pytest.mark.skipif(sys.platform != "linux", reason="run_kit_tests.sh is for Linux")


def kit_test_names() -> list[str]:
    """Every method of the test classes of ``kit/tests``, as unittest finds them, read without Kit.

    Also those that a class inherits from another one of its file, and those of a file that Kit does not load.
    """
    names: list[str] = []
    for path in sorted(KIT_TESTS.rglob("*.py")):
        classes: dict[str, set[str]] = {TEST_CASE: set()}
        for node in ast.parse(path.read_text("utf-8")).body:
            if isinstance(node, ast.ClassDef) and (bases := classes.keys() & map(ast.unparse, node.bases)):
                own = {m.name for m in node.body if isinstance(m, ast.FunctionDef | ast.AsyncFunctionDef)}
                classes[node.name] = own.union(*(classes[base] for base in bases))
                names += [f"{path.stem}.{node.name}.{m}" for m in classes[node.name] if m.startswith("test")]
    return names


ALL_TESTS = len(kit_test_names())


@dataclass
class Launch:
    """One of the scripts, and a Kit SDK with the simulated Kit, in folders with spaces and accents."""

    shell: str  # bash, pwsh or powershell
    folder: Path
    environment: dict[str, str] = field(init=False)

    def __post_init__(self) -> None:
        for name in ("exts", "extscache"):
            (self.sdk / name).mkdir(parents=True)
        # Not what a developer has set for the real Kit, nor the modules of the PowerShell that started the
        # tests, which another version of PowerShell cannot load.
        dropped = ("KIT_EXE", "OMNI_", "XDG_", "PSMODULEPATH")
        kept = {k: v for k, v in os.environ.items() if not k.upper().startswith(dropped)}
        self.environment = {
            **kept,
            "OMNI_KIT_ALLOW_ROOT": "1",  # for whoever runs the tests as root
            "SIMULATED_KIT_PYTHON": sys.executable,
            "SIMULATED_KIT_PROGRAM": str(SIMULATED_KIT),
        }
        if WINDOWS:
            self.kit.write_text('@"%SIMULATED_KIT_PYTHON%" "%SIMULATED_KIT_PROGRAM%" %*\n', "ascii")
        else:
            program = '"$SIMULATED_KIT_PYTHON" "$SIMULATED_KIT_PROGRAM"'
            self.kit.write_text(f'#!/bin/sh\nexec {program} "$@"\n', "ascii")
            self.kit.chmod(0o755)

    @property
    def sdk(self) -> Path:
        return self.folder / "kit sdk ñ"

    @property
    def kit(self) -> Path:
        return self.sdk / ("kit.cmd" if WINDOWS else "kit")

    @property
    def root(self) -> Path:
        return self.folder / "portable root é"

    @property
    def log(self) -> Path:
        return self.root / "kit-tests.log"

    @property
    def record(self) -> Path:
        return self.folder / "arguments.json"

    @property
    def started(self) -> Path:
        return self.folder / "children started"

    def command(self, *more: str, **options: str | Path) -> list[str]:
        """The command line: ``options`` by their name in ``OPTIONS``, and ``more`` as it is."""
        if self.shell == "bash":
            names, command = OPTIONS["bash"], ["bash", str(SCRIPTS / "run_kit_tests.sh")]
        else:
            policy = ["-ExecutionPolicy", "Bypass"] if WINDOWS else []
            names, command = OPTIONS["powershell"], [self.shell, "-NoProfile", "-NonInteractive", *policy]
            command += ["-File", str(SCRIPTS / "run_kit_tests.ps1")]
        for name, value in {"kit": self.kit, "root": self.root, **options}.items():
            command += [names[name], str(value)]
        return [*command, *more]

    def variables(self, case: dict[str, Any]) -> dict[str, str]:
        files = {"record": str(self.record), "started": str(self.started)}
        full = {"count": ALL_TESTS, "exit_code": 0, **case, **files}
        return {**self.environment, "SIMULATED_KIT": json.dumps(full, ensure_ascii=False)}

    def run(
        self, *more: str, case: dict[str, Any] | None = None, **options: str | Path
    ) -> subprocess.CompletedProcess[str]:
        """Run the script from another folder, with a Kit that does what ``case`` says."""
        done = subprocess.run(
            self.command(*more, **options),
            env=self.variables(case or {}),
            cwd=self.folder,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",  # PowerShell 5.1 writes accents in the code page of the console
            timeout=300,
            check=False,
        )
        print(done.stdout, done.stderr)  # pytest shows it when the test fails
        return done

    def arguments(self) -> list[str]:
        return json.loads(self.record.read_text("utf-8"))


@pytest.fixture(params=["pwsh", "powershell"] if WINDOWS else ["bash", "pwsh"])
def launch(request: pytest.FixtureRequest, tmp_path: Path) -> Launch:
    shell: str = request.param
    if shutil.which(shell) is None:
        pytest.skip(f"there is no {shell} here")
    return Launch(shell, tmp_path)


@pytest.fixture
def linux(tmp_path: Path) -> Launch:
    return Launch("bash", tmp_path)


def read_log(path: Path) -> str:
    content = path.read_bytes()
    # PowerShell 5.1 writes UTF-16.
    return content.decode("utf-16" if content.startswith(b"\xff\xfe") else "utf-8", "replace")


def test_every_kit_test_is_on_a_line_that_the_scripts_count(launch: Launch) -> None:
    """The scripts count lines, because neither system surely has Python. ``ast`` says if that is right.

    A test that is not a method of a class directly in ``omni.kit.test.AsyncTestCase``, or is inherited, or is
    indented in another way, or has the name of another one, makes the two numbers differ. So does one in a
    file whose name does not start with ``test``, which Kit does not load.
    """
    assert ALL_TESTS > 0
    assert f"Tests: 5 ran, {ALL_TESTS} in the source" in launch.run(case={"count": 5}).stdout


def test_kit_gets_the_same_launch_from_both_scripts(launch: Launch) -> None:
    done = launch.run(filter="test_smoke")
    assert done.returncode == 0
    root = launch.root.resolve().as_posix()
    registry = [
        f"--/exts/omni.kit.registry.nucleus/cachePath={root}/registry-cache",
        "--/exts/omni.kit.registry.nucleus/cachePrune/enabled=false",
    ]
    folders = [REPO_ROOT / "exts", launch.sdk / "exts", launch.sdk / "extscache"]
    assert launch.arguments() == [
        "--no-window",
        *("--enable", "omni.kit.test"),
        *("--enable", "omni.kit.loop-default"),
        "--/app/enableStdoutOutput=0",
        "--/exts/omni.kit.test/testExts/0='orlandodorival.lm_chat'",
        f"--/exts/omni.kit.test/testExtOutputPath={root}/testoutput",
        *("--portable-root", root),
        "--/telemetry/mode=test",
        *registry,
        *(f"--/exts/omni.kit.test/testExtArgs/{i}={setting}" for i, setting in enumerate(registry)),
        "--/exts/omni.kit.test/runTestsFilter=test_smoke",
        *(part for folder in folders for part in ("--ext-folder", folder.as_posix())),
    ]


def test_a_kit_app_template_build_has_its_extensions_next_to_kit(launch: Launch) -> None:
    """There ``kit`` is a link to the folder of the SDK, so the extensions are next to the link."""
    build = launch.folder / "build"
    (build / "extscache").mkdir(parents=True)
    if WINDOWS:  # where a link needs special rights
        launch.sdk.rename(build / "kit")
    else:
        (build / "kit").symlink_to(launch.sdk)
    assert launch.run(kit=build / "kit" / launch.kit.name).returncode == 0
    folders = [build / "kit" / "exts", build / "kit" / "extscache", build / "extscache"]
    assert launch.arguments()[-5:] == [
        folders[0].as_posix(),
        *(part for folder in folders[1:] for part in ("--ext-folder", folder.as_posix())),
    ]


def test_a_good_run_passes_and_leaves_its_log(launch: Launch) -> None:
    log = launch.folder / "my log.txt"
    done = launch.run(log=log)
    assert done.returncode == 0
    for text in (done.stdout, read_log(log)):
        assert f"|| Ran {ALL_TESTS} tests" in text
        assert "All 2 tests processes returned 0." in text


def test_a_failed_test_gives_the_exit_code_of_kit(launch: Launch) -> None:
    assert launch.run(case={"exit_code": 21}).returncode == 21


@pytest.mark.parametrize("count", [0, ALL_TESTS - 1])
def test_a_run_with_missing_tests_is_not_good(launch: Launch, count: int) -> None:
    done = launch.run(case={"count": count})
    assert done.returncode == MISSING_TESTS
    assert "tests are missing" in done.stdout


@pytest.mark.parametrize(
    ("count", "code"), [(ALL_TESTS, 0), (ALL_TESTS - 1, MISSING_TESTS), (0, MISSING_TESTS)]
)
def test_kit_110_has_its_summary_only_in_a_file(launch: Launch, count: int, code: int) -> None:
    """The file keeps the older runs. Here that is a good one, which must not count for this one."""
    assert launch.run(case={"summaries": 0}).returncode == 0
    done = launch.run(case={"count": count, "summaries": 0})
    assert "Extension Tests Run Summary" not in done.stdout
    assert f"Tests: {count} ran, {ALL_TESTS} in the source" in done.stdout
    assert done.returncode == code


def test_a_repeated_summary_does_not_hide_missing_tests(launch: Launch) -> None:
    """Kit can run a test process again, and then it has two lines."""
    assert launch.run(case={"count": ALL_TESTS - 1, "summaries": 2}).returncode == MISSING_TESTS


@pytest.mark.parametrize("source", ["missing", "without a test"])
def test_nothing_starts_when_the_source_has_no_tests(launch: Launch, source: str) -> None:
    """Otherwise any run would have as many tests as expected."""
    copy = launch.folder / "copy"
    shutil.copytree(SCRIPTS, copy / "scripts")
    if source != "missing":
        tests = copy / KIT_TESTS.relative_to(REPO_ROOT)
        tests.mkdir(parents=True)
        (tests / "test_nothing.py").write_text("# def test_nothing\n", "ascii")
    command = [part.replace(str(SCRIPTS), str(copy / "scripts")) for part in launch.command()]
    done = subprocess.run(command, env=launch.variables({}), capture_output=True, timeout=300, check=False)
    assert done.returncode != 0
    assert not launch.record.exists()


@pytest.mark.parametrize(("count", "code"), [(1, 0), (0, MISSING_TESTS)])
def test_with_a_filter_one_test_is_enough(launch: Launch, count: int, code: int) -> None:
    assert launch.run(case={"count": count}, filter="test_smoke").returncode == code


@pytest.mark.parametrize(("exit_code", "code"), [(139, 139), (0, MISSING_TESTS)])
def test_a_kit_that_ends_before_its_summary_is_not_good(launch: Launch, exit_code: int, code: int) -> None:
    """Also after a good run in the same folder, whose results are still there."""
    assert launch.run().returncode == 0
    assert (launch.root / "testoutput" / "ext_test_results.txt").is_file()
    done = launch.run(case={"crash": True, "exit_code": exit_code})
    assert done.returncode == code
    assert f"Ran {ALL_TESTS} tests" not in read_log(launch.log)


@linux_only
def test_a_kit_that_cannot_start_is_not_good(launch: Launch) -> None:
    launch.kit.write_text("#!/no/such/program\n", "ascii")
    assert launch.run().returncode not in (0, MISSING_TESTS)


@pytest.mark.skipif(not WINDOWS, reason="the folder of Kit's data on Windows")
def test_the_data_folder_of_kit_is_refused_on_windows(launch: Launch) -> None:
    data = launch.folder / "Local"
    launch.environment["LOCALAPPDATA"] = str(data)
    done = launch.run(root=data / "ov" / "tests")
    assert done.returncode != 0
    assert "PortableRoot" in done.stderr
    assert not launch.record.exists()


@linux_only
@pytest.mark.parametrize(
    ("variables", "folder"),
    [
        ({}, ".local/share/ov"),
        ({}, ".cache/ov/tests"),
        ({}, ".nvidia-omniverse/logs"),
        ({}, "Documents/Kit/shared"),
        ({"XDG_DATA_HOME": "data"}, "data/ov/data"),
        ({"XDG_CACHE_HOME": "cache"}, "cache/ov"),
        ({"OMNI_CONFIG_PATH": "config"}, "moved data/tests"),
        ({}, "link to the cache/tests"),
    ],
)
def test_the_data_folders_of_kit_are_refused_on_linux(
    linux: Launch, variables: dict[str, str], folder: str
) -> None:
    home = linux.folder / "a home"
    linux.environment |= {"HOME": str(home), **{name: str(home / value) for name, value in variables.items()}}
    (home / "config").mkdir(parents=True)
    (home / "config" / "omniverse.toml").write_text(f'[paths]\ndata_root = "{home}/moved data"\n', "utf-8")
    (home / "link to the cache").symlink_to(home / ".cache" / "ov")
    done = linux.run(root=home / folder)
    assert done.returncode == 2
    assert "must not be inside" in done.stderr
    assert not linux.record.exists()
    assert not (home / folder).exists()


@linux_only
@pytest.mark.parametrize("root", ["with a link", "with the moved data"])
def test_a_folder_that_leads_to_the_data_of_kit_is_refused_on_linux(linux: Launch, root: str) -> None:
    """The run writes in the folders of the portable root, such as ``registry-cache`` and ``data``."""
    home = linux.folder / "a home"
    linux.environment["HOME"] = str(home)
    (home / ".nvidia-omniverse" / "config").mkdir(parents=True)
    moved = f"[paths]\ndata_root = '{home}/with the moved data/data'\n"
    (home / ".nvidia-omniverse" / "config" / "omniverse.toml").write_text(moved, "utf-8")
    (home / "with the moved data" / "data").mkdir(parents=True)
    (home / "with a link").mkdir()
    (home / "with a link" / "registry-cache").symlink_to(home / ".local" / "share" / "ov" / "data" / "exts")
    done = linux.run(root=home / root)
    assert done.returncode == 2
    assert "lead there" in done.stderr
    assert not linux.record.exists()


@linux_only
def test_the_default_folder_is_in_the_cache_of_the_user(linux: Launch) -> None:
    linux.environment |= {"KIT_EXE": str(linux.kit), "XDG_CACHE_HOME": str(linux.folder / "cache")}
    done = subprocess.run(
        [SCRIPTS / "run_kit_tests.sh"], env=linux.variables({}), capture_output=True, timeout=300, check=False
    )
    assert done.returncode == 0
    assert (linux.folder / "cache" / "lm_chat_kit_tests" / "kit-tests.log").is_file()


@linux_only
def test_root_is_told_that_kit_does_not_start(linux: Launch) -> None:
    """With an ``id`` that says so: the tests themselves run as another user."""
    commands = linux.folder / "commands"
    commands.mkdir()
    (commands / "id").write_text("#!/bin/sh\necho 0\n", "ascii")
    (commands / "id").chmod(0o755)
    linux.environment["PATH"] = f"{commands}{os.pathsep}{linux.environment['PATH']}"
    assert linux.run().returncode == 0  # with the variable of Kit that allows it
    linux.record.unlink()
    del linux.environment["OMNI_KIT_ALLOW_ROOT"]
    done = linux.run()
    assert done.returncode == 2
    assert "OMNI_KIT_ALLOW_ROOT=1" in done.stderr
    assert not linux.record.exists()


@linux_only
@pytest.mark.parametrize(
    "wrong",
    [
        ("--kit", "missing/kit"),
        ("--kit", ""),
        ("--filter",),
        ("--allow-root",),
        ("--time-limit", "0"),
        ("--time-limit", "soon"),
        ("--log", "missing/log.txt"),
    ],
)
def test_a_wrong_call_starts_nothing(linux: Launch, wrong: tuple[str, ...]) -> None:
    done = linux.run(*wrong)
    assert done.returncode == 2
    assert "run_kit_tests.sh: " in done.stderr
    assert not linux.record.exists()


def left_running(case: Launch) -> list[str]:
    """The processes that got the environment of this run: the script, the simulated Kit and its children."""
    mark, left = str(case.record).encode(), list[str]()
    for process in Path("/proc").glob("[0-9]*"):
        try:
            if mark in (process / "environ").read_bytes():
                left.append(process.name)
        except OSError:  # it has ended, or is of another user
            continue
    return left


@linux_only
def test_the_time_limit_ends_kit_and_its_children(linux: Launch) -> None:
    done = linux.run("--time-limit", "5", case={"children": "stubborn", "hang": True})
    assert done.returncode == TIME_LIMIT
    assert "still running after 5 seconds" in done.stdout
    assert linux.started.exists()
    assert left_running(linux) == []


@linux_only
def test_children_that_kit_leaves_behind_are_ended_too(linux: Launch) -> None:
    """They hold the output of Kit open, which must not keep the script waiting."""
    assert linux.run(case={"children": "polite"}).returncode == 0
    assert linux.started.exists()
    assert left_running(linux) == []


@linux_only
@pytest.mark.parametrize(("sent", "code"), [(signal.SIGINT, 130), (signal.SIGTERM, 143)])
def test_stopping_the_script_ends_all_of_the_run(linux: Launch, sent: signal.Signals, code: int) -> None:
    variables = linux.variables({"children": "polite", "hang": True})
    script = subprocess.Popen(linux.command(), env=variables, cwd=linux.folder, stdout=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 120
        while not linux.started.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert linux.started.exists()
    finally:
        script.send_signal(sent)
    assert script.wait(timeout=120) == code
    assert left_running(linux) == []
