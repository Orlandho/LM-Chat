# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""A program that prints what Omniverse Kit prints when it runs the Kit tests, for ``test_run_kit_tests.py``.

It stands in for Kit only to test the two scripts that start it: Kit's license does not allow it on the
machines of CI. The text is that of Kit 107.3.7, 110.4.1 and 110.4.2, colors included. All three write the
summary to a file, and only 107.3.7 prints it too.

The scripts run it through a launcher called ``kit``. The variable ``SIMULATED_KIT`` holds the case, as JSON:
``count`` (how many tests ran), ``exit_code``, ``summaries`` (how many times it prints the summary: 1 if not
given, as Kit 107, and 0 as Kit 110), ``crash`` (end before the summary), ``children`` (start two that never
end: ``polite`` ones, or ``stubborn`` ones that do not end when asked to) and ``hang`` (never end).
It writes its arguments to the file in ``record``, and makes the one in ``started`` when the children run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

NAME = "orlandodorival.lm_chat"
RULE = "=" * 60
GREEN, RED, YELLOW, RESET = "\x1b[32m", "\x1b[31m", "\x1b[33m", "\x1b[0m"


def output_folder(arguments: list[str]) -> Path:
    prefix = "--/exts/omni.kit.test/testExtOutputPath="
    return Path(next(a.removeprefix(prefix) for a in arguments if a.startswith(prefix)))


def summary(count: int, exit_code: int) -> str:
    label, end = f"{GREEN}[   ok   ]{RESET}", "[OK] All 2 tests processes returned 0."
    if exit_code != 0:
        label, end = f"{RED}[  fail  ]{RESET}", "[ERROR] 1 tests processes failed out of 2."
    return "\n".join(
        [
            RULE,
            "Extension Tests Run Summary (Date: 2026-12-24T01-28-59)",
            RULE,
            " app: [empty]",
            " retry strategy: no-retry, max test run: 1",
            RULE,
            f"{GREEN}[   ok   ]{RESET} [  7.2s] {NAME}-startup (Count: 0)",
            f"{label} [ 18.6s] {YELLOW}{NAME}{RESET} (Count: {count})",
            RULE,
            RULE,
            end,
            "",
        ]
    )


def start_children(kind: str) -> None:
    """Two processes that never end and keep the output open. Each is hard to find in its own way.

    One does not get the environment of Kit, and the other is in a session of its own.
    """
    ignore = "signal.signal(signal.SIGTERM, signal.SIG_IGN); " if kind == "stubborn" else ""
    code = f"import signal, sys, time; {ignore}print('up', file=sys.stderr, flush=True); time.sleep(600)"
    case = {"SIMULATED_KIT": os.environ["SIMULATED_KIT"]}  # the tests look for it
    for environment, new_session in ((case, False), (None, True)):
        read, write = os.pipe()
        subprocess.Popen(
            [sys.executable, "-c", code], stderr=write, env=environment, start_new_session=new_session
        )
        os.close(write)
        os.read(read, 1)  # it is up


def main() -> int:
    case: dict[str, Any] = json.loads(os.environ["SIMULATED_KIT"])
    arguments = sys.argv[1:]
    Path(case["record"]).write_text(json.dumps(arguments), "utf-8")
    # What a test prints comes after a bar, and is not the summary.
    print(f"|| [   ok   ] [  1.0s] {NAME} (Count: 9999)", flush=True)
    if "children" in case:
        start_children(case["children"])
        Path(case["started"]).touch()
    if case.get("hang"):
        time.sleep(600)
    if case.get("crash"):
        print("Segmentation fault", file=sys.stderr)
        return int(case["exit_code"])
    count, exit_code = int(case["count"]), int(case["exit_code"])
    result, end = ("OK", "[ ok ] Extension test passed.")
    if exit_code != 0:
        result, end = ("FAILED (failures=1)", "[fail] Extension test failed.")
    print(f"|| {'-' * 70}\n|| Ran {count} tests in 16.000s\n|| \n|| {result}\n|| {'=' * 40}\n{end}")
    text = summary(count, exit_code)
    results = output_folder(arguments) / "ext_test_results.txt"
    results.parent.mkdir(parents=True, exist_ok=True)
    with results.open("a", encoding="utf-8") as file:  # Kit keeps the earlier runs in it
        file.write(text)
    print(text * int(case.get("summaries", 1)), flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
