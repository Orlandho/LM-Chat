# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Command-line options of the CLI and the settings they select.

Settings come from the same file as the Kit extension, ``~/.omni_lm_chat/settings.json``,
or from ``--settings FILE``. A missing file gives the built-in profiles (keys from the
environment). ``--provider`` picks a profile by name, ignoring case and punctuation,
with a few aliases (``claude`` for Anthropic, ``google`` for Gemini, and the v1 profile
names); a name the file does not define falls back to the built-in profile of that
name. ``--model``, ``--max-rounds`` and ``--no-mcp`` then adjust the result.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, TextIO

from ..app.settings import (
    AppSettings,
    ProviderProfile,
    SettingsStore,
    default_settings,
    default_settings_path,
)
from ..domain.errors import ConfigError
from .terminal import ApprovalPolicy

if TYPE_CHECKING:
    from _typeshed import SupportsWrite

PROG = "lmchat"

DESCRIPTION = """\
Chat with the LM-Chat agent about one USD file, without NVIDIA Omniverse. The agent
reads the stage with typed scene tools and changes it with typed scene ops that you
approve. The file is opened in memory and written only when you save."""

EPILOG = """\
approvals:
  Reads (such as scene_snapshot or audit_missing_assets) never ask. Each stage change
  (apply_scene_ops, WRITE) and each run_python or MCP call (EXTERNAL) shows the tool,
  its effect and a preview, then asks y/N. When stdin is not a terminal there is nobody
  to ask, so those calls are DENIED. --approve-writes approves stage changes without
  asking (EXTERNAL calls still need a y on a terminal); --deny-all denies every change.

run_python:
  Off by default: without Kit there is no Kit process to run it in. --enable-run-python
  offers it with this process as the host (not sandboxed: your user's full rights).
  Every call still asks, and is denied when stdin is not a terminal.

providers (--provider):
  lm_studio (http://localhost:1234/v1), ollama, openai, anthropic, gemini (native API),
  gemini_openai, nvidia, or a profile of the settings file (which wins when it has the
  same name). Keys come from the environment (OPENAI_API_KEY,
  ANTHROPIC_API_KEY, GEMINI_API_KEY or GOOGLE_API_KEY, NVIDIA_API_KEY) or the file.
  Keys are never printed.

saving:
  The stage file is never written unless you ask: --save writes the changes back to it
  at the end, --save-as FILE writes another file, and /save does it during a session.
  An existing FILE is replaced only with --overwrite (/save --overwrite FILE). --save
  refuses if the stage file changed on disk meanwhile. Only the root layer is written;
  run_python edits in other layers are reported as not saved (exit code 1).
  Nothing is saved at the end if a --prompt turn failed, if Ctrl-C ended the session,
  or if a cancelled turn left changes that were not undone.

REPL commands:
  /undo, /save [FILE], /help, /quit. Ctrl-C cancels the running turn (code that
  run_python is running is stopped and rolled back first); at the prompt it ends the
  session without saving. /undo does not revert files that run_python wrote.

exit codes:
  0 ok, 1 runtime error (provider, network, save), 2 usage error (bad option, settings
  or stage file), 3 incomplete (a --prompt turn used up its tool round or repair budget,
  even if the model then answered, or ended with a tool call written as text instead of
  an answer; --save and --save-as still write the approved changes), 130 interrupted,
  143 stopped by SIGTERM and 129 by SIGHUP (nothing is saved then).

example:
  lmchat --stage examples/stages/gemini_industrial_cell.usda --provider gemini \\
    --model <model id> --prompt "Add a 1 m cube named Crate at (0, 0, 0.5)" \\
    --approve-writes --save-as out.usda
"""

# Normalized name -> canonical key. Covers v1 profile names ("Claude API", ...).
_ALIASES = {
    "claude": "anthropic",
    "claudeapi": "anthropic",
    "anthropicapi": "anthropic",
    "google": "gemini",
    "googlegemini": "gemini",
    "googlegeminiapi": "gemini",
    "geminiapi": "gemini",
    "geminiopenai": "geminiopenaicompatible",
    "openaiapi": "openai",
    "nvidiaspark": "nvidia",
    "nemotron": "nvidia",
}
_NON_ALNUM = re.compile(r"[^a-z0-9]")


@dataclass(frozen=True, slots=True)
class CliOptions:
    """Parsed command line."""

    stage: Path
    prompts: tuple[str, ...] = ()
    provider: str | None = None
    model: str | None = None
    settings: Path | None = None
    no_mcp: bool = False
    max_rounds: int | None = None
    approval: ApprovalPolicy = ApprovalPolicy.ASK
    enable_python: bool = False
    save: bool = False
    save_as: Path | None = None
    overwrite: bool = False
    json: bool = False

    @property
    def settings_path(self) -> Path:
        """The settings file to read: ``--settings``, else the one the Kit extension uses."""
        return self.settings if self.settings is not None else default_settings_path()


class _Parser(argparse.ArgumentParser):
    """``ArgumentParser`` that writes to the given streams instead of ``sys.stdout``/``sys.stderr``."""

    def __init__(self, out: TextIO, err: TextIO) -> None:
        super().__init__(
            prog=PROG,
            description=DESCRIPTION,
            epilog=EPILOG,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        self._out = out
        self._err = err

    def print_help(self, file: SupportsWrite[str] | None = None) -> None:
        """Print the help to the output stream."""
        super().print_help(self._out if file is None else file)

    def print_usage(self, file: SupportsWrite[str] | None = None) -> None:
        """Print the usage line to the error stream."""
        super().print_usage(self._err if file is None else file)

    def exit(self, status: int = 0, message: str | None = None) -> NoReturn:
        """Write ``message`` to the error stream and raise ``SystemExit(status)``."""
        if message:
            self._err.write(message)
        raise SystemExit(status)

    def error(self, message: str) -> NoReturn:
        """Usage error: exit status 2."""
        self.print_usage()
        self.exit(2, f"{PROG}: error: {message}\n")


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def build_parser(out: TextIO, err: TextIO) -> argparse.ArgumentParser:
    """The argument parser; help goes to ``out``, usage errors to ``err``."""
    parser = _Parser(out, err)
    parser.add_argument("--stage", required=True, type=Path, metavar="FILE", help="USD file to open")
    parser.add_argument(
        "--prompt",
        action="append",
        default=[],
        metavar="TEXT",
        help="run a turn with TEXT and exit instead of starting the REPL (repeat for more turns)",
    )
    parser.add_argument("--provider", metavar="NAME", help="provider profile (default: the settings file's)")
    parser.add_argument(
        "--model", metavar="ID", help="model id (default: the profile's, else the first listed)"
    )
    parser.add_argument(
        "--settings",
        type=Path,
        metavar="FILE",
        help="LM-Chat settings file (default: ~/.omni_lm_chat/settings.json, as in Kit)",
    )
    parser.add_argument("--no-mcp", action="store_true", help="do not start the MCP servers of the settings")
    parser.add_argument(
        "--max-rounds", type=_positive_int, metavar="N", help="tool rounds per turn (default: 8)"
    )
    approvals = parser.add_mutually_exclusive_group()
    approvals.add_argument(
        "--approve-writes",
        action="store_true",
        help="approve every stage change (WRITE) without asking; EXTERNAL calls still ask",
    )
    approvals.add_argument(
        "--deny-all", action="store_true", help="deny every stage change and EXTERNAL call without asking"
    )
    parser.add_argument(
        "--enable-run-python",
        action="store_true",
        help="offer run_python, run in this process (not sandboxed); every call asks",
    )
    save = parser.add_mutually_exclusive_group()
    save.add_argument(
        "--save", action="store_true", help="write the changes back to the stage file at the end"
    )
    save.add_argument("--save-as", type=Path, metavar="FILE", help="write the stage to FILE at the end")
    parser.add_argument(
        "--overwrite", action="store_true", help="let --save-as and /save FILE replace an existing file"
    )
    parser.add_argument("--json", action="store_true", help="print one JSON object per event on stdout")
    return parser


def parse_args(argv: Sequence[str] | None, *, out: TextIO, err: TextIO) -> CliOptions:
    """Parse ``argv`` (default: ``sys.argv[1:]``).

    Raises:
        SystemExit: ``--help`` (status 0) or a usage error (status 2), already reported.
    """
    parser = build_parser(out, err)
    namespace = parser.parse_args(argv)
    prompts: list[str] = namespace.prompt
    if any(not prompt.strip() for prompt in prompts):
        parser.error("--prompt: the text is empty")
    if namespace.approve_writes:
        approval = ApprovalPolicy.APPROVE_WRITES
    elif namespace.deny_all:
        approval = ApprovalPolicy.DENY_ALL
    else:
        approval = ApprovalPolicy.ASK
    return CliOptions(
        stage=namespace.stage,
        prompts=tuple(prompts),
        provider=namespace.provider,
        model=namespace.model,
        settings=namespace.settings,
        no_mcp=namespace.no_mcp,
        max_rounds=namespace.max_rounds,
        approval=approval,
        enable_python=namespace.enable_run_python,
        save=namespace.save,
        save_as=namespace.save_as,
        overwrite=namespace.overwrite,
        json=namespace.json,
    )


def profile_key(name: str) -> str:
    """``name`` normalized for matching: lower case, letters and digits only, aliases applied."""
    key = _NON_ALNUM.sub("", name.lower())
    return _ALIASES.get(key, key)


def _find_profile(profiles: Sequence[ProviderProfile], wanted: str) -> ProviderProfile | None:
    return next((p for p in profiles if profile_key(p.name) == wanted), None)


def resolve_settings(options: CliOptions) -> AppSettings:
    """The settings to build the agent from: profile, model, budgets and MCP servers applied.

    Raises:
        ConfigError: the settings file cannot be read, or no profile has that name.
    """
    base = SettingsStore(options.settings_path).load()
    profiles = list(base.profiles)
    if options.provider is None:
        profile = base.profile()
    else:
        wanted = profile_key(options.provider)
        found = _find_profile(profiles, wanted)
        if found is None:
            found = _find_profile(default_settings().profiles, wanted)
            if found is None:
                names = sorted({p.name for p in (*profiles, *default_settings().profiles)})
                raise ConfigError(f"unknown provider {options.provider!r}; choose one of: {', '.join(names)}")
            profiles.append(found)
        profile = found
    if options.model:
        chosen = replace(profile, default_model=options.model)
        profiles = [chosen if p is profile else p for p in profiles]
        profile = chosen
    budgets = base.budgets
    if options.max_rounds is not None:
        budgets = replace(budgets, max_tool_rounds=options.max_rounds)
    servers = () if options.no_mcp else base.mcp_servers
    return AppSettings(tuple(profiles), profile.name, servers, budgets)
