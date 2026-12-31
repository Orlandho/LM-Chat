# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""Command-line options of the CLI and the settings they select.

Settings come from the same file and variables as in the Kit extension (``app.environment``),
or from ``--settings FILE``. A missing file gives the built-in profiles (keys from the
environment). ``--provider`` picks a profile by name, ignoring case and punctuation,
with a few aliases (``claude`` for Anthropic, ``google`` for Gemini, and the v1 profile
names); a name the file does not define falls back to the built-in profile of that
name. ``--model``, ``--max-rounds``, ``--no-mcp`` and ``--activity-log`` then adjust the result.

What takes protection away can be in the file too: ``stage_changes``, ``allow_python`` and
``use_mcp_servers``. For each one there is an option in both directions, which wins over the file:
``--ask``, ``--approve-writes`` and ``--deny-all``; ``--enable-run-python`` and ``--no-run-python``;
``--with-mcp`` and ``--no-mcp``. ``resolve_settings`` gives what holds for this run. The option
``--approve-writes`` approves more than the file can (``TerminalApprovalGate``), so the options for
approvals are not turned into the setting: with one of them, the setting is ASK and says nothing.

A run has one of four things to do: a session on a stage (``CliOptions``), or list, export or import the
chats that the window saves (``ChatsOptions``, LMCHAT-57), which needs no stage, model or settings.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, TextIO

from ..app.environment import load_settings, profile_key
from ..app.settings import ActivityLog, AppSettings, StageChanges, default_settings_path
from ..app.settings_file import warn
from .terminal import ApprovalPolicy

if TYPE_CHECKING:
    from _typeshed import SupportsWrite

__all__ = [
    "EPILOG",
    "PROG",
    "ChatsOptions",
    "CliOptions",
    "build_parser",
    "parse_args",
    "profile_key",
    "resolve_settings",
]

PROG = "lmchat"

DESCRIPTION = """\
Chat with the LM-Chat agent about one USD file, without NVIDIA Omniverse. The agent
reads the stage with typed scene tools and changes it with typed scene ops that you
approve. The file is opened in memory and written only when you save."""

EPILOG = """\
approvals:
  Reads (such as scene_snapshot or audit_missing_assets) never ask. Each stage change
  (apply_scene_ops, WRITE) and each run_python or MCP call (EXTERNAL) shows the tool,
  its effect and a preview, then asks y/N. When stdin or stderr is not a terminal there is nobody
  to ask, so those calls are DENIED. --approve-writes approves stage changes without
  asking (EXTERNAL calls still need a y on a terminal); --deny-all denies every change.
  stage_changes in the settings file keeps the choice: "ask", "approve-writes" or
  "deny-all". There, "approve-writes" approves less than the option: a change that can
  run code or contact another machine still asks, and is DENIED without a terminal.

run_python:
  On by default on a terminal: the agent can run Python code, for what its other tools
  cannot do, such as animation. The code runs in this process (not sandboxed: your user's
  full rights). Every call shows the code and asks. --no-run-python, or allow_python false
  in the settings file, takes it away. When stdin or stderr is not a terminal nobody can say yes, so
  it is not offered; with --enable-run-python it is, and each call is denied.

settings:
  An option holds for this run and wins over the settings file. (setting: NAME) after an
  option is the field of that file that keeps the choice, also for the window in
  Omniverse. The other options belong to one run, and no setting keeps them.

providers (--provider):
  lm_studio (http://localhost:1234/v1), ollama, openai, anthropic, gemini (native API),
  gemini_openai, nvidia, or a profile of the settings file (which wins when it has the
  same name). Keys come from the environment (OPENAI_API_KEY,
  ANTHROPIC_API_KEY, GEMINI_API_KEY or GOOGLE_API_KEY, NVIDIA_API_KEY), from those saved
  in the window, or from the file. Keys are never printed.

environment (for a server or a container; an option wins, then the variable, then the file):
  LM_CHAT_SETTINGS_PATH  the settings file, as --settings
  LM_CHAT_PROVIDER       the provider, as --provider
  LM_CHAT_BASE_URL       the address of that provider's server; its key is sent there
  LM_CHAT_MODEL          the model of that provider, as --model
  HTTP_PROXY, HTTPS_PROXY and NO_PROXY apply to the connection with the model, except when
  it runs on this machine.

record:
  --activity-log json (or text) writes one line on stderr for each turn and each tool call: when,
  how long, the tokens, which tool, who approved it and how it ended. It has no keys and nothing of
  the conversation or the stage. LM_CHAT_ACTIVITY_LOG does the same, and LM_CHAT_ACTIVITY_DETAIL=true
  adds the texts of errors, which can quote both.

saving:
  The stage file is never written unless you ask: --save writes the changes back to it
  at the end, --save-as FILE writes another file, and /save does it during a session.
  An existing FILE is replaced only with --overwrite (/save --overwrite FILE). --save
  refuses if the stage file changed on disk meanwhile. Only the root layer is written;
  run_python edits in other layers are reported as not saved (exit code 1).
  Nothing is saved at the end if a --prompt turn failed, if Ctrl-C ended the session,
  or if a cancelled turn left changes that were not undone.

saved chats (those of the window in Omniverse; a session here is not saved as one):
  --list-chats shows them, with their ids. --export-chat ID --to FILE writes one to a file,
  to keep it or to open it on another computer, and --import-chat FILE adds the chat of
  such a file as a new one. The file has all that the user and the scene said in the chat,
  and none of the keys of the settings, so look at it before you send it to somebody. The
  model gets all of an imported chat, so import only those of people that you trust. An
  existing FILE is replaced only with --overwrite. The chats are in ~/.lm_chat/sessions, or
  in the folder of LM_CHAT_STORAGE_PATH.

REPL commands:
  /undo, /save [FILE], /status, /help, /quit. Ctrl-C cancels the running turn (code that
  run_python is running is stopped and rolled back first); at the prompt it ends the
  session without saving. /undo does not revert files that run_python wrote.

exit codes:
  0 ok, 1 runtime error (provider, network, save, a saved chat), 2 usage error (bad option, settings
  or stage file), 3 incomplete (a --prompt turn used up its tool round or repair budget,
  even if the model then answered, or ended with a tool call written as text instead of
  an answer, or said and did nothing; --save and --save-as still write the approved
  changes), 130 interrupted,
  143 stopped by SIGTERM and 129 by SIGHUP (nothing is saved then).

example:
  lmchat --stage examples/stages/gemini_industrial_cell.usda --provider gemini \\
    --model <model id> --prompt "Add a 1 m cube named Crate at (0, 0, 0.5)" \\
    --approve-writes --save-as out.usda
"""


@dataclass(frozen=True, slots=True)
class CliOptions:
    """Parsed command line. None, and ``approval`` ASK without ``ask``: the settings say it."""

    stage: Path
    prompts: tuple[str, ...] = ()
    provider: str | None = None
    model: str | None = None
    settings: Path | None = None
    no_mcp: bool | None = None
    """True for ``--no-mcp``, False for ``--with-mcp``."""
    max_rounds: int | None = None
    approval: ApprovalPolicy = ApprovalPolicy.ASK
    ask: bool = False
    """``--ask`` was given: ``approval`` is ASK whatever the settings say."""
    enable_python: bool | None = None
    """True for ``--enable-run-python``, False for ``--no-run-python``."""
    save: bool = False
    save_as: Path | None = None
    overwrite: bool = False
    json: bool = False
    activity_log: ActivityLog | None = None

    @property
    def says_approval(self) -> bool:
        """Whether an option says how stage changes are approved, so that the settings do not."""
        return self.ask or self.approval is not ApprovalPolicy.ASK

    @property
    def settings_path(self) -> Path:
        """The settings file to read: ``--settings``, else the one the Kit extension uses.

        Raises: as ``default_settings_path``, when there is no ``--settings``.
        """
        return self.settings if self.settings is not None else default_settings_path()


@dataclass(frozen=True, slots=True)
class ChatsOptions:
    """The command line of a run that only works with the saved chats. With no field, it lists them."""

    export_id: str | None = None
    to: Path | None = None
    """Where to write the chat ``export_id``; None only without it."""
    import_file: Path | None = None
    overwrite: bool = False
    json: bool = False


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
    task = parser.add_mutually_exclusive_group()  # one of them is needed: ``parse_args``
    task.add_argument("--stage", type=Path, metavar="FILE", help="USD file to open")
    task.add_argument(
        "--list-chats", action="store_true", help="list the saved chats of the window, the newest first"
    )
    task.add_argument("--export-chat", metavar="ID", help="write this saved chat to the file of --to")
    task.add_argument(
        "--import-chat", type=Path, metavar="FILE", help="add the chat of an exported file as a new one"
    )
    parser.add_argument("--to", type=Path, metavar="FILE", help="the file that --export-chat writes")
    parser.add_argument(
        "--prompt",
        action="append",
        default=[],
        metavar="TEXT",
        help="run a turn with TEXT and exit instead of starting the REPL (repeat for more turns)",
    )
    parser.add_argument(
        "--provider",
        metavar="NAME",
        help="provider profile (setting: active_profile)",
    )
    parser.add_argument(
        "--model",
        metavar="ID",
        help="model id; without one, the first that the server lists (setting: default_model of the profile)",
    )
    parser.add_argument(
        "--settings",
        type=Path,
        metavar="FILE",
        help="LM-Chat settings file (default: $LM_CHAT_SETTINGS_PATH, else "
        "~/.omni_lm_chat/settings.json, as in Kit)",
    )
    mcp = parser.add_mutually_exclusive_group()
    mcp.add_argument(
        "--no-mcp",
        action="store_true",
        default=None,
        help="do not start the MCP servers of the settings (setting: use_mcp_servers)",
    )
    mcp.add_argument(
        "--with-mcp",
        dest="no_mcp",
        action="store_false",
        default=None,
        help="start them, whatever that setting says; one with enabled false stays off "
        "(setting: use_mcp_servers)",
    )
    parser.add_argument(
        "--max-rounds",
        type=_positive_int,
        metavar="N",
        help="tool rounds per turn, 8 by default (setting: max_tool_rounds in budgets)",
    )
    approvals = parser.add_mutually_exclusive_group()
    approvals.add_argument(
        "--ask",
        action="store_true",
        help="ask about every stage change (WRITE) and EXTERNAL call, as by default (setting: stage_changes)",
    )
    approvals.add_argument(
        "--approve-writes",
        action="store_true",
        help="approve every stage change (WRITE) without asking; EXTERNAL calls still ask "
        "(setting: stage_changes, which approves less)",
    )
    approvals.add_argument(
        "--deny-all",
        action="store_true",
        help="deny every stage change and EXTERNAL call without asking (setting: stage_changes)",
    )
    python = parser.add_mutually_exclusive_group()
    python.add_argument(
        "--enable-run-python",
        action="store_true",
        default=None,
        help="offer run_python, run in this process (not sandboxed), as by default on a terminal; every call "
        "asks (setting: allow_python)",
    )
    python.add_argument(
        "--no-run-python",
        dest="enable_run_python",
        action="store_false",
        default=None,
        help="do not offer run_python (setting: allow_python)",
    )
    save = parser.add_mutually_exclusive_group()
    save.add_argument(
        "--save", action="store_true", help="write the changes back to the stage file at the end"
    )
    save.add_argument("--save-as", type=Path, metavar="FILE", help="write the stage to FILE at the end")
    parser.add_argument(
        "--overwrite", action="store_true", help="let --save-as, /save FILE and --to replace an existing file"
    )
    parser.add_argument("--json", action="store_true", help="print one JSON object per event on stdout")
    parser.add_argument(
        "--activity-log",
        choices=[style.value for style in ActivityLog],
        help="write a line on stderr for each turn and each tool call; off by default "
        "(setting: activity_log)",
    )
    return parser


def parse_args(argv: Sequence[str] | None, *, out: TextIO, err: TextIO) -> CliOptions | ChatsOptions:
    """Parse ``argv`` (default: ``sys.argv[1:]``).

    Raises:
        SystemExit: ``--help`` (status 0) or a usage error (status 2), already reported.
    """
    parser = build_parser(out, err)
    namespace = parser.parse_args(argv)
    prompts: list[str] = namespace.prompt
    if (namespace.to is None) != (namespace.export_chat is None):
        parser.error("--export-chat and --to go together: the chat, and the file to write")
    if namespace.stage is None:
        if not (namespace.list_chats or namespace.export_chat or namespace.import_chat):
            parser.error("the following arguments are required: --stage")
        for option, given in (
            ("--prompt", prompts),
            ("--save", namespace.save),
            ("--save-as", namespace.save_as),
        ):
            if given:
                parser.error(f"{option} needs --stage")
        return ChatsOptions(
            export_id=namespace.export_chat,
            to=namespace.to,
            import_file=namespace.import_chat,
            overwrite=namespace.overwrite,
            json=namespace.json,
        )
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
        ask=namespace.ask,
        enable_python=namespace.enable_run_python,
        save=namespace.save,
        save_as=namespace.save_as,
        overwrite=namespace.overwrite,
        json=namespace.json,
        activity_log=None if namespace.activity_log is None else ActivityLog(namespace.activity_log),
    )


def resolve_settings(options: CliOptions, environ: Mapping[str, str] | None = None) -> AppSettings:
    """The settings to build the agent from: file, environment, then the options over both.

    ``stage_changes`` is ASK if an option says how to approve (``CliOptions.says_approval``), and
    ``allow_python`` is whether this run may offer ``run_python``.

    Raises:
        ConfigError: the settings file cannot be read, a variable is not valid, or no profile
            has the name asked for.
    """
    base = load_settings(options.settings, environ, provider=options.provider)
    if options.settings is not None and not options.settings.is_file():
        warn("settings: --settings names a file that does not exist, and the built-in settings are used")
    profile = base.profile()
    profiles = base.profiles
    if options.model:
        chosen = replace(profile, default_model=options.model)
        profiles = tuple(chosen if p is profile else p for p in profiles)
    # The gate reads lines, and it cannot take a question back: a line typed after a time limit would
    # answer the next question. And ``approval_without_window`` is left out: it is for Kit, and here the
    # options and ``stage_changes`` decide.
    budgets = replace(base.budgets, approval_timeout_s=None)
    if options.max_rounds is not None:
        budgets = replace(budgets, max_tool_rounds=options.max_rounds)
    use_mcp = base.use_mcp_servers if options.no_mcp is None else not options.no_mcp
    return AppSettings(
        profiles,
        profile.name,
        base.mcp_servers if use_mcp else (),
        budgets,
        activity_log=options.activity_log or base.activity_log,
        activity_detail=base.activity_detail,
        stage_changes=StageChanges.ASK if options.says_approval else base.stage_changes,
        allow_python=base.allow_python if options.enable_python is None else options.enable_python,
        use_mcp_servers=use_mcp,
        mcp_start_timeout_s=base.mcp_start_timeout_s,
    )
