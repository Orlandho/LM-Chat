# The command-line interface

Paths in this page are relative to
`exts/orlandodorival.lm_chat/orlandodorival/lm_chat/` unless they start with `examples/`.

The CLI runs the same agent loop as the Kit window on one USD file, with usd-core in place
of Kit. It builds the agent with the same `build_services` (`app/compose.py`); only the
scene gateway (`scene/usd_file.py`), the approval prompt and `run_python` differ.

**Install.** On a Linux server, [as the command `lmchat`](LINUX_SERVER.md), which also says how to run it as a
service or in Docker. It takes the place of `python -m orlandodorival.lm_chat.cli` below. From a clone,
with Python 3.11 to 3.14, in a virtual environment:

```bash
pip install aiohttp==3.14.5 usd-core==26.11   # or: pip install -r requirements-test.txt
cd exts/orlandodorival.lm_chat                 # or set PYTHONPATH to this folder
```

**Run.** Start a chat (REPL) on a stage, or run scripted turns with `--prompt`:

```bash
python -m orlandodorival.lm_chat.cli --stage ../../examples/stages/gemini_industrial_cell.usda
python -m orlandodorival.lm_chat.cli --stage scene.usda --provider gemini --model <model id> \
    --prompt "Add a 1 m cube named Crate at (0, 0, 0.5)" --approve-writes --save-as out.usda
```

`--help` lists every option. An option holds for one run and wins over the settings file. The last column says
which [field of that file](CONFIGURATION.md#settings-file-and-keys) keeps the choice for every run, and for the
window in Omniverse too. The main options:

| Option | Effect | Setting |
|---|---|---|
| `--provider NAME`, `--model ID` | Profile (`lm_studio`, `ollama`, `openai`, `anthropic`, `gemini`, `gemini_openai`, `nvidia`, or one from the settings file) and model. [Where the key comes from](CONFIGURATION.md#api-keys): a variable, the keys saved in the window or the settings file. | `active_profile`, and `default_model` of the profile |
| `--settings FILE` | Settings file (default: `$LM_CHAT_SETTINGS_PATH`, else the one Kit uses). | none |
| `--no-mcp`, `--with-mcp` | Do not start the MCP servers of the settings file, or start them although `use_mcp_servers` is `false`. One with `"enabled": false` stays off. | `use_mcp_servers` |
| `--max-rounds N` | Answers of the model in one turn that ask for tools. 8 by default. | `max_tool_rounds` in `budgets` |
| `--prompt TEXT` | Run this turn and exit instead of the REPL. Repeat it for more turns. | none |
| `--ask`, `--approve-writes`, `--deny-all` | Ask about each change, which is the default; approve stage changes without asking; or deny every change: see "Approvals" below. The field `approval_without_window` of the settings file, and its variable, are only for Kit without a window: they do nothing here. | `stage_changes`: `ask`, `approve-writes`, which approves less than the option, or `deny-all` |
| `--save`, `--save-as FILE` | At the end, write the changes back to the stage file, or to another `.usda`, `.usdc` or `.usd` file. | none |
| `--overwrite` | Let `--save-as` and `/save FILE` replace an existing file. | none |
| `--enable-run-python`, `--no-run-python` | Offer `run_python` and `add_scene_script`, whose code runs in the CLI process, or do not. On by default on a terminal: see "Python code" below. | `allow_python` |
| `--json` | One JSON object per event on stdout (format in `cli/output.py`). | none |
| `--activity-log text`, `json` or `off` | [One line on stderr for each turn and each tool call](CONFIGURATION.md#what-the-agent-did): the time, the tokens, who approved and how it ended, without keys or texts of the chat. By default there is none, unless the settings file or `LM_CHAT_ACTIVITY_LOG` asks for it. What goes to stdout does not change. | `activity_log` |

**Saved chats.** A session here is not saved as a chat. These options work on the
[chats that the window saves](CONFIGURATION.md#saved-chats-in-the-kit-window), without a stage, a model or settings:

| Option | Effect |
|---|---|
| `--list-chats` | One line for each chat, the newest first: its id, title, date and number of messages. |
| `--export-chat ID --to FILE` | Write that chat to a file. An existing file is replaced only with `--overwrite`. |
| `--import-chat FILE` | Add the chat of an exported file as a new one, with a new id. It never replaces a chat. |

```bash
python -m orlandodorival.lm_chat.cli --list-chats
python -m orlandodorival.lm_chat.cli --export-chat <id> --to table.json
python -m orlandodorival.lm_chat.cli --import-chat table.json
```

The file has all that the user and the scene said in the chat, and none of the keys of the settings: look at it before
you send it to somebody. [What can be imported](CONFIGURATION.md#export-and-import-a-chat). With `--json`, each chat is
one object of the type `chat`, `chat_exported` or `chat_imported`. The chats are in `~/.lm_chat/sessions`, or in the
folder of `LM_CHAT_STORAGE_PATH`. Omniverse can be open: click **Refresh** there to see an imported chat.

**Servers and containers.** `LM_CHAT_PROVIDER`, `LM_CHAT_BASE_URL`, `LM_CHAT_MODEL` and
`LM_CHAT_SETTINGS_PATH` replace the settings file, and `HTTP_PROXY`, `HTTPS_PROXY` and `NO_PROXY` name
the proxy: see [CONFIGURATION.md](CONFIGURATION.md#environment-variables). An option wins over its
variable. The CLI needs no home folder and no disk that can be written, except to save.

**Tools.** The line `tools:` at the start (`tools` in the first object of `--json`) lists those that there are
then. An MCP server that starts later adds its own from the next message on. When you type in a terminal, the CLI
waits at most 8 s for MCP servers that are slow to start. The next line then says which ones are still starting, and
`/status` when they run. With `--prompt`, or when the input is no terminal, it waits for all of them, each one up to
[`mcp_start_timeout_s`](CONFIGURATION.md#fields-from-22-on), because the first message can be the only one.

**Approvals.** READ tools run without asking. Each WRITE call (`apply_scene_ops`, `apply_motion_ops`, `play_scene`) and
each EXTERNAL call (`run_python`, `add_scene_script`, MCP) shows the tool, its effect and what it would do, then asks
`y/N` (`a` approves stage changes for the rest of the session). A change of the stage is shown with the value of
now where that is certain: `Set /World/Lamp: inputs:intensity 6500 -> 3000`. The line that asks names the
tool, and only what you type after it counts. What you typed or pasted before it is dropped: the question waits until
nothing more has come in for a tenth of a second. When stdin or stderr, where the question is written, is not a
terminal, nobody can answer, so those calls are denied. `--approve-writes` covers WRITE calls only: EXTERNAL calls are
never approved without a `y` typed in a terminal. Control, bidirectional and invisible characters in what is shown are
escapes (`\u202E`).

`stage_changes` of the settings file says the same for every run, unless `--ask`, `--approve-writes` or
`--deny-all` is given. Its `approve-writes` approves less than the option: only what "Approve stage changes for
this session" covers in the window. A change that can run code or make USD contact another machine
([the list](SECURITY_MODEL.md#tool-effects)) still asks `y/N`, without the answer `a`, and is denied when there is no
terminal. When the settings file, and not an option, takes that protection away, the first lines say so, on stderr
also with `--json`: "Stage changes run without asking (stage_changes in the settings file)." The first object of `--json`
has the choice in `approvals`, and in `approvals_from` whether an `option` or the `settings` made it.

**Python code.** For what its other tools cannot do, such as animation, the agent can run Python code. That is on by
default from 2.2 on, when stdin and stderr are a terminal. Each run shows the code and asks `y/N`, and nothing approves it in advance:
not the answer `a`, not `--approve-writes` and no setting. `--deny-all` refuses it. The code has your user's full rights
([what that means](SECURITY_MODEL.md#run_python-is-trusted-code-not-a-sandbox)).

- **To turn it off,** use `--no-run-python` for one run, or `"allow_python": false` in the settings file for every run and
  for the window in Omniverse. A file with `"allow_python_in_kit": false`, the older field, has it off here too, if it
  does not have `allow_python` ([the details](CONFIGURATION.md#turn-python-off-or-on)).
- **When stdin or stderr is not a terminal,** nobody can say yes, so it is not offered, whatever the settings say. With
  `--enable-run-python` it is, and each call is denied.
- The first lines say how it is, after `run_python:`. For example: "on (asks every call)", or "off (stdin or stderr
  is not a terminal, so nobody could approve the code)". With `--json`, `run_python` is in the `tools` of the first object if it is
  offered.

**Settings that change while it is open.** Before each message, also before each `--prompt`, the CLI looks whether the
settings file or the saved keys changed. Another model, address, key or limit counts from that message, and so does what
allows less. What allows more, such as `approve-writes`, Python or a new MCP server, waits until you start the CLI again
([the whole rule](CONFIGURATION.md#changing-the-settings-while-lm-chat-is-open)). A line on stderr says what changed, before
anything is sent. The options of the run still win over the file. The stage, the conversation and `/undo` stay as they
are. If the CLI cannot connect with the new settings, it says that the message was not sent, and the next one tries again.
With `--json`, the notices are the objects `settings` and `not_sent` on stdout, and `not_sent` has the message in `text`.

**Scenes that move.** `apply_motion_ops` makes prims move, fall, collide and react, `play_scene` shows the
model what moves, and `add_scene_script` keeps a Python program in the scene, for other logic ([what each one
writes](architecture/overview.md#scenes-that-move-and-react)). The last one is there only with Python on. Here
is what the command line can play:

| | Here |
|---|---|
| Animation, reactions and approved programs | They run as in Omniverse, in the same code (`scene/scene_player.py`) |
| Physics: what falls, collides or hangs on a joint | It does not run, because there is no engine here. The result says so, and those objects stay where they are. In Omniverse they move |
| Keys of the keyboard and clicks | Nobody can press them. `play_scene` does it in place of the user, one after another, and says which |
| The actions `start`, `pause`, `step` and `stop` | Refused: nobody could see the scene play. The action `test` works |
| A program that came with the file | It does not run, and `play_scene` says so. Only the programs that you approve in this session run |

The time does not pass: `play_scene` computes the steps one after another. Afterwards the scene is as before, and nothing
is left to save or undo. Ctrl-C stops a program that does not end.

**Saving and undo.** The stage is opened in memory, and the file is written only when you
ask: `--save`, `--save-as`, or `/save [FILE]` in the REPL. The REPL also has `/undo`, which
reverts the last turn as a whole (every batch it applied, and its messages), `/status`, which says whether the
model answers, which MCP servers run and whether there are changes that are not saved, and `/help`.
Ctrl-C cancels the running turn; at the prompt it ends the session without saving. A cancelled
turn that had started a stage change or an EXTERNAL call stays in the conversation, so the model
knows about it, until you revert it with `/undo`. Each turn is one undo step, and there is no
limit to their number. Together they may take 100 MB of memory: over that the oldest are dropped,
and `/undo` says how many when it reaches them. A turn that only used `apply_scene_ops` or `apply_motion_ops` usually
takes a few KB. One that ran `run_python` takes the text of each layer that the code changed,
compressed. After the first `run_python` of a session, each `apply_scene_ops` takes the text of the
root layer too, because the code can have left something behind that edits the stage. In a large file
every change is then slower: about 1.7 s with 100,000 prims.

**When the system stops it.** SIGTERM (a service or a container that ends) and SIGHUP (the terminal
or SSH session is gone) end the session at once, on Linux and macOS. The scene operation that is
running finishes, `run_python` code is stopped and rolled back, and the MCP servers that the CLI
started are closed, which takes about 4 seconds at most. Nothing is saved, not even with `--save` or
`--save-as`, because the work is unfinished: the CLI says how many changes are lost. Each
`apply_scene_ops`, `apply_motion_ops`, `add_scene_script` and `run_python` call that worked is one.
With `--json` the number is `changes` in the object `not_saved`.

**Notices.** A line in brackets says when an answer is incomplete and why (output limit, content
filter, context window), when the conversation did not fit the model and was sent again shortened, when
it got long and older content is left out, and when the model declined a turn, which is then not sent again. Another
one says, once, that the model does not take the `temperature` of the settings, which is then not used; with `--json` it
is the object `temperature_left_out`, with `model` and `temperature`. The details are in
[CONFIGURATION.md](CONFIGURATION.md). With `--json`, the first is `cut_by` in `turn_finished`, the
second is the object `history_shortened`, and the third is the error kind `refusal`. The `error` of
`history_shortened` is null when no request failed: an earlier answer had filled the window, or the
conversation got long. In the last case it has `results` and `turns` too: how many old tool results go
without their text, and how many of the oldest turns as an outline. The first two
do not change the exit code. A declined turn is a failed one, as before. A content filter that stops
the answer before any text gives no error: `cut_by` is then `content_filter` and `answer` is empty,
and that turn is not sent again either.

**Exit codes.**

| Code | Meaning |
|---|---|
| 0 | Ok. A chat that ends with `/quit` gives 0 even if a turn in it failed. |
| 1 | Runtime error, a save that failed, or a saved chat that could not be exported or imported. |
| 2 | Usage error. |
| 3 | Incomplete: a `--prompt` turn used up its tool round or repair budget, even if the model then answered, or ended with a tool call written as text instead of an answer. The changes you approved are still saved when `--save` or `--save-as` is given. |
| 130 | Interrupted. |
| 143, 129 | Stopped by SIGTERM, by SIGHUP. systemd takes 143 as a failure unless the unit has `SuccessExitStatus=143`. |

A save never replaces work by surprise: `--save` refuses if the stage file changed on disk
since it was opened, unless it was `run_python` code that saved the stage with USD's own `Save()`.
Other existing files need `--overwrite` (in the REPL, `/save --overwrite FILE`), and a file the
stage uses as a sublayer or reference is always refused, and so is a stage that USD could not open
again after the save. Nothing is saved at the end if a `--prompt` turn failed, if Ctrl-C or a signal
ended the session, or if a cancelled turn left changes that you did not undo.

Example (REPL, scripted provider; the model's text will differ):

```text
you> Add a 1 m cube named Crate at (0, 0, 0.5)

[approval] apply_scene_ops (WRITE): changes the stage in memory; the file is written only when you save
  2 scene op(s), applied all or nothing as one undo step:
  1. Create /World/Crate (Cube)
  2. Set /World/Crate: translate to (0, 0, 0.5), scale to (0.5, 0.5, 0.5)
Approve apply_scene_ops? [y]es / [N]o / [a]ll stage changes this session: y
-> apply_scene_ops [write] {"ops": [...]}
<- apply_scene_ops ok: applied 2 op(s) as one undo step; created: /World/Crate
Added /World/Crate, a 1 m cube at (0, 0, 0.5).

you> /save out.usda
Saved the stage to /path/to/out.usda
```

**For scripts.** `cli/session.py` exposes the same session without argparse:
`open_stage(path)`, `open_session(stage, settings, approval=...)` and `StageSession`
(`ask`, `run_turn`, `undo`, `save`, `export`, `status`). The [evaluation harness](../evals/README.md)
uses it.

**Live runs.** Every recorded run with a real model, failures included:
[acceptance/cli-lm-studio.md](acceptance/cli-lm-studio.md).

**Moving and grouping prims.** `move_prim` and `group_prims` keep each prim where it is in the
world, as Kit does, and update what points to it in the edited layer (`scene/usd_reparent.py`):
relationships such as material bindings, connections, inherits, specializes, internal references
and payloads, path expressions such as those of collections, relocates, the default prim and the
render settings prim. A move that cannot keep the position, for example of an animated prim,
fails and changes nothing. So does one after which a moved prim would lose or change what it takes
from another prim, layer or file, such as a child, its type or an attribute: if `/Copy` references
`/Chair`, a group of `/Chair/Leg` and `/Copy` fails, because `/Copy` would lose its leg, also when
the content of the leg comes from another file. What does not show is not lost: a value that the
copy overrides, or a leg that it has deactivated.

A move, a rename or a group fails when, after it, a `specializes` would lead from a prim back to itself
or to a prim above or below it, also through other prims. USD 25.11 and later may never finish such a
scene. If the loop was there before, remove one of its `specializes` first.

A move also fails when a path expression would have to name a path with letters other than a to z,
digits and `_`, such as `/World/Montaña`. USD writes that expression, but cannot open the file again.
Prims that no expression names can have any name that USD allows.

Other layers are not edited. The result names those that still point to the old path, such as a
material binding in a sublayer, and the prims that reference a moved prim and may have moved with
it. But the move fails when a reference, an inherit or another arc in such a layer or in a file
gives a moved prim its content from the old path, and when another layer, such as the session
layer, also has the prim to move.

A move does not update, and does not report:

- paths in plain text: string and token attributes, `customData`, `customLayerData` and `assetInfo`;
- path expressions that reach the prim through a wildcard (`/World/Ch*`) or through a predicate
  on the prim or on one above it (`/World/Chair{isa:Cube}`). `/World/Chair//{isa:Mesh}`, with
  the predicate on what is below the prim, is updated;
- the names in `reorder nameChildren`;
- other files that name the prim by its path, and a reference that names the edited file itself;
- copies of a part, when they do not move with it: if `/Copy` references `/Chair`, moving
  `/Chair/Leg` out of `/Chair`, alone or in a group, takes the leg out of `/Copy` too. If `/Copy`
  changes the leg, those changes stay at the old path, on a prim without type or content. The leg
  that moves keeps its content.

A default prim that a move puts below another prim is saved as a path (`/Group/World`), and the
result says so. USD reads that since version 24.08. An older one, such as that of Kit 107.3.7,
finds no default prim in the file: a reference to it must then name the prim.

**Limits.**

- Only the stage's root layer is saved. `apply_scene_ops` edits only that layer.
  `run_python` can also change sublayers and referenced layers in memory: `/undo` reverts
  that, and a save warns that those edits were not written (`--save` then exits with 1).
- `--save-as` and `/save FILE` copy asset paths as written. A relative reference breaks if
  the new file is in another folder.
- `run_python` runs in the CLI process with your user's full rights. It is not a sandbox
  and has no timeout (Ctrl-C stops the code and cancels the turn). It sees `stage` (a
  `pxr.Usd.Stage`), not `omni`. A failed or stopped run rolls the stage back. Files the code
  wrote are not rolled back, nor reverted by `/undo`.
- The conversation and the undo steps live only as long as the process.
