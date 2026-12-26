# The MCP servers

LM Chat has two, with the same scene tools. Paths in this page are relative to
`exts/orlandodorival.lm_chat/orlandodorival/lm_chat/`.

| | [For a USD file](#for-a-usd-file) | [For the open stage](#for-the-stage-open-in-omniverse) |
|---|---|---|
| What the other AI works on | One file. No Omniverse is needed | The stage that is open in Omniverse, while you work on it |
| How the client reaches it | It starts the server (stdio) | An address on this computer, with a token (HTTP) |
| Who approves a change | The client | You, in LM Chat, each one |
| Code | `mcp_server/` | `live_server/`, `app/live.py`, `kit/live.py` |

## For a USD file

`mcp_server/` serves the agent's scene tools for one USD file over the
[Model Context Protocol](https://modelcontextprotocol.io) (stdio). The client brings the
model; no API key or Omniverse is needed. It uses the official
[MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk), an optional
dependency that the Kit extension does not have.

**Install and run.** On a Linux server, [as the command `lmchat-mcp`](LINUX_SERVER.md), which also says how a
client on another computer starts it over SSH, and how to use it in Docker. It takes the place of
`python -m orlandodorival.lm_chat.mcp_server` below, without `PYTHONPATH`. From a clone or the ZIP, with Python
3.11 to 3.14, in a virtual environment:

```bash
pip install mcp==2.4.0 usd-core==26.11   # the mcp-server extra in pyproject.toml
export PYTHONPATH=<path-to-clone>/exts/orlandodorival.lm_chat
python -m orlandodorival.lm_chat.mcp_server --stage scene.usda \
    [--allow-writes | --read-only] [--save-to out.usda [--save-on-exit | --no-save-on-exit]] [--settings FILE]
```

The client normally starts this command itself. Use absolute paths in its configuration.
The server has been used live from the [TypeScript agent](../ts/agent/README.md#live-edit-runs).
Claude Code 2.1.354 has used it on Windows: it read a prim, moved it and undid that. The configuration for Claude
Desktop follows its documentation and has not been tried.

**Claude Desktop.** Add the server to `claude_desktop_config.json`
([where it is](https://modelcontextprotocol.io/docs/develop/connect-local-servers)), then
restart the app:

```json
{
  "mcpServers": {
    "lm-chat": {
      "command": "<path-to-venv>/bin/python",
      "args": ["-m", "orlandodorival.lm_chat.mcp_server", "--stage", "<path-to>/scene.usda"],
      "env": {"PYTHONPATH": "<path-to-clone>/exts/orlandodorival.lm_chat"}
    }
  }
}
```

**Claude Code** ([docs](https://code.claude.com/docs/en/mcp)):

```bash
claude mcp add --env PYTHONPATH=<path-to-clone>/exts/orlandodorival.lm_chat --transport stdio lm-chat \
  -- <path-to-venv>/bin/python -m orlandodorival.lm_chat.mcp_server --stage <path-to>/scene.usda
```

On Windows the interpreter is `<path-to-venv>/Scripts/python.exe`.

On a server or in a container it needs no home folder, no settings and no environment variables. Without a
home folder, a path that starts with `~` is an error: write it in full.

**What an AI may do: options and settings.** The server only reads, until you allow changes. You can do it for one
server, with an option in the configuration of the client, or for all of them, in the
[settings file](CONFIGURATION.md#settings-file-and-keys) that the chat uses too:

```json
{"schema_version": 2, "file_server": {"allow_writes": true, "save_on_exit": false}}
```

| Setting | Default | Options that win over it | What it does |
|---|---|---|---|
| `allow_writes` | `false` | `--allow-writes`, `--read-only` | Offers the tools that change the scene |
| `save_on_exit` | `false` | `--save-on-exit`, `--no-save-on-exit` | Saves at the end what is not saved. Only for a server with `--save-to`; without it, nothing is saved, and it is no error |

- **The risk of `allow_writes` in the settings:** every AI client that starts this server, for any scene, can then
  change the scene in memory without a click in LM Chat. Whether the client asks you is up to the client. That
  includes the changes that the window always asks about, such as the code of a Script Node. A file on
  the disk changes only with `--save-to`, and only that file. To let one client change one scene, use the option
  `--allow-writes` instead. Use `--read-only` where a server must never change anything.
- **The order:** the option, then the settings file, then the default. The file is the one of `--settings FILE`, else
  the one that `LM_CHAT_SETTINGS_PATH` names, else `~/.omni_lm_chat/settings.json`. Many clients give a server only a
  few of your variables: put that one in the `env` of the server, or use `--settings`.
- When the file allows changes, and not an option, the log on stderr says so in one line, with the name of the file.
- With no settings file, the server is read-only. If the file cannot be read, is not valid JSON, or has a value
  that is not exactly `true` or `false`, that gives no permission: the server starts, and the log has one warning with
  the file and the problem. So does a file that you named and is not there. The chat forgives
  [a missing comma](CONFIGURATION.md#python-after-an-update) next to `allow_python_in_kit`. This server does not, and only
  reads.
- `--save-to` is always an option, because it belongs to one scene. Without permission to change the scene there is
  nothing to save, so `--save-to` is then a usage error, and the server does not start (exit code 2). If you use it
  with the permission of the settings file, it therefore does not start any more after you take that permission away.
- **While the server runs,** it looks before each call whether the file changed. When you turn `allow_writes` off, the
  next call is already refused, and the tools that change the scene are not listed any more. That includes `undo_last` and
  `save_stage`: what was changed before stays in memory. When you turn it on, that counts when the client starts the server
  again, and the log says so once ([why](CONFIGURATION.md#changing-the-settings-while-lm-chat-is-open)). `save_on_exit` is
  what the file says when the server ends. While the file is not valid JSON, the server goes on as it was.
- The server uses only the group `file_server`, and never writes the file. It does not use keys, and does not open the
  files next to it. No tool shows or changes the settings.

In the rest of this page, "with `--allow-writes`" and "with `--save-on-exit`" also mean the setting.

**Tools.** Names, descriptions and input schemas are the agent's own
(`tools/scene_tools.py`). `apply_scene_ops` builds the scene, and `apply_motion_ops` makes it move: keys over time,
physics, joints, and objects that react ([what each one writes](architecture/overview.md#from-an-operation-to-the-stage)).

| Tool | Listed | `readOnlyHint` | `destructiveHint` | `idempotentHint` | `openWorldHint` |
|---|---|---|---|---|---|
| `scene_snapshot`, `describe_prim`, `find_prims`, `audit_missing_assets`, `get_layer_stack` | always | true | not set | not set | false |
| `apply_scene_ops`, `apply_motion_ops` | with `--allow-writes` | false | true | false | false |
| `undo_last` | with `--allow-writes` | false | true | false | false |
| `save_stage` | with `--allow-writes` and `--save-to` | false | true | false | false |

- `run_python` is never served. Neither are the other two tools of the chat for scenes that move:
  - `add_scene_script` keeps a Python program in the scene. Like `run_python`, it runs code with all the rights of the
    process, and neither server offers a tool that runs code.
  - `play_scene` waits while the scene plays. Here a change runs from its start to its end without waiting, so that no
    other call can come in between. And there is no physics without Omniverse.
  - So the client cannot see what moves. The answer of `apply_motion_ops` says what is ready to move and what is
    missing, and `describe_prim` says what makes a prim move. To see it, save the scene and open that file in Omniverse
    with LM Chat, or in the [command line](CLI.md), which has `play_scene`.
- `audit_missing_assets` opens no file and contacts no other machine. Its report counts what it
  did not check: network paths, variable expressions it cannot evaluate, muted layers, files the
  stage has not opened and prims with value clips. Asset paths in metadata are never checked.
- `move_prim` and `group_prims`, two of the operations of `apply_scene_ops`, keep the world
  position, as [in the CLI](CLI.md).

**Results.**

- Every successful result has text and structured content, `{"notice": string, "data": object | null}`,
  described by the tool's `outputSchema`. `data` is null when it would be over 40,000
  characters, and the text is cut at 40,000, to stay under
  [Claude Code's default](https://code.claude.com/docs/en/mcp) of 50,000. Ask for less with
  `max_prims`, `max_depth` or `limit`.
- The text is the agent's readable form, not a copy of the JSON as the specification
  recommends, because it carries the untrusted-data envelope.
- Text read from the file is untrusted. READ results are wrapped in the
  `<untrusted-data>` envelope, and `notice` repeats the warning for clients that show the
  model only the structured part.
- A failed call is a result with `isError: true` and the reason. Only an unknown tool name
  is a protocol error (`-32602`).
- When `apply_scene_ops` or `apply_motion_ops` gets faulty arguments, the error names each faulty operation (at most
  8), the fields it accepts and those missing or unknown, and says that nothing was applied.
- The data of `apply_motion_ops` can have two more lists: `motion`, a line for each prim that moves now, and
  `motion_warnings`, why something may not move. That of `describe_prim` always has `motion`.

**Writes, undo and saving.**

- The client is responsible for asking you before each call. The server only marks which
  tools change the stage. Without `--allow-writes` it refuses them.
- Changes stay in memory. Each call of `apply_scene_ops` or `apply_motion_ops` is all or nothing and is one
  `undo_last` step. The last 50 are kept, or fewer when together they take over 100 MB
  (`MAX_UNDO_BYTES` in `scene/undo_limit.py`): then the oldest are dropped, the server log says
  so, and those changes stay. The newest step is always kept. `remaining_steps`, in the answer of
  `undo_last`, is how many more can be undone.
- A step keeps only what its change replaced, compressed: under 1 KB to move an object, whatever
  the size of the file. Deleting prims keeps those prims. A call that changes over 1,000 places
  keeps the text of the whole layer instead. For this the server holds one more copy of the stage's
  layers in memory (`scene/layer_history.py`), from the start with `--allow-writes`. Without it
  there is no copy.
- What that gives, with usd-core 26.11 and Python 3.11 on a Linux server with 4 cores and no GPU,
  measured with `python scripts/measure_undo.py` (100 changes that move one cube each):

  | Prims | Move one cube (median, slowest) | `undo_last` | Memory after opening | After the changes |
  |---|---|---|---|---|
  | 10,000 | 2 ms, 14 ms | 25 ms | 178 MB | 181 MB |
  | 100,000 | 2 ms, 11 ms | 0.44 s | 366 MB | 369 MB |

  `move_prim` and `group_prims` take longer in a large file, about 1.4 s with 100,000 prims: they
  read every prim to find what points to the ones that move.
- Only `save_stage`, and the server itself with `--save-on-exit` (below), write a file, and only
  to `--save-to`, replacing it if it exists. The
  server refuses a `--save-to` that is the `--stage` file or any other file the stage
  names, even one that is missing or not in use (an unselected variant, a value clip). One
  exception: of a name with variables that stands for several files, only one is known
  ([security model](SECURITY_MODEL.md)).
- The server lists those files in the background, so a slow network share does not delay
  start-up. Until the list is ready `save_stage` answers that the check is still running,
  and it refuses to save if the list cannot be made (a damaged or locked layer, over 5
  minutes), or if a layer that the stage has open was missing when the list was made. The
  other tools work and the changes stay in memory. In those cases each `save_stage` makes the
  list again first: solve the cause and save again.
- That recovery needs the layers the stage has open to be on disk as they were when it
  opened them. If another program has saved one since, saving stays off while the stage has
  that layer open.
- Other changes on disk are not noticed: restart the server if a file that the stage names
  changes, or one that was missing appears. **A restart loses the unsaved changes**, so save
  first, and restart with the saved file as `--stage` and another `--save-to`. With the old
  `--stage`, the next save would replace the file you just saved.
- As with the CLI, only the root layer is saved, and a relative reference breaks if
  `--save-to` is in another folder.

**When the server ends.** It ends when the client closes stdin or stdout, on Ctrl-C (Ctrl-Break on
Windows), and on Linux and macOS on SIGTERM and SIGHUP too. The call that is running finishes
first. Then:

- If changes were made since the last save, the log on stderr says how many are lost, for example
  `the server ends, and 3 changes were not saved`. One call that changes the scene is one change,
  however many of them can still be undone, and so is an `undo_last` of something already saved.
- With `--save-on-exit`, which needs `--save-to`, they are saved to `--save-to` instead, never to
  the `--stage` file. The checks are those of `save_stage`, except that the server waits at most 3
  seconds for the list of the stage's files. If it cannot save, the log says how many changes were
  not saved and why, and the exit code is 1.
- Without unsaved changes it writes nothing, so a server that a client only starts and stops leaves
  the file of an earlier one alone. One that did change something replaces it, as `save_stage` does.
  To go on with that earlier work, give it as `--stage`, with another `--save-to`.
- A client that follows the MCP specification closes stdin and ends the server by force some seconds
  later: the official SDKs wait 2 seconds, and on Linux and macOS 2 more after SIGTERM. The save takes
  well under a second for a small scene, and longer for a very large one. It writes another file first
  and then replaces the target, so a server that is killed in the middle leaves the old file whole. On
  Windows a client ends a server without a signal, so only the closed stdin gives it time to save.

| Exit code | Meaning |
|---|---|
| 0 | The client disconnected, with or without unsaved changes. |
| 1 | The stage could not be opened, a package is missing, or `--save-on-exit` could not save. |
| 2 | Usage error, such as `--save-to` on a server that may not change the scene. |
| 130 | Ctrl-C. |
| 143, 129 | SIGTERM, SIGHUP. A program started with `nohup` ignores SIGHUP. While the stage is still being opened, the signal itself ends the process, and shells show the same number. systemd takes 143 as a failure unless the unit has `SuccessExitStatus=143`. |

## For the stage open in Omniverse

Claude Code, Codex or another AI on the same computer can read the stage that you have open in Omniverse, and
ask for changes in it. LM Chat shows you each change and makes it only if you click **Approve**. LM Chat needs no
model for this.

> Tried on Windows in Omniverse 107.3.7 and 110.4.2 with Claude Code 2.1.354. Codex 0.180.0 was tried on Linux,
> outside Omniverse ([QA matrix](QA_MATRIX.md)).

### Turn it on

It is off until you turn it on. In the LM Chat window, press the gear, open the tab **MCP**, tick **Let another AI
connect**, under **Other AIs on the open stage**, and press **Apply**. The line below then says
`On, at http://127.0.0.1:28411/mcp`. From then on it starts with Omniverse, until you untick it. While it is on, the
top of the chat says **Other AIs: on**, and a click there opens that tab. In 2.1, all this is in the section **Other
AIs (MCP)** of the window instead.

The lines to paste are there too. Press **Show the token** first, and then click in a line and press Ctrl+A and Ctrl+C.
These are the lines, with `TOKEN` in place of yours:

**Claude Code** ([docs](https://code.claude.com/docs/en/mcp)), in a terminal, in the folder where you use it:

```bash
claude mcp add --transport http lm-chat-live http://127.0.0.1:28411/mcp --header "Authorization: Bearer TOKEN"
claude mcp get lm-chat-live    # to check: it says Connected
```

It is added for that folder only, so other projects do not get your stage. Claude Code keeps the token in
`~/.claude.json`.

**Codex** ([docs](https://learn.chatgpt.com/docs/extend/mcp)) reads the token from an environment variable, and
keeps only the name of the variable. In Windows, in PowerShell:

```powershell
setx LM_CHAT_MCP_TOKEN "TOKEN"
codex mcp add lm-chat-live --url http://127.0.0.1:28411/mcp --bearer-token-env-var LM_CHAT_MCP_TOKEN
```

`setx` keeps the variable for your user, but what was open before does not see it: open a new terminal, or restart
the Codex app. On Linux, use `export LM_CHAT_MCP_TOKEN="TOKEN"` in the terminal where you start Codex, or in
your `~/.profile`.

Another client needs three things: the address, the header `Authorization: Bearer TOKEN`, and MCP over
Streamable HTTP, version 2026-07-28, 2025-11-25 or 2025-06-18.

- **Use `127.0.0.1`, and not `localhost`.** The server listens only on that address. On some computers `localhost`
  is `::1` first, where this server does not answer and another program could.
- **With a proxy** (`HTTP_PROXY`), add `127.0.0.1` to `NO_PROXY` where the client starts. Otherwise the client can
  send its requests, with the token, to the proxy.
- **From WSL or a container,** `127.0.0.1` is not Windows. In WSL 2 it is with
  [mirrored networking](https://learn.microsoft.com/en-us/windows/wsl/networking) (Windows 11 22H2 or later). The
  easy way is to start the client in Windows. The server never listens on another address.

### What another AI can do

| Can | Cannot |
|---|---|
| Read the open stage, without asking you: `scene_snapshot`, `describe_prim`, `find_prims`, `audit_missing_assets`, `get_layer_stack`. An AI in the cloud sends what it reads to its provider | Run Python, keep a program in the scene, use the MCP servers that you added to LM Chat, or read files |
| Ask for a change: `apply_scene_ops`, and `apply_motion_ops` to make things move, up to 64 operations that are made all together or not at all | Change anything without your click. What you approved in the chat, also for the session, does not count here, and the reverse |
| | Undo. Each change is one step: you press Ctrl+Z |
| | Save, or open another stage |
| | Play the scene, with `play_scene`. You press Play, and what it made moves and reacts then |
| | See the chat, or the model that you use in it |

The tools are the same as [for a file](#for-a-usd-file), except `undo_last` and `save_stage`.

### When it asks for a change

A window of its own opens, also when the LM Chat window is closed. It says that another AI asks, the name that it
gives itself, which **LM Chat cannot check**, and what would change, with the value of now, as in the chat. The client
can ask you too, before it sends the change. That is its own question: only the one in LM Chat makes the change.

- **You have 50 seconds.** Codex documents a limit of 60 seconds for a call, so LM Chat ends it before that, and the
  other AI is told that nobody approved it. The window says how long is left. If the time ends, the client
  cancels, or it closes, the question goes away and says why. Nothing changed, and a late click does nothing.
- **One question at a time.** The others wait, and their 50 seconds go on. Clicks count only after about half a
  second, so that one meant for something else does not approve a question that has just come up.
- **After you say no,** the same change is refused without asking you, whoever sends it. After three
  questions in a row without an approval, nothing is asked for two minutes, and other AIs are told to stop.
  **Ask me again**, in the tab **MCP** of the settings, ends both.
- **While the chat works,** changes of other AIs are refused, and they can still read. If you send a message in the
  chat while a question is open, the question goes away.
- **If you open another stage,** a change that waits is refused, also if you approve it. The server goes on, with the
  stage that is open now.
- A change that takes over 20,000 characters to show is refused: you could not check it.
- **Turn off for other AIs**, in the question, turns the server off.

### The token, the port and the settings

- Whoever has the token can read the stage and ask for changes. It is in `live_server_token.json`, next to the
  settings file, which only your user can read. It is never in the settings file or in the log, and the window
  shows it only after you press **Show the token**, until you leave the settings.
- **New token** disconnects every AI. Then give it to them again: for Claude Code,
  `claude mcp remove lm-chat-live` and the new line; for Codex, the line of the variable.
- The tab shows who is connected and the last five calls. The log of Omniverse has a line for each one, with the tool,
  how it ended and whether you approved it, and without what it changed ([fields](CONFIGURATION.md#what-the-agent-did)), unless
  `activity_log` is `off`.
- To take a client away, turn the switch off, or run `claude mcp remove lm-chat-live` or
  `codex mcp remove lm-chat-live`.
- The port is 28411. If another program uses it, the tab says so, and the rest of LM Chat works. A second
  Omniverse with LM Chat is such a program: only the first one has the server. To use another port, type it in the same
  tab and press **Apply**, and add the server to the clients again, because its address is another one.

What protects the server and what does not: [security model](SECURITY_MODEL.md#lm-chat-as-an-mcp-server-for-the-open-stage).
