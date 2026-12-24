# The MCP server

Paths in this page are relative to
`exts/orlandodorival.lm_chat/orlandodorival/lm_chat/`.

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
    [--allow-writes] [--save-to out.usda [--save-on-exit]]
```

The client normally starts this command itself. Use absolute paths in its configuration.
The server has been used live from the [TypeScript agent](../ts/agent/README.md#live-edit-runs).
The two configurations below follow each client's documentation and have not been tried yet.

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

**Tools.** Names, descriptions and input schemas are the agent's own
(`tools/scene_tools.py`):

| Tool | Listed | `readOnlyHint` | `destructiveHint` | `idempotentHint` | `openWorldHint` |
|---|---|---|---|---|---|
| `scene_snapshot`, `describe_prim`, `find_prims`, `audit_missing_assets`, `get_layer_stack` | always | true | not set | not set | false |
| `apply_scene_ops` | with `--allow-writes` | false | true | false | false |
| `undo_last` | with `--allow-writes` | false | true | false | false |
| `save_stage` | with `--allow-writes` and `--save-to` | false | true | false | false |

- `run_python` is never served.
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
- When `apply_scene_ops` gets faulty arguments, the error names each faulty operation (at most
  8), the fields it accepts and those missing or unknown, and says that nothing was applied.

**Writes, undo and saving.**

- The client is responsible for asking you before each call. The server only marks which
  tools change the stage. Without `--allow-writes` it refuses them.
- Changes stay in memory. Each `apply_scene_ops` call is all or nothing and is one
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
  `the server ends, and 3 changes were not saved`. One `apply_scene_ops` call is one change,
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
| 2 | Usage error. |
| 130 | Ctrl-C. |
| 143, 129 | SIGTERM, SIGHUP. A program started with `nohup` ignores SIGHUP. While the stage is still being opened, the signal itself ends the process, and shells show the same number. systemd takes 143 as a failure unless the unit has `SuccessExitStatus=143`. |
