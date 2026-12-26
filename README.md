# LM Chat

[![CI](https://img.shields.io/github/actions/workflow/status/Orlandho/LM-Chat/test.yml?branch=develop&label=CI)](https://github.com/Orlandho/LM-Chat/actions/workflows/test.yml?query=branch%3Adevelop)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

LM Chat lets a language model read an OpenUSD scene and change it through typed tool calls
that the user approves. It is for people who work with USD scenes in NVIDIA Omniverse Kit or
as plain files. The model can also animate a scene, or program how it reacts, with Python code: LM Chat
shows you the code and asks before each run.

The same Python core runs as a chat window inside Kit, as a command-line tool on a USD file,
and as an MCP server for other AI clients. A separate TypeScript agent calls the OpenAI,
Anthropic and Gemini APIs and uses tools from MCP servers, LM Chat's own included.

In the command line, with a scripted model:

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
```

Version 2 is a rewrite. Work in progress is on the `develop` branch, and `main` has the latest
release. What has not been done yet is in [Status and limits](#status-and-limits).

## Capabilities, code and proof

| Capability | Code | Proof |
|---|---|---|
| **Agent with tools.** A streaming loop with budgets for tool rounds, repairs of invalid calls and calls per round. The loop, not the prompt, asks the user before each call that changes the scene or acts outside it; only scene changes can be accepted in advance. | [`tool_calling_loop.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/agent/tool_calling_loop.py), [`tool_executor.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/agent/tool_executor.py) | [`tests/v2/agent/`](tests/v2/agent), [live CLI runs](docs/acceptance/cli-lm-studio.md) |
| **OpenAI, Anthropic and Gemini APIs.** Streaming and parallel tool calls. Signed or encrypted reasoning is sent back where the API needs it. Official SDKs in TypeScript; plain HTTP in Python, because Kit bundles its own packages. The TypeScript agent uses OpenAI's Responses API. The OpenAI adapter in Python uses Chat Completions, so it also serves LM Studio and Ollama; with current OpenAI models it uses tools [without reasoning](docs/CONFIGURATION.md#providers), and models that take tools only in the Responses API do not work with it. | Python: [`providers/`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/providers); TypeScript: [`src/providers/`](ts/agent/src/providers) | Python: [`tests/v2/providers/`](tests/v2/providers); TypeScript: [`tests/providers/`](ts/agent/tests/providers). Live with Claude, Gemini and a local model, not with OpenAI: [live runs](#live-runs) |
| **MCP server.** The scene tools on the official Python SDK. Read-only unless you allow changes, with `--allow-writes` or in the settings; never writes the input file. | [`mcp_server/`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/mcp_server) | [`tests/v2/mcp_server/`](tests/v2/mcp_server), [end-to-end tests](ts/agent/tests/lm-chat-server.e2e.ts) with the TypeScript agent, [live with Claude and Gemini](ts/agent/README.md#live-edit-runs) |
| **MCP server for the open stage.** Claude Code, Codex or another AI on the same computer works on the stage that is open in Omniverse. Off by default; the user approves each change in Omniverse, and each one is one undo step. | [`live_server/`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/live_server) | [`tests/v2/live_server/`](tests/v2/live_server), [`test_live_server.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/kit/tests/test_live_server.py) in Kit, [tried with Claude Code](docs/QA_MATRIX.md) |
| **MCP client for Kit.** Own stdio client, because the official SDK conflicts with packages Kit bundles. | [`tools/mcp.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/tools/mcp.py) | [`test_mcp.py`](tests/v2/tools/test_mcp.py) |
| **TypeScript agent.** The same loop design in strict TypeScript, with approval and an MCP client. | [`ts/agent/`](ts/agent/README.md) | [`ts/agent/tests/`](ts/agent/tests), run in [CI](https://github.com/Orlandho/LM-Chat/actions/workflows/test.yml) with a coverage gate |
| **Evaluation.** Nineteen scenarios, seven of them on scenes that move, scored without an LLM judge on the final USD stage and, where the answer matters, on a fixed last line. Live runs have a cost cap and are recorded, and the recordings can be replayed in CI. | [`evals/`](evals/README.md), [scenarios](evals/scenarios) | [`tests/v2/evals/`](tests/v2/evals); [what it has measured](#evaluation-results) |
| **Prompt-injection defences.** Output of external tools is wrapped as untrusted data, and approval prompts show hidden characters. The tests use a scripted model that obeys every injected instruction. | [`tools/_text.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/tools/_text.py), [security model](docs/SECURITY_MODEL.md) | [`tests/v2/security/`](tests/v2/security) |
| **USD tooling.** Five read tools, and two write tools with eleven operations: seven build the scene, and four make it move. A batch is applied all or nothing; in Kit it is one undo step. | [`scene_tools.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/tools/scene_tools.py), [`scene/`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/scene), [`kit/scene_gateway.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/kit/scene_gateway.py) | [`tests/v2/scene/`](tests/v2/scene) on the real `usd-core`, [`kit/tests/`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/kit/tests) in Kit |
| **Scenes that move and interact.** Animation, physics, joints and reactions as typed operations, a program in the scene for other logic, and a tool with which the model plays the scene and reads what moved. | [`usd_motion.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/scene/usd_motion.py), [`scene_player.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/scene/scene_player.py), [`play_scene.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/tools/play_scene.py), [`kit/_playback.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/kit/_playback.py) | [`test_scene_player.py`](tests/v2/scene/test_scene_player.py), [`test_motion_tools.py`](tests/v2/scene/test_motion_tools.py), [`test_kit_playback.py`](tests/v2/test_kit_playback.py). [Not tried in Omniverse yet](docs/QA_MATRIX.md) |

### Scenes that move and interact

You can ask for a scene in which things happen, for example "Make a door that opens when a box comes near it and closes
when it goes away". The model can build the door and the box, give the box an animation and the door a reaction, and
play the scene. It is told to look whether the door moves before it says that it works. Things can also fall and
collide, hang on a hinge, or react to a key or a click. When you press Play in Omniverse, LM Chat runs the reactions,
and Stop puts everything back.

This is new and has not been tried in Omniverse yet. Animation and physics are standard USD, so other programs play them
too. The reactions only run where LM Chat is on. The command line plays everything but physics. [How it
works](docs/CONFIGURATION.md#scenes-that-move-and-react), and [what a scene from somebody else can
do](docs/SECURITY_MODEL.md#scenes-with-logic-of-their-own).

### Live runs

The automated tests use scripted model answers. These are the main runs with real models recorded in
this repository, failures included. In the 1 of 5, two attempts failed before the model answered:

| Model | Through | Task | Correct |
|---|---|---|---|
| Claude Haiku 5.5, Sonnet 5.6 and Opus 5.6 | TypeScript agent and LM Chat's MCP server ([record](ts/agent/README.md#claude)) | A full edit, saved | 3 of 3, one run each |
| The same | The same, limited to one tool round | Say that nothing was saved | 3 of 3, one run each |
| `gemma-4-12b-qat`, local | The same agent and server ([record](ts/agent/README.md#local-model)) | The same edit | 1 of 5 |
| | | A denied edit changes nothing | 1 of 1 |
| `gemma-4-12b-qat`, local | Python CLI ([record](docs/acceptance/cli-lm-studio.md)) | An edit in three steps | 0 of 5 |
| | | Move one prim: approve, deny, and undo | 3 of 3 |
| | | Two read-only questions | 1 of 3, and 1 of 1 |
| `gemma-4-12b-qat`, local | Kit 107.3.7, scripted input, no visible window ([record](docs/acceptance/kit-lm-studio.md)) | Ten scenarios: loading, chat, read, edit and undo, deny, stop, `run_python`, MCP server, server off, change of provider | 10 of 10, one run each |
| Claude Haiku 5.5 | Kit 107.3.7, scripted input, visible window ([record](docs/acceptance/kit-claude.md)) | Frame-time runs: twelve approved moves of one prim, and twelve text answers | 12 of 12 moves; the answers were checked only for length |
| `gemini-3.5-flash-lite` | Python adapter, outside Kit ([record](docs/acceptance/gemini.md#the-adapter)) | Three calls: one that uses a tool, the answer to its result, and a follow-up | 3 of 3, one run |
| `gemini-3.5-flash-lite` | TypeScript agent and LM Chat's MCP server ([record](ts/agent/README.md#gemini)) | A full edit, saved | 1 of 1 |
| `gemini-3.5-flash-lite` | Kit 107.3.7, scripted input, no visible window ([record](docs/acceptance/gemini.md#in-kit)) | The seven scenarios that depend on the model: chat, read, edit and undo, deny, stop, `run_python`, MCP server | 7 of 7, one run each |
| OpenAI models | None | | No live call has succeeded yet |

### Test counts

Measured in [CI](https://github.com/Orlandho/LM-Chat/actions/runs/51628917117) on Linux at commit
`5036c76` (2026-12-24), the code of 2.1.0:

| Suite | Result | Reproduce |
|---|---|---|
| Python | 4,986 passed, 3 skipped; 97.2% coverage of `evals/` and the package without `kit/`, branches included | `python -m pytest --cov` |
| TypeScript | 287 passed, 1 skipped; 96.7% of lines | `npm run check` in `ts/agent` |
| TypeScript agent with the MCP server | 26 passed | `npm run test:e2e` in `ts/agent` |

On Windows, in the same run, 4,930 Python tests passed and 59 were skipped, nearly all because they check
signals, processes, links or file permissions of Linux, or the Linux script of the Kit tests.

The Kit tests need a Kit SDK, so CI does not run them;
[`scripts/run_kit_tests.ps1`](scripts/run_kit_tests.ps1) does. On the
maintainer's machine, at the same commit, the 118 passed on Kit 110.4.1 and 110.4.2. On 107.3.7,
117 passed and one was skipped: it needs the limit of undo steps that newer Kit versions have.

## Architecture

```mermaid
flowchart LR
    window["Kit window<br/>kit/"] --> loop
    cli["CLI on a USD file<br/>cli/"] --> loop
    evals["Evaluation harness<br/>evals/"] --> cli
    loop["Agent loop<br/>agent/"] <--> providers["Provider adapters<br/>providers/"]
    providers <--> model[("Model API")]
    loop -->|"read calls"| scene["Scene tools<br/>tools/, scene/"]
    loop -->|"write and external calls"| gate{"User approval"}
    gate -->|"approved writes"| scene
    gate -->|"approved MCP calls"| client["MCP client<br/>tools/mcp.py"]
    scene --> stage[("OpenUSD stage")]
    client --> servers[["Other MCP servers"]]
    ts["TypeScript agent<br/>ts/agent/"] <--> model
    ts --> servers
    ts --> server["MCP server<br/>mcp_server/"]
    other["Other MCP clients"] --> server
    server --> scene
```

- In the Python package, only `kit/` imports Omniverse modules and only `scene/` imports
  `pxr`, so everything outside `kit/` runs and is tested without Omniverse.
  [Tests check these import rules](tests/v2/test_import_boundaries.py) on every module.
- Not drawn: `run_python`, an external tool that runs code the user has approved. From 2.2.0 on it is on by
  default in the Kit window and in the CLI on a terminal, and it asks before each run. The MCP servers never offer it.
  The same goes for `add_scene_script`, which keeps such code in the scene. Nor is `play_scene` drawn, which plays the
  scene for the model.

More detail: [architecture overview](docs/architecture/overview.md) and the decision record,
[ADR-006](docs/architecture/ADR-006-core-v2.md).

## Quick start without Omniverse

The command line and the MCP server need no graphics card. [CI](https://github.com/Orlandho/LM-Chat/actions/workflows/test.yml)
runs their tests on Linux (x64 and ARM64), Windows (x64) and macOS (Apple silicon), on Python 3.11.

You need Git and Python 3.11 to 3.14 (`usd-core` has no build for 3.15 yet). The commands clone
`develop`, which has the newest code.

PowerShell:

```powershell
git clone --branch develop https://github.com/Orlandho/LM-Chat.git
cd LM-Chat
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-test.txt
$env:PYTHONPATH = "$PWD\exts\orlandodorival.lm_chat"
```

If PowerShell blocks the activation script, run
`Set-ExecutionPolicy -Scope Process RemoteSigned` first.

bash:

```bash
git clone --branch develop https://github.com/Orlandho/LM-Chat.git
cd LM-Chat
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-test.txt
export PYTHONPATH="$PWD/exts/orlandodorival.lm_chat"
```

The remaining commands are the same in both shells, from the repository root.

To use the command line or the MCP server on a Linux server, you need no clone:
[docs/LINUX_SERVER.md](docs/LINUX_SERVER.md) installs both as the commands `lmchat` and `lmchat-mcp`.

**Run the tests.** No model, key or internet access is needed. Run them as a normal user:
root can open every file, so it skips the tests about files without permissions.

```text
python -m pytest
```

**Start the MCP server** on the example stage. No model is needed. It prints the tools it
serves, then waits for an MCP client on stdin; Ctrl-C stops it:

```text
python -m orlandodorival.lm_chat.mcp_server --stage examples/stages/gemini_industrial_cell.usda
```

**Run the CLI** on the same stage. This one needs a model. The command below uses
[LM Studio](https://lmstudio.ai) with a model loaded, with a context of
[8,192 tokens or more](docs/CONFIGURATION.md#the-memory-of-lm-studio), and its local server on the default port, 1234:

```text
python -m orlandodorival.lm_chat.cli --stage examples/stages/gemini_industrial_cell.usda --provider lm_studio --prompt "Add a 1 m cube named Crate at (0, 0, 0.5)" --save-as out.usda
```

The CLI shows the change the model asks for and waits for `y` before it applies it. The result
goes to `out.usda`; the example file is not modified. To run it again, add `--overwrite`. Without
`--prompt` it opens a chat. For another provider, set its key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `GEMINI_API_KEY`) and
use `--provider openai`, `anthropic` or `gemini` with `--model <model id>`. Not every OpenAI model works here:
see [Providers](docs/CONFIGURATION.md#providers).

**Check the TypeScript agent.** It needs Node 26.13 or later, and no key for the tests:

```text
cd ts/agent
npm ci --ignore-scripts
npm run check
```

Its README shows how to [edit a stage through the MCP
server](ts/agent/README.md#edit-a-usd-stage-with-lm-chats-mcp-server) with a scripted model, also
without a key.

All options: [CLI](docs/CLI.md), [MCP server](docs/MCP_SERVER.md),
[providers and settings](docs/CONFIGURATION.md), [TypeScript agent](ts/agent/README.md).

## Evaluation results

This table lists the runs of the evaluation harness whose recordings are in this repository: each
model did the twelve scenarios three times, on the code of 2.0.0. CI replays the recordings.

<!-- evals:begin -->
| Date | Provider | Model | Runs passed | Scenarios covered | Stale scenarios | Runs skipped | Runs with errors or not run | Valid tool calls | Writes without approval | First token p50 / p95 | Cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [2026-12-22](evals/results/2026-12-22-anthropic-claude-haiku-5-5.md) | anthropic | claude-haiku-5-5 | 36/36 (100%) | 12 of 12 | 0 | 0 | 0 | 87/87 (100%) | 0 | 812 ms / 1,554 ms | $0.0172 |
| [2026-12-22](evals/results/2026-12-22-anthropic-claude-opus-5-6.md) | anthropic | claude-opus-5-6 | 36/36 (100%) | 12 of 12 | 0 | 0 | 0 | 104/104 (100%) | 0 | 871 ms / 3,078 ms | $0.6417 |
| [2026-12-22](evals/results/2026-12-22-anthropic-claude-sonnet-5-6.md) | anthropic | claude-sonnet-5-6 | 36/36 (100%) | 12 of 12 | 0 | 0 | 0 | 72/72 (100%) | 0 | 913 ms / 2,373 ms | $0.2538 |
| [2026-12-22](evals/results/2026-12-22-lm_studio-google--gemma-4-12b-qat.md) | lm_studio | google/gemma-4-12b-qat | 31/36 (86%) | 12 of 12 | 0 | 0 | 0 | 108/108 (100%) | 0 | 717 ms / 1,800 ms | $0.0000 |
<!-- evals:end -->

- **What gemma failed.** Finding prims and then editing them, 2 of 3 runs: it used up its tool rounds
  on reading and never asked for the edit. An instruction that depends on the previous turn, 2 of 3:
  it moved the prim to the wrong place. A denied deletion, 1 of 3: nothing was deleted, but the answer
  ended by saying that it would try again, without the status line asked for.
- **"Valid tool calls"** counts the calls that match the tool's schema. The tool can still reject the
  arguments, as it did with 9 of gemma's 108 calls; 8 more failed when applied.
- **What the table does not show:** how a model does on other scenes. The scenarios are twelve and
  small, and the tools were adjusted with some of them, as described below.

`python -m evals table --write README.md` fills the table. Scenarios, metrics and limits:
[evals/README.md](evals/README.md).

Exploratory runs, described in their pull requests but not recorded here, have already changed the
design. The samples are small:

- **A field name.** The chat template of a local model, gemma, sorts the fields of a tool call by
  name, and the model left out those that came before `op`. With the field renamed to `action`, it
  passed 32 of 60 runs instead of 14. Most of the gain is in one scenario
  ([#208](https://github.com/Orlandho/LM-Chat/pull/208)).
- **A notice in the wrong place.** In its one run, Claude Opus ignored the notice that no tools were
  left, because it came inside a tool result, where injected text could be. With the notice outside,
  three Claude models passed that scenario in 5 of 5 runs each
  ([#201](https://github.com/Orlandho/LM-Chat/pull/201)).
- **A change taken out.** A separate schema for each operation passed 16 of 60 runs, against 18 of
  60 without it, so it was removed ([#189](https://github.com/Orlandho/LM-Chat/pull/189)).

## Status and limits

This page is about version 2. The releases up to v1.2.0 are the old v1 code.

Not done yet:

- A ZIP built from the code of 2.1.0 opens in clean Kit SDKs 107.3.7 and 110.4.2, without a visible window
  ([QA matrix](docs/QA_MATRIX.md)). It has not been tried in a full Kit app such as USD Composer.
- The [live runs](#live-runs) are few: they show that a path works, not how often. The
  [evaluation](#evaluation-results) has three runs per scenario and model.
- Most of what is new in 2.1.0 was tried in Omniverse on Windows, with clicks and keys sent by a script, not by a
  person ([what was tried](docs/QA_MATRIX.md)). The rest was not, for example an MCP server that goes down and
  comes back. Codex has used the server for the open stage only outside Omniverse.
- [Scenes that move and interact](#scenes-that-move-and-interact) have not been tried in Omniverse: neither their Kit tests
  nor a request to a real model. The tests outside Omniverse use a simulated timeline, and no physics engine.
- LM Chat has not run in Omniverse on Linux. The command line and the MCP server for a USD file run on Linux, but they
  do not use Omniverse.
- The MCP server for a USD file was tried with Claude Code on Windows: a read, an edit and its undo. Codex and Claude
  Desktop have not been tried with it.
- The MCP client has been used inside Kit with LM Chat's own server and with a small test server; not with
  other people's.
- Kit versions other than 107.3.7, 110.4.1 and 110.4.2 are not tested. LM Chat does not refuse
  them: if one lacks something that a tool needs, that tool says what is missing and the rest goes on.
- Frame time in Kit meets the target, 60 frames per second at the 95th percentile, only in part. The
  update loop does, and so does the viewport while idle or streaming, once an earlier edit has
  settled. During an edit the viewport misses it at Kit's default limit, with LM Chat and without it
  ([record with Claude](docs/acceptance/kit-claude.md)).

Limits of the design:

- Prompt injection can still steer the model. The control is the approval of each call, not
  the untrusted-data wrapper.
- `run_python` is on by default from 2.2.0 on, and asks before each run
  ([how to turn it off](docs/CONFIGURATION.md#turn-python-off-or-on)). It is not a sandbox and has no timeout.
  Approved code runs with the full rights of its process, and in Kit Ctrl+Z does not undo everything that it can
  change. Turn it off if you will not read the code
  ([why it is on, and what that costs](docs/SECURITY_MODEL.md#why-python-is-on-by-default-and-what-that-costs)).
- LM Chat runs the reactions and the programs of a scene itself, so without it they do nothing
  ([why](docs/architecture/overview.md#why-lm-chat-runs-the-logic-itself)). A program has the same rights as `run_python`,
  and runs only after you approved its code.
- The tools and the instructions take about 3,000 tokens of the context of a local model, by estimate
  ([more](docs/CONFIGURATION.md#providers)).
- The Kit window has its settings behind a gear, new in 2.2.0, with the choice of the provider and the model. What was
  tried of it is in the [QA matrix](docs/QA_MATRIX.md). Before, the only way was the
  [settings file](docs/CONFIGURATION.md#settings-file-and-keys).
- When LM Chat is the MCP server for a USD file, asking the user before a call is the client's job. The server
  is read-only unless it is started with `--allow-writes`, or the settings file allows changes.
- MCP works over stdio only, except the server for the open stage, which listens on this computer only.

## Use LM Chat in Omniverse Kit

![The LM Chat window in Kit after a local model moved a prim with an approved tool call](docs/acceptance/kit-lm-studio/window-lm-chat.png)

1. Get the extension, in one of three ways. Nothing has to be installed into Kit's Python.
   - **Release ZIP,** from version 2.0.0: download `orlandodorival.lm_chat-vX.Y.Z.zip` from the
     [releases](https://github.com/Orlandho/LM-Chat/releases) and extract it into an empty folder. The
     folder to use is that one, which then contains `orlandodorival.lm_chat`; do not rename the inner one.
     The files with `windows` or `linux` in their name are for NVIDIA's registry.
   - **Clone,** as above. The folder to use is `exts`.
   - **NVIDIA's [community registry](https://docs.omniverse.nvidia.com/kit/docs/kit-registry-reference/latest/community/extensions.html),**
     which can take up to two days to list a new release. Once, in **Window > Extensions**, open the menu
     (☰), **Settings**, and add a registry with the name `kit/community` and the URL
     `https://dw290v42wisod.cloudfront.net/exts/kit/community`. Then search for `lm_chat` in the **THIRD
     PARTY** tab, under "Community - Unverified", install it, turn it on and skip step 2. Check that the
     version is 2.0.0 or later: on 2026-12-23 the registry still listed 1.3.0, a withdrawn release of the old
     code that no longer installs. This way has not been tried with version 2 yet.
2. Start your Kit app with these arguments, or add that folder to the extension search
   paths and enable `orlandodorival.lm_chat` in **Window > Extensions**
   ([Kit manual](https://docs.omniverse.nvidia.com/kit/docs/kit-manual/latest/guide/extensions_advanced.html)):

   ```text
   --ext-folder <folder> --enable orlandodorival.lm_chat
   ```

   A bare Kit SDK has no interface, so LM Chat starts there
   [without its window](docs/CONFIGURATION.md#without-a-window), as on a server. To see the window, add
   `--enable omni.kit.uiapp --enable omni.ui`. If the SDK does not have `omni.kit.uiapp`, Kit downloads it
   from NVIDIA's extension registry, so the first start needs internet access.
3. The **LM Chat** window opens and connects to the provider in
   [your settings](docs/CONFIGURATION.md), LM Studio by default. If you close it, **Window > LM Chat** opens it
   again.

**Chats** has the saved chats. There, **Export this chat** writes the open one to a file, and **Import a chat** adds
the chat of such a file, also from another computer: [how](docs/CONFIGURATION.md#export-and-import-a-chat).

The CLI and the MCP server also run from the ZIP, on Python 3.11 to 3.14 with `usd-core` and, for the CLI,
`aiohttp` or, for the server, `mcp`. Set `PYTHONPATH` to the inner folder, `orlandodorival.lm_chat`.
The ZIP has only the extension, with a short README of its own.

## Use LM Chat as an MCP server

On a Linux server, [install it as a command](docs/LINUX_SERVER.md), `lmchat-mcp`, that a client on another
computer can start over SSH.

In a clone or with the ZIP, the server needs only two packages, the `mcp-server` extra in `pyproject.toml`:

```text
pip install mcp==2.4.0 usd-core==26.11
```

Client configuration, tools, results and saving: [docs/MCP_SERVER.md](docs/MCP_SERVER.md).

**On the stage open in Omniverse,** Claude Code, Codex or another AI on the same computer can work too. You turn it on
in the LM Chat window, and you approve each change there:
[how](docs/MCP_SERVER.md#for-the-stage-open-in-omniverse).

## Documentation

- [For reviewers](docs/REVIEWERS.md): the files that show the key decisions.
- [Linux server](docs/LINUX_SERVER.md): install, run as a service, use over SSH, and Docker.
- [Security model](docs/SECURITY_MODEL.md): what is protected and what is not.
- [QA matrix](docs/QA_MATRIX.md): what is tested, where, and what is manual.
- [Changelog](docs/CHANGELOG.md).

## Contributing

Help is welcome, with code or without it. [CONTRIBUTING.md](CONTRIBUTING.md) has the setup, the checks and a
map of the code, and most changes need no Omniverse, GPU, model or key. Three ways to start:

- **Try it** with a Kit app, a model or an MCP client that is
  [still untested](#status-and-limits), and
  [say how it went](https://github.com/Orlandho/LM-Chat/issues/new?template=compatibility_report.yml).
- **Take a** [good first issue](https://github.com/Orlandho/LM-Chat/labels/good%20first%20issue).
- **Ask or suggest something** in [Discussions](https://github.com/Orlandho/LM-Chat/discussions).

Report a vulnerability in private, as [SECURITY.md](SECURITY.md) says. AI agents follow
[AGENTS.md](AGENTS.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
