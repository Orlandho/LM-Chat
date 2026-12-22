# LM-Chat

[![CI](https://img.shields.io/github/actions/workflow/status/Orlandho/LM-Chat/test.yml?branch=develop&label=CI)](https://github.com/Orlandho/LM-Chat/actions/workflows/test.yml?query=branch%3Adevelop)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

LM-Chat lets a language model read an OpenUSD scene and change it through typed tool calls
that the user approves. It is for people who work with USD scenes in NVIDIA Omniverse Kit or
as plain files.

The same Python core runs as a chat window inside Kit, as a command-line tool on a USD file,
and as an MCP server for other AI clients. A separate TypeScript agent calls the OpenAI,
Anthropic and Gemini APIs and uses tools from MCP servers, LM-Chat's own included.

Version 2 is in development on the `develop` branch. What has not been done yet is in
[Status and limits](#status-and-limits).

## Capabilities, code and proof

| Capability | Code | Proof |
|---|---|---|
| **Agent with tools.** A loop with separate budgets for tool rounds, repairs of invalid calls and calls per round. When rounds or repairs run out, one last request, in which no tool can be called, asks for an answer. | [`tool_calling_loop.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/agent/tool_calling_loop.py) | [`tests/v2/agent/`](tests/v2/agent), [live CLI runs](docs/acceptance/cli-lm-studio.md) |
| **OpenAI API.** Responses API with the official SDK (TypeScript). Chat Completions over plain HTTP (Python), also for LM Studio and Ollama. | [`openai.ts`](ts/agent/src/providers/openai.ts), [`openai_compat.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/providers/openai_compat.py) | [`openai.test.ts`](ts/agent/tests/providers/openai.test.ts), [`test_openai_compat.py`](tests/v2/providers/test_openai_compat.py); live only with a [local model](#live-runs) |
| **Anthropic API.** Messages API in both languages. Signed thinking is sent back as the API requires; the Python adapter also uses prompt caching. | [`anthropic.ts`](ts/agent/src/providers/anthropic.ts), [`anthropic.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/providers/anthropic.py) | [`anthropic.test.ts`](ts/agent/tests/providers/anthropic.test.ts), [`test_anthropic.py`](tests/v2/providers/test_anthropic.py); [live with three Claude models](ts/agent/README.md#claude) (TypeScript) |
| **Google Gemini API.** `streamGenerateContent` in both languages, with thought signatures sent back. | [`gemini.ts`](ts/agent/src/providers/gemini.ts), [`gemini.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/providers/gemini.py) | [`gemini.test.ts`](ts/agent/tests/providers/gemini.test.ts), [`test_gemini.py`](tests/v2/providers/test_gemini.py); not yet live |
| **MCP server.** The scene tools on the official Python SDK. Read-only unless started with `--allow-writes`; never writes the input file. | [`mcp_server/`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/mcp_server) | [`tests/v2/mcp_server/`](tests/v2/mcp_server), [end-to-end tests](ts/agent/tests/lm-chat-server.e2e.ts) with the TypeScript agent, [live with Claude](ts/agent/README.md#claude) |
| **TypeScript with tests.** The agent, in strict TypeScript: streaming, parallel tool calls, approval and an MCP client. | [`ts/agent/`](ts/agent/README.md) | [`ts/agent/tests/`](ts/agent/tests), run in [CI](https://github.com/Orlandho/LM-Chat/actions/workflows/test.yml) with a coverage gate |
| **Evaluation.** Twelve scenarios, scored without an LLM judge on the final USD stage and, where the answer matters, on a fixed last line. Live runs have a cost cap and are recorded; the recordings can be replayed, and scored again when a check changes. | [`evals/`](evals/README.md), [scenarios](evals/scenarios) | [`tests/v2/evals/`](tests/v2/evals); [results](#evaluation-results) are pending |
| **Approval.** The loop, not the prompt, asks the user before each call that changes the scene or acts outside it. The user can accept scene changes for the whole session; external calls always ask. A denied call does not run. | [`agent/approval.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/agent/approval.py), [`cli/terminal.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/cli/terminal.py), [`kit/approval.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/kit/approval.py) | [`test_tool_calling_loop.py`](tests/v2/agent/test_tool_calling_loop.py), [`test_terminal.py`](tests/v2/cli/test_terminal.py) |
| **Prompt-injection defences.** External tool output is wrapped as untrusted data, and hidden characters are shown in approval prompts. The tests use a scripted model that obeys every injected instruction. | `wrap_untrusted` in [`tool_calling_loop.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/agent/tool_calling_loop.py), [`tools/_text.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/tools/_text.py), [security model](docs/SECURITY_MODEL.md) | [`tests/v2/security/`](tests/v2/security) |
| **MCP client in Python.** Own stdio client, because the official SDK conflicts with packages Kit bundles. Speaks the 2026-07-28 protocol revision and the earlier `initialize` handshake. | [`tools/mcp.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/tools/mcp.py) | [`test_mcp.py`](tests/v2/tools/test_mcp.py) |
| **USD tooling.** Five read tools, including a missing-asset audit and the layer stack, and one write tool with seven operations. A batch is applied all or nothing; in Kit it is one undo step. | [`scene_tools.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/tools/scene_tools.py), [`scene/`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/scene), [`kit/scene_gateway.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/kit/scene_gateway.py) | [`tests/v2/scene/`](tests/v2/scene) on the real `usd-core`, [`kit/tests/`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/kit/tests) in Kit |

### Live runs

The automated tests use scripted model answers. These are the runs with real models recorded in
this repository, failures included:

| Model | Through | Result |
|---|---|---|
| Claude Haiku 5.5, Sonnet 5.6 and Opus 5.6 | TypeScript agent and LM-Chat's MCP server ([record](ts/agent/README.md#claude)) | One full edit each, with `--approve-all`: all three saved the stage correctly. One run each limited to one tool round: nothing was saved, and all three said so. |
| `gemma-4-12b-qat`, local | The same ([record](ts/agent/README.md#local-model)) | Six attempts at the same edit: one saved it correctly, four failed, and one was denied on purpose and changed nothing. |
| `gemma-4-12b-qat`, local | Python CLI ([record](docs/acceptance/cli-lm-studio.md)) | Moving one prim worked, with approve, deny, save and undo. An edit in three steps failed in five of five attempts. |
| OpenAI and Gemini models | None | No live call has succeeded yet. |

### Test counts

<!-- PENDING(final counts): replace the commit, date, run link and figures of this section with those of the release commit. -->

Measured in [CI on Linux](https://github.com/Orlandho/LM-Chat/actions/runs/51002506754) at commit
`3f89ca8` (2026-12-22):

| Suite | Result | Reproduce |
|---|---|---|
| Python | 2,236 passed, 1 skipped; 95.7% coverage of `evals/` and the package without `kit/`, branches included | `python -m pytest --cov` |
| TypeScript | 178 passed, 1 skipped; 96.7% of lines | `npm run check` in `ts/agent` |
| TypeScript agent with the MCP server | 26 passed | `npm run test:e2e` in `ts/agent` |

<!-- PENDING(final Kit run): replace this paragraph with the run of the whole suite on the release commit. -->

The 64 Kit tests need a Kit SDK, so CI does not run them;
[`scripts/run_kit_tests.ps1`](scripts/run_kit_tests.ps1) does. On Kit 107.3.7, all 62 that existed
at commit `5f1aa80` passed ([#200](https://github.com/Orlandho/LM-Chat/pull/200)). The two added
since, in [#198](https://github.com/Orlandho/LM-Chat/pull/198), have not been run yet.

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
- Not drawn: `run_python`, an external tool that runs code the user has approved. It is on in
  Kit, off by default in the CLI, and never offered by the MCP server.

More detail: [architecture overview](docs/architecture/overview.md) and the decision record,
[ADR-006](docs/architecture/ADR-006-core-v2.md).

## Quick start without Omniverse

You need Git and Python 3.11 or later. Version 2 is on `develop`, so clone that branch.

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

**Run the tests.** No model, key or internet access is needed:

```text
python -m pytest
```

**Start the MCP server** on the example stage. No model is needed. It prints the tools it
serves, then waits for an MCP client on stdin; Ctrl-C stops it:

```text
python -m orlandodorival.lm_chat.mcp_server --stage examples/stages/gemini_industrial_cell.usda
```

**Run the CLI** on the same stage. This one needs a model. The command below uses
[LM Studio](https://lmstudio.ai) with a model loaded and its local server on the default port,
1234:

```text
python -m orlandodorival.lm_chat.cli --stage examples/stages/gemini_industrial_cell.usda --provider lm_studio --prompt "Add a 1 m cube named Crate at (0, 0, 0.5)" --save-as out.usda
```

The CLI shows the change the model asks for and waits for `y` before it applies it. The result
goes to `out.usda`; the example file is not modified. Without `--prompt` it opens a chat. For
another provider, set its key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `GEMINI_API_KEY`) and
use `--provider openai`, `anthropic` or `gemini` with `--model <model id>`.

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

<!-- PENDING(final evals): publish the final runs of gemma and Claude with the command below. It rewrites the block between the evals markers; do not edit that block by hand. Then update the next paragraph, the Evaluation row of the first table and "Status and limits". -->

This table is for runs of the evaluation harness whose recordings are in this repository. The
final runs, with gemma and Claude, are pending.

<!-- evals:begin -->
_No live run yet: results are pending._
<!-- evals:end -->

`python -m evals table --write README.md` fills it. Scenarios, metrics and limits:
[evals/README.md](evals/README.md). Exploratory runs are only described in their pull requests. In
[#189](https://github.com/Orlandho/LM-Chat/pull/189), 180 runs with a local model showed no
measurable gain from a separate schema for each operation, so that change was taken out.

## Status and limits

Not done yet:

- v2.0.0 is not released. The latest release, v1.2.0, is the old v1 code.
- <!-- PENDING(release ZIP): replace this item with the result of the install in a clean Kit 107.3.7. -->
  Installing from a release ZIP has not been tested.
- There are no published evaluation results, and the [live runs](#live-runs) are few: they show
  that a path works, not how often.
- The MCP server has not been tried in Claude Desktop or Claude Code.
- The Kit test suite has run on Kit 107.3.7 only. On Kit 110 the extension loads
  (maintainer check), but the suite has not been run there. No run with a real model in Kit is recorded.

Limits of the design:

- Prompt injection can still steer the model. The control is the approval of each call, not
  the untrusted-data wrapper.
- `run_python` is not a sandbox and has no timeout. Approved code runs with the full rights of
  its process.
- The Kit window has no settings screen or model picker.
- When LM-Chat is the MCP server, asking the user before a call is the client's job. The server
  is read-only unless it is started with `--allow-writes`.
- MCP works over stdio only.

## Use LM-Chat in Omniverse Kit

1. Clone the `develop` branch as above. Nothing has to be installed into Kit's Python.
2. Start your Kit app with these arguments, or add the `exts` folder to the extension search
   paths and enable `orlandodorival.lm_chat` in **Window > Extensions**
   ([Kit manual](https://docs.omniverse.nvidia.com/kit/docs/kit-manual/latest/guide/extensions_advanced.html)):

   ```text
   --ext-folder <path-to-clone>/exts --enable orlandodorival.lm_chat
   ```

3. The **LM-Chat** window opens and connects to the provider in
   [your settings](docs/CONFIGURATION.md), LM Studio by default.

## Use LM-Chat as an MCP server

The server needs only two packages, the `mcp-server` extra in `pyproject.toml`:

```text
pip install mcp==2.4.0 usd-core==26.11
```

Client configuration, tools, results and saving: [docs/MCP_SERVER.md](docs/MCP_SERVER.md).

## Documentation

- [For reviewers](docs/REVIEWERS.md): the files that show the key decisions.
- [Security model](docs/SECURITY_MODEL.md): what is protected and what is not.
- [QA matrix](docs/QA_MATRIX.md): what is tested, where, and what is manual.
- [Changelog](docs/CHANGELOG.md) and [contribution rules](AGENTS.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
