# LM-Chat

[![CI](https://img.shields.io/github/actions/workflow/status/Orlandho/LM-Chat/test.yml?branch=develop&label=CI)](https://github.com/Orlandho/LM-Chat/actions/workflows/test.yml?query=branch%3Adevelop)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

LM-Chat lets a language model read an OpenUSD scene and change it through typed tool calls
that the user approves. It is for people who work with USD scenes in NVIDIA Omniverse Kit or
as plain files.

The same Python core runs as a chat window inside Kit, as a command-line tool on a USD file,
and as an MCP server for other AI clients. A separate TypeScript agent uses tools from
MCP servers.

Version 2 is in development on the `develop` branch. What has not been done yet is in
[Status and limits](#status-and-limits).

## Capabilities and where to check them

| Capability | Code | Tests |
|---|---|---|
| **Provider streaming and tool calls.** Three wire formats (OpenAI-compatible, Anthropic, Gemini): text, reasoning, arguments split across chunks, several calls in one response, and replay of the signatures each API needs back. | [`providers/`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/providers) | [`tests/v2/providers/`](tests/v2/providers), against local HTTP servers |
| **Agent loop.** Separate budgets for tool rounds, repairs of invalid calls and calls per round. When rounds or repairs run out, one last request without tools still gives an answer. | [`agent/tool_calling_loop.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/agent/tool_calling_loop.py) | [`tests/v2/agent/`](tests/v2/agent) |
| **Approval.** The loop, not the prompt, asks the user before each call that changes the scene or acts outside it. The user can accept scene changes for the whole session; external calls always ask. A denied call does not run. | [`agent/approval.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/agent/approval.py), [`cli/terminal.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/cli/terminal.py), [`kit/approval.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/kit/approval.py) | [`test_tool_calling_loop.py`](tests/v2/agent/test_tool_calling_loop.py), [`test_terminal.py`](tests/v2/cli/test_terminal.py) |
| **Prompt-injection defences.** External tool output is wrapped as untrusted data, and hidden characters are shown in approval prompts. The tests use a scripted model that obeys every injected instruction. | `wrap_untrusted` in [`tool_calling_loop.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/agent/tool_calling_loop.py), [`tools/_text.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/tools/_text.py), [security model](docs/SECURITY_MODEL.md) | [`tests/v2/security/`](tests/v2/security) |
| **MCP client.** Own stdio client, because the official SDK conflicts with packages Kit bundles. Speaks the 2026-07-28 protocol revision and the earlier `initialize` handshake. | [`tools/mcp.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/tools/mcp.py) | [`test_mcp.py`](tests/v2/tools/test_mcp.py) |
| **MCP server.** The scene tools on the official Python SDK. Read-only unless started with `--allow-writes`; never writes the input file. | [`mcp_server/`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/mcp_server) | [`tests/v2/mcp_server/`](tests/v2/mcp_server), in memory and as a process |
| **USD tooling.** Five read tools, including a missing-asset audit and the layer stack, and one write tool with seven operations. A batch is applied all or nothing; in Kit it is one undo step. | [`tools/scene_tools.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/tools/scene_tools.py), [`scene/`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/scene), [`kit/scene_gateway.py`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/kit/scene_gateway.py) | [`tests/v2/scene/`](tests/v2/scene) on the real `usd-core`, [`test_scene_tools.py`](tests/v2/tools/test_scene_tools.py), [`kit/tests/`](exts/orlandodorival.lm_chat/orlandodorival/lm_chat/kit/tests) in Kit |
| **TypeScript agent.** Strict TypeScript on the official OpenAI, Anthropic and Gemini SDKs, with the same loop design and tools from MCP servers. | [`ts/agent/`](ts/agent/README.md) | [`ts/agent/tests/`](ts/agent/tests), with a real MCP server in [`e2e.test.ts`](ts/agent/tests/e2e.test.ts) |
| **Evaluation.** Eleven scenarios, scored without an LLM judge on the final USD stage and, where the answer matters, on a fixed last line. Live runs have a cost cap and are recorded for replay. | [`evals/`](evals/README.md) | [`tests/v2/evals/`](tests/v2/evals) |
| **CI.** Lint, strict type checks, tests and coverage gates for Python and TypeScript on each pull request. | [`test.yml`](.github/workflows/test.yml), [`release.yml`](.github/workflows/release.yml) | [runs on GitHub](https://github.com/Orlandho/LM-Chat/actions/workflows/test.yml) |

### Test counts

Measured at commit `d6c4010` (2026-12-21):

| Suite | Result | Reproduce |
|---|---|---|
| Python, [CI on Linux](https://github.com/Orlandho/LM-Chat/actions/runs/50944846957) | 1,733 passed; 95.2% coverage of `evals/` and the package without `kit/`, branches included | `python -m pytest --cov` |
| TypeScript, same CI run | 122 passed, 1 skipped (Windows only); 95.9% of lines | `npm run check` in `ts/agent` |

The 45 Kit tests need a Kit SDK, so CI does not run them;
[`scripts/run_kit_tests.ps1`](scripts/run_kit_tests.ps1) does. All 45 have not been run together
yet: on Kit 107.3.7, 41 passed for [#169](https://github.com/Orlandho/LM-Chat/pull/169) and 31
for [#168](https://github.com/Orlandho/LM-Chat/pull/168), before the two were merged.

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
    client --> servers[["MCP servers"]]
    other["MCP clients"] --> server["MCP server<br/>mcp_server/"]
    server --> scene
    ts["TypeScript agent<br/>ts/agent/"] --> servers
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

All options: [CLI](docs/CLI.md), [MCP server](docs/MCP_SERVER.md),
[providers and settings](docs/CONFIGURATION.md), [TypeScript agent](ts/agent/README.md).

## Evaluation results

<!-- evals:begin -->
_No live run yet: results are pending._
<!-- evals:end -->

`python -m evals table --write README.md` fills this table from recorded live runs. Scenarios,
metrics and limits: [evals/README.md](evals/README.md).

## Demo

_Video pending._

## Status and limits

Not done yet:

- There are no evaluation results yet, and no run with a cloud provider has succeeded. In the
  automated tests, model answers are scripted and come from local servers and fixtures.
- The MCP server is tested with the official SDK's client. It has not been tried in Claude
  Desktop or Claude Code.
- v2.0.0 is not released. The latest release, v1.2.0, is the old v1 code. Installing from a
  release ZIP has not been tested.
- The Kit test suite has run on Kit 107.3.7 only. On Kit 110 the extension loads, but the
  suite has not been run.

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
