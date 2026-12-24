# Contributing to LM Chat

Thank you for helping. Most changes need no Omniverse, GPU, model or API key: in the Python package,
everything outside `kit/` runs and is tested on plain Python.

También puedes escribir en español, en issues, discussions y pull requests.

## Ways to help

- **Try it and tell us how it went.** There is no record yet of a run in a full Kit app such as USD
  Composer, of the Kit tests on Linux or on a Kit version that the README does not name, of a model in Ollama, or of
  an MCP client such as Claude Desktop, and no call to an OpenAI or Gemini model has succeeded. Send a
  [compatibility report](https://github.com/Orlandho/LM-Chat/issues/new?template=compatibility_report.yml),
  even if everything worked.
- **Report a bug** with the [bug form](https://github.com/Orlandho/LM-Chat/issues/new?template=bug_report.yml).
- **Take an issue** marked [good first issue](https://github.com/Orlandho/LM-Chat/labels/good%20first%20issue)
  or [help wanted](https://github.com/Orlandho/LM-Chat/labels/help%20wanted). Say in a comment that you
  are on it.
- **Ask a question or share an idea** in [Discussions](https://github.com/Orlandho/LM-Chat/discussions).

A security problem goes in a private report, never in an issue: see [SECURITY.md](SECURITY.md). Everybody
here follows the [code of conduct](CODE_OF_CONDUCT.md).

For a small fix, open a pull request directly. For a new feature or a change of design, open an issue
first, so that you do not work in vain.

## Set up

You need Git and Python 3.11 to 3.14. Work starts from `develop`; `main` has the latest release.

[Fork the repository](https://github.com/Orlandho/LM-Chat/fork), then run these commands with your
GitHub user in place of `YOUR-USER`.

bash:

```bash
git clone --branch develop https://github.com/Orlandho/LM-Chat.git
cd LM-Chat
git remote rename origin upstream
git remote add origin https://github.com/YOUR-USER/LM-Chat.git
git switch -c fix/short-name
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-test.txt
```

PowerShell:

```powershell
git clone --branch develop https://github.com/Orlandho/LM-Chat.git
cd LM-Chat
git remote rename origin upstream
git remote add origin https://github.com/YOUR-USER/LM-Chat.git
git switch -c fix/short-name
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-test.txt
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

If you already cloned a fork that has only `main`, add the original repository and start from its
`develop`: `git remote add upstream https://github.com/Orlandho/LM-Chat.git`, `git fetch upstream` and
`git switch -c fix/short-name upstream/develop --no-track`.

To run the command line or the MCP server on the example scene, use the
[quick start](README.md#quick-start-without-omniverse). You have done its clone and install steps, so you
only need the line that sets `PYTHONPATH`. To run the extension from your clone, see
[Use LM Chat in Omniverse Kit](README.md#use-lm-chat-in-omniverse-kit).

## Check your change

Run the checks of the part you changed. CI runs the first two groups on every pull request, on Linux, and the
Python tests on Windows, Linux ARM64 and macOS too. It also installs the Python package on a clean Ubuntu
and builds the Docker image. It asks for 80% coverage and replays the recorded
evaluations. Run `python -m evals run --mode replay --fail-on-stale` too if you change `evals/`, `agent/`, `providers/` or
anything else that is sent to the model: the system prompt of the command line, or the text, the arguments
or the results of a scene tool. If it names stale recordings, say so in the pull request: they have to be
recorded again with the real models, which costs money, and the maintainer does it.

**Python,** from the root of the repository:

```text
ruff check
ruff format --check
pyright
python -m pytest
```

`ruff format` fixes the format. The tests take a minute or two. Run them as a normal user: root can open
every file, so on Linux and macOS the tests about files without permissions are skipped for root.

**TypeScript,** with Node 26.13 or later, from `ts/agent`:

```text
npm ci --ignore-scripts
npm run check
npm run test:e2e
```

The last command builds the agent and tests it against the Python MCP server, with the `.venv` of the set-up
active. Check that its tests passed: if it finds no Python with `mcp` and `usd-core`, it skips them all and
ends without an error.

**Code in `kit/`,** with a Kit SDK. The suite has passed on Kit 107.3.7, 110.4.1 and 110.4.2, on Windows. CI cannot run
it. Use the path of your own SDK, on a Windows desktop:

```powershell
./scripts/run_kit_tests.ps1 -KitExe C:\kit-sdk\kit.exe
```

Or on Linux, which needs no display. Nobody has done this with a real Kit yet:
[what the server needs](docs/LINUX_SERVER.md#test-the-extension-in-omniverse-kit).

```bash
./scripts/run_kit_tests.sh --kit ~/kit-sdk/kit
```

Both count the tests in `kit/tests/` and fail when fewer ran, so a new test needs no number anywhere.

If you have no Kit SDK, say so in the pull request, and the maintainer runs the suite.

**Only documentation:** no checks, except `python -m pytest` if you change `README.md`, because a test reads
it.

## Where things are

The Python package is `exts/orlandodorival.lm_chat/orlandodorival/lm_chat/`. Its folders:

| Folder | What it holds | Its tests |
|---|---|---|
| `domain/` | Messages, tool calls, scene operations and errors | `tests/v2/test_contracts.py` |
| `providers/` | The adapters for OpenAI-compatible servers, Anthropic and Gemini | `tests/v2/providers/` |
| `scene/` | Reading and editing USD | `tests/v2/scene/` |
| `tools/` | The tools that the model can call, and the MCP client | `tests/v2/tools/` |
| `agent/` | The loop between the model, the approval and the tools | `tests/v2/agent/` |
| `app/` | Settings, saved chats, what the chat window does, and how the parts are put together | `tests/v2/app/` |
| `cli/` | The command line | `tests/v2/cli/` |
| `mcp_server/` | The MCP server for a USD file | `tests/v2/mcp_server/` |
| `live_server/` | The MCP server for the stage open in Omniverse | `tests/v2/live_server/` |
| `kit/` | What the window draws, the approval prompt and the scene inside Omniverse | `kit/tests/` |

Outside the package:

- `ts/agent/`: the TypeScript agent, with its own [README](ts/agent/README.md) and tests.
- `evals/`: the [evaluation](evals/README.md) of models on twelve scenarios, with tests in `tests/v2/evals/`.
- `tests/v2/security/`: attacks on the agent, such as injected instructions.
- `docs/`: the [architecture](docs/architecture/overview.md), the [security model](docs/SECURITY_MODEL.md)
  and the [QA matrix](docs/QA_MATRIX.md), which maps each area to its tests.

## Rules that a change keeps

These matter most. The full rules are in sections 2, 4 and 5 of [AGENTS.md](AGENTS.md). Unless you are an AI
agent, those three sections are the only ones that apply to you.

- **The user approves.** In the window and in the command line, the agent loop asks before a call that changes
  the scene or acts outside it. Do not add a way around it.
- **One undo step.** In Kit, a change to the scene runs as Kit commands in one undo group.
- **Layers.** In the package, only `kit/` imports `omni` or `carb`, only `scene/` imports `pxr`, and only
  `mcp_server/` imports `mcp`. Tests check this.
- **Nothing blocks the window.** Network calls are asynchronous. The scene tools run on Omniverse's main
  thread, so they stay short.
- **A test for each new behavior.** The tests use the real `usd-core`, with no stand-ins for `omni` or `pxr`.
- **No version numbers and no changelog.** The maintainer writes both for a release.
- **No secrets.** Keep API keys, personal paths and private scenes out of commits, tests and logs.

## Send it

1. Commit with a message in the [Conventional Commits](https://www.conventionalcommits.org) format, such
   as `fix(providers): accept Retry-After as a date`. The types are `feat`, `fix`, `refactor`, `docs`,
   `test` and `chore`. The `LMCHAT-` numbers in older commits belong to a private tracker, and you do not
   need one.
2. If `develop` moved on, bring it in: `git fetch upstream` and `git merge upstream/develop`.
3. Push the branch: `git push -u origin fix/short-name`. Start its name with `feat/`, `fix/`, `docs/` or
   `chore/`.
4. Open the pull request **into `develop`**. GitHub proposes `main`, so change the base branch.
5. Fill in the template: what changes, how, and which checks you ran.

The first time, CI may wait until the maintainer allows it to run. The maintainer reviews the change and
merges it into `develop`, and it reaches `main` with the next release. LM Chat has one maintainer, so an
answer can take a while, and a reminder in a comment is welcome.

**AI tools.** You can use them. Read and test what they write, because you answer for the change, and say
in the pull request that you used one.

**License.** LM Chat is under the [Apache License 2.0](LICENSE). Under its section 5, what you send is
under the same license unless you say otherwise. There is no agreement to sign. Send only work that you
have the right to share. New source files start with the same two `SPDX` lines as the others. You can put your
own name in the copyright line.
