# 🤖 Universal Charter for AI & Human Collaboration (AGENTS.md)
**Project: LM-Chat, an AI chat and tool-calling extension for NVIDIA Omniverse Kit**

This document establishes the universal development laws, architectural invariants, code quality standards, and automated release protocols for **all contributors**—whether autonomous AI coding agents (Antigravity, Jules, Claude Code, Devin, Aider), AI-assisted IDEs (Cursor, GitHub Copilot), or human software engineers.

> **Current working agreement (since 2026-12-16):** Codex and ChatGPT are paused until further notice (the Codex subscription was not renewed; until 2026-12-16 Codex was part of the team). **Claude Code takes over all their roles**: directing, documenting, coding, and QA or independent audit. Independent QA is done by a separate Claude agent that has no context from whoever made the change.

---

## 🌟 1. Core Mission & Technical Identity

- **Name:** LM Chat (repository `LM-Chat`)
- **NVIDIA Omniverse Extension ID:** `orlandodorival.lm_chat`
- **Target Runtime:** NVIDIA Omniverse Kit SDK. The Kit test suite passed on Kit 107.3.7, 110.4.1 and 110.4.2 at 5036c76 (2026-12-24, 118 tests), the code of 2.1.0 ([QA matrix](docs/QA_MATRIX.md)). Other versions are not tested. Never ask which Kit version is running: look for what the code needs, and when it is missing, say what (see the docstring of `kit/extension.py`).
- **Primary Interface:** Native `omni.ui` dockable chat window (GUI).
- **Secondary Interface:** The v2 command-line host (`orlandodorival.lm_chat.cli`, run with `python -m orlandodorival.lm_chat.cli --stage <file.usda>`): the same agent loop on a USD file with usd-core, without Kit. It never imports `omni` or `carb`, and reaches `pxr` only through `scene/`. The v1 terminal CLI was removed with the rest of v1.
- **Philosophy:** *"Mejor que sobre a que falte"* — We prioritize depth, maximum cognitive reasoning, and bulletproof engineering over hasty, incomplete shortcuts.

---

## 🏛️ 2. Omniverse Architectural Invariants (Non-Negotiable)

Any contribution, fork, or variant of this codebase MUST comply with the following architectural invariants:

### 2.1. Non-Destructive USD Mutations (Command Pattern)
- **Hard Rule:** Never mutate the `pxr.Usd` Stage directly via destructive writes that bypass Omniverse history.
- **Implementation:** In Kit, the typed write tools (`apply_scene_ops`, which builds the scene, and `apply_motion_ops`, which makes it move) run every operation as a Kit command inside one undo group (`kit/scene_gateway.py`), so one `Ctrl+Z` reverts the whole batch. So does `add_scene_script`, for the program that it keeps in the scene. New write tools must do the same. An operation for which Kit has no command that undoes exactly gets a `Plan` (`scene/usd_author.py`) and goes through the command `LMChatAuthor`.
- **While a scene plays:** `play_scene`, the third tool with the effect WRITE, leaves no change. What the reactions and the programs of a scene change goes to an anonymous layer that is thrown away on Stop (`scene/scene_player.py`). It is never written to a layer of the user, so there is nothing to undo.
- **Exception:** `run_python`. Only what its code does through `omni.kit.commands` can be undone. Direct USD API edits bypass Kit's undo stack and are neither undone nor rolled back, so prefer `apply_scene_ops`.

### 2.2. Sacred 60 FPS Async Execution Loop
- **Hard Rule:** Heavy computation, network I/O, or LLM token streaming must **NEVER** block the Omniverse main rendering thread.
- **Implementation:** The agent runs as tasks on Kit's asyncio loop. Network I/O is asynchronous: aiohttp requests and streamed responses read with `async for`, and MCP servers run as subprocesses over stdio. `SessionManager.record_after_turn_async` (`app/sessions.py`) gives `asyncio.to_thread` the write of a saved chat, disk work on values that nobody changes; the chat window (`app/chat.py`) calls it after every turn, and the user can go on meanwhile. The main thread waits for a write that is under way only when the user opens, starts, deletes, refreshes, exports or imports chats, and when Omniverse closes; a write only adds what the turn added. When a start finds many chats that the index of the list does not know, as after an update from 2.0, a thread reads the older ones too (`SessionManager.read_rest_async`), and the main thread then lists them. Nothing else uses a thread pool or `run_in_executor`. Scene tools and `run_python` run synchronously on the main thread, so they must stay short; `run_python` has no timeout (see `docs/SECURITY_MODEL.md`). `play_scene` waits for each frame while the scene plays, and holds none of them. The logic of a scene runs on the main thread in every frame (`kit/_playback.py`), so each step of it must be short.

### 2.3. Tool Failures Go Back to the Model, Within Budgets
- **Hard Rule:** When a tool call fails, the turn must not crash or leave the user stranded.
- **Implementation:** `ToolCallingAgentLoop` (`agent/tool_calling_loop.py`) runs each call through `ToolExecutor` (`agent/tool_executor.py`) and returns a failed one to the model as an error result: the `ToolError` text, a trimmed traceback for `run_python`, or a generic error for an unexpected exception (logged with its traceback). The model may then try again in its next round. Retries are bounded by `AgentBudgets` (`agent/loop.py`): `max_tool_rounds` (default 8) caps tool rounds, and `max_repairs` (default 2) caps rounds with an invalid call (unknown tool, arguments that are not a JSON object, or invalid arguments). When a budget runs out, the loop makes one final request in which no tool can be called, so the user can still get an answer (Claude keeps the tool list, with `tool_choice: none`; the other providers get no tools). A failed scene batch or `run_python` run is rolled back as one undo group first.

### 2.4. Contract-First Modular Decomposition (Swarm & Jules Ready)
- **Hard Rule:** All major features must define typed contracts (`Protocol`s and the types in `orlandodorival/lm_chat/domain/`) before writing concrete logic. See `docs/architecture/ADR-006-core-v2.md`.
- **Purpose:** Enables concurrent, parallel development by autonomous swarms (e.g. multiple concurrent Jules instances) on separate branches with zero merge conflicts.

### 2.5. Every Round of Tests Has Scenes That Move and Interact
- **Hard Rule (from the owner, 2026-12-25):** Every round of tests of LM Chat, automatic or by hand, includes scenes that move and interact, and the AI makes them through LM Chat. A scene that only stands still does not show that LM Chat works.
- **Always in it,** word for word, as two requests to the model:
  - "Make a ball roll down a ramp and knock over a row of dominoes"
  - "Make a door that opens when a box comes near it and closes when it goes away"
- **What counts:** play the scene and look at it. That the model says that it works is no proof. In the command line, physics does not run, so the ball can only be tried in Omniverse.
- **Keep the scenes that come out** in `examples/interactive/`, each in a folder of its own, with the code that it needs. Keep also the ones that fail, and say so in a line at the top of their README.

---

## 📦 3. Versioning, SemVer 2.0.0 & Release Pipeline

Releases follow **Semantic Versioning (SemVer 2.0.0)**. Commit messages follow Conventional Commits (checked by the optional pre-commit hook). Versions are bumped only by `scripts/release.py`; CI never bumps or pushes anything:

### 3.1. Conventional Commits Format
Every git commit message MUST strictly adhere to the Conventional Commits specification:
```
<type>(<scope>): <short summary in imperative mood>

[optional body explaining rationale]
```
Allowed types:
- `feat:` New user-facing feature or capability (Triggers **Minor** version bump: `1.0.0` -> `1.1.0`).
- `fix:` Bug fix or error resolution (Triggers **Patch** version bump: `1.0.0` -> `1.0.1`).
- `refactor:` Code restructuring without changing behavior or adding features.
- `docs:` Documentation updates, branding specifications, changelogs.
- `test:` Adding or updating unit tests and mocks.
- `chore:` Maintenance, dependency updates, CI/CD workflows.
- `BREAKING CHANGE:` Incompatible architectural change (Triggers **Major** version bump: `1.0.0` -> `2.0.0`).

### 3.2. Strict Multi-File Version Synchronization
The software version MUST remain 100% identical across all target files:
1. `exts/orlandodorival.lm_chat/config/extension.toml` (`version = "X.Y.Z"`)
2. `exts/orlandodorival.lm_chat/__init__.py` (`__version__ = "X.Y.Z"`)
3. `exts/orlandodorival.lm_chat/orlandodorival/lm_chat/__init__.py` (`__version__ = "X.Y.Z"`)
4. `CITATION.cff` (`version: X.Y.Z` and `date-released: YYYY-MM-DD`)
5. `pyproject.toml` (`version = "X.Y.Z"`)
6. `docs/CHANGELOG.md` (Structured according to *Keep a Changelog*)

> ⚠️ **Sanity Check Rule:** Never edit version numbers manually in only one file. Always run `python scripts/release.py [patch|minor|major] --dry-run` to verify synchronization across all files before cutting a release.

### 3.3. How to cut a release
The ruleset of `main` blocks deletion and force pushes. It takes changes only through a PR, squash merged, that is up to date with `main` and green in the `test` check. Nobody can bypass it.

1. **Version and changelog, in a normal PR to `develop`.** On a branch from `develop`: `python scripts/release.py <patch|minor|major> --no-tag`. It syncs the version in every file above, sets the date in `CITATION.cff`, adds a placeholder section to `docs/CHANGELOG.md` and makes one local commit. Example: `major` takes `1.2.0` to `2.0.0`. Then edit the changelog: replace the placeholder with real release notes. If the version already has an `unreleased` section, put the date on that one and delete the placeholder; with both, the GitHub release would publish both. Last, add a `## X.Y.Z` section (no brackets or date) with the main changes to `exts/orlandodorival.lm_chat/docs/CHANGELOG.md`, the short one that Omniverse shows; a test requires it.
2. **Final QA on the exact `develop` commit to release.** All its CI jobs must be green (the ruleset only checks `test`), and the Kit tests must pass locally (`scripts/run_kit_tests.ps1` on Windows, `scripts/run_kit_tests.sh` on Linux); they cannot run on GitHub runners. The round includes the scenes of [section 2.5](#25-every-round-of-tests-has-scenes-that-move-and-interact).
3. **PR from `develop` to `main`.** The owner squash merges it by hand.
4. **Tag the new commit on `main`** and push the tag: `git tag -a v2.0.0 <sha> -m "Release v2.0.0" && git push origin v2.0.0`. Never delete the tag of a published release: NVIDIA's community registry installs the extension from it, and without the tag the installation fails.
5. **Merge `main` back into `develop`** with a merge commit, not a squash. Otherwise `develop` does not contain the squash commit, and the next release PR is not up to date with `main`.

`.github/workflows/release.yml` runs when the tag is pushed. It refuses a tag whose commit is not reachable from `main`, or that does not match the version in `extension.toml`. It requires the full CI workflow to pass, so a failure on Windows, Linux ARM64 or macOS stops the release too. Then it builds the ZIP files with `scripts/package_extension.py` and the Python package, `omni_lm_chat-X.Y.Z-py3-none-any.whl`, whose version must be that of the tag, and publishes the GitHub release with all of them and that version's `docs/CHANGELOG.md` section as notes.

### 3.4. Packaging for NVIDIA Omniverse
`scripts/package_extension.py` builds the three ZIP files of a release, with the same extension in all of them:

- `orlandodorival.lm_chat-vX.Y.Z.zip`, for people. Its top-level directory is `orlandodorival.lm_chat/`, always. Never put the repository name or the version in the root folder, as Kit requires an exact directory match for its Extension Manager.
- `Orlandho-LM-Chat-windows-x86_64-vX.Y.Z.zip` and `Orlandho-LM-Chat-linux-x86_64-vX.Y.Z.zip`, for NVIDIA's community registry, with the extension under `exts/`. [NVIDIA asks for these names and this layout](https://docs.omniverse.nvidia.com/kit/docs/kit-manual/latest/guide/publishing_exts.html), and for both files to be there when the release is published.

The manifest pins no version of Kit, Python or another extension, so that a newer Kit still offers LM Chat. A test checks it.

### 3.5. The Python package and the Docker image
`pyproject.toml` builds the package of the command line and the MCP server for Linux servers ([docs/LINUX_SERVER.md](docs/LINUX_SERVER.md)): everything of `orlandodorival/` except `kit/`, so nothing outside `kit/` may import it. Its `dependencies`, the `mcp-server` extra and `requirements-test.txt` have the same pins; tests check it. The `Dockerfile` installs the same package. Neither is published on PyPI or in a container registry: that waits for the owner's decision.

---

## 🧪 4. Testing, Mocks & CI/CD Invariants

- **CI Must Be Green:** No Pull Request shall be merged unless all the jobs of `.github/workflows/test.yml` pass:
  - `test`, on Python 3.11. Locally: `pip install -r requirements-test.txt`, then `ruff check`, `ruff format --check`, `pyright` (strict), `python -m pytest` and `python -m evals run --mode replay --fail-on-stale`.
  - `test-other-systems`, three jobs: the same tests and replay on Windows, Linux ARM64 and macOS, without lint, types and coverage.
  - `test-kit-libraries`, the tests of the code that runs inside Kit, once with the Python, USD and aiohttp versions of each tested Kit. It is no substitute for the Kit tests.
  - `package`, two jobs: the Python package on a clean Ubuntu and the Docker image, built and used on Linux x64 and ARM64, and not published. Locally, `tests/test_package.py` covers the package, and with Docker you can run the commands of the job.
  - `ts-agent`, on Node 26. Locally, in `ts/agent`: `npm ci --ignore-scripts`, `npm run check` and `npm run build`.
  - `ts-agent-e2e`, the TypeScript agent against the Python MCP server. Locally, in `ts/agent`: `npm run test:e2e`. It needs the packages of both jobs above, and is skipped locally if it finds no Python with `mcp` and `usd-core`.
- **No Fake Omniverse:** `pytest` runs on plain Python with the real `usd-core` and no stand-ins for `omni` or `pxr`. Code that needs Kit is tested by the Kit tests in `orlandodorival.lm_chat.kit.tests`, run locally with `scripts/run_kit_tests.ps1` on Windows or `scripts/run_kit_tests.sh` on Linux (GitHub runners have no Kit SDK). Both scripts start Kit in the same way, so change both together, and both fail when fewer tests ran than `kit/tests/` has.
- **Tests Never Touch the Real Home:** an autouse fixture in `tests/conftest.py` points `HOME`, `USERPROFILE` and `Path.home()` at a temporary directory, and removes the variables that configure LM-Chat or name a proxy.
- **The Owner's Files Are Off Limits:** agents and tests never read, write or delete the real `.lm_chat` folder in the home directory. Before running anything that uses the chat history, set the environment variable `LM_CHAT_STORAGE_PATH` to a temporary folder; it replaces `~/.lm_chat/sessions`. They never write the real settings file, `~/.omni_lm_chat/settings.json`, either. That variable does not move it: set `LM_CHAT_SETTINGS_PATH` to another file, or give the CLI one with `--settings FILE`.
- **Live Runs Keep Their Raw Output:** every live run with a model keeps its raw console output in a file next to the run's record, failed runs included, except as the next rule says. Check it for keys and personal data before committing it.
- **No Omniverse Performance Figures in the Repository:** NVIDIA's software license asks for its written permission before benchmark results and performance data about its software are disclosed. Kit's frame times, frame rates and update-loop times go to the owner in private, with their raw output. Keep them out of files, screenshots, pull requests, issues and release notes. The speed of a model, and how long a turn or a scenario of LM-Chat takes, are not affected.
- **Production Code Is Mock-Free:** no `unittest.mock` and no "am I under test" branches outside the test modules (`kit/tests/`).
- **Pre-Commit Verification:** Run `uvx --from commitizen cz check --message "<your message>"` or use `pre-commit` to prevent committing invalid git messages.

---

## 🔀 5. Git Workflow & Branching Strategy

1. **Branch Protection:** Pushing directly to `main` is strictly prohibited by repository rules.
2. **Feature Branches:** All work must originate from dedicated branches:
   - `feat/<feature-name>` for new features.
   - `fix/<bug-name>` for bug fixes.
   - `docs/<topic>` for documentation.
   - `chore/<task>` for maintenance.
   - `jules/<task-description>` for autonomous tasks dispatched to Jules.
3. **Pull Request & Code Review:**
   - Every PR must detail: (1) Problem solved, (2) Architectural changes, (3) Testing evidence.
   - Every AI-generated PR gets an independent review, by a person or agent other than its author, before it is merged. Only the owner merges to `main`.
   - A PR is merged only after it was updated with the current `develop` and all CI jobs passed on that exact commit.
4. **Merge Method:** PRs to `develop` use a merge commit. PRs to `main` use **Squash and Merge**, which keeps the history of `main` clean and linear.

---

## 🤝 6. Camaraderie & Multi-Agent Collaboration Protocol

For multi-agent swarms operating within this repository:
- **No Agent Works Alone:** Always collaborate, review, and validate with peer agents (e.g. Supervisor, Atenea, Hermes, Jules).
- **Mutual Responsibility:** Double-check configurations, respect host security rules (e.g. Bitdefender Total Security safe practices, no port scans or chained remote PowerShell bursts), and preserve workspace integrity.

---

## 🌐 7. Universal Invariant: Zero Outdated Knowledge & Mandatory Pre-Flight Research

To guarantee that `LM-Chat` remains permanently at the cutting edge of Spatial and Generative AI, **all contributors (AI and human) are strictly bound to this invariant**:

1. **Strict Prohibition of Static / Parametric Assumptions:**
   - Never assume that LLM model catalogs, API parameters, inference endpoints, library versions, or hardware microservices remain unchanged.
   - Any agent proposing models, endpoints, or capabilities based purely on static memory without live verification is committing an architectural violation.

2. **Mandatory Pre-Flight Research (`search_web` & Live Discovery):**
   - Before drafting implementation plans, modifying provider catalogs, or implementing protocol handlers, agents **MUST** execute live web searches (`search_web`) or query upstream official API endpoints (`/v1/models`, `/api/tags`, official docs) to verify the actual state of the art. This file names no models, because such a list ages. The default models are in `evals/__main__.py` (`PRESETS`) and `ts/agent/src/providers/index.ts` (`DEFAULT_MODELS`); the provider profiles are in `app/settings.py` (`default_settings`).

3. **Software Architecture Invariant (Dynamic Self-Updating Systems):**
   - Every provider adapter of the Python core must be able to ask its provider for the available models (`list_models` in `providers/base.py`), so that users do not depend on a hardcoded list. A profile without a model uses the first one listed.

