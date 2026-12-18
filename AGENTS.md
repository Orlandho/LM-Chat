# 🤖 Universal Charter for AI & Human Collaboration (AGENTS.md)
**Project: LM-Chat, an AI chat and tool-calling extension for NVIDIA Omniverse Kit**

This document establishes the universal development laws, architectural invariants, code quality standards, and automated release protocols for **all contributors**—whether autonomous AI coding agents (Antigravity, Jules, Claude Code, Devin, Aider), AI-assisted IDEs (Cursor, GitHub Copilot), or human software engineers.

> **Current working agreement (since 2026-12-16):** Codex and ChatGPT are paused until further notice (the Codex subscription was not renewed; until 2026-12-16 Codex was part of the team). **Claude Code takes over all their roles**: directing, documenting, coding, and QA or independent audit. Independent QA is done by a separate Claude agent that has no context from whoever made the change.

---

## 🌟 1. Core Mission & Technical Identity

- **Name:** `LM-Chat`
- **NVIDIA Omniverse Extension ID:** `orlandodorival.lm_chat`
- **Target Runtime:** NVIDIA Omniverse Kit SDK. The Kit test suite passes on Kit 107.3.7; the extension also loads in Kit 110. Earlier Kit versions are not tested.
- **Primary Interface:** Native `omni.ui` dockable chat window (GUI).
- **Secondary Interface:** The v2 command-line host (`orlandodorival.lm_chat.cli`, run with `python -m orlandodorival.lm_chat.cli --stage <file.usda>`): the same agent loop on a USD file with usd-core, without Kit. It never imports `omni` or `carb`, and reaches `pxr` only through `scene/`. The v1 terminal CLI was removed with the rest of v1.
- **Philosophy:** *"Mejor que sobre a que falte"* — We prioritize depth, maximum cognitive reasoning, and bulletproof engineering over hasty, incomplete shortcuts.

---

## 🏛️ 2. Omniverse Architectural Invariants (Non-Negotiable)

Any contribution, fork, or variant of this codebase MUST comply with the following architectural invariants:

### 2.1. Non-Destructive USD Mutations (Command Pattern)
- **Hard Rule:** Never mutate the `pxr.Usd` Stage directly via destructive writes that bypass Omniverse history.
- **Implementation:** All prim creation, transformation, shading, or physics operations must be executed via `omni.kit.commands.execute()` or wrapped in reversible undo blocks. Native `Ctrl+Z` / `Ctrl+Y` support must always remain intact.

### 2.2. Sacred 60 FPS Async Execution Loop
- **Hard Rule:** Heavy computation, network I/O, or LLM token streaming must **NEVER** block the Omniverse main rendering thread.
- **Implementation:** The agent runs as tasks on Kit's asyncio loop. Network I/O is asynchronous: aiohttp requests and streamed responses read with `async for`, and MCP servers run as subprocesses over stdio. No thread pool or `run_in_executor` is used. Scene tools and `run_python` run synchronously on the main thread, so they must stay short; `run_python` has no timeout (see `docs/SECURITY_MODEL.md`).

### 2.3. Tool Failures Go Back to the Model, Within Budgets
- **Hard Rule:** When a tool call fails, the turn must not crash or leave the user stranded.
- **Implementation:** `ToolCallingAgentLoop` (`agent/tool_calling_loop.py`) returns a failed call to the model as an error result: the `ToolError` text, a trimmed traceback for `run_python`, or a generic error for an unexpected exception (logged with its traceback). The model may then try again in its next round. Retries are bounded by `AgentBudgets` (`agent/loop.py`): `max_tool_rounds` (default 8) caps tool rounds, and `max_repairs` (default 2) caps rounds with an invalid call (unknown tool, arguments that are not a JSON object, or invalid arguments). When a budget runs out, the loop makes one final request without tools so the user still gets an answer. A failed scene batch or `run_python` run is rolled back as one undo group first.

### 2.4. Contract-First Modular Decomposition (Swarm & Jules Ready)
- **Hard Rule:** All major features must define typed contracts (`Protocol`s and the types in `orlandodorival/lm_chat/domain/`) before writing concrete logic. See `docs/architecture/ADR-006-core-v2.md`.
- **Purpose:** Enables concurrent, parallel development by autonomous swarms (e.g. multiple concurrent Jules instances) on separate branches with zero merge conflicts.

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
1. Run the Kit tests locally (`scripts/run_kit_tests.ps1`); they cannot run on GitHub runners.
2. On a release branch from `develop`: `python scripts/release.py <patch|minor|major> --no-tag`. It syncs the version in every file above, adds a section to `docs/CHANGELOG.md` (edit it into real release notes) and makes one commit. Example: `major` takes `1.2.0` to `2.0.0`.
3. PR the release branch to `main`, with CI green, and merge it.
4. Tag the merge commit on `main` and push the tag: `git tag -a v2.0.0 <sha> -m "Release v2.0.0" && git push origin v2.0.0`.
5. `.github/workflows/release.yml` then runs on the tag. It refuses a tag whose commit is not reachable from `main`, or that does not match the version in `extension.toml`. It requires the full CI workflow to pass, builds `orlandodorival.lm_chat-vX.Y.Z.zip`, and publishes the GitHub release with that version's `docs/CHANGELOG.md` section as notes.

### 3.4. Packaging for NVIDIA Omniverse
The release zip has the top-level directory `orlandodorival.lm_chat/`, always. Never put the repository name or the version in the root folder, as Kit requires an exact directory match for its Extension Manager.

---

## 🧪 4. Testing, Mocks & CI/CD Invariants

- **CI Must Be Green:** No Pull Request shall be merged unless `.github/workflows/test.yml` passes: `ruff check`, `ruff format --check`, `pyright` (strict) and `pytest`, on Python 3.11. Reproduce it locally with `pip install -r requirements-test.txt`, then `ruff check`, `ruff format --check`, `pyright` and `python -m pytest`.
- **No Fake Omniverse:** `pytest` runs on plain Python with the real `usd-core` and no stand-ins for `omni` or `pxr`. Code that needs Kit is tested by the Kit tests in `orlandodorival.lm_chat.kit.tests`, run locally with `scripts/run_kit_tests.ps1` (GitHub runners have no Kit SDK).
- **Tests Never Touch the Real Home:** an autouse fixture in `tests/conftest.py` points `HOME`, `USERPROFILE` and `Path.home()` at a temporary directory.
- **Production Code Is Mock-Free:** no `unittest.mock` and no "am I under test" branches outside the test modules (`kit/tests/`).
- **Pre-Commit Verification:** Run `uvx --from commitizen cz check --message "<your message>"` or use `pre-commit` to prevent committing invalid git messages.

---

## 🔀 5. Git Workflow & Branching Strategy

1. **Branch Protection:** Pushing directly to `main` is strictly prohibited by repository rules.
2. **Feature Branches:** All work must originate from dedicated branches:
   - `feat/<feature-name>` for new features.
   - `fix/<bug-name>` for bug fixes.
   - `jules/<task-description>` for autonomous tasks dispatched to Jules.
3. **Pull Request & Code Review:**
   - Every PR must detail: (1) Problem solved, (2) Architectural changes, (3) Testing evidence.
   - All AI-generated PRs must undergo human/supervisory code review prior to merge.
4. **Merge Method:** Always use **Squash and Merge** to maintain a clean, linear, and bisect-friendly git history on `main`.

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
   - Before drafting implementation plans, modifying provider catalogs, or implementing protocol handlers, agents **MUST** execute live web searches (`search_web`) or query upstream official API endpoints (`/v1/models`, `/api/tags`, official docs) to verify the actual state of the art (e.g., current frontier lineages: OpenAI GPT-6 Astra/Sol/Luna, Anthropic Claude Opus 5.5 / Fable 5.1 / Sonnet 5.5, Google Gemini 3.8 / 3.7 Flash, NVIDIA Nemotron 3.5 / Cosmos 3, DeepSeek V4/R1, Qwen 3.6, Llama 4).

3. **Software Architecture Invariant (Dynamic Self-Updating Systems):**
   - All client software developed in this repository must implement active discovery mechanisms (`fetch_remote_models`, dynamic `/v1/models` querying, and live GUI refresh buttons) so that end users and autonomous agents never depend on hardcoded legacy lists.

