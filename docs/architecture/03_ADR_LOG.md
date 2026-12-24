# Architecture decision log

Key architecture decisions of LM-Chat. Add a new decision as its own file,
`ADR-NNN-<short-name>.md`, and list it here.

| ID | Date | Status | Decision |
|---|---|---|---|
| ADR-001 | 2024-05-08 | Superseded by ADR-006 | Split the v1 code into `ui/` and `logic/`. |
| ADR-002 to ADR-005 | | Not on `develop` | Drafts exist only on an unmerged branch (`fix/lmchat-execution-integrity`). They describe v1 and are not part of this log. |
| [ADR-006](ADR-006-core-v2.md) | 2026-12-14 | Accepted | Core v2: one package in ten layers (`domain`, `providers`, `scene`, `tools`, `agent`, `app`, `cli`, `mcp_server`, `live_server`, `kit`), typed tools with per-call approval, `run_python` as trusted code that is not a sandbox, MCP output as untrusted data. Target release 2.0.0. |

## ADR-001 (superseded)

- **Context:** the v1 agent needed a home that would not block Kit's main thread.
- **Decision:** separate the UI (`ui/`) from agent and USD logic (`logic/`).
- **Why it was superseded:** `logic/` still imported `omni` and `pxr` behind fallbacks
  (ADR-006, context), so the split did not isolate Kit. v2 replaces it with layers whose
  import rules are enforced by tests. The v1 directories were removed in 2.0.0.

## Documents replaced in 2.0.0

The v1 architecture notes (`01_MACRO_ARCHITECTURE.md`, `02_SYSTEM_DESIGN.md`,
`docs/patterns/`, `docs/standards/`, `docs/diagrams/`) described the removed v1 modules.
They were deleted. Their current counterparts:

- architecture and diagrams: [overview.md](overview.md);
- trust model: [../SECURITY_MODEL.md](../SECURITY_MODEL.md);
- contribution, style and release rules: [AGENTS.md](../../AGENTS.md).
