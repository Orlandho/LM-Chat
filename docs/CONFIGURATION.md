# Configuration

The Kit window and the CLI read the same settings file. Paths in this page are relative to
`exts/orlandodorival.lm_chat/orlandodorival/lm_chat/` unless they start with `scripts/` or
`tests/`.

## Providers

Three adapters (`providers/`) serve seven built-in profiles (`default_settings` in
`app/settings.py`). The CLI's `--provider` takes the name in the first column.

| `--provider` | Adapter | Default base URL | Key from |
|---|---|---|---|
| `lm_studio` (default) | OpenAI-compatible | `http://localhost:1234/v1` | none |
| `ollama` | OpenAI-compatible | `http://localhost:11434/v1` | none |
| `openai` | OpenAI-compatible | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| `anthropic` | Anthropic Messages | `https://api.anthropic.com/v1` | `ANTHROPIC_API_KEY` |
| `gemini` | Gemini API, native | `https://generativelanguage.googleapis.com/v1beta` | `GEMINI_API_KEY`, else `GOOGLE_API_KEY` |
| `gemini_openai` | OpenAI-compatible | `https://generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY`, else `GOOGLE_API_KEY` |
| `nvidia` | OpenAI-compatible | `https://integrate.api.nvidia.com/v1` | `NVIDIA_API_KEY` |

- The adapters use plain aiohttp, not the providers' SDKs. The native Gemini adapter sends
  the key only in the `x-goog-api-key` header.
- Reasoning that a provider needs back is replayed: Anthropic thinking blocks only after the
  last user message, and Gemini thought signatures (kept in `ToolCall.signature`, and on the
  native adapter in the exact part they came in).
- The adapters are tested against local HTTP servers that follow each provider's documented
  wire format (`tests/v2/providers/`). `scripts/smoke_gemini.py` runs a three-call live check
  of the Gemini adapter when a key is set. Other OpenAI-compatible servers use the same
  adapter but are untested.

## Settings file and keys

- At startup the extension reads `~/.omni_lm_chat/settings.json`
  (`default_settings_path` in `app/settings.py`), the same file v1 used. A v2 file looks
  like this (the module docstring of `app/settings.py` has the full schema):

  ```json
  {"schema_version": 2,
   "active_profile": "LM Studio",
   "profiles": [{"name": "LM Studio", "kind": "openai_compat",
                 "base_url": "http://localhost:1234/v1", "default_model": ""}],
   "mcp_servers": [{"name": "files", "command": "my-mcp-server", "args": [], "enabled": true}],
   "budgets": {"max_tool_rounds": 8, "max_repairs": 2}}
  ```

  A v1 file is read too. A missing file gives built-in defaults with LM Studio active.
  Invalid entries are skipped with a warning that names the entry, never a value.
- API keys: each profile can name environment variables in `api_key_env`. The first
  non-empty one wins; the key stored in the file (`api_key`) is the fallback. An empty
  key sends no auth header.
- With no `default_model`, the first model the provider lists is used
  (`choose_model` in `app/compose.py`).
- Settings and history files are written atomically with mode `0o600` in a `0o700`
  directory (`app/_files.py`; best effort on Windows). Chat sessions go to
  `~/.lm_chat/sessions`, or `$LM_CHAT_STORAGE_PATH` when set (`app/history.py`). They
  hold messages only, never API keys or headers. A session file that is not valid JSON
  (v1 files too), or a v2 file that is not a valid session, is moved unchanged to
  `quarantine/` in that folder, and the window names it. v1 chats can be opened, but the
  content of their files is never changed: going on with one saves a copy as a new chat. Set
  `/exts/orlandodorival.lm_chat/saveHistory` to false to keep chats in memory only.
- `repr` hides secrets: `ProviderConfig` leaves out `api_key` and `extra_headers`, and
  `McpServerConfig` shows only how many `args` and `env` entries it has. Provider error
  text is redacted (`providers/_http.py`).
- The Kit setting `/exts/orlandodorival.lm_chat/connectOnStartup` (default `true`) builds
  the agent at startup. The Kit tests turn it off.
- There is no settings screen. Edit the file, then re-enable the extension or restart the CLI.
- If the provider cannot be reached at startup (for example, LM Studio is not running), the
  Kit window opens and its status reads "Not connected: …" with the reason, or with a pointer
  to the Kit log for an unexpected error. The CLI prints the reason and exits with 1.

## Saved chats in the Kit window

- Saved chats can be filtered by title only; there is no search in message text. A turn
  that is stopped is not saved. One that a provider error ends stays in the open chat and
  is saved with the next turn that ends well, or when you open another chat or start a new
  one; it is lost if Kit closes before that.
- Run one Kit app with LM-Chat per history folder at a time. A second one opens the same
  newest chat, and the last save of that chat wins.
