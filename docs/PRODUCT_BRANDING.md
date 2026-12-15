# LM-Chat: names and identifiers

The names and identifiers that LM-Chat 2.0 uses, and where each one is defined.

| Item | Value | Defined in |
|---|---|---|
| Product name | LM-Chat | this file |
| Kit extension ID | `orlandodorival.lm_chat` | folder name `exts/orlandodorival.lm_chat/` |
| Extension title | LM-Chat: AI Agent & MCP Integration | `exts/orlandodorival.lm_chat/config/extension.toml` |
| Python package | `orlandodorival.lm_chat` | `exts/orlandodorival.lm_chat/orlandodorival/lm_chat/` |
| Kit entry module | `orlandodorival.lm_chat.kit.extension` | `[[python.module]]` in `extension.toml` |
| `IExt` class | `LMChatExtension` (the only one) | `kit/extension.py` |
| Window title | LM-Chat | `WINDOW_TITLE` in `kit/window.py` |
| Approval prompt title | LM-Chat: approve tool call | `PROMPT_TITLE` in `kit/approval.py` |
| Icon and preview | `data/icon.png`, `data/preview.png` | `extension.toml` |
| Release archive | `orlandodorival.lm_chat-vX.Y.Z.zip`, top folder `orlandodorival.lm_chat` | `.github/workflows/release.yml` |
| Author | Orlando Dorival | `extension.toml` |
| License | Apache-2.0 | `LICENSE` |
| Repository | https://github.com/Orlandho/LM-Chat | `extension.toml` |

`kit/` paths are relative to the Python package folder, and `data/` paths to the
extension folder `exts/orlandodorival.lm_chat/`.

## Retired identifiers

These v1 names no longer exist in 2.0:

- extension IDs `omni.lm_chat` and `orlandoexplorer.ia_test`;
- the `MyExtension` alias of the extension class;
- the terminal CLI (`cli/lmchat_cli.py`, `LMChatCLI`) and its brand "LM-Chat CLI".
