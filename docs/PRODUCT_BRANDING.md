# LM-Chat: names and identifiers

The names and identifiers that LM-Chat 2.0 uses, and where each one is defined.

| Item | Value | Defined in |
|---|---|---|
| Product name | LM Chat | this file |
| Kit extension ID | `orlandodorival.lm_chat` | folder name `exts/orlandodorival.lm_chat/` |
| Extension title | LM Chat | `exts/orlandodorival.lm_chat/config/extension.toml` |
| Python package | `orlandodorival.lm_chat` | `exts/orlandodorival.lm_chat/orlandodorival/lm_chat/` |
| Kit entry module | `orlandodorival.lm_chat.kit.extension` | `[[python.module]]` in `extension.toml` |
| `IExt` class | `LMChatExtension` (the only one) | `kit/extension.py` |
| Window title | LM Chat | `WINDOW_TITLE` in `kit/window.py` |
| Title of the question about another AI | LM Chat: another AI asks | `QUESTION_TITLE` in `kit/live.py` |
| Icon and preview | `data/icon.png`, `data/preview.png` | `extension.toml` |
| Page and changelog in the Extensions window | `README.md` and `docs/CHANGELOG.md` of the extension folder, not the repository's | `extension.toml` |
| Release archives | `orlandodorival.lm_chat-vX.Y.Z.zip`, top folder `orlandodorival.lm_chat`, and one per platform for NVIDIA's community registry | `scripts/package_extension.py` |
| Author | Orlando Dorival | `extension.toml` |
| License | Apache-2.0 | `LICENSE` |
| Repository | https://github.com/Orlandho/LM-Chat | `extension.toml` |

`kit/` paths are relative to the Python package folder, and `data/` paths to the
extension folder `exts/orlandodorival.lm_chat/`.

In Omniverse, users see the name **LM Chat**, without a hyphen. The repository is `LM-Chat`, because GitHub
names have no spaces, and most of the documentation, the logs, the CLI, the MCP server and the system prompt
still write LM-Chat. The search of the Extensions window compares the text with the title and the ID only, so
`lm chat` and `lm_chat` find the extension there, and `lm-chat` does not.

The extension ID must not change. NVIDIA's community registry and Kit identify an extension by it, so another
ID would be another extension: installed copies would not be updated, and the old entry would stay.

## Retired identifiers

These v1 names no longer exist in 2.0:

- extension IDs `omni.lm_chat` and `orlandoexplorer.ia_test`;
- the `MyExtension` alias of the extension class;
- the terminal CLI (`cli/lmchat_cli.py`, `LMChatCLI`) and its brand "LM-Chat CLI";
- the extension title "LM-Chat: AI Agent & MCP Integration".
