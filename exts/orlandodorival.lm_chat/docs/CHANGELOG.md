# Changelog

The main changes of each version. The full list is at
https://github.com/Orlandho/LM-Chat/blob/main/docs/CHANGELOG.md

## 2.0.0

A rewrite of the extension.

- The model reads the scene and edits it through typed tools. It asks before each edit, unless you approve the
  scene tools' edits for the whole session. Each of those edits is one undo step. What approved `run_python` code
  does may not be undoable.
- It can connect to LM Studio, Ollama, OpenAI, Gemini, Claude and NVIDIA. See the README for the ones that have been
  used live.
- It can use the tools of MCP servers.
- Chats are saved, and you can open them again. Chats and settings of version 1 can still be read.
- Removed from version 1: the immediate and plan modes, turbo mode, and the management of clusters and GPU memory.

Known gaps

- Moving or grouping part of a prim that another prim references can leave that other prim without the part, and
  the result does not say so. This was seen outside Omniverse and is expected here too. You can undo the move.
- During an edit, the viewport can take longer than 16.6 ms per frame. In our measurements this also happened
  without LM Chat, at Kit's default frame limit.
