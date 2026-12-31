# Changelog

The main changes of each version. The full list is at
https://github.com/Orlandho/LM-Chat/blob/main/docs/CHANGELOG.md

## 2.2.0

A window with its own settings, and approvals and errors inside the chat.

- The AI can run Python code, to animate a scene or program how it reacts. It shows you the code and asks before each
  run.
- Press the gear for all the settings: the model and its key, permissions, MCP servers, limits and more. The command
  line uses the same ones.
- The question before a change is part of the chat. It says each change in words, with the value of now and the new one.
- An error says what happened, with buttons to try again and to open the setting that can help.
- LM Chat tells you when your model is not there any more, its server is off, another model answers or the answer takes
  long. "Ready" means that the server answers and has your model, as far as its list tells.
- Answers are easier to read: no more asterisks and backticks, and code in a box of its own.
- Copy a message with one click. Export a chat and import it on another computer, under "Chats".
- See which model LM Studio has in memory, and free it from the settings.
- A slow MCP server no longer holds back the chat.
- **Window > LM Chat** opens the window again after you close it.

Before you update

- **The AI can now run Python code, and asks you before each run.** In 2.0.1 to 2.1 it was off unless you turned it on.
  Read the code before you approve it: it can do anything that Omniverse can. To turn it off, press the gear, open
  "Permissions", untick "Let the AI run Python" and press "Apply". If your settings file says
  `"allow_python_in_kit": false`, it stays off.
- What you allow or refuse in the window also holds for the command line. The MCP server for a file has settings of its
  own, on the tab MCP.
- If you go back to 2.1, it does not know the new settings, nor a key that you saved in the window. Keep a copy of your
  settings file.
- "Other AIs (MCP)" is now in the settings, on the tab MCP.

## 2.1.0

Other AIs on your open scene, long chats that stay fast, and LM Chat without a window.

- Claude Code, Codex and other AIs on your computer can work on the scene that is open. It is off until you turn it on
  under "Other AIs (MCP)", and you approve each change in LM Chat.
- LM Chat connects by itself when you start the model after Omniverse. MCP servers that go down come back too.
- Long chats stay within what the model can read, and a notice says when old turns go shortened. The chat itself stays
  complete.
- Chats save in the background. Chats of 2.0 open as before; what you add to one goes to a new file that 2.0 does not
  see.
- The question before a change shows all of it, and says at the top if something is deleted.
- LM Chat also starts in an app without an interface, for servers. Nobody can approve there, so it only reads unless you
  allow edits in the settings.
- A move that would make Omniverse hang is refused with the reason.

Before you update

- If your computer has a proxy in `HTTP_PROXY` and your model runs on another computer of your network, add that
  computer to `NO_PROXY`.

## 2.0.2

LM Chat on Kit 110.4, the stable version of Omniverse.

- Tested on Kit 110.4.1 and 110.4.2 too, not only on 107.3.7.
- When your version of Kit lacks something that a tool needs, the tool says what, and the rest goes on.
- When an edit fails, LM Chat tells correctly whether it was undone, also with a full undo history.
- Turning LM Chat off while LM Studio is closed leaves nothing in memory.
- An MCP tool without parameters no longer makes LM Studio refuse every message.

## 2.0.1

Fixes for 2.0.0.

- Python code is off until you turn it on. If you used `run_python` in 2.0.0, add `"allow_python_in_kit": true` to
  `.omni_lm_chat/settings.json` in your home folder, or create that file with `{"allow_python_in_kit": true}`. Then
  turn the extension off and on.
- An approval is good only for the scene it was asked for. The approval for the session ends with the scene or the
  chat, the window shows it, and "Ask again" withdraws it.
- The chat goes on after a turn that the model declined or that did not fit its context window.
- When you stop a turn after an edit, the model knows about the edit.
- An answer that was cut says so.

Known gaps

- Moving or grouping part of a prim can take that part from another prim that references it, and the result does not
  say so. You can undo it.
- When a chat almost fills the context of a model in LM Studio, answers can be cut. A new chat helps.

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
