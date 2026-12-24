# LM Chat

Chat with a language model about the USD scene that is open in Omniverse, and let it edit the scene for you.
Every edit needs your approval. Edits made with the scene tools can be undone, and you can approve those in
advance, until you open another stage or another chat.

It can connect to models on your own computer (LM Studio, Ollama) and in the cloud (Claude, and the APIs of
Google Gemini, OpenAI and NVIDIA). It can also use the tools of MCP servers that you add.

Claude Code, Codex and other AIs on this computer can work on the open scene too, if you turn that on under
"Other AIs (MCP)" in the window. You approve each of their changes there.

## Start

1. Start LM Studio on this computer, load a model and start its server. By default, LM Chat connects to it at
   `http://localhost:1234` and uses the first model it lists, which may not be the one you loaded. To choose
   one, set `default_model` in the settings file.
2. Turn the extension on. The LM Chat window opens. If it says "Not connected" and that it keeps trying, start
   the server of the model: LM Chat then connects by itself. For any other cause, fix it, then turn the
   extension off and on.

To use another model, create or edit the settings file, `.omni_lm_chat/settings.json` in your home folder,
then turn the extension off and on. There is no settings screen yet.

Settings: https://github.com/Orlandho/LM-Chat/blob/main/docs/CONFIGURATION.md

## Before you use it

- A cloud provider receives your messages, a snapshot of the scene and the results of the tools.
- LM Chat cannot run Python code unless you turn that on: set `"allow_python_in_kit": true` in the settings file
  (a new file holds only `{"allow_python_in_kit": true}`), then turn the extension off and on. It then asks you
  before each run of its `run_python` tool. Code that you approve runs in Omniverse with all of your
  permissions. It is not a sandbox, and Ctrl+Z does not undo changes made with the USD API directly, nor
  changes to files, settings or the network.
- It is tested in Kit 107.3.7, 110.4.1 and 110.4.2, not in other versions. If your Kit lacks something that a tool
  needs, the tool says what is missing.
- It has been used live only with LM Studio and Claude. Ollama and NVIDIA are untested, and no live call to
  OpenAI or Gemini has succeeded yet.

What works and what does not: https://github.com/Orlandho/LM-Chat#status-and-limits

## About

By Orlando Dorival. Apache-2.0 license. Not affiliated with or endorsed by NVIDIA.

Code, documentation and issues: https://github.com/Orlandho/LM-Chat
