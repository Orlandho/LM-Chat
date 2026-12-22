# LM Chat

Chat with a language model about the USD scene that is open in Omniverse, and let it edit the scene for you.
Edits need your approval, one by one or for the whole session, and you can undo them.

It works with models on your own computer (LM Studio, Ollama) and in the cloud (Claude, and the APIs of Google
Gemini, OpenAI and NVIDIA). It can also use the tools of MCP servers that you add.

## Start

1. Turn the extension on. The LM Chat window opens.
2. By default it connects to LM Studio on this computer, at `http://localhost:1234`. Load a model there and
   start its server.
3. To use another model, edit the settings file, `.omni_lm_chat/settings.json` in your home folder. Then turn
   the extension off and on. There is no settings screen yet.

Settings: https://github.com/Orlandho/LM-Chat/blob/main/docs/CONFIGURATION.md

## Before you use it

- A cloud provider receives your messages and what the model reads from the scene.
- Approving `run_python` runs that code in Omniverse with all of your permissions. It is not a sandbox.
- It is tested in Kit 107.3.7. In Kit 110.1 it loads, but its tests have not been run there.
- No live call to OpenAI or Gemini has succeeded yet.

What works and what does not: https://github.com/Orlandho/LM-Chat#status-and-limits

## About

By Orlando Dorival. Apache-2.0 license. Not affiliated with or endorsed by NVIDIA.

Code, documentation and issues: https://github.com/Orlandho/LM-Chat
