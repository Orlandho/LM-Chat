# LM Chat

Chat with a language model about the USD scene that is open in Omniverse, and let it edit the scene for you.
Every edit needs your approval. Edits made with the scene tools can be undone, and you can approve those in
advance, until you open another stage or another chat.

You can also ask for things that move and react, for example "Make a door that opens when a box comes near it and closes when
it goes away". LM Chat gives the objects animation, physics and reactions, and can keep a program in the scene for other
logic. Press Play to see them, or ask for it. Stop puts everything back. This is new, and has not been tried in Omniverse
yet.

It can connect to models on your own computer (LM Studio, Ollama) and in the cloud (Claude, and the APIs of
Google Gemini, OpenAI and NVIDIA). It can also use the tools of MCP servers that you add.

Claude Code, Codex and other AIs on this computer can work on the open scene too, if you turn that on: press the gear,
and open the tab "MCP". You approve each of their changes in the window.

## Start

1. Start LM Studio on this computer, load a model with a context of 8,192 tokens or more, and start its server. By
   default, LM Chat connects to it at `http://localhost:1234` and uses the first model it lists, which may not be the one
   you loaded. To choose one, click the name of the model at the top of the window.
2. Turn the extension on. The LM Chat window opens. If it says "Not connected" and that it keeps trying, start
   the server of the model: LM Chat then connects by itself. For any other cause, fix it, then turn the
   extension off and on. If you close the window, **Window > LM Chat** opens it again.

To use another model or service, press the gear at the top of the window. Choose it in the tab "Model", type its key if it
needs one, and press "Apply". The command line and the MCP servers of LM Chat use the same settings. They are in the file
`.omni_lm_chat/settings.json` in your home folder, which you can also edit.

Settings: https://github.com/Orlandho/LM-Chat/blob/main/docs/CONFIGURATION.md

## Before you use it

- A cloud provider receives your messages, a snapshot of the scene and the results of the tools.
- The AI can run Python code, and LM Chat asks you before each run of its `run_python` tool. Read the code first. Code
  that you approve runs in Omniverse with all of your permissions. It is not a sandbox, and Ctrl+Z does not undo changes
  made with the USD API directly, nor changes to files, settings or the network. If you will not read the code, turn
  Python off: press the gear, open the tab "Permissions", untick "Let the AI run Python" and press "Apply".
- With Python on, the AI can also keep a program in the scene, which runs each time that you press Play. LM Chat asks before
  it runs code that you have not approved, also when it comes with a scene that you open.
- Reactions run without a question. They can move objects and change numbers, colors and visibility until you press Stop, and
  cannot run code. They only run where LM Chat is on.
- Physics needs `omni.physx`, the physics engine of Omniverse. If it is off, LM Chat asks before it turns it on.
- It is tested in Kit 107.3.7, 110.4.1 and 110.4.2, not in other versions. If your Kit lacks something that a tool
  needs, the tool says what is missing.
- It has been used live only with LM Studio, Claude and Gemini. Ollama and NVIDIA are untested, and no live call
  to OpenAI has succeeded yet.

What works and what does not: https://github.com/Orlandho/LM-Chat#status-and-limits

## About

By Orlando Dorival. Apache-2.0 license. Not affiliated with or endorsed by NVIDIA.

Code, documentation and issues: https://github.com/Orlandho/LM-Chat
