# Kit acceptance: live runs with LM Studio

Record of the runs of the LM-Chat window in Omniverse Kit with a local model. Every attempt with the
model is here.

- **Date:** 2026-12-22
- **Commit:** `5b080a2` (2.0.0), loaded from the extracted release ZIP
- **Kit:** SDK 107.3.7 (`107.3.7+production.285824.9f6d3f04.gl`)
- **Model:** `google/gemma-4-12b-qat` (GGUF, Q4_0), 16384-token context, on a local LM Studio 0.4.32, no key
- **System:** Windows 11, Intel Core i5-12600K, NVIDIA GeForce RTX 5060 Ti. The model and Kit shared the GPU
- **Settings:** a temporary settings file and chat history; 8 tool rounds, 2 repairs, ask before each change
- **Stage:** a copy of `examples/stages/gemini_industrial_cell.usda`. Its file was unchanged after every run:
  nothing was saved
- **Input:** a script. In scenarios 1 to 10 it filled in the prompt and used simulated clicks on Send, Stop,
  Approve and Deny, and a simulated Ctrl+Z. In scenario 11 it called the same handlers directly
- **Raw results:** [`kit-lm-studio/`](kit-lm-studio) has the JSON and the console output of scenarios 1 to 10, and a
  screenshot of scenario 11, cropped to LM-Chat's window. Local paths in the output were replaced with `<work>` and
  `<repo>`. Kit's frame times were taken out of the JSON, and the raw results of scenario 11 are not published:
  [kit-claude.md](kit-claude.md) says why

## Result

- **The extension did what it should in scenarios 1 to 10.** The log has no errors.
- **The model passed each scenario at the first attempt,** so none was repeated. One attempt each shows
  that the path works, not how often.
- **Frame time (11):** Kit's update loop met the target, 60 frames per second at the 95th percentile, in every phase. At
  Kit's default limit, the viewport did not during an edit, with or without LM-Chat, nor in 10 of the 12 idle phases
  with a visible window, nearly all of them soon after an edit. With gemma running, an edit through LM-Chat was slower
  than a plain edit; without a model it was about the same.

| # | Scenario | Time | Result |
|---|---|---|---|
| 1 | Extension loads | 1.5 s | Passed |
| 2 | Streaming chat | 13 s | Passed |
| 3 | Read tool | 4 s | Passed: correct answer |
| 4 | Write tool approved, then undone with Ctrl+Z | 7 s | Passed |
| 5 | Write tool denied | 84 s | Passed; the model kept asking for the denied call |
| 6 | Stop while streaming | 28 s | Passed |
| 7 | `run_python` confirmed | 6 s | Passed: correct answer |
| 8 | Tool of an external MCP server | 2 s | Passed: correct answer |
| 9 | Server off | 5 s | Passed: a clear error, no crash |
| 10 | Change of provider and model | 6 s | Passed, but not with a second real model |
| 11 | Frame time against 60 frames per second | – | At the 95th percentile, default limit. Update loop: **pass**. Viewport: **pass** while streaming, **fail** during an edit, **not steady** when idle (passed in 2 of 12 phases with a visible window) |

## Scenarios 1 to 10

One Kit process without a window (`--no-window`) and without a viewport. Scenarios 2 to 8 are one chat.

1. **Load.** One copy of the extension, one window, `Ready. Model: google/gemma-4-12b-qat`, 7 tools of its own
   and 5 of the MCP server.
2. **Streaming.** "In about 120 words, explain what a USD layer is. Do not use any tool." The first text of the
   answer came after 9.8 s, because the model reasons first; then 119 words in 154 updates over 3.4 s.
3. **Read.** "Call describe_prim on /World/DynamicPayloads/Payload_Blue and tell me its mass. Do not change
   anything." One `describe_prim` call, no approval question, and the answer 0.5.
4. **Write.** "Move /World/DynamicPayloads/Payload_Blue to translate (1, 2, 0.8)." The prompt showed
   `set_transform /World/DynamicPayloads/Payload_Blue translate=(1, 2, 0.8)`. After Approve the prim was at
   (1, 2, 0.8). One Ctrl+Z put it back at (1, -1.5, 0.8), and the text of the root layer was the same as before.
5. **Deny.** The same request, denied. The stage did not change. The model sent the same call three more times;
   LM-Chat refused each one without asking the user again. It then said, correctly, that the move was denied and
   where the prim is. The chat still held the move of scenario 4, and nothing tells the model that the user
   undid it; its reasoning shows that this confused it.
6. **Stop.** "Write a long explanation, of at least 600 words, …" Stop was clicked after 252 characters. The turn
   ended 88 ms later, click included, no more text arrived, and the next turn worked.
7. **`run_python`.** "Call run_python with exactly this code: print(len(list(stage.Traverse())))" The prompt showed
   that code. After Approve the output was 35, the right number of prims, marked as untrusted. The script would
   have denied any other code.
8. **External MCP server.** "Call the tool mcp__cell__get_layer_stack and tell me how many layers it lists."
   The server was LM-Chat's own MCP server, over stdio, on another copy of the stage. It asked for approval, the
   output was marked as untrusted, and the answer, 2 layers, is correct.
9. **Server off.** The settings pointed to a local port where nothing listens; LM Studio was not stopped.
   With a model named in the settings, the turn ended with
   `Provider error (network): cannot reach 127.0.0.1:<port> (ClientConnectorError)`. With none, the window
   opened and its status was `Not connected: cannot reach 127.0.0.1:<port> (ClientConnectorError)`.
10. **Change of provider and model.** The settings file was edited and the extension disabled and enabled, as
    the [settings guide](../CONFIGURATION.md) says. **The other provider was a scripted local server with
    canned answers, not a second real model.** The chat was kept, the other server answered, and so did gemma
    after the change back.

## 11. Frame time

The verdict on the target comes from a later run with Claude, on a quiet PC and without a local model on the GPU:
[kit-claude.md](kit-claude.md). That page also says why the figures are not published.

There were four runs: a rehearsal with a scripted server, with a viewport and no visible window; the run with gemma,
and a second run of the edits without a model, both with a visible window; and one with neither a window nor a
viewport, for the update loop only.

The runs measured the time between two updates of Kit's main loop, and between two new frames of the viewport. Kit
renders the viewport asynchronously, so the two can differ. Target: 60 frames per second at the 95th percentile.

- **Window:** a real window of 1280x720, not minimised, on a 240 Hz display, with the RTX real-time renderer at
  1280x720 (DLSS setting `execMode` 3) and the stage open. Kit's log shows no errors.
- **Limiter:** vsync was off. By default Kit limits its main loop, which hides smaller costs, so everything was measured
  again with that limit off.
- **Load:** the model ran on the same GPU, and the PC was in use for other work.
- **Phases:** "Edit" is the second after Approve. "Plain edit" is the same move as a Kit command, with LM-Chat
  disabled. Two edits of each kind in the run with gemma, three in the run without a model.

### Reading

- **Cost of LM-Chat in the update loop,** with its window open and while streaming: small next to the time that one frame
  has at 60 frames per second.
- **Single slow updates.** A few single updates took longer than 16.6 ms, at both settings. Most were idle; two were in edits
  through LM-Chat and two in plain edits. In the run without a window, one fell in a streaming turn, before the answer's
  first text.
- **Edits.** With gemma, an edit through LM-Chat took the viewport longer than a plain edit. With the limit off, the plain
  edits of that run met the target and those through LM-Chat did not. Without a model both took about the same at the
  default limit, and with the limit off LM-Chat's edits were no slower than plain ones. This suggests that the extra time
  comes from the model working during the edit. It was not isolated: no plain edit was measured while gemma was
  answering, GPU and CPU use were not measured, and streaming alone did not slow the viewport.
- **What remains without LM-Chat.** At the default limit every kind of edit misses the target: a frame that is not ready
  for one update waits for the next.
- **Idle is not a steady pass.** At the default limit, the idle phases of the rehearsal passed. With a visible window,
  most of them did not. Nearly all of those came soon after an edit, and rendering stays slower for some seconds after
  one.
- **Other turns.** All eight edit turns of this scenario and its four streaming turns ended well; in one of them the
  model made an extra tool call.
- **Profiler.** A CPU capture was taken in the run without a window. It has not been analysed and is not published.

## Not tested

- Scenarios 9 and 10 with a second real model, and all the checks of scenario 1. Scenarios 2 to 8 ran with Gemini:
  [gemini.md](gemini.md#in-kit).
- A person at the keyboard and mouse: all input was scripted.
- The server stopping in the middle of an answer.
- A full Kit app with its own panels, larger stages, and frame times with the model on another GPU.
- That the objects of the stage were in view during the measurement: the camera was the default one, and the
  LM-Chat window covered the middle of the viewport.
