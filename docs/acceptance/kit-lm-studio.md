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
- **Raw results:** [`kit-lm-studio/`](kit-lm-studio) has the JSON and the console output of every run, and a
  screenshot of scenario 11, whole (`window.png`) and cropped to LM-Chat's window. Local paths in the output were
  replaced with `<work>` and `<repo>`. The frame rate that Kit shows in `window.png` is not one of the measurements

## Result

- **The extension did what it should in scenarios 1 to 10.** The log has no errors.
- **The model passed each scenario at the first attempt,** so none was repeated. One attempt each shows
  that the path works, not how often.
- **Frame time (11):** Kit's update loop stayed under 16.6 ms at the 95th percentile in every phase. At Kit's
  default limit, the viewport did not during an edit, with or without LM-Chat, nor in 10 of the 12 idle phases with a
  visible window. With gemma running, an edit through LM-Chat was slower than a plain edit; without a model it was
  about the same.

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
| 11 | Frame time against 16.6 ms | – | At the 95th percentile, default limit. Update loop: **pass**. Viewport: **pass** while streaming, **fail** during an edit, **not steady** when idle (passed in 2 of 12 phases with a visible window) |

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
[kit-claude.md](kit-claude.md).

There were three runs with a viewport: a rehearsal with a scripted server and no visible window, the run with gemma,
and a second run of the edits without a model. The last two had a visible window.

The time between two updates of Kit's main loop, and between two new frames of the viewport. Kit renders the
viewport asynchronously, so the two can differ. Target: 16.6 ms (60 frames per second).

- **Window:** a real window of 1280x720, not minimised, on a 240 Hz display, with the RTX real-time renderer at
  1280x720 (DLSS setting `execMode` 3) and the stage open. Kit's log shows no errors.
- **Limiter:** vsync was off. By default Kit limits its main loop to 120 updates per second (8.3 ms), which hides
  smaller costs, so everything was measured again with that limit off.
- **Load:** the model ran on the same GPU, and the PC was in use for other work.
- **Phases:** idle phases last 5 s. "Edit" is the second after Approve. "Plain edit" is the same move as a Kit
  command, with LM-Chat disabled. Two edits of each kind; both figures are given.

### With a window and a viewport, Kit's default limit

Milliseconds: median / 95th percentile / maximum.

| Phase | Update loop | Viewport |
|---|---|---|
| Idle, LM-Chat disabled | 8.7 / 9.3 / 9.8 | 8.7 / 9.4 / 18.3 |
| Plain edit, LM-Chat disabled | 8.6 / 9.7 / 11.3 and 8.6 / 9.7 / 9.8 | 9.0 / 18.3 / 34.8 and 8.8 / 18.0 / 18.4 |
| Idle, LM-Chat window closed | 8.6 / 9.6 / 10.2 | 9.0 / 17.8 / 18.5 |
| Idle, LM-Chat window open | 8.7 / 9.3 / 9.8 | 8.7 / 9.3 / 17.8 |
| Streaming | 8.7 / 9.4 / 12.4 | 8.7 / 9.4 / 18.4 |
| Edit through LM-Chat | 8.7 / 9.8 / 10.2 and 8.8 / 9.8 / 11.8 | 17.1 / 18.1 / 26.1 and 17.2 / 18.5 / 27.2 |

### The same, limit off

| Phase | Update loop | Viewport |
|---|---|---|
| Idle, LM-Chat disabled | 1.6 / 2.7 / 9.8 | 11.7 / 13.3 / 17.5 |
| Plain edit, LM-Chat disabled | 1.6 / 2.6 / 9.5 and 1.6 / 2.8 / 4.2 | 11.7 / 13.1 / 18.7 and 11.8 / 13.2 / 14.0 |
| Idle, LM-Chat window closed | 1.6 / 2.7 / 6.2 | 11.7 / 13.2 / 15.5 |
| Idle, LM-Chat window open | 1.8 / 2.6 / 4.5 | 9.1 / 11.8 / 13.8 |
| Streaming | 2.2 / 3.0 / 9.7 | 8.9 / 11.9 / 14.8 |
| Edit through LM-Chat | 2.0 / 10.6 / 14.0 and 2.0 / 3.0 / 9.3 | 14.6 / 25.5 / 32.0 and 13.4 / 19.2 / 30.3 |

### Rehearsal with a scripted server

Before the run with gemma, with the same viewport and settings but no visible window (`--no-window`). No model
answered; gemma was loaded but not in use. At Kit's default limit:

| Phase | Viewport |
|---|---|
| Idle, three phases | 95th percentile between 9.2 and 9.3 |
| Edit through LM-Chat | 9.1 / 17.9 / 26.7 and 8.8 / 17.8 / 20.8 |

### Edits again, without a model

The same window and settings on the same day, with no model loaded and a scripted server in place of gemma. Each kind
of edit was made three times in alternating order, 5 s or more apart. Each line is one measurement.

Kit's default limit:

| Phase | Update loop | Viewport |
|---|---|---|
| Edit through LM-Chat | 8.7 / 9.8 / 20.2<br>8.7 / 9.7 / 11.8<br>8.7 / 9.7 / 13.3 | 11.7 / 19.5 / 35.5<br>9.0 / 17.9 / 18.3<br>8.8 / 17.8 / 18.4 |
| Plain edit, LM-Chat window open | 8.6 / 9.7 / 10.1<br>8.7 / 9.8 / 11.9<br>8.7 / 9.4 / 9.8 | 9.1 / 17.9 / 18.3<br>9.2 / 17.9 / 20.3<br>8.9 / 17.7 / 18.2 |
| Plain edit, LM-Chat disabled | 8.6 / 9.7 / 10.4<br>8.6 / 9.8 / 10.4<br>8.6 / 9.4 / 11.8 | 8.7 / 17.9 / 18.7<br>9.0 / 17.9 / 18.3<br>8.8 / 17.7 / 18.4 |
| Idle before each edit, in time order | 8.7 / 9.4 / 9.9<br>8.7 / 9.4 / 18.0<br>8.6 / 9.4 / 10.4<br>8.6 / 9.7 / 11.4<br>8.6 / 9.7 / 10.2<br>8.7 / 9.6 / 10.1<br>8.7 / 9.7 / 12.9<br>8.7 / 9.3 / 9.8<br>8.6 / 10.2 / 23.0 | 8.7 / 17.5 / 18.4<br>8.9 / 17.9 / 26.5<br>8.7 / 17.8 / 18.6<br>9.1 / 17.9 / 18.7<br>9.2 / 18.0 / 18.4<br>9.0 / 17.9 / 18.7<br>8.9 / 18.0 / 19.9<br>8.9 / 17.8 / 18.0<br>8.8 / 18.6 / 26.2 |

Limit off:

| Phase | Update loop | Viewport |
|---|---|---|
| Edit through LM-Chat | 2.0 / 3.7 / 14.2<br>2.0 / 4.0 / 11.8<br>2.0 / 3.9 / 20.4 | 11.8 / 14.5 / 25.0<br>11.4 / 14.9 / 29.4<br>11.7 / 14.0 / 28.7 |
| Plain edit, LM-Chat window open | 2.0 / 3.2 / 9.7<br>2.0 / 9.3 / 11.4<br>2.0 / 9.1 / 10.5 | 12.1 / 16.6 / 19.9<br>13.0 / 20.1 / 27.9<br>11.5 / 15.5 / 20.4 |
| Plain edit, LM-Chat disabled | 1.8 / 3.4 / 11.0<br>1.6 / 3.4 / 11.3<br>1.6 / 6.3 / 18.8 | 11.5 / 15.5 / 19.8<br>14.0 / 19.6 / 24.3<br>11.7 / 35.6 / 51.4 |
| Idle before each edit, in time order | 1.9 / 4.3 / 14.6<br>1.9 / 7.2 / 12.2<br>1.7 / 3.4 / 35.6<br>1.8 / 5.9 / 23.0<br>1.8 / 3.9 / 18.1<br>2.0 / 8.2 / 11.0<br>2.0 / 7.2 / 19.2<br>1.6 / 2.8 / 12.8<br>1.8 / 8.1 / 12.1 | 11.5 / 18.5 / 23.6<br>11.4 / 13.3 / 21.1<br>11.8 / 19.9 / 36.8<br>12.5 / 19.9 / 47.5<br>11.7 / 15.7 / 28.6<br>11.7 / 13.0 / 20.0<br>11.7 / 18.4 / 27.4<br>11.7 / 14.2 / 24.0<br>11.6 / 16.5 / 21.1 |

### Without a window or a viewport

Update loop only.

| Phase | Default limit | Limit off |
|---|---|---|
| Idle, LM-Chat disabled | 8.7 / 9.4 / 9.8 | 1.5 / 2.0 / 2.6 |
| Idle, LM-Chat window closed | 8.7 / 9.3 / 9.7 | 1.5 / 2.0 / 2.5 |
| Idle, LM-Chat window open | 8.7 / 9.3 / 9.9 | 1.5 / 2.0 / 2.5 |
| Streaming | 8.7 / 9.3 / 9.6 | 1.5 / 2.2 / 7.6 |
| Edit through LM-Chat | 8.7 / 9.3 / 14.0 and 8.7 / 9.3 / 16.3 | 1.5 / 2.1 / 8.3 and 1.5 / 2.1 / 8.1 |

### Reading

- **Cost of LM-Chat in the update loop,** limit off, with a window: about 0.2 ms at the median with its window
  open and 0.6 ms while streaming.
- **One slow update.** Without a window and with the limit off, one update of 17.5 ms fell in a streaming turn,
  before the answer's first text, so it is not in the streaming row. In the second run with a
  window, a few single updates also went over it, up to 35.6 ms, most of them idle.
- **Edits.** With gemma, the viewport's median during an edit through LM-Chat was about twice that of a plain edit
  (17.1 and 17.2 against 9.0 and 8.8 ms). Without a model it was 11.7, 9.0 and 8.8 against 8.7, 9.0 and 8.8, and with
  the limit off LM-Chat's edits were no slower than plain ones. With gemma and the limit off, the
  medians were 14.6 and 13.4 ms against 11.7 and 11.8, 14% to 26% more: at the default limit, waiting for the next
  update makes the difference look larger. This suggests that the extra time comes from the model working during the
  edit. It was not isolated: no plain edit was measured while gemma was answering, GPU and CPU use were not measured,
  and streaming alone did not slow the viewport.
- **What remains without LM-Chat.** At the default limit every kind of edit misses 16.6 ms at the 95th percentile. The
  values near 17.5 ms are two updates of 8.7 ms: a frame that is not ready for one update waits for the next.
- **Idle is not a steady pass.** At the default limit and the 95th percentile, all three idle phases of the
  rehearsal, without a visible window, passed. With one, two of three passed in the run with gemma, and none of nine
  in the run without a model: 17.5 to 18.0 ms with LM-Chat's window open and 17.8 to 18.6 ms with LM-Chat disabled.
  Those nine last 2 s, and all but the first follow an edit.
- **"Window closed" is slower than "window open" in the viewport** because it was measured right after an edit,
  and rendering stays slower for some seconds after one. It is not a gain from opening the window.
- **Other turns.** All eight edit turns of this scenario and its four streaming turns ended well; in one of them the
  model made an extra tool call.
- **Profiler.** A CPU capture was taken in the run without a window, so its figures may include the cost of the
  profiler. The capture has not been analysed and is not published.

## Not tested

- Scenarios 1 to 10 with a second real model or provider. Gemini: there is no valid key.
- A person at the keyboard and mouse: all input was scripted.
- The server stopping in the middle of an answer.
- A full Kit app with its own panels, larger stages, and frame times with the model on another GPU.
- That the objects of the stage were in view during the measurement: the camera was the default one, and the
  LM-Chat window covered the middle of the viewport.
