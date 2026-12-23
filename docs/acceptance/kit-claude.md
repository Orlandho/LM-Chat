# Kit frame time with Claude

Record of the frame-time runs of the LM-Chat window in Omniverse Kit with Claude, so that no local model used
the GPU that Kit renders with. The earlier runs of the same day, with a local model and with a scripted server, and
what the extension does in Kit, are in [kit-lm-studio.md](kit-lm-studio.md).

**The figures are not published.** Section 8.9 of
[NVIDIA's software license](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/)
asks for NVIDIA's written permission before performance data about its software is disclosed. The maintainer keeps the
figures, the reports of each run and the full rule for the verdict. This page says in words what they show.

- **Date:** 2026-12-22
- **Commit:** `5b080a2` (2.0.0), loaded from the extracted release ZIP
- **Kit:** SDK 107.3.7 (`107.3.7+production.285824.9f6d3f04.gl`)
- **Model:** `claude-haiku-5-5`, through the Anthropic API
- **System:** Windows 11, Intel Core i5-12600K, NVIDIA GeForce RTX 5060 Ti
- **Window:** a real one of 1280x720, with the RTX viewport and vsync off
- **Stage:** a copy of `examples/stages/gemini_industrial_cell.usda`, unchanged after both runs
- **Input:** a script that called the window's own handlers. In each run Claude answered 12 turns: six answers of
  text, checked only for an error and for 100 words or more, and six approved moves of one prim, all correct. There
  were 18 requests and no provider error
- **Target:** 60 frames per second at the 95th percentile of the frame times, in every phase, also in those without
  LM-Chat

## Method

- **Phases:** idle and a plain Kit edit with LM-Chat disabled; idle with its window open; streaming; an edit through
  LM-Chat. Each was measured three times in alternating order, at Kit's default limit for its main loop and with that
  limit off.
- **Signals:** the time between two updates of Kit's main loop, and between two new frames of the viewport.
- **An edit** is the second after it is applied or approved. "Idle" is the settled state: each phase waited for the
  renderer to settle after the previous one.
- **The rule for the verdict** was written before the first run with Claude, and after some rehearsals with a scripted
  server. A setting passes only if every phase passes on both signals.
- **Two runs.** In run 1 the PC was busy with other work, so the rule asked for a repeat. The verdict is that of run 2.

## Result

**The target is not met in the viewport during an edit. At Kit's default limit, Kit alone misses it too.**

| Setting | Kit's update loop | New frames in the viewport |
|---|---|---|
| Kit's default limit | **Pass** in every phase | **Fail** during an edit, with and without LM-Chat |
| The main loop's limit off | **Pass** in every phase | **Fail** during an edit through LM-Chat, by a narrow margin; a plain edit passes |

- **At the default limit, LM-Chat does not make the viewport slower during an edit,** compared with the same move made
  by a Kit command with LM-Chat disabled.
- **LM-Chat does add single slow updates to an edit.** They are few, and do not change the verdict of the update loop.
- **With the limit off,** an edit through LM-Chat was slightly slower than a plain one in both runs. In run 2 the
  difference was smaller than the spread between repetitions.
- **Idle and streaming pass** once the renderer has settled after an edit.
- **LM-Chat's own cost** in the update loop is small, with its window open and while streaming.
- **Run 1, on a busy PC,** gave the same verdict at the default limit. With the limit off, both edits passed.

## Not tested

- Another machine, a larger stage, or a full Kit app with its own panels.
- Any code after `5b080a2`. The later fixes in 2.0.0 did not change the window or the agent loop. In the path measured
  here they changed the Anthropic adapter and its HTTP code, the approval text of an edit, and the rotation that the
  scene gateway passes to Kit's command.
- The scenarios of [kit-lm-studio.md](kit-lm-studio.md) with Claude: only answers and one kind of edit were run.
