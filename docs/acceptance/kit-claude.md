# Kit frame time with Claude

Record of the frame-time runs of the LM-Chat window in Omniverse Kit with Claude, so that no local model used
the GPU that Kit renders with. Both runs with Claude are here. The earlier runs of the same day, with a local model
and with a scripted server, and what the extension does in Kit, are in [kit-lm-studio.md](kit-lm-studio.md).

- **Date:** 2026-12-22
- **Commit:** `5b080a2` (2.0.0), loaded from the extracted release ZIP
- **Kit:** SDK 107.3.7 (`107.3.7+production.285824.9f6d3f04.gl`)
- **Model:** `claude-haiku-5-5`, through the Anthropic API
- **System:** Windows 11, Intel Core i5-12600K, NVIDIA GeForce RTX 5060 Ti with about 14.1 of its 16 GB free
- **Window:** a real one of 1280x720, with the RTX viewport and vsync off
- **Stage:** a copy of `examples/stages/gemini_industrial_cell.usda`, unchanged after both runs
- **Input:** a script that called the window's own handlers. In each run Claude answered 12 turns: six answers of
  text, checked only for an error and for 100 words or more, and six approved moves of one prim, all correct. There
  were 18 requests and no provider error
- **Target:** 16.6 ms or less (60 frames per second) at the 95th percentile, in every phase, also in those
  without LM-Chat. [The rule](kit-claude/verdict-rule.md) was written before the first run with Claude and after some
  rehearsals with a scripted server, which are not published. In the longest one, on a busy PC, the viewport also
  missed the target during an edit, with and without LM-Chat and with and without the limit

## Result

**The target is not met in the viewport during an edit. At Kit's default limit, Kit alone misses it too.**

The verdict is that of run 2. In run 1 the PC was busy with other work, so the rule asked for a repeat.

| Setting | Kit's update loop | New frames in the viewport |
|---|---|---|
| Kit's default limit, 120 updates per second | **Pass** in every phase | **Fail** during an edit, with and without LM-Chat |
| The main loop's limit off | **Pass** in every phase | **Fail** during an edit through LM-Chat, by 0.08 ms; a plain edit passes |

Run 2, milliseconds: median / 95th percentile / maximum, three repetitions of each phase together.

| Phase | Update loop, limit 120 | Viewport, limit 120 | Update loop, limit off | Viewport, limit off |
|---|---|---|---|---|
| Idle, LM-Chat disabled | 8.7 / 9.3 / 10.8 | 8.7 / 9.3 / 18.7 | 1.6 / 2.5 / 4.0 | 8.7 / 10.4 / 15.8 |
| Idle, LM-Chat window open | 8.7 / 9.4 / 10.0 | 8.7 / 9.4 / 18.5 | 1.9 / 2.7 / 3.9 | 8.8 / 10.7 / 12.3 |
| Streaming | 8.7 / 9.3 / 11.5 | 8.7 / 9.3 / 17.9 | 2.0 / 2.9 / 11.1 | 8.8 / 10.8 / 17.2 |
| Plain edit, LM-Chat disabled | 8.7 / 9.7 / 11.7 | 9.1 / **18.1** / 26.8 | 1.6 / 2.6 / 11.3 | 11.6 / 16.2 / 31.7 |
| Edit through LM-Chat | 8.7 / 9.7 / 17.6 | 9.1 / **18.0** / 26.6 | 2.0 / 2.9 / 24.1 | 11.7 / **16.7** / 34.0 |

An edit is the second after it is applied or approved. On average the viewport drew 82 or 83 new frames per second in
the edit phases and 112 or 113 in the others. The average does not replace the target.

## Reading

- **At the default limit, LM-Chat does not change the viewport's 95th percentile during an edit:** 18.0 ms against
  18.1 ms for the same move made by a Kit command with LM-Chat disabled. About 36% of the frames took longer than
  16.6 ms in both.
- **LM-Chat does add single slow updates to an edit.** In run 2 the longest update was 17.6 ms, and 24.1 ms with the
  limit off, against 11.7 and 11.3 ms for a plain edit. Three updates in all went over 16.6 ms with LM-Chat, and none
  without it.
- **With the limit off,** an edit through LM-Chat was 0.3 ms slower in run 1 and 0.5 ms in run 2, at the viewport's 95th
  percentile. In run 2 the three repetitions gave 15.8, 16.4 and 18.8 ms, and the plain edits 16.1, 16.2 and 15.0 ms, so
  the difference is smaller than the spread.
- **Why Kit misses it at the default limit, most likely.** With the limit off, the median frame during an edit took
  about 12 ms. At 120 updates per second a frame that is not ready for one update waits for the next, so about a third of
  the frames took two updates of about 9 ms. In the unpublished rehearsals this lasted about 6 s after an edit.
- **Idle and streaming pass** once the renderer has settled. These phases start 5 s after the previous one, or 10 s after
  an edit. In the earlier runs most idle phases started sooner after an edit, and 10 of the 12 with a visible window
  missed the target.
- **LM-Chat's own cost** in the update loop, limit off, at the median: 0.3 ms with its window open and 0.4 ms while
  streaming.
- **Run 1, on a busy PC:** at the default limit, 18.0 ms for a plain edit and 18.2 ms through LM-Chat. With the limit
  off both passed, with 15.8 and 16.2 ms.

## Raw results

[`kit-claude/`](kit-claude) has, for each run, the full table (`.md`), the figures of every repetition (`.json`) and the
console output (`.log`). Local paths were replaced with `<work>`. The time of each single frame and the samples of the
PC's load are not published. The busy limits of the rule are 15% of the CPU and 5% of the GPU, used by anything but Kit
and the desktop compositor, which used 0% in both runs. In run 2 that load was 6% and 0.3% on average.

## Not tested

- Another machine, a larger stage, or a full Kit app with its own panels.
- Any code after `5b080a2`. The later fixes in 2.0.0 did not change the window or the agent loop. In the path measured
  here they changed the Anthropic adapter and its HTTP code, the approval text of an edit, and the rotation that the
  scene gateway passes to Kit's command.
- The scenarios of [kit-lm-studio.md](kit-lm-studio.md) with Claude: only answers and one kind of edit were run.
