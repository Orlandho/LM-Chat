# Rule for the 60 FPS verdict

Written 2026-12-22 14:19:15 -0500, before any run with Claude; the desktop compositor was set apart on 14:30:16, also before. Each report carries the SHA-256 of this file.

- **Setup.** LM-Chat from the release ZIP with Claude (claude-haiku-5-5) as the provider, no local model on the GPU, a real
  1280x720 Kit window with the RTX viewport, vsync off.
- **Phases.** Idle and a plain Kit edit with LM-Chat disabled; idle with its window open; streaming; an edit through LM-Chat.
  Three valid repetitions or more of each, in alternating order, at each of two settings: Kit's default limit (120 updates
  per second) and the main loop's limit off. Idle lasts 5 s, an edit is the second after it is applied or approved,
  streaming goes from the first text to the end of the turn.
- **Pause.** 10 s after an edit and 5 s before the other phases. Rehearsals showed that the renderer keeps working for
  about 6 s after an edit at these two settings. So "idle" is the settled state, and the edit phase is where an edit's cost counts.
- **Target.** The 95th percentile (nearest rank, rounded up) of the repetitions of a phase taken together is 16.6 ms or less.
  The measured value is compared, not the rounded one.
- **Verdict.** One for each setting and each signal (Kit's update loop, new frames in the viewport): four in all. Each is a pass
  only if every phase passes, those without LM-Chat included. The criterion is met at a setting only if both signals pass.
  All four are published, with every phase that fails. Average FPS is given next to them and does not replace them.
- **What is LM-Chat's.** Next to the verdict, each LM-Chat phase is compared with the same phase without it. This does
  not change the verdict.
- **Invalid repetitions.** A turn with a provider error, an edit that was not applied, or an answer under 100 words. They
  are listed, left out and repeated, up to 20 turns and 3 provider errors in all. No repetition is left out for its frame times.
- **Busy PC.** A phase is busy if everything but Kit and the desktop compositor (which draws Kit's own window; shown apart) uses more than 15 % of the total CPU or more than 5 % of the GPU, averaged
  over the repetitions of that phase at that setting. A run with a busy phase is a run on a busy PC: it is reported as such
  and repeated, at most twice. All runs are published. The verdict is that of the first run that is not busy;
  if there is none, all are given, marked as measured on a busy PC.
