# Frame time: claude, tag claude2

- Provider: Anthropic API, claude-haiku-5-5. Window: real, 1280x720. Pause before each phase: 5.0 s, after an edit 10.0 s
- Turns 12, requests seen 18, provider errors 0, stopped early: no, errors in Kit's log: 0
- Before: {'free_gpu_mib': 14150, 'models_loaded_in_lm_studio': None}. After: {'free_gpu_mib': 14149, 'models_loaded_in_lm_studio': None}
- Rule for the verdict, SHA-256: b3deaa25bbb187f512443bce4cf1d71b348e891c24f1499989c412fb0b659c44

ms: p50 / p95 / max; share of frames over 16.6 ms; average FPS (frames divided by seconds). Clock and load are means of the samples in the phase.

| Limit | Phase | Loop ms | over | FPS | Viewport ms | over | FPS | GPU MHz | CPU Kit / others % | GPU Kit / others / desktop % | PC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 120 | idle, LM-Chat disabled, 1 | 8.7 / 9.3 / 9.6 | 0.0 % | 114 | 8.7 / 9.3 / 9.6 | 0.0 % | 114 | 1419 | 12 / 6 | 11 / 0 / 0 | quiet |
| 120 | idle, LM-Chat disabled, 2 | 8.8 / 9.3 / 10.8 | 0.0 % | 113 | 8.8 / 9.3 / 18.7 | 0.9 % | 112 | 1472 | 6 / 5 | 11 / 0 / 0 | quiet |
| 120 | idle, LM-Chat disabled, 3 | 8.7 / 9.3 / 10.1 | 0.0 % | 113 | 8.7 / 9.3 / 10.0 | 0.0 % | 113 | 1432 | 4 / 7 | 11 / 0 / 0 | quiet |
| 120 | **idle, LM-Chat disabled, pooled (3)** | 8.7 / 9.3 / 10.8 | 0.0 % | 113 | 8.7 / 9.3 / 18.7 | 0.3 % | 113 | 1441 | 7 / 6 | 11 / 0 / 0 | quiet |
| 120 | plain edit, LM-Chat disabled, 1 | 8.7 / 9.7 / 11.7 | 0.0 % | 113 | 9.1 / 18.2 / 26.2 | 38.8 % | 80 | 2527 | 16 / 5 | 99 / 0 / 0 | quiet |
| 120 | plain edit, LM-Chat disabled, 2 | 8.7 / 9.6 / 9.8 | 0.0 % | 114 | 9.1 / 17.9 / 25.9 | 33.3 % | 84 | 2111 | 7 / 6 | 95 / 0 / 0 | quiet |
| 120 | plain edit, LM-Chat disabled, 3 | 8.7 / 9.6 / 10.0 | 0.0 % | 114 | 8.9 / 17.9 / 26.8 | 36.6 % | 82 | 2257 | 9 / 6 | 98 / 0 / 0 | quiet |
| 120 | **plain edit, LM-Chat disabled, pooled (3)** | 8.7 / 9.7 / 11.7 | 0.0 % | 114 | 9.1 / 18.1 / 26.8 | 36.2 % | 82 | 2298 | 11 / 5 | 97 / 0 / 0 | quiet |
| 120 | idle, LM-Chat window open, 1 | 8.7 / 9.4 / 10.0 | 0.0 % | 113 | 8.7 / 9.4 / 10.0 | 0.0 % | 113 | 1458 | 8 / 6 | 11 / 0 / 0 | quiet |
| 120 | idle, LM-Chat window open, 2 | 8.7 / 9.4 / 9.8 | 0.0 % | 114 | 8.7 / 9.5 / 18.5 | 4.4 % | 109 | 1439 | 5 / 6 | 11 / 0 / 0 | quiet |
| 120 | idle, LM-Chat window open, 3 | 8.7 / 9.3 / 9.6 | 0.0 % | 113 | 8.7 / 9.3 / 9.6 | 0.0 % | 113 | 1469 | 6 / 5 | 11 / 0 / 0 | quiet |
| 120 | **idle, LM-Chat window open, pooled (3)** | 8.7 / 9.4 / 10.0 | 0.0 % | 113 | 8.7 / 9.4 / 18.5 | 1.4 % | 112 | 1456 | 6 / 6 | 11 / 0 / 0 | quiet |
| 120 | streaming, 1 | 8.8 / 9.3 / 10.7 | 0.0 % | 113 | 8.7 / 9.3 / 10.7 | 0.0 % | 113 | 1430 | 5 / 6 | 11 / 0 / 0 | quiet |
| 120 | streaming, 2 | 8.7 / 9.3 / 10.7 | 0.0 % | 114 | 8.7 / 9.3 / 10.7 | 0.0 % | 114 | 1488 | 7 / 7 | 11 / 0 / 0 | quiet |
| 120 | streaming, 3 | 8.7 / 9.3 / 11.5 | 0.0 % | 113 | 8.7 / 9.3 / 17.9 | 1.8 % | 111 | 1447 | 5 / 5 | 11 / 0 / 0 | quiet |
| 120 | **streaming, pooled (3)** | 8.7 / 9.3 / 11.5 | 0.0 % | 113 | 8.7 / 9.3 / 17.9 | 0.7 % | 113 | 1457 | 6 / 6 | 11 / 0 / 0 | quiet |
| 120 | edit through LM-Chat, 1 | 8.7 / 9.6 / 10.9 | 0.0 % | 113 | 9.1 / 18.0 / 25.9 | 32.1 % | 84 | 2122 | 15 / 4 | 100 / 0 / 0 | quiet |
| 120 | edit through LM-Chat, 2 | 8.7 / 9.7 / 17.2 | 0.9 % | 113 | 9.1 / 17.9 / 25.9 | 37.8 % | 82 | 2232 | 5 / 6 | 91 / 1 / 0 | quiet |
| 120 | edit through LM-Chat, 3 | 8.6 / 9.7 / 17.6 | 0.9 % | 113 | 9.0 / 18.0 / 26.6 | 37.8 % | 82 | 2335 | 8 / 5 | 89 / 1 / 0 | quiet |
| 120 | **edit through LM-Chat, pooled (3)** | 8.7 / 9.7 / 17.6 | 0.6 % | 113 | 9.1 / 18.0 / 26.6 | 35.9 % | 83 | 2243 | 9 / 5 | 92 / 1 / 0 | quiet |
| off | idle, LM-Chat disabled, 1 | 1.6 / 2.5 / 3.2 | 0.0 % | 565 | 8.7 / 10.3 / 12.1 | 0.0 % | 113 | 1316 | 8 / 5 | 11 / 0 / 0 | quiet |
| off | idle, LM-Chat disabled, 2 | 1.6 / 2.5 / 4.0 | 0.0 % | 559 | 8.7 / 10.6 / 15.8 | 0.0 % | 113 | 1347 | 7 / 6 | 11 / 0 / 0 | quiet |
| off | idle, LM-Chat disabled, 3 | 1.6 / 2.4 / 3.2 | 0.0 % | 568 | 8.7 / 10.3 / 11.8 | 0.0 % | 113 | 1399 | 6 / 5 | 10 / 0 / 0 | quiet |
| off | **idle, LM-Chat disabled, pooled (3)** | 1.6 / 2.5 / 4.0 | 0.0 % | 564 | 8.7 / 10.4 / 15.8 | 0.0 % | 113 | 1354 | 7 / 6 | 11 / 0 / 0 | quiet |
| off | plain edit, LM-Chat disabled, 1 | 1.6 / 2.6 / 8.5 | 0.0 % | 543 | 11.6 / 16.1 / 23.7 | 4.9 % | 82 | 2222 | 11 / 8 | 86 / 1 / 0 | quiet |
| off | plain edit, LM-Chat disabled, 2 | 1.6 / 2.5 / 11.3 | 0.0 % | 550 | 11.7 / 16.2 / 31.7 | 4.9 % | 82 | 1997 | 7 / 6 | 86 / 1 / 0 | quiet |
| off | plain edit, LM-Chat disabled, 3 | 1.6 / 2.6 / 8.3 | 0.0 % | 548 | 11.6 / 15.0 / 28.1 | 3.6 % | 84 | 2017 | 14 / 11 | 97 / 0 / 0 | quiet |
| off | **plain edit, LM-Chat disabled, pooled (3)** | 1.6 / 2.6 / 11.3 | 0.0 % | 547 | 11.6 / 16.2 / 31.7 | 4.4 % | 83 | 2086 | 10 / 8 | 89 / 1 / 0 | quiet |
| off | idle, LM-Chat window open, 1 | 2.0 / 2.8 / 3.9 | 0.0 % | 501 | 8.8 / 10.7 / 12.2 | 0.0 % | 114 | 2496 | 6 / 11 | 9 / 1 / 0 | quiet |
| off | idle, LM-Chat window open, 2 | 1.9 / 2.6 / 3.6 | 0.0 % | 526 | 8.8 / 10.7 / 11.7 | 0.0 % | 113 | 1357 | 7 / 6 | 11 / 0 / 0 | quiet |
| off | idle, LM-Chat window open, 3 | 1.9 / 2.6 / 3.4 | 0.0 % | 526 | 8.7 / 10.7 / 12.3 | 0.0 % | 114 | 1368 | 6 / 6 | 11 / 0 / 0 | quiet |
| off | **idle, LM-Chat window open, pooled (3)** | 1.9 / 2.7 / 3.9 | 0.0 % | 518 | 8.8 / 10.7 / 12.3 | 0.0 % | 113 | 1741 | 6 / 7 | 10 / 1 / 0 | quiet |
| off | streaming, 1 | 2.1 / 3.0 / 11.1 | 0.0 % | 468 | 8.9 / 10.7 / 17.2 | 0.4 % | 113 | 1423 | 8 / 11 | 11 / 0 / 0 | quiet |
| off | streaming, 2 | 2.0 / 2.9 / 10.3 | 0.0 % | 476 | 8.8 / 10.8 / 11.9 | 0.0 % | 113 | 1346 | 7 / 7 | 11 / 0 / 0 | quiet |
| off | streaming, 3 | 2.0 / 2.9 / 9.3 | 0.0 % | 481 | 8.7 / 11.0 / 12.2 | 0.0 % | 113 | 1360 | 7 / 6 | 11 / 0 / 0 | quiet |
| off | **streaming, pooled (3)** | 2.0 / 2.9 / 11.1 | 0.0 % | 475 | 8.8 / 10.8 / 17.2 | 0.1 % | 113 | 1379 | 7 / 8 | 11 / 0 / 0 | quiet |
| off | edit through LM-Chat, 1 | 1.9 / 3.0 / 10.4 | 0.0 % | 495 | 11.6 / 15.8 / 34.0 | 4.9 % | 82 | 2047 | 9 / 6 | 91 / 1 / 0 | quiet |
| off | edit through LM-Chat, 2 | 1.9 / 2.8 / 13.8 | 0.0 % | 490 | 11.6 / 16.4 / 27.5 | 4.9 % | 82 | 2062 | 11 / 5 | 94 / 0 / 0 | quiet |
| off | edit through LM-Chat, 3 | 2.0 / 2.9 / 24.1 | 0.2 % | 468 | 11.8 / 18.8 / 30.2 | 6.1 % | 82 | 2794 | 9 / 8 | 93 / 0 / 0 | quiet |
| off | **edit through LM-Chat, pooled (3)** | 2.0 / 2.9 / 24.1 | 0.1 % | 484 | 11.7 / 16.7 / 34.0 | 5.3 % | 82 | 2265 | 10 / 6 | 93 / 1 / 0 | quiet |

## Verdict by the rule

PC during the run: not busy

- Limit 120, Update loop: PASS, worst p95 9.67 ms (edit through LM-Chat)
- Limit 120, Viewport: FAIL: plain edit, LM-Chat disabled (18.12 ms), edit through LM-Chat (17.96 ms)
- Limit off, Update loop: PASS, worst p95 2.94 ms (streaming)
- Limit off, Viewport: FAIL: edit through LM-Chat (16.68 ms)

Repetitions not valid and left out: 0

Load of everything but Kit, before Kit: CPU 8.1 % (of it Docker and WSL 0.1 %), GPU 0.7 %, desktop compositor 0.0 %

Load of everything but Kit, in the phases: CPU 6.4 % (of it Docker and WSL 0.1 %), GPU 0.3 %, desktop compositor 0.0 %

Cost of the sampling: 0.1 % of the CPU

Samples: 690; Kit window seen in 663, minimised in 0. Others' CPU: mean 7 %, max 52 %.
