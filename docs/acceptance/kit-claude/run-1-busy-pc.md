# Frame time: claude, tag claude1

- Provider: Anthropic API, claude-haiku-5-5. Window: real, 1280x720. Pause before each phase: 5.0 s, after an edit 10.0 s
- Turns 12, requests seen 18, provider errors 0, stopped early: no, errors in Kit's log: 0
- Before: {'free_gpu_mib': 14082, 'models_loaded_in_lm_studio': None}. After: {'free_gpu_mib': 14100, 'models_loaded_in_lm_studio': None}
- Rule for the verdict, SHA-256: b3deaa25bbb187f512443bce4cf1d71b348e891c24f1499989c412fb0b659c44

ms: p50 / p95 / max; share of frames over 16.6 ms; average FPS (frames divided by seconds). Clock and load are means of the samples in the phase.

| Limit | Phase | Loop ms | over | FPS | Viewport ms | over | FPS | GPU MHz | CPU Kit / others % | GPU Kit / others / desktop % | PC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 120 | idle, LM-Chat disabled, 1 | 8.7 / 9.3 / 10.0 | 0.0 % | 114 | 8.7 / 9.2 / 9.7 | 0.0 % | 114 | 1486 | 14 / 30 | 11 / 0 / 0 | BUSY |
| 120 | idle, LM-Chat disabled, 2 | 8.7 / 9.4 / 12.1 | 0.0 % | 114 | 8.7 / 9.4 / 18.3 | 1.1 % | 113 | 1475 | 7 / 11 | 11 / 0 / 0 | quiet |
| 120 | idle, LM-Chat disabled, 3 | 8.7 / 9.3 / 9.7 | 0.0 % | 114 | 8.7 / 9.3 / 17.4 | 0.9 % | 113 | 1477 | 5 / 14 | 11 / 0 / 0 | quiet |
| 120 | **idle, LM-Chat disabled, pooled (3)** | 8.7 / 9.3 / 12.1 | 0.0 % | 114 | 8.7 / 9.3 / 18.3 | 0.6 % | 114 | 1479 | 8 / 18 | 11 / 0 / 0 | BUSY |
| 120 | plain edit, LM-Chat disabled, 1 | 8.6 / 9.7 / 10.8 | 0.0 % | 114 | 8.8 / 17.9 / 34.4 | 38.3 % | 81 | 2111 | 16 / 21 | 94 / 2 / 0 | BUSY |
| 120 | plain edit, LM-Chat disabled, 2 | 8.6 / 9.7 / 13.9 | 0.0 % | 114 | 8.8 / 18.2 / 34.5 | 33.7 % | 83 | 2100 | 10 / 8 | 96 / 0 / 0 | quiet |
| 120 | plain edit, LM-Chat disabled, 3 | 8.6 / 9.7 / 12.0 | 0.0 % | 114 | 8.8 / 17.9 / 26.9 | 34.5 % | 84 | 2774 | 10 / 6 | 95 / 0 / 0 | quiet |
| 120 | **plain edit, LM-Chat disabled, pooled (3)** | 8.6 / 9.7 / 13.9 | 0.0 % | 114 | 8.8 / 18.0 / 34.5 | 35.5 % | 83 | 2328 | 12 / 12 | 95 / 1 / 0 | quiet |
| 120 | idle, LM-Chat window open, 1 | 8.6 / 9.2 / 9.6 | 0.0 % | 116 | 8.6 / 9.2 / 9.6 | 0.0 % | 116 | 1402 | 13 / 32 | 11 / 0 / 0 | BUSY |
| 120 | idle, LM-Chat window open, 2 | 8.7 / 9.3 / 10.9 | 0.0 % | 114 | 8.7 / 9.3 / 17.3 | 0.4 % | 114 | 1494 | 7 / 15 | 11 / 0 / 0 | quiet |
| 120 | idle, LM-Chat window open, 3 | 8.6 / 9.2 / 9.5 | 0.0 % | 115 | 8.6 / 9.2 / 9.5 | 0.0 % | 115 | 1489 | 6 / 24 | 11 / 0 / 0 | BUSY |
| 120 | **idle, LM-Chat window open, pooled (3)** | 8.6 / 9.2 / 10.9 | 0.0 % | 115 | 8.6 / 9.2 / 17.3 | 0.1 % | 115 | 1462 | 8 / 24 | 11 / 0 / 0 | BUSY |
| 120 | streaming, 1 | 8.6 / 9.3 / 14.0 | 0.0 % | 115 | 8.6 / 9.2 / 14.0 | 0.0 % | 115 | 1447 | 14 / 28 | 11 / 0 / 0 | BUSY |
| 120 | streaming, 2 | 8.7 / 9.3 / 10.8 | 0.0 % | 114 | 8.7 / 9.3 / 10.8 | 0.0 % | 114 | 1494 | 6 / 15 | 11 / 0 / 0 | BUSY |
| 120 | streaming, 3 | 8.6 / 9.3 / 10.8 | 0.0 % | 114 | 8.6 / 9.3 / 10.8 | 0.0 % | 114 | 1458 | 7 / 23 | 11 / 0 / 0 | BUSY |
| 120 | **streaming, pooled (3)** | 8.7 / 9.3 / 14.0 | 0.0 % | 114 | 8.6 / 9.3 / 14.0 | 0.0 % | 114 | 1464 | 9 / 22 | 11 / 0 / 0 | BUSY |
| 120 | edit through LM-Chat, 1 | 8.8 / 9.9 / 11.4 | 0.0 % | 113 | 9.2 / 18.1 / 26.2 | 33.7 % | 83 | 2576 | 19 / 27 | 100 / 0 / 0 | BUSY |
| 120 | edit through LM-Chat, 2 | 8.6 / 9.7 / 16.4 | 0.0 % | 114 | 8.8 / 18.0 / 25.8 | 38.3 % | 81 | 2108 | 7 / 22 | 96 / 2 / 0 | BUSY |
| 120 | edit through LM-Chat, 3 | 8.6 / 9.7 / 16.8 | 0.9 % | 113 | 9.0 / 18.2 / 30.1 | 40.0 % | 80 | 1998 | 9 / 15 | 100 / 0 / 0 | quiet |
| 120 | **edit through LM-Chat, pooled (3)** | 8.6 / 9.8 / 16.8 | 0.3 % | 113 | 9.1 / 18.2 / 30.1 | 37.3 % | 81 | 2227 | 12 / 21 | 99 / 1 / 0 | BUSY |
| off | idle, LM-Chat disabled, 1 | 1.9 / 2.6 / 3.2 | 0.0 % | 516 | 8.7 / 10.6 / 12.1 | 0.0 % | 115 | 1387 | 7 / 18 | 11 / 0 / 0 | BUSY |
| off | idle, LM-Chat disabled, 2 | 2.0 / 2.7 / 3.5 | 0.0 % | 500 | 8.7 / 10.3 / 11.7 | 0.0 % | 114 | 1385 | 8 / 17 | 11 / 0 / 0 | BUSY |
| off | idle, LM-Chat disabled, 3 | 1.9 / 2.6 / 4.3 | 0.0 % | 529 | 8.7 / 10.6 / 11.9 | 0.0 % | 114 | 1383 | 7 / 10 | 10 / 0 / 0 | quiet |
| off | **idle, LM-Chat disabled, pooled (3)** | 1.9 / 2.6 / 4.3 | 0.0 % | 515 | 8.7 / 10.5 / 12.1 | 0.0 % | 114 | 1385 | 7 / 15 | 11 / 0 / 0 | quiet |
| off | plain edit, LM-Chat disabled, 1 | 2.0 / 3.2 / 10.1 | 0.0 % | 448 | 11.6 / 15.8 / 31.7 | 3.6 % | 83 | 2782 | 11 / 19 | 98 / 1 / 0 | BUSY |
| off | plain edit, LM-Chat disabled, 2 | 1.7 / 2.8 / 11.0 | 0.0 % | 516 | 11.7 / 17.3 / 31.0 | 6.1 % | 82 | 2302 | 12 / 16 | 85 / 1 / 0 | BUSY |
| off | plain edit, LM-Chat disabled, 3 | 1.6 / 2.5 / 9.9 | 0.0 % | 550 | 11.6 / 15.7 / 33.1 | 2.4 % | 84 | 2138 | 8 / 7 | 93 / 0 / 0 | quiet |
| off | **plain edit, LM-Chat disabled, pooled (3)** | 1.8 / 2.9 / 11.0 | 0.0 % | 505 | 11.6 / 15.8 / 33.1 | 4.0 % | 83 | 2392 | 11 / 14 | 91 / 1 / 0 | quiet |
| off | idle, LM-Chat window open, 1 | 2.4 / 3.1 / 3.8 | 0.0 % | 423 | 9.0 / 10.2 / 13.3 | 0.0 % | 114 | 1424 | 8 / 29 | 11 / 0 / 0 | BUSY |
| off | idle, LM-Chat window open, 2 | 2.3 / 3.1 / 3.8 | 0.0 % | 432 | 9.0 / 10.1 / 11.6 | 0.0 % | 115 | 1431 | 7 / 27 | 11 / 0 / 0 | BUSY |
| off | idle, LM-Chat window open, 3 | 1.9 / 2.8 / 3.5 | 0.0 % | 506 | 8.8 / 10.6 / 12.1 | 0.0 % | 114 | 1332 | 7 / 6 | 11 / 0 / 0 | quiet |
| off | **idle, LM-Chat window open, pooled (3)** | 2.1 / 3.0 / 3.8 | 0.0 % | 454 | 9.0 / 10.3 / 13.3 | 0.0 % | 114 | 1395 | 7 / 21 | 11 / 0 / 0 | BUSY |
| off | streaming, 1 | 2.6 / 3.6 / 11.5 | 0.0 % | 381 | 8.7 / 10.6 / 13.3 | 0.0 % | 114 | 1476 | 8 / 46 | 11 / 0 / 0 | BUSY |
| off | streaming, 2 | 2.3 / 3.1 / 10.6 | 0.0 % | 429 | 8.8 / 10.5 / 15.4 | 0.0 % | 114 | 1391 | 8 / 19 | 11 / 0 / 0 | BUSY |
| off | streaming, 3 | 2.1 / 3.1 / 10.2 | 0.0 % | 450 | 8.8 / 10.5 / 12.7 | 0.0 % | 114 | 1480 | 9 / 12 | 11 / 0 / 0 | quiet |
| off | **streaming, pooled (3)** | 2.4 / 3.3 / 11.5 | 0.0 % | 418 | 8.8 / 10.5 / 15.4 | 0.0 % | 114 | 1446 | 8 / 27 | 11 / 0 / 0 | BUSY |
| off | edit through LM-Chat, 1 | 2.1 / 3.2 / 9.7 | 0.0 % | 427 | 11.9 / 16.2 / 25.8 | 4.9 % | 81 | 2216 | 12 / 15 | 100 / 0 / 0 | BUSY |
| off | edit through LM-Chat, 2 | 2.2 / 3.2 / 13.2 | 0.0 % | 415 | 11.6 / 15.0 / 29.1 | 2.4 % | 84 | 2108 | 12 / 16 | 99 / 0 / 0 | BUSY |
| off | edit through LM-Chat, 3 | 2.0 / 3.2 / 12.6 | 0.0 % | 462 | 11.4 / 15.3 / 26.8 | 4.8 % | 83 | 2324 | 12 / 6 | 100 / 1 / 0 | quiet |
| off | **edit through LM-Chat, pooled (3)** | 2.1 / 3.2 / 13.2 | 0.0 % | 435 | 11.7 / 16.2 / 29.1 | 4.0 % | 83 | 2216 | 12 / 13 | 100 / 0 / 0 | quiet |

## Verdict by the rule

PC during the run: BUSY in: 120, idle, LM-Chat disabled; 120, idle, LM-Chat window open; 120, streaming; 120, edit through LM-Chat; off, idle, LM-Chat window open; off, streaming

- Limit 120, Update loop: PASS, worst p95 9.75 ms (edit through LM-Chat)
- Limit 120, Viewport: FAIL: plain edit, LM-Chat disabled (18.02 ms), edit through LM-Chat (18.22 ms)
- Limit off, Update loop: PASS, worst p95 3.28 ms (streaming)
- Limit off, Viewport: PASS, worst p95 16.16 ms (edit through LM-Chat)

Repetitions not valid and left out: 0

Load of everything but Kit, before Kit: CPU 50.6 % (of it Docker and WSL 18.5 %), GPU 0.8 %, desktop compositor 0.0 %

Load of everything but Kit, in the phases: CPU 19.6 % (of it Docker and WSL 5.5 %), GPU 0.3 %, desktop compositor 0.0 %

Cost of the sampling: 0.12 % of the CPU

Samples: 692; Kit window seen in 662, minimised in 0. Others' CPU: mean 23 %, max 100 %.
