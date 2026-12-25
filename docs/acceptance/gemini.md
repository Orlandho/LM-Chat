# Gemini: live runs

Record of the runs of LM Chat's native Gemini adapter against Google's API, failed ones included.

- **Date:** 2026-12-24
- **Model:** `gemini-3.5-flash-lite`
- **System:** Windows 11
- **Commit:** `5036c76` (2.1.0)
- **Key:** in an environment variable. A search for it in the output and in the files of the runs found nothing

The TypeScript agent has its own adapter: its run is in [ts/agent/README.md](../../ts/agent/README.md#gemini).

## The adapter

19:25 (Lima), outside Kit, Python 3.14. One run at this commit, exit code 0. An earlier run, on 2026-12-18 with a key
that was not valid, was rejected with a 401 at the list of models, before any call to the model
([PR #171](https://github.com/Orlandho/LM-Chat/pull/171) quotes the output).

```bash
# With GEMINI_API_KEY set.
python scripts/smoke_gemini.py
```

```text
provider=GeminiProvider(base_url='https://generativelanguage.googleapis.com/v1beta') model=gemini-3.5-flash-lite
[models] 57 models can generateContent; gemini-3.5-flash-lite listed: True
[call 1] deltas={'text': 0, 'reasoning': 0, 'tool_call': 1}
[call 1] finish=tool_calls in=76 out=16
[call 1] call get_weather({"city": "Paris"}) id=call_3287939093033539218 thoughtSignature=yes (224 chars)
[call 1] text-part signatures kept: 0
[call 2] deltas={'text': 2, 'reasoning': 0, 'tool_call': 0}
[call 2] finish=stop in=115 out=6
[call 2] text='14.5°C'
[call 2] text-part signatures kept: 1
[call 3] deltas={'text': 1, 'reasoning': 0, 'tool_call': 0}
[call 3] finish=stop in=95 out=1
[call 3] text='Cool'
[call 3] text-part signatures kept: 1
```

- **Call 1, with one tool offered.** The model called `get_weather` for Paris, and the call came with a thought
  signature.
- **Call 2, with the result of the tool.** The API took the call back with its signature, and the answer is the
  14.5 degrees of the result.
- **Call 3, a follow-up without tools.** It answered.

## In Kit

19:30 (Lima), Kit SDK 107.3.7 (`107.3.7+production.285824.9f6d3f04.gl`), without a visible window (`--no-window`). LM
Chat 2.1.0 was loaded from the repository, not from the release ZIP, with the `gemini` profile and `run_python` turned
on. As in the [runs with LM Studio](kit-lm-studio.md), a script filled in the prompts and used simulated clicks on Send,
Stop, Approve and Deny, and a simulated Ctrl+Z. The prompts are the same.

- **The seven scenarios passed at the first attempt,** so none was repeated. One attempt each shows that the path works,
  not how often.
- Kit's log has no errors, and Kit closed with exit code 0. The file of the stage did not change, and no process of the
  MCP server was left.
- An earlier start of Kit did not turn the extension on, because of a mistake in its command. It sent nothing to the
  model.

| # | Scenario | Result |
|---|---|---|
| 2 | Streaming chat | Passed |
| 3 | Read tool | Passed: correct answer |
| 4 | Write tool approved, then undone with Ctrl+Z | Passed |
| 5 | Write tool denied | Passed; the model asked with two tools, both denied |
| 6 | Stop while streaming | Passed |
| 7 | `run_python` confirmed | Passed: correct answer |
| 8 | Tool of an external MCP server | Passed: correct answer |

One chat, in this order. [`scenarios-2-8.log`](gemini/scenarios-2-8.log) joins the output of the commands that opened
Kit, ran the scenarios and closed it. Its labels are in Spanish and it cuts long answers. Local paths were replaced with
`<work>`, and the times and a few lines about other runs were taken out.

2. **Streaming.** 109 words in 10 updates, without tools.
3. **Read.** One `describe_prim` call, no approval question, and the answer 0.5.
4. **Write.** The approval prompt showed `set_transform /World/DynamicPayloads/Payload_Blue translate=(1, 2, 0.8)`.
   After Approve the prim was there. One Ctrl+Z put it back at (1, -1.5, 0.8), and the text of the root layer was the
   same as before.
5. **Deny.** The same request. The model read the prim and asked to move it twice: with `run_python` and with
   `apply_scene_ops`. These are different calls, so LM Chat asked about each one, as designed, and the script denied
   both. Neither ran and the stage did not change. The answer said that the user had denied the operation. The output
   does not show if the model made the second call after the first denial, which says not to retry, or both at once.
6. **Stop.** After Stop no more text arrived, the chat showed `Stopped by the user.`, and the next turn worked.
7. **`run_python`.** The prompt showed the code that was asked for. After Approve the output was 47, the number of prims
   that the script had counted in the open stage, marked as untrusted. The file itself has 35: the rest are not in it.
   The log also shows 45, the count just after the stage was opened.
8. **External MCP server.** LM Chat's own MCP server, over stdio, on another copy of the stage. LM Chat asked for
   approval, the output was marked as untrusted, and the answer, 2 layers, is correct.

**Not repeated with Gemini:** the server off (9) and the change of provider (10). The extension did load (1), with the
status `Ready. Gemini: gemini-3.5-flash-lite`. The frame time (11) was measured with Claude:
[kit-claude.md](kit-claude.md), which also says why Kit's performance figures are not published.
