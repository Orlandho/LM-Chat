# CLI acceptance: live runs with LM Studio

Record of every real run of `python -m orlandodorival.lm_chat.cli`, failures included.

- **Date:** 2026-12-21
- **Commits:** `cdb3491` (runs 1 to 4 and the first attempt at b) and `e898a26` (the rest)
- **Model:** `google/gemma-4-12b-qat` (GGUF, Q4_0), 16384-token context, on a local LM Studio 0.4.32, no key.
  Read just before the runs on `e898a26`: the version from the properties of the installed program,
  the context from `lms ps`, the quantization from the server's `/api/v0/models`. LM Studio was
  updated after the runs on `cdb3491`, and its version then was not noted
- **System:** Windows 11, Python 3.12.13, usd-core 26.11, in a Windows pseudo console (ConPTY)
  with scripted typing
- **Settings:** the built-in ones (8 tool rounds, 2 repairs, ask before each change), from an
  empty home folder, except where a run says otherwise
- **Stage:** a fresh copy of `examples/stages/gemini_industrial_cell.usda` for each run (runs 2 and 3
  reused the unchanged copy of run 1)
- **Times:** whole process, typing included. Only indicative: other work shared the server
- **Tokens:** unknown for every run; the CLI does not report them

"Unchanged" means the same SHA-256 before and after the run.

## Result

- **The CLI did what it should in every run on `e898a26`:** approve, deny, save, undo, Ctrl-C and
  the network error all behave as documented, and no file changed without an approved change and a save.
- **The model did not manage the planned edit** (create a cube, place it, bind a material): it failed
  in five of five attempts, four of them recorded with output, and never reached the approval question.
  Approve, deny and undo were therefore checked with a smaller edit, moving one prim.
- **The read-only question about masses** was answered correctly in one of the three runs that reached the model.

| # | Case | Commit | Time | Exit | Result | File |
|---|---|---|---|---|---|---|
| 1 | a. Masses | `cdb3491` | 51 s | 0 | **Failed:** 8 rounds used, no answer | Unchanged |
| 2 | a. Masses, 16 rounds, server off | `cdb3491` | 14 s | 1 | Network error, as expected | Unchanged |
| 3 | a. Lights, server off | `cdb3491` | 5 s | 1 | Network error, as expected | Unchanged |
| – | b. Crate, first attempt, server off | `cdb3491` | Stopped after 3 min | None | No result, output not saved | Unchanged |
| 4 | f. Wrong port | `cdb3491` | 5 s | 1 | Passed | Unchanged |
| 5 | a. Masses, again | `e898a26` | 17 s | 0 | Passed: correct answer | Unchanged |
| 6 | b. Crate, approve | `e898a26` | Over 100 s | None | **Failed:** 3 invalid calls, nothing to approve | Unchanged |
| 7 | a. Masses, 16 rounds | `e898a26` | 11 s | 0 | **Failed:** wrong answer | Unchanged |
| 8 | a. Lights | `e898a26` | 15 s | 0 | Passed: correct answer | Unchanged |
| 9 | b. Crate, approve, again | `e898a26` | 24 s | 0 | **Failed:** 3 invalid calls | Unchanged |
| 10 | c. Crate, deny | `e898a26` | 22 s | 0 | **Failed:** 3 invalid calls | Unchanged |
| 11 | d. Crate, undo | `e898a26` | 35 s | 0 | **Failed:** 3 invalid calls | Unchanged |
| 12 | b. Move, approve and save | `e898a26` | 9 s | 0 | Passed | Changed as approved, and line endings |
| 13 | c. Move, deny | `e898a26` | 8 s | 0 | Passed | Unchanged |
| 14 | d. Move, save, undo, save | `e898a26` | 7 s | 0 | Passed | Same as the original, except line endings |
| 15 | e. Ctrl-C while streaming | `e898a26` | 27 s | 0 | Passed | Unchanged |
| 16 | f. Wrong port, again | `e898a26` | 3 s | 1 | Passed | Unchanged |
| – | Crate, extra diagnostic run | `e898a26` | Not noted | 3 | **Failed:** 3 invalid calls | Unchanged |

- **Exit codes:** interactive sessions end with 0 after `/quit`, even if a turn in them failed. Run 6 has
  none: the script waited for an approval question that never came, then closed the console.
- **First attempt at b:** it started at 20:14:23, just after runs 2 and 3 (20:14:09 and 20:14:16) had found
  the server off. The script waited for the approval question until it was stopped at 20:17:38. The
  copies for c and d were made at the same moment, but those cases were not started.

## Commands

Run them from `exts/orlandodorival.lm_chat`, or set `PYTHONPATH` to that folder. In the rest of this page,
`lmchat` is short for the command below, not a program. `COPY.usda` is the path of a copy of the stage.

```text
python -m orlandodorival.lm_chat.cli --stage COPY.usda --provider lm_studio --model google/gemma-4-12b-qat --no-mcp
```

## a. Read-only questions

```text
lmchat --prompt "Which prims in this stage have a mass, and how heavy is each one? Do not change anything."
lmchat --max-rounds 16 --prompt "Which prims in this stage have a mass, and how heavy is each one? Do not change anything."
lmchat --prompt "How many lights are in this stage, and what are their paths and types?"
```

**Masses.** Expected: `Payload_Blue` and `Payload_Orange`, 0.5 each.

- **Run 1:** eight `describe_prim` calls, one per round, used up the tool rounds. Asked for an answer
  without tools, the model wrote another call as text (`<|tool_call>call:describe_prim{...}`), and the
  CLI ended with 0. Since then the CLI tells the model that no tools are left, and such a turn ends with 3.
- **Run 5:** `scene_snapshot`, `find_prims` for "Payload" and two `describe_prim` calls, then the
  correct answer. The rounds did not run out, so this run does not exercise that change.
- **Run 7:** the model looked at three joints only and answered that no prim has a mass, which is
  false. It used 4 of the 16 rounds, so the limit was not the cause.

**Lights.** Run 8 answered correctly, without calling a tool (the request already carries a scene
snapshot): `/World/Lighting/DomeLight` (DomeLight) and `/World/Lighting/WorkstationLight` (RectLight).

**Server off.** Runs 2 and 3: `[provider error (network): cannot reach localhost:1234 (ClientConnectorError)]`.

## b, c, d. The planned edit: failed

```text
you> Create a cube named Crate under /World at translate (3, 0, 0.5) with size 1, and bind the material /World/Materials/AlertOrange to it.
```

Run 10 also had `--save`. Runs 6, 9, 10 and 11 went the same way:

- **Calls:** three `apply_scene_ops` calls, all rejected before the approval question, for example
  `invalid arguments: ops[2]: unknown field(s) translate, value`. The turn then ended with
  `[turn ended: too many invalid tool calls]`.
- **What the model said:** in runs 6, 10 and 11 it said that the cube had been created. That is false: a batch is
  all or nothing, and `/World/Crate` is not in any of the files.
- **`/save` and `/undo`** (`/save` in runs 9 and 11, `/undo` in run 11) worked, with no change to write or revert.

**Cause.** The CLI does not show the arguments of a rejected call, so an extra run (22:20) printed them
with a small wrapper around the CLI. It had no terminal to approve from, and failed the same way. Its raw
output was not saved. This is the third operation of its first call:

```json
{"op":"bind_material","path":"/World/Crate","translate":[3,0,0.5],"value":"/World/Materials/AlertOrange"}
```

(The field `op` is called `action` since LMCHAT-41. The call is shown as the model sent it.)

The cause comes from that one run. The errors of the other four fit it, except the second call of run 6,
which was rejected only for `paths`, so the model did not always make the same mistake.

- **The model's part:** in the extra run it put the material in `value`, although the tool description says
  `bind_material {path, material_path}`, and did so again after both errors. It used `material_path`
  only in the final request, which offers no tools.
- **Our part:** the error names the unknown fields, but not the fields that the operation takes, nor that
  nothing in the batch was applied. The tool's JSON schema also lists the fields of all operations
  together, so it allows this mix. Both were tried later: the errors are clearer now, but neither change
  brought a measurable gain with this model ([#189](https://github.com/Orlandho/LM-Chat/pull/189)).

## b, c, d. A smaller edit: passed

```text
you> Move /World/DynamicPayloads/Payload_Blue to translate (1, 2, 0.8).
```

Each run showed the preview `set_transform /World/DynamicPayloads/Payload_Blue translate=(1, 2, 0.8)` and
asked for approval. The files were then opened again with usd-core.

- **Run 12:** `y`, `/save`, `/quit`. The translate went from (1, -1.5, 0.8) to (1, 2, 0.8). Ignoring line
  endings, that is the only line that differs from the original.
- **Run 13** (with `--save`)**:** `n`, `/quit`. The call was not executed and the file was not written.
  The model then asked the user to approve the change, as if it were still pending.
- **Run 14:** `y`, `/save`, `/undo`, `/save`, `/quit`. Ignoring line endings, the file is the same as the original.

**Line endings.** The copies had Windows line endings (CRLF), from the Git checkout. In runs 12 and 14 saving
changed all 311 of them to LF, so a byte-by-byte comparison shows every line as different.

## e. Ctrl-C while streaming

```text
lmchat --save
you> Write a long explanation, of at least 600 words, of what Universal Scene Description is. Do not use any tool.
```

Run 15: Ctrl-C after about 60 words stopped the text at once, with
`[turn cancelled; stage changes made so far stay, /undo reverts them]`, and the prompt came back. After
`/quit`, the file was not written.

## f. Wrong port

`wrong-port.json` points the LM Studio profile to port 1235, where nothing listens:

```json
{"schema_version":2,"active_profile":"LM Studio","profiles":[{"name":"LM Studio","kind":"openai_compat","base_url":"http://localhost:1235/v1","default_model":"google/gemma-4-12b-qat"}]}
```

```text
python -m orlandodorival.lm_chat.cli --stage COPY.usda --settings wrong-port.json --no-mcp --prompt "Add a cube named Crate." --save
```

Runs 4 and 16: `[provider error (network): cannot reach localhost:1235 (ClientConnectorError)]`, and
the file was unchanged although `--save` was given.

## Not tested

- The server stopping in the middle of an answer.
- The notice that no tools are left, on a turn that runs out of tool rounds with this model. The Crate
  turns used up the repairs instead: in runs 6, 9, 10 and 11 the model then answered in words; in the extra
  run, in words and one more call as text.
