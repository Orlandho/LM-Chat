# CLI acceptance: live runs with LM Studio

Record of every real run of `python -m orlandodorival.lm_chat.cli`, failures included.

- **Date:** 2026-12-21
- **Commits:** `cdb3491` (runs 1 to 3) and `e898a26` (the rest)
- **Model:** `google/gemma-4-12b-qat` (GGUF, Q4_0), 16384-token context, on a local LM Studio, no key.
  LM Studio was updated between the two commits: 0.4.32 for `e898a26`, not noted for `cdb3491`
- **System:** Windows 11, Python 3.12.13, usd-core 26.11, in a Windows pseudo console (ConPTY)
  with scripted typing
- **Settings:** the built-in ones (8 tool rounds, 2 repairs, ask before each change), from an
  empty home folder, except where a run says otherwise
- **Stage:** a fresh copy of `examples/stages/gemini_industrial_cell.usda` for each run
- **Times:** whole process, typing included. Only indicative: other work shared the server
- **Tokens:** unknown for every run; the CLI does not report them

"Unchanged" means the same SHA-256 before and after the run. One more attempt at case b, on
`cdb3491`, has no result: the LM Studio server was turned off while it was in progress.

## Result

- **The CLI did what it should in every run on `e898a26`:** approve, deny, save, undo, Ctrl-C and
  the network error all behave as documented, and no file changed without an approved change and a save.
- **The model did not manage the planned edit** (create a cube, place it, bind a material): it failed
  in all four runs and never reached the approval question. Approve, deny and undo were
  therefore checked with a smaller edit, moving one prim.
- **The read-only question about masses** was answered correctly in one of three runs.

| # | Case | Commit | Time | Exit | Result | File |
|---|---|---|---|---|---|---|
| 1 | a. Masses | `cdb3491` | 51 s | 0 | **Failed:** 8 rounds used, no answer | Unchanged |
| 2, 3 | Server off | `cdb3491` | Not noted | 1 | Network error, as expected | Unchanged |
| 4 | f. Wrong port | `cdb3491` | 5 s | 1 | Passed | Unchanged |
| 5 | a. Masses, again | `e898a26` | 17 s | 0 | Passed: correct answer | Unchanged |
| 6 | b. Crate, approve | `e898a26` | Over 100 s | None | **Failed:** 3 invalid calls, nothing to approve | Unchanged |
| 7 | a. Masses, 16 rounds | `e898a26` | 11 s | 0 | **Failed:** wrong answer | Unchanged |
| 8 | a. Lights | `e898a26` | 15 s | 0 | Passed: correct answer | Unchanged |
| 9 | b. Crate, approve, again | `e898a26` | 24 s | 0 | **Failed:** 3 invalid calls | Unchanged |
| 10 | c. Crate, deny | `e898a26` | 22 s | 0 | **Failed:** 3 invalid calls | Unchanged |
| 11 | d. Crate, undo | `e898a26` | 35 s | 0 | **Failed:** 3 invalid calls | Unchanged |
| 12 | b. Move, approve and save | `e898a26` | 9 s | 0 | Passed | Changed as approved |
| 13 | c. Move, deny | `e898a26` | 8 s | 0 | Passed | Unchanged |
| 14 | d. Move, save, undo, save | `e898a26` | 7 s | 0 | Passed | Same content as the original |
| 15 | e. Ctrl-C while streaming | `e898a26` | 27 s | 0 | Passed | Unchanged |
| 16 | f. Wrong port, again | `e898a26` | 3 s | 1 | Passed | Unchanged |

Interactive sessions end with exit code 0 after `/quit`, even if a turn in them failed. Run 6 has no
exit code: the script waited for an approval question that never came, then closed the console.

Every command below starts with this, called `lmchat` for short:

```text
python -m orlandodorival.lm_chat.cli --stage COPY.usda --provider lm_studio \
  --model google/gemma-4-12b-qat --no-mcp
```

## a. Read-only questions

```text
lmchat --prompt "Which prims in this stage have a mass, and how heavy is each one? Do not change anything."
lmchat --max-rounds 16 --prompt "(the same question)"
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

## b, c, d. The planned edit: failed

```text
you> Create a cube named Crate under /World at translate (3, 0, 0.5) with size 1, and bind the material /World/Materials/AlertOrange to it.
```

Run 10 also had `--save`. The four runs went the same way:

- **Calls:** three `apply_scene_ops` calls, all rejected before the approval question, for example
  `invalid arguments: ops[2]: unknown field(s) translate, value`. The turn then ended with
  `[turn ended: too many invalid tool calls]`.
- **What the model said:** in runs 6, 10 and 11 it said that the cube had been created. That is false: a batch is
  all or nothing, and `/World/Crate` is not in any of the files.
- **`/save` and `/undo`** (runs 9 and 11) worked, with no change to write or revert.

**Cause.** The CLI does not show the arguments of a rejected call, so one more run (22:20, not in the
table) printed them with a small wrapper around the CLI. It had no terminal to approve from, failed the same
way and ended with 3, file unchanged. Third operation of its first call:

```json
{"op":"bind_material","path":"/World/Crate","translate":[3,0,0.5],"value":"/World/Materials/AlertOrange"}
```

- **The model's part:** it put the material in `value`, although the tool description says
  `bind_material {path, material_path}`, and did so again after both errors. It used `material_path`
  only in the final request, which offers no tools.
- **Our part:** the error names the unknown fields, but not the fields that the operation takes, nor that
  nothing in the batch was applied. The tool's JSON schema also lists the fields of all operations
  together, so it allows this mix. Whether changing either would be enough for this model has not been tested.

## b, c, d. A smaller edit: passed

```text
you> Move /World/DynamicPayloads/Payload_Blue to translate (1, 2, 0.8).
```

Each run showed the preview `set_transform /World/DynamicPayloads/Payload_Blue translate=(1, 2, 0.8)` and
asked for approval. The files were then opened again with usd-core.

- **Run 12:** `y`, `/save`, `/quit`. The translate went from (1, -1.5, 0.8) to (1, 2, 0.8), and that is
  the only line that differs from the original.
- **Run 13** (with `--save`)**:** `n`, `/quit`. The call was not executed and the file was not written.
  The model then asked the user to approve the change, as if it were still pending.
- **Run 14:** `y`, `/save`, `/undo`, `/save`, `/quit`. The file has the same content as the original.

## e. Ctrl-C while streaming

```text
lmchat --save
you> Write a long explanation, of at least 600 words, of what Universal Scene Description is. Do not use any tool.
```

Run 15: Ctrl-C after about 60 words stopped the text at once, with
`[turn cancelled; stage changes made so far stay, /undo reverts them]`, and the prompt came back. After
`/quit`, the file was not written.

## f. Wrong port

`wrong-port.json` is a settings file whose LM Studio profile points to port 1235, where nothing
listens.

```text
python -m orlandodorival.lm_chat.cli --stage COPY.usda --settings wrong-port.json --no-mcp \
  --prompt "Add a cube named Crate." --save
```

Runs 4 and 16: `[provider error (network): cannot reach localhost:1235 (ClientConnectorError)]`, and
the file was unchanged although `--save` was given. Runs 2 and 3 gave the same error for port 1234, because
they started after the server had been turned off.

## Not tested

- The server stopping in the middle of an answer.
- The notice that no tools are left, on a turn that runs out of tool rounds with this model. The Crate runs
  used up the repairs instead: in the four of the table the model answered in words; in the extra one, in words and one more call as text.
