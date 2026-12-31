# Changelog

Todas las modificaciones notables de este proyecto serán documentadas en este archivo.
El formato se basa en [Keep a Changelog](https://keepachangelog.com/es-ES/1.0.0/),
y este proyecto se adhiere a [Semantic Versioning (SemVer 2.0.0)](https://semver.org/spec/v2.0.0.html).

---

## [2.2.0] - 2026-12-31

A window with its own settings, which the command line and the MCP servers use too, approvals and errors inside the
chat, and what the window of 1.2 had: copy, export and import, temperature and the memory of LM Studio.

### Before you update

- **The AI can now run Python code, and asks you before each run.** In 2.0.1 to 2.1.0 it could not unless you had turned
  that on. Now it can, in the window and in `lmchat` on a terminal, so that it can also animate a scene and program how it
  reacts. Each time you see the code first. Read it: it has all of your permissions, it is not a sandbox, and Ctrl+Z does
  not undo everything that it can change. To turn Python off, press the gear, open "Permissions", untick "Let the AI run
  Python" and press "Apply". Or write `"allow_python": false` in the settings file. For one run of `lmchat`, use
  `--no-run-python`. If your file says `"allow_python_in_kit": false`, Python stays off. It is not offered where nobody
  can say yes: in Omniverse without a window, or in `lmchat` without a terminal. `docs/SECURITY_MODEL.md` says what this
  costs and who should turn it off. (LMCHAT-138)
- **One settings file now decides for the window, the command line and the MCP server for a file.** Except for Python and
  the next two points, a file of 2.0 or 2.1 means the same as before. What you allow or refuse in the window also holds
  for `lmchat` the next time it starts. `lmchat-mcp` only takes the settings below "Other AIs on a saved file". Their
  options still win for one run, so give a script the ones that it needs, such as `--ask`, `--no-run-python` or
  `--read-only`. (LMCHAT-124, LMCHAT-125)
- **If the provider that you chose has a mistake in the settings file, or is not there, LM Chat now sends nothing** and
  says what is wrong. `lmchat` ends with the exit code 2. Before, it used another provider of the file, and only the log
  said so. (LMCHAT-167)
- **If the settings name no model, LM Chat uses the first one of the list that can chat,** as far as its name tells. It
  was the first one, which could be a model for something else. (LMCHAT-167)
- **In the window, "Ready" now means that the server of the model answered and has your model.** If its list does not
  tell, the status says "Ready" and what LM Chat does not know. LM Chat asks for the list of models when it connects,
  also if the settings name a model. While the window can be seen, it asks a server on your computer or your network
  again every 30 seconds, and one on the internet when you come back to the window. It sends your key, and nothing of
  the chat or the stage. (LMCHAT-133, LMCHAT-167)
- **`lmchat` now asks only if both stdin and stderr are a terminal.** With `2> file` nobody would see the question, so
  it counts as a no, and Python is not offered. For a script that changes the stage, use `--approve-writes`. What you
  typed before a question is no answer to it any more. (LMCHAT-138)
- **Keep a copy of your settings file in case you go back to 2.1.** That version does not know the new settings: it asks
  about each change, saves the chats and starts your MCP servers, whatever they say. If the file has no `profiles` of
  its own, 2.1 uses the built-in providers without what you changed in the window. It has no key that you saved in the
  window, and to save one takes the old one out of the settings file. (LMCHAT-122, LMCHAT-123)
- "Other AIs (MCP)" is no longer a section of the window. It is in the settings, on the tab MCP, and the header says
  "Other AIs: on" while it is on. (LMCHAT-131)

### Added

- The window has a gear with all the settings, in five tabs: Model, Permissions, MCP, Limits and General. What takes a
  protection away has its risk next to it and needs a second click. A change writes only what you changed in the
  file, also if another program changes it at the same time. (LMCHAT-122, LMCHAT-128, LMCHAT-129)
- You can type an API key in the window. It is saved as plain text in a file of its own, `provider_keys.json`, for one
  provider and one server, and the command line uses it too. The file is next to the settings, in your user folder,
  where other users of the computer cannot read it. The window never shows the key again. Environment variables still
  come first. (LMCHAT-123)
- "Find models" and "Test" ask the server that the button names, and only after a click. (LMCHAT-130)
- With its Python tool, the model gets short examples: an animation, physics, and code on each frame. In a test, a local
  model without them invented calls of Omniverse. Physics needs NVIDIA's physics extensions, which not every app has.
  (LMCHAT-138)
- Settings that were options of one run: what to do with changes of the stage (`stage_changes`), Python (`allow_python`),
  whether to use MCP servers (`use_mcp_servers`) and what the MCP server for a file may do (`file_server`). New options
  undo them for a single run: `--ask`, `--no-run-python`, `--with-mcp`, `--read-only` and `--no-save-on-exit`.
  `save_history` says whether the window saves the chats. (LMCHAT-124, LMCHAT-125)
- Temperature and the longest answer, for each provider. Without them LM Chat asks as before. If a model does not take
  the temperature, LM Chat sends the message without it and says so once. Claude never gets it, because its API takes
  none. (LMCHAT-134)
- `mcp_start_timeout_s` sets how long an MCP server may take to start. (LMCHAT-65)
- A button copies the whole text of a message or an answer. (LMCHAT-135)
- The tab Model says which model LM Studio has in its memory, and "Free memory" takes it out. It needs LM Studio 0.4 or
  later. (LMCHAT-135)
- Chats can be exported to a file and imported, in the window under "Chats" and with `lmchat --list-chats`,
  `--export-chat` and `--import-chat`. The file has all that was said in the chat, and none of the keys of your
  settings. An imported chat never replaces another one. (LMCHAT-57)
- **Window > LM Chat** opens the window again after you close it, in an app that has that menu. (LMCHAT-137)
- LM Chat tells you what it kept to itself. The window says by itself that the model was deleted or its server went off
  while you did nothing; `lmchat` says it when it starts and with `/status`. Both say that another model answered than
  the one that you chose, that the model has said nothing for 20 seconds, that an MCP server stopped, and that the
  settings have something that it does not understand. (LMCHAT-167)

### Changed

- New look: messages in cards, the steps of a turn and the reasoning folded, the name of the model in the header, and
  text that wraps from 320 points of width. (LMCHAT-16, LMCHAT-82)
- Answers are shown without the signs of their Markdown, with larger headings and code in a dark box. "Copy", the
  saved chat and the model keep the text as it came. (LMCHAT-139)
- The question before a change is a card at the end of the chat, and no longer a dialog. It says each change in words,
  with the value of now next to the new one, and a click counts only once the card has stood still for half a second.
  (LMCHAT-112, LMCHAT-132)
- An error is a card with one sentence, the details folded, "Try again", and "Open settings" when a setting can help.
  After an error, "Try again" tells the model what the failed turn had already changed. (LMCHAT-133)
- Errors say more exactly what to do: the account has no credit, the model cannot use tools, the key may not use it, how
  long to wait for more requests, or that the answer stopped halfway. `lmchat` says the same sentences. (LMCHAT-167)
- `lmchat --prompt` ends with the exit code 3 when the model said and did nothing. It was 0. (LMCHAT-167)
- Programs that are open use a change of the settings from their next message, and say so. In the window where you
  click, stricter stage changes and Python off count at once, also in an answer that is running. What allows more waits
  for a click in that window or for the next start, so nothing that a running agent does widens its own permissions.
  Whether to save the chats waits for the next start. (LMCHAT-126)
- A slow MCP server no longer holds back the chat. After 8 seconds you can start with the tools that are ready, and the
  others come with a later message. `--prompt` and scripts still wait for all of them. (LMCHAT-65)
- LM Chat opens at once also with hundreds of long chats that it has not listed before. (LMCHAT-48)
- `lmchat --json` has new types of objects, such as `settings`, `not_sent`, `model` and `another_model_answered`. The
  `connection` of `/status` can also be `no_model` or `unknown`. See `docs/CLI.md`. (LMCHAT-126, LMCHAT-167)

### Fixed

- With a model named in the settings, the window said "Ready" when its server was off. (LMCHAT-133)
- Files of other programs in the folder of the chats were listed, moved to quarantine or deleted. Chats edited by hand
  could lose text or stop a turn. (LMCHAT-48)
- An answer cut by its maximum length says where to change it, and still says so when you open the chat again.
  (LMCHAT-134)
- `/status` could say that an MCP server runs while it still failed to start. (LMCHAT-133)
- `/status` said "connected" also when the server did not have the model. (LMCHAT-167)
- A change that stopped halfway and could not be taken back looked like one that changed nothing. (LMCHAT-167)
- With no stage open, another AI could ask you to approve a change that was not possible. (LMCHAT-167)
- When the server of the model says with a date when to try again (`Retry-After`), LM Chat understands it, and waits if
  that is a minute away or less. Before, it only understood seconds. By Paradoxicaly. (#230, #237)

### Known gaps

- In our tries, no local model has made a scene that reacts, or that uses physics, and that works. The tries are in
  `examples/`. Nobody has tried it with a cloud model yet.
- Opening a file that already has prims specializing each other in a circle can still hang, inside USD. (LMCHAT-136)
- In Kit, moving a prim does not change the path expressions that name it, and LM Chat does not say so.
- In Omniverse on Linux, LM Chat has only been started, without a window and without a graphics card, and has opened
  a scene. Nobody has used its chat there.
- Another program that runs as your user can write the settings file, and a permission that it writes there counts from
  the next start. LM Chat cannot tell who wrote it. See `docs/SECURITY_MODEL.md`.

### For contributors

- The logic of the settings page, of the question before a change and of the errors is in `app/`, without Kit
  (`settings_panel.py`, `window_approval.py`, `problems.py`). `kit/` only draws it. (LMCHAT-128, LMCHAT-132, LMCHAT-133)
- `app/settings_in_use.py` has a table that says for each setting what a program that is open does when it changes. A
  new setting without a line there fails a test. (LMCHAT-126)

## [2.1.0] - 2026-12-24

LM Chat on servers and without a window, other AIs on the stage that is open in Omniverse, and long chats that stay
fast.

### Before you update

- **The connection to the model now uses the proxy of the environment,** `HTTP_PROXY`, `HTTPS_PROXY` and `NO_PROXY`.
  If you have a proxy there and your model runs on another computer of your network, add that computer to
  `NO_PROXY`: 2.0 connected to it directly. A model on the same computer never goes through the proxy. (LMCHAT-98)
- **`omni.ui`, `omni.kit.uiapp` and `omni.kit.mainwindow` are optional dependencies.** Nothing changes in an app with
  an interface. A Kit SDK started with only `--enable orlandodorival.lm_chat` now has no chat window: add
  `--enable omni.kit.uiapp --enable omni.ui`. (LMCHAT-104)
- **Chats are saved in a new format,** `.jsonl`. Chats of 2.0 open as before and their files are not changed. Going on
  with one makes a new file, which 2.0 does not see. (LMCHAT-108)

### Added

- Claude Code, Codex and other AIs on your computer can work on the stage that is open in Omniverse, through MCP. It
  is off by default: turn it on under "Other AIs (MCP)" in LM Chat. You approve each change there, and each one is a
  single Ctrl+Z. Access needs a private token, and other computers and web pages cannot connect. Omniverse's log
  has a line for each call, with `asked_by=other_ai`. See `docs/MCP_SERVER.md`. (LMCHAT-81)
- LM Chat starts in an Omniverse app without an interface. The agent is ready, and the status and the errors go to the
  log. The Kit setting `/exts/orlandodorival.lm_chat/window` is `auto`, `on` or `off`. (LMCHAT-104)
- Where nobody can answer, a rule decides the permissions: by default every change is refused.
  `approval_without_window` or `LM_CHAT_APPROVAL_WITHOUT_WINDOW` can allow the edits of the stage, which LM Chat does
  not save. Python code and the tools of MCP servers are never approved by a rule. (LMCHAT-103)
- `budgets.approval_timeout_s` sets a time limit to answer any permission. There is none by default. (LMCHAT-103)
- LM Chat connects by itself when you start the model after Omniverse. If you send a message before that, it tries at
  once and gives your text back if it cannot send it. (LMCHAT-105)
- MCP servers that start late or go down come back by themselves, and their tools are available from your next
  message. (LMCHAT-105)
- Long chats stay within a limit: old tool results are left out before a request is too long, and then the oldest turns
  go as an outline. A notice says so, and the chat itself stays complete. `context_window` in a profile sets the size
  of the model's window when the server does not tell it. (LMCHAT-90)
- One line in the log for each turn and each tool call: the time, the tokens, who approved it and how it ended, as text
  or JSON. It is on in Omniverse and optional in the CLI, with `--activity-log`. It has no keys and no text of the
  chat or the stage. (LMCHAT-106)
- `/status` in the CLI and `await get_extension().status()` in Omniverse tell how LM Chat is doing: model, MCP servers
  and unsaved changes. (LMCHAT-106)
- On Linux, one command installs the command line and the MCP server as `lmchat` and `lmchat-mcp`. From this version,
  each release has that Python package next to the ZIP files. There is a `Dockerfile` too, and a guide:
  `docs/LINUX_SERVER.md`. (LMCHAT-102)
- Environment variables choose the settings file, the provider, the address and the model: `LM_CHAT_SETTINGS_PATH`,
  `LM_CHAT_PROVIDER`, `LM_CHAT_BASE_URL` and `LM_CHAT_MODEL`. LM Chat also starts with no home folder and on a
  read-only disk. (LMCHAT-98)
- MCP server: `--save-on-exit` saves the changes to the `--save-to` file when the server ends. Without it, the log says
  how many changes no file has. (LMCHAT-101)

### Changed

- With Claude, the conversation is cached, so long chats with tools cost less. (LMCHAT-90)
- Saving a turn only adds what is new and runs in the background, and LM Chat starts faster with many chats.
  (LMCHAT-108)
- If two Omniverse apps have the same chat open, the second one goes on as a separate chat, and a notice says so.
  (LMCHAT-108)
- In very long chats, the window shows only the newest turns. The chat itself is complete. (LMCHAT-108)
- CLI and MCP server: a change in a large file takes milliseconds, and undo keeps only what it replaced, 100 MB at
  most. With 100,000 prims a small change took more than a second. (LMCHAT-99)
- CLI and MCP server: SIGTERM and SIGHUP end them in order, without cutting a change in half. (LMCHAT-101)
- CLI: with `--json`, the `error` of `history_shortened` can be null, and `/status` prints a new object, `status`. See
  `docs/CLI.md`. (LMCHAT-90, LMCHAT-106, LMCHAT-110)
- An MCP server that starts three times in a row and never answers, for example one that waits for you to sign in, is
  left alone with a warning. (LMCHAT-105)

### Fixed

- Moving, grouping or renaming a prim that would leave prims specializing each other in a circle is refused with the
  reason. It made USD hang and use all the memory. (LMCHAT-119)
- A prim path of thousands of levels, or with thousands of paths in it, no longer freezes or closes Omniverse.
  (LMCHAT-81)
- The question before a change shows all of it, also what comes after `##`, and says at the top if a batch deletes
  something. (LMCHAT-81)
- When an answer fills the model's context window in LM Studio, the notice says so instead of naming the output token
  limit, and the next messages of that chat go with the earlier turns shortened. Before, every answer of such a chat
  was cut. (LMCHAT-110)
- A key in the address of a model's server, or in the settings of an MCP server, could show in an error message or the
  log. (LMCHAT-106)
- A chat that could not be saved made a good answer look like a failed turn. (LMCHAT-98)
- A chat that you open again says which turns did not finish. (LMCHAT-101)
- On Linux and macOS, an MCP server that ends leaves none of its processes running. (LMCHAT-101)
- When an MCP server ends as soon as it starts, the error always has its exit code. (LMCHAT-121)
- CLI: saving works after `run_python` code has saved the stage itself. (LMCHAT-120)
- A settings file with only a few fields brings no warning, and a time limit or a profile that is not valid does.
  `true` as a time limit was one second. (LMCHAT-81)

### Known gaps

- Opening a file that already has prims specializing each other in a circle can still hang, inside USD.
- In Kit, moving a prim does not change the path expressions that name it, and LM Chat does not say so.
- LM Chat has not run in Omniverse on Linux.
- If the settings name a model and its server is off, the window says "Ready" all the same, as in 2.0.2. A message then
  ends with an error that says why.
- The gaps of 2.0.1 and 2.0.2 that this version does not name as fixed remain.

### For contributors

- CI runs the Python tests on Linux ARM64 and macOS too, and installs and uses the Python package and the Docker image
  on x64 and ARM64. (LMCHAT-100, LMCHAT-102)
- `scripts/run_kit_tests.sh` runs the tests of the extension in Kit on Linux. It and the one for Windows fail if fewer
  tests ran than there are. (LMCHAT-107)
- The logic of the chat is in `app/chat.py` and `app/connection.py`, without Kit, and every tool call goes through
  `agent/tool_executor.py`. (LMCHAT-88, LMCHAT-89, LMCHAT-105)

## [2.0.2] - 2026-12-24

LM Chat on Kit 110.4, and less that a newer Kit can break.

### Changed

- LM Chat is now tested on Kit 110.4.1 and 110.4.2 too, not only on 107.3.7. (LMCHAT-55)
- A release has two more ZIP files, for Windows and for Linux, with the names and folders that NVIDIA's
  community registry asks for. The one to download is still `orlandodorival.lm_chat-vX.Y.Z.zip`.
  (LMCHAT-114)
- When a Kit version lacks something that a tool needs, such as a command or the undo groups, that tool says
  what is missing, and the window, the chat and the other tools go on. Without undo groups, edits are
  refused and `run_python` does not run. (LMCHAT-113)

### Fixed

- When an edit failed while Kit's undo history was full, 10,000 steps by default in Kit 110.4, LM Chat said that
  the rollback had failed, although the stage was as before. (LMCHAT-111)
- When `run_python` fails and the Kit commands it ran could not be undone, the error says so. That can happen
  after more commands than Kit's undo history holds. (LMCHAT-111)
- With LM Studio closed, turning the extension off left it in memory for a while, and Kit 110.4 wrote a warning
  in its log. (LMCHAT-115)
- With LM Studio, one MCP tool without parameters could make every message fail with status 400: when its server
  leaves `properties` out of the schema, as MCP allows. LM Chat now adds it, empty. (LMCHAT-118)
- CLI and MCP server: moving or grouping a prim that a path expression names, such as that of a collection, to a
  path with an accent or another letter outside a to z is refused. LM Chat made the move, and USD could not
  open the file after it was saved. (LMCHAT-117)
- CLI and MCP server: before a save replaces a file, LM Chat reads what it wrote. When USD cannot read it, the
  original file stays as it was. Until now such a save could leave only a file that does not open: with one of
  those expressions, or with a Python list that `run_python` put in `customLayerData`. (LMCHAT-117)
- CLI and MCP server: with such content, a failed edit is undone in full, and an undo that cannot put back one
  layer changes none. (LMCHAT-117)
- CLI: `--save-as` with a name that does not end in `.usda`, `.usdc` or `.usd` is refused before the first turn.
  (LMCHAT-117)

### Known gaps

- In Kit, moving a prim does not change the path expressions that name it, such as that of a collection, and
  LM Chat does not say so: they keep the old path. The CLI and the MCP server do change them.
- The known gaps of 2.0.1 remain, except the message about a failed rollback.

### For contributors

- CI also runs the tests of the code that Kit runs with the Python, USD and aiohttp versions of Kit 107.3.7 and
  110.4.2. `scripts/package_extension.py` builds the ZIP files of a release. (LMCHAT-113, LMCHAT-114)

## [2.0.1] - 2026-12-23

Fixes for 2.0.0. Python code in Omniverse is now off until you turn it on.

### Changed

- `run_python` is off by default in Kit. If you used it in 2.0.0, add `"allow_python_in_kit": true` to
  `.omni_lm_chat/settings.json` in your home folder, or create that file with
  `{"allow_python_in_kit": true}`. Then turn the extension off and on. While it is off, the model says so and
  how to turn it on. While it is on, it still asks before each run, and the prompt says what Ctrl+Z does not
  undo. A comma missing next to that field, or one too many after it, does no harm. The CLI keeps its own
  switch, `--enable-run-python`. See `docs/CONFIGURATION.md`. (LMCHAT-85, #226)
- In the window, the approval of stage changes for the session ends with the stage or the chat. The window
  shows it while it is on, and "Ask again" withdraws it. An edit that writes the address of another machine,
  or an attribute that can hold code, asks in spite of it. The CLI's `--approve-writes` still covers every
  stage change. (LMCHAT-83, #227)
- The CLI and the MCP server refuse a move or a grouping after which a moved prim would lose what it takes
  from another prim, and say what it would lose. 2.0.0 made some of these moves without saying so.
  (LMCHAT-77, #225)
- CLI: a cancelled turn that had started a change stays in the conversation until `/undo`. With `--json`,
  `turn_finished` has a new field, `cut_by`, and there is a new object, `history_shortened`. See
  `docs/CLI.md`. (LMCHAT-84, #228)

### Fixed

- An approval is good only for the stage it was asked for. If another stage is opened while the prompt waits,
  the approved edit or Python code does not run, and the window says why. Send the request again to work on
  the new stage. (LMCHAT-83, #227)
- The chat goes on after a turn that did not fit the model's context window, or that the model declined. In
  2.0.0 later messages could fail too. A request that does not fit is sent again with less of the earlier
  turns, and a declined turn is not sent again. The chat and its file stay complete. A turn that was declined
  in 2.0.0 is still sent: if the model keeps declining, start a new chat. (LMCHAT-84, #228)
- When a turn is stopped after an edit, Python code or an MCP call, also by closing Kit or turning the
  extension off, the chat keeps it and the model is told about it. (LMCHAT-84, #228)
- An answer that was cut says so and why. No tool call of an answer cut by a content filter or a full context
  window runs, as was already so for the output limit. (LMCHAT-84, #228)
- When the answer of an MCP tool has a number that JSON does not allow, such as `NaN`, the error says that the
  tool call may have run. Thanks to Paradoxicaly. (#229, #234)
- Moving and grouping prims in big files is fast with the CLI and the MCP server: one prim in a file of
  100,000 took 2 to 2.5 s in place of 43 s on the test machine. (LMCHAT-86, #224)

### For contributors

- CI runs the Python tests on Windows too, and fails when a recorded evaluation is out of date. A change to
  what is sent to the model, such as a prompt or a tool, means recording it again. (LMCHAT-87, #223)

### Known gaps

- Moving part of a prim still takes that part from the prims that reference it and do not move, and the result
  does not say so. The move can be undone.
- In Kit, grouping part of a prim together with another prim that references it can still leave that other
  prim without the part: it is Kit's own `GroupPrims` command. The grouping can be undone. (LMCHAT-77)
- When a conversation almost fills the context window of a model in LM Studio, answers can be cut turn after
  turn. LM-Chat names the output limit as the cause and does not shorten the conversation. A new chat, or a
  larger context in LM Studio, helps.
- Newer Kit versions keep at most 10,000 undo entries by default. LM-Chat keeps editing when that history is
  full, but if an edit fails then, it can say that the rollback failed although the scene is as it was before.
  (LMCHAT-111)
- The approval prompt is narrower than intended. Its text can be read in full.
- Version 2.0.0 opens the chats that this one saves, but sends the declined turns again.

## [2.0.0] - 2026-12-23

A rewrite of the extension core. Design and rationale: `docs/architecture/ADR-006-core-v2.md`.
The entries below 2.0.0 describe the v1 code, which this release removes.

### Breaking changes

- One Python package, `orlandodorival.lm_chat`, split into nine layers (`domain`,
  `providers`, `scene`, `tools`, `agent`, `app`, `cli`, `mcp_server`, `kit`). Kit loads
  `orlandodorival.lm_chat.kit.extension`, which defines a single `IExt`
  (`LMChatExtension`). The `MyExtension` alias, which made Kit start the extension twice,
  is gone. (#156, #161, #163)
- The v1 code is removed: `core/`, `logic/`, `ui/`, `mcp/`, the old `extension.py` and the
  terminal CLI (`cli/`). (#162)
- v1 execution modes (immediate and plan), turbo mode, cluster and VRAM management and the
  AST allowlist "sandbox" are removed. Per-call user approval replaces the execution
  modes. (#159, #161, #162)
- Settings: v2 keeps the v1 file location, `~/.omni_lm_chat/settings.json`. The store
  (`app/settings.py`) reads v1 and v2 files and writes the v2 format (`schema_version`
  2). From v1 it drops the "Local Cluster" provider and v1's placeholder model names.
  API keys come from the environment variables named in a profile's `api_key_env` first,
  then from the file. (#163)
- Provider presets are LM Studio, Ollama, OpenAI, Gemini (native Gemini API), Gemini
  through its OpenAI-compatible endpoint (`gemini_openai`), Anthropic and NVIDIA. The v1 vLLM
  preset is not carried over. (#157, LMCHAT-39)
- Existing settings files are not changed: their Gemini profile keeps using the
  OpenAI-compatible endpoint. To use the native adapter, add a profile by hand with
  `"kind": "gemini"`,
  `"base_url": "https://generativelanguage.googleapis.com/v1beta"` and
  `"api_key_env": ["GEMINI_API_KEY", "GOOGLE_API_KEY"]`. (LMCHAT-39)
- New Kit dependencies: `omni.kit.pip_archive` (bundled aiohttp), `omni.kit.commands` and
  `omni.kit.usd_undo`. Kit 107.3.7 is tested; earlier Kit versions are no longer claimed.
  (#161)

### Added

- Domain contracts: frozen messages, tool calls and scene ops, the `StreamEvent` union,
  the `LMChatError` hierarchy, and Protocol ports for providers, scene, tools, approval
  and the agent loop. Import boundaries are checked by tests. (#156)
- Provider adapters on aiohttp: OpenAI-compatible Chat Completions and Anthropic Messages,
  streaming text, reasoning and tool calls, with model listing. Failures become one
  in-band `StreamError`, and secrets are redacted. (#157)
- Native Gemini adapter (`providers/gemini.py`, preset `gemini`) on
  `streamGenerateContent` with aiohttp and no Google SDK: streaming text and thoughts,
  single and parallel function calls, function responses, tool schemas converted to the
  subset Gemini accepts, thought signatures sent back in the part they came with, finish
  reasons and blocked prompts mapped to clear errors, and paged model listing. The key
  (`GEMINI_API_KEY`, else `GOOGLE_API_KEY`) goes only in the `x-goog-api-key` header.
  `scripts/smoke_gemini.py` runs a live check. (LMCHAT-39)
- Scene gateways: `KitSceneGateway` (Kit commands for each op inside one undo group, with
  rollback on failure) and `UsdSceneGateway` on usd-core for tests. (#160)
- `ToolCallingAgentLoop` with separate budgets for tool rounds, repairs and calls per
  round, and a final request, in which no tool can be called, when the tool-round or repair
  budget runs out. (#159)
- Typed scene tools: `scene_snapshot`, `describe_prim`, `find_prims` (READ) and
  `apply_scene_ops` (WRITE). (#159)
- When `apply_scene_ops` gets faulty arguments, the error lists every faulty op (at most 8)
  with the fields it accepts, the missing and the unknown ones, and says that nothing in
  the batch was applied. What it quotes from the call is cut, with hidden characters and `<`
  shown as escapes. An operation sent without the `ops` list is told to use it. (LMCHAT-41)
- The field of `apply_scene_ops` that names each operation is `action`, not `op` as in
  earlier 2.0.0 builds. (LMCHAT-41)
- `run_python` (EXTERNAL), with a lint preview in the approval prompt, run by
  `KitPythonExecutor` as one undo step. (#159)
- In-house MCP stdio client that speaks the 2026-07-28 revision and falls back to the
  `initialize` handshake of earlier revisions. MCP tools are EXTERNAL. (#159)
- omni.ui chat window (streaming transcript, Send, Stop) and `KitApprovalGate` prompt for
  WRITE and EXTERNAL calls. (#161)
- Kit test harness, `scripts/run_kit_tests.ps1`, with smoke, scene gateway and Python
  executor tests. (#161)
- CI on GitHub Actions: ruff, ruff format, pyright (strict) and pytest on Python 3.11 with
  the real usd-core. Release workflow gated on tag, version and CI. (#162)
- Kit-free `app` layer: settings store, chat history store (one JSON file per session,
  v1 files read too), atomic owner-only file writes, and `build_services`, which builds
  the agent graph from the settings. (#163)
- The Kit window runs the real `ToolCallingAgentLoop` with the provider, MCP servers and
  budgets from the settings. MCP servers start with the extension, close when it is
  disabled, and are killed by PID and process handle when Kit exits. (#163)
- `PrimDetail.world_bbox` (world-space bounds in `describe_prim`) and
  `ChatRequest.tool_choice`. (#163)
- Reasoning replay: Anthropic thinking blocks are sent back only after the last user
  message; Gemini 3 thought signatures round-trip through `ToolCall.signature`, to the
  Gemini host only. (#163)
- Kit end-to-end acceptance test (`kit/tests/test_acceptance.py`): scripted provider,
  real loop, `KitSceneGateway`, `KitPythonExecutor` and approval gate. (#163)
- CI: 80% branch-coverage gate on `evals/` and the package without `kit/`, JUnit and coverage reports
  kept per commit SHA, and `docs/QA_MATRIX.md`. (#165)
- READ tools `audit_missing_assets` (sublayers, references, payloads and asset attributes
  that do not resolve, with the authoring layer and prim, capped) and `get_layer_stack`
  (layers in strength order with anonymous, dirty, muted and missing flags and the edit
  target), on both scene gateways. Neither contacts another machine: the audit counts
  network paths, and variable expressions it cannot evaluate, as not checked. It also
  counts muted layers, files the stage has not opened and prims with value clips, and does
  not call itself complete when there are any. (LMCHAT-17)
- Command-line host, `python -m orlandodorival.lm_chat.cli --stage <file.usda>`: the same
  agent loop on a USD file with usd-core, without Omniverse. y/N approval prompts in the
  terminal (denied when stdin is not a terminal; `--approve-writes` covers WRITE only),
  `/undo` of a whole turn, saving only on `--save`, `--save-as` or `/save` (existing files
  need `--overwrite`; a stage file that changed on disk is not replaced), scripted runs
  with `--prompt`, `--json` event output, and `run_python` in the CLI process only with
  `--enable-run-python`. Scripts can use the headless API in `cli/session.py`
  (`open_stage`, `open_session`, `StageSession`). New `scene/usd_file.py`
  (`UsdFileStage`); `run_python` takes a `PythonHost` that describes where it runs;
  `build_services` takes host `extra_tools`. New `ApprovalDecision.AUTO_DENIED`, for a call
  the host refused without asking: the model is no longer told that the user denied it.
  (LMCHAT-37)
- MCP server, `python -m orlandodorival.lm_chat.mcp_server --stage <file.usda>`: the scene
  tools on a USD file for any MCP client, over stdio, on the official MCP Python SDK
  (optional extra `mcp-server`). Read-only by default; `--allow-writes` adds
  `apply_scene_ops` and `undo_last`, and `--save-to` adds `save_stage`, which never writes
  a file the stage uses. Those files are listed by a background process, so network
  shares that do not answer delay neither start-up nor each save. Results carry text and
  structured content. (LMCHAT-40)
- TypeScript agent, `ts/agent` (Node 26.13 or later): a command-line agent that streams from
  the OpenAI Responses, Anthropic Messages and Gemini APIs through their official SDKs, and
  calls the tools of MCP servers over stdio, LM-Chat's own included. It has budgets like the
  Python loop, asks before each tool that its server does not declare read-only, and prints
  JSON events with `--json`. Its tests replay provider streams from fixtures, and a CI job
  runs it against LM-Chat's MCP server. Live runs, with Claude and a local model, are listed in
  `ts/agent/README.md`; no OpenAI or Gemini call has succeeded yet. It is a separate program:
  the extension and the release zip do not contain it. (LMCHAT-42)
- Evaluation harness, `python -m evals`: twelve scenarios on USD stages, scored on the
  final stage, and on a fixed last line where the answer matters, without an LLM judge; an
  independent check that no write skipped approval;
  tool-call validity, latency, tokens and cost; a cost cap per run; live runs recorded as
  cassettes that CI replays without network or keys.
  The runs on the code of 2.0.0 are recorded in the repository: Claude Haiku 5.5, Sonnet 5.6 and
  Opus 5.6 passed 36 of 36 runs each, and a local gemma-4-12b-qat passed 31 of 36. The
  OpenAI-compatible adapter takes `upstream_url`, so that a proxy in front of the server
  does not change the request dialect. A live run stops at the first lost connection, and a
  run with missing results, or a replay of recordings of several runs, is reported as
  partial. `python -m evals rescore` updates recordings and reports after a change to the
  checks. (LMCHAT-41)
- The OpenAI-compatible adapter asks every server for token usage while streaming
  (`stream_options.include_usage`), LM Studio and Ollama included. A server that refuses the
  option gets the request again without it, and is not asked again. (LMCHAT-41)
- Saved chats in the Kit window (LMCHAT-22): each turn that ends without a provider error
  is saved, the newest chat comes back when the extension starts again, and a "Saved
  chats" list opens, filters (by title), refreshes and deletes chats (two clicks: Delete,
  then Confirm); New chat starts an empty one. A turn that a provider error ended is saved
  with the next good turn, when the user leaves the chat, or when the extension closes.
  The last two never replace a chat that another Kit app changed: a separate chat is
  saved. If its file is gone, leaving saves a new chat, with a notice, and closing saves
  nothing, unless a damaged version of the chat is in quarantine. If a chat cannot be saved when the user leaves it, it stays open, and
  only the separate "Discard and continue" button drops the unsaved turns, which the
  window names. Kit setting `/exts/orlandodorival.lm_chat/saveHistory` (default true). Headless logic in
  `app/sessions.py` (`SessionManager`).

### Fixed

- CLI and MCP server: `move_prim` and `group_prims` keep the prims where they are in the
  world, as in Kit, and update what points to them in the edited file: relationships such as
  material bindings, shader connections, inherits, and internal references and payloads, in
  every variant. A move that cannot keep the position (an animated transform, a parent with
  a zero scale, content inside an instance), or that puts a prim under one that references
  it, or under an inactive prim, fails and changes nothing. Other layers are not
  edited; the result names those that still point to the old path, and the prims that
  reference a moved prim and may have moved with it. (LMCHAT-17)
- CLI and MCP server: the default prim, path expressions (the members of a collection),
  relocates and the render settings prim follow a moved prim too. Before, a file that
  references the edited one by its default prim lost its content, and a collection its
  members, without a warning. `docs/CLI.md` names what a move does not update. The result
  warns when the default prim ends below another prim, where USD before 24.08 does not find
  it. (LMCHAT-17)
- CLI and MCP server: `set_transform` works on prims whose ops are not double3 translate and
  float3 rotate and scale, such as the double3 ops that Kit saves. (LMCHAT-17)
- `set_transform` turns a prim as asked (XYZ Euler degrees) when its rotate op has another axis
  order, such as the `rotateYXZ` that Kit adds to a camera when it first moves or turns it; the
  op keeps its order. In Kit such a prim, or a camera without a rotate op, got another
  rotation, and the CLI and MCP server failed with a raw USD error on such an op.
  `describe_prim` shows the XYZ angles of such an op next to its own. (LMCHAT-17)
- The approval prompt shows every digit of the numbers of `set_transform`. It rounded them to
  six: 1000001 was shown as 1e+06. (LMCHAT-17)
- The error for a settings file that is not valid JSON names the file without its folder, as
  for chat files. The full path is in the log. (LMCHAT-17)
- An operation that the stage refuses after approval, and the errors of the read tools, quote
  names and paths cut, with hidden characters and `<` shown as escapes, as faulty arguments
  already did. (LMCHAT-41)
- `set_attribute` refuses a number too large for a half or float attribute, which was stored as
  infinity and reported as applied. `set_transform` gives that reason too. (LMCHAT-41)
- MCP server: `save_stage` is refused when the list of the stage's files is incomplete,
  because a layer could not be opened (for example, locked by another program) or an open
  layer was missing while the list was made. The changes stay in memory, and the next
  `save_stage` makes the list again, so saving works once the cause is solved, unless another
  program has saved a layer that the stage has open. The process that makes the list ends with
  the server. (LMCHAT-40)
- MCP server: a scene can be saved when a layer in another folder names a file by its bare
  name (`@part.usda@`) and USD finds it beside the scene. The file was listed as missing, so
  saving stayed off. (LMCHAT-40)
- MCP server: saving again works after another program replaced one of the scene's files. On
  Linux the saved file could get the file number that the old one had, and the next save was
  refused as if both were the same file. (LMCHAT-40)
- Saving a USD file no longer overwrites a layer that the stage opened under a `\\?\C:\`
  name, or, for a target on a network share, under another name of that share. On Windows, a
  save tries again for a moment when another program has the file open. (LMCHAT-40)
- When a turn runs out of tool rounds or repairs, the last request now tells the model that
  no more tools can be used. The notice is in that request only and is not saved in the
  chat. (LMCHAT-37)
- That notice is now sent as the app's own words, outside every tool result: after them for
  Claude, and at the end of the system prompt for Gemini and OpenAI-compatible servers.
  Claude ignored it inside one, as it should with instructions in tool output, and gave no
  final answer. (LMCHAT-47)
- OpenAI-compatible servers: after a turn that failed, models whose chat template wants
  strict user/assistant turns (Mistral Small 3.2, Ministral 3, Mistral Nemo) no longer refuse
  every later message of that chat. The same goes for Ministral 3 after an empty answer. The
  saved chat does not change. (LMCHAT-47)
- A turn that ends with only a tool call written as text (Gemma, Hermes and Qwen syntax), or
  with nothing after a budget ran out, is reported as "The model gave no answer" in the CLI
  and the Kit window; the original text stays visible. In `--json`, `turn_finished` has an
  empty `answer` and the text in the new `raw_answer`. (LMCHAT-37)
- CLI: a `--prompt` run with a turn stopped by a budget, or without an answer, ends with the
  new exit code 3 instead of 0. (LMCHAT-37)
- A chat history file that is not valid JSON (whichever version wrote it), or a v2 file
  that is not a valid session, is moved unchanged to `<history folder>/quarantine/`,
  instead of being skipped or stopping the window. A file that cannot be used for another
  reason (an I/O error, a newer `schema_version`, a v1 file that is valid JSON but not a
  valid session) is left in place. The notice in the window names the files. (LMCHAT-22)
- The content of v1 chat files is never changed: going on with a v1 chat saves it as a new chat.
  Saved chats have no size limit; the 10 MB limit is for `import_json` only. (LMCHAT-22)
- Text with a lone surrogate no longer raises `TypeError` in the window or the approval
  prompt; it is shown as a `\u` escape. (LMCHAT-22)
- On Windows, a history or settings file that another process holds for a moment is
  tried again; temporary files of interrupted writes are deleted at startup. (LMCHAT-22)
- Saving text with a lone surrogate (half of a UTF-16 pair, which models and MCP servers
  can send) no longer fails with `UnicodeEncodeError`; it is written as a `\u` escape
  and read back unchanged. (LMCHAT-22)
- JSON nested thousands of levels deep, which Python cannot decode, no longer raises out of
  the turn. In tool arguments it is an invalid call, which the model may repair; in a
  provider's answer, a protocol error; from an MCP server, an ignored line, as is a number
  with too many digits. (LMCHAT-47)
- A tool call that the output limit cut off no longer breaks the chat. Its broken JSON went
  back to OpenAI-compatible servers in the history, and LM Studio answered HTTP 500 to the
  next request. With every provider, no call of such an answer runs now: the model is told
  which call was cut off, what it had sent and which calls to send again, and it counts as a
  repair. Calls with broken arguments go back empty, and the saved chat keeps the original
  text. (LMCHAT-47)
- An MCP server that needs over 5 s to start (a first `npx` download, an antivirus scan)
  no longer loses its tools: its late answer to the version probe is used. A server that
  answers nothing within 60 s is skipped with a message that says so. The 60 s are for the
  whole start, listing its tools included. (LMCHAT-45)
- Cancelling while MCP servers start or stop leaves none of them running: the cancellation
  takes effect once all have stopped. On Windows, a `taskkill` that hangs no longer blocks
  the close. (LMCHAT-45)
- Anthropic: tool calls run only when the response stopped to use tools. A refusal, output
  that never matched a schema, an output limit reached before any text or call, and a full
  context window now end the turn with an error that says so, instead of a blank answer.
  An API error message shows the wait the server asks for (`Retry-After`). (LMCHAT-43)
- Evaluation cost cap: cached prompt tokens are counted and priced, a missing final output
  count is charged as the worst case, and the prompt estimate is one token per byte; the
  old one was too low for Claude's tokenizer. Prices for `claude-sonnet-5-6` and
  `claude-opus-5-6`. (LMCHAT-43)
- Evaluation: a refused request (Claude, or a prompt blocked by Gemini) and an output limit
  reached before a usable answer are failed scenarios with their reason, not provider errors
  that make the run partial. (LMCHAT-43)
- OpenAI-compatible servers and Gemini: an answer whose thinking used up the output limit,
  with no text or tool call, ends the turn with an error that says so, as with Claude,
  instead of a blank answer. (LMCHAT-43)
- Anthropic: the last request of a turn, after its tool budget, keeps the tool list and sends
  `tool_choice: none`, so the thinking of the turn is kept. Other providers send what they
  sent before. (LMCHAT-43)
- A request that fails with a rate limit, an overload or another temporary server error
  before any output is sent again, twice at most. The wait is the one the server asks for,
  up to 60 s, or 2 s and 8 s; the CLI and the window show it, and Ctrl-C or Stop ends it. A
  spend cap or an empty balance is never retried. (LMCHAT-43)
- The CLI and the window say so when the model ends a turn without a final answer.
  (LMCHAT-43)
- Anthropic: the tools and the system prompt are cached between the requests of a turn, so
  a turn that uses tools costs less. The tools stay cached when the scene changes between
  turns. (LMCHAT-43)
- The cost cap of the evals counts the thinking that goes back to the model from the output
  tokens reported, the cache-write price, and the higher price of the US region. (LMCHAT-43)
- OpenAI: a request with tools that `api.openai.com` refuses is sent once more with
  `reasoning_effort: "none"`, because current models take tools in Chat Completions only that
  way. The model is remembered, so later requests are right the first time. If the second
  request is refused with another message, the error adds that the model may need the Responses
  API, which the Python adapter does not use. Tested against a scripted server only. (LMCHAT-23)
- Anthropic: an earlier answer that is only whitespace is no longer sent. The API refused such
  an answer in the history (2026-12-22; Claude Haiku 5.5, Sonnet 5.6 and Opus 5.6). (LMCHAT-23)
- Anthropic: a chat with tool calls from another server goes on. Call ids that the API does not
  accept, such as `functions.get_prim:0`, are sent as valid ones, the same for the call and its
  result; the saved chat does not change. (LMCHAT-23)
- A base URL that is not valid gives a clear error in the chat and in the model list, and is not
  tried again. (LMCHAT-23)
- MCP: half an emoji in the text of a server (a result, an error, a tool description or its
  schema) is replaced with U+FFFD. It was sent to the provider in every later request and
  saved with the chat. (LMCHAT-25)
- MCP: an answer with `NaN`, `Infinity` or a number out of range is refused as invalid JSON,
  and the call fails at once. It made every later request to the provider invalid. (LMCHAT-25)
- MCP: a long tool name with half an emoji no longer stops the chat from connecting. A tool
  that cannot be offered is skipped, the others and the other servers still work, and every
  server that started is stopped. (LMCHAT-25)
- Settings: an MCP server whose `args`, `env` or `enabled` has the wrong type is skipped, with
  a warning that names the server and the field. `"enabled": "false"` started the server, and
  numbers in `args` or `env` disappeared. A skipped server stays in the file. (LMCHAT-25)
- Settings: the warning about a v1 provider whose URL cannot be parsed no longer shows the user
  name and password in that URL. (LMCHAT-25)
- `scripts/release.py` prints the release steps of `AGENTS.md` instead of a direct push to
  `main`. (LMCHAT-25)
- `docs/LM_Chat_Product_Specification.docx`, which described v1 as the current product, is
  removed. (LMCHAT-25)

### Changed

- Single license: Apache-2.0, with SPDX headers in the extension's source files. (#158)
- Tests run without Kit mocks, and never write to the real home directory. (#162)
- The README is shorter and written for reviewers. The CLI, MCP server and configuration
  references moved to `docs/CLI.md`, `docs/MCP_SERVER.md` and `docs/CONFIGURATION.md`.
  (LMCHAT-34)
- In Omniverse the extension is called **LM Chat**: its title in the Extensions window, the chat window
  and the approval prompt. It has a new description, icon and preview image, and a short page and changelog
  of its own instead of the repository's. The extension ID is still `orlandodorival.lm_chat`. (LMCHAT-78)
- The repository has a contributing guide, a security policy, a code of conduct, an accessibility page, and
  templates for issues and pull requests. (LMCHAT-79)

### Security

- Every tool declares an effect (READ, WRITE, EXTERNAL); the agent loop asks the user
  before each WRITE and EXTERNAL call. (#159)
- `run_python` is documented as trusted code that is always confirmed, not a sandbox.
  (#159)
- MCP and `run_python` output reach the model in an escaped untrusted-data envelope, and
  the window marks them as untrusted. (#159, #161)
- `repr` hides secrets: `ProviderConfig` shows no API key or extra headers and redacts
  the base URL; `McpServerConfig` shows only how many `args` and `env` entries it has.
  (#156, #159, #163)
- MCP server processes inherit only an allowlist of environment variables plus their
  configured `env`, so provider API keys in Kit's environment do not reach them. (#163)
- Settings and session files are written atomically with mode `0o600`. (#163)
- Adversarial tests (`tests/v2/security`): a scripted model that obeys text injected
  through MCP output, scene text and tool results cannot run a WRITE or EXTERNAL call
  without approval, a denial leaves the stage unchanged, text that imitates tool calls or
  chat roles never becomes one, and looping models are stopped by the tool-round and
  repair budgets. (#167)
- The untrusted-data envelope also escapes closing tags disguised with fullwidth forms or
  invisible characters. (#167)
- Approval prompts for `run_python` and MCP calls show hidden characters (bidirectional
  overrides, zero-width, tag, filler and control characters, and a lone carriage return)
  as escapes, and `run_python`'s lint names the lines that hold them. (#167)
- An MCP server can no longer fake its own approval prompt through a tool name: the name is
  quoted on one line, escaped and cut to 120 characters. MCP arguments are never cut in the
  prompt; a call that takes more than 20,000 characters to show is refused. (LMCHAT-47)
- After the user denies a call, the agent loop refuses an identical one (same tool, same
  arguments) for the rest of the turn without asking again. A different call still asks,
  and approvals are never remembered this way. (LMCHAT-47)
- `apply_scene_ops` previews and lint warnings show hidden characters as escapes, one op per
  line. The lint lists risky calls first and at most 20 lines with hidden characters.
  (LMCHAT-47)
- Provider error text is redacted before it is cut to its length limit, so a key at the
  cut is no longer partly shown. (#167)
- Provider requests no longer follow redirects. The Anthropic and Gemini keys and extra headers
  could reach another host, and a 302 turned the request into a GET. The error names the status
  and asks to check the base URL. (LMCHAT-23)
- A base URL that cannot be parsed no longer reaches the log, with any password in it.
  (LMCHAT-23)

### Known gaps

- No live call to OpenAI or Gemini has succeeded yet. Inside Kit, the functional scenarios ran with one
  local model, and Claude only answered and moved a prim in the frame-time runs.
- The Python adapter for OpenAI uses Chat Completions: current models use tools there without
  reasoning, and models that take tools only in the Responses API do not work with it. The
  TypeScript agent uses the Responses API. (LMCHAT-23)
- The release ZIP was checked in a clean Kit SDK 107.3.7, not in a full Kit app.
- Kit 110: loads in Kit 110.1.x (maintainer check, 2026-12-15); test suite not run.
- Moving or grouping a part of a prim that another prim references can leave that other prim without
  the part, or with an empty one, and the result does not say so. Seen in the CLI and the MCP server;
  expected in Kit too, not tried there. The moved part keeps its content, and the move can be undone.
  (LMCHAT-77)
- In Kit, the viewport misses the target, 60 frames per second at the 95th percentile, during an edit
  and for some seconds after it. At Kit's default limit that happens with and without LM-Chat, with
  Claude as the provider. Record: `docs/acceptance/kit-claude.md`. (LMCHAT-24)

## [1.1.0] - 2026-10-14

### Añadido (Features)
- **Estandarización Omniverse Kit Layout & Registro Comunitario:**
  - Migración al layout estándar `exts/orlandodorival.lm_chat/` para cumplimiento estricto con NVIDIA Community Registry.
  - Actualización del namespace técnico a `orlandodorival.lm_chat` evitando colisiones con prefijos reservados de NVIDIA.
  - Incorporación de recursos visuales oficiales `data/icon.png` (256x256) y `data/preview.png` (800x450).
  - Configuración multicanal de instalación en Omniverse Extension Manager (Git URL, Community Registry con topic `omniverse-kit-extension`, Release ZIP).
- **Soporte Nativo para Modelos de Razonamiento (Reasoning Models):**
  - Detección automática mediante regex de modelos tipo o1, o3, DeepSeek R1 y Claude Thinking (`is_reasoning_model`).
  - Adaptación transparente de payload (omisión de `temperature` y mapeo a `max_completion_tokens`).
  - Parseo asíncrono en tiempo real de etiquetas `<think>...</think>` y campos nativos `reasoning_content`.
  - Componente de interfaz colapsable `CollapsibleFrame` para visualizar el flujo de pensamiento sin saturar el chat.
  - Aislamiento de seguridad: el extractor de código ReAct ignora estrictamente bloques dentro de `<think>`.
- **Inspección y Edición Avanzada de OpenUSD:**
  - `USDInspector` (`IUSDInspector`): auditoría automática de texturas y referencias rotas (`audit_missing_assets`), consulta jerárquica por tipo, ruta o atributo (`find_prims_by_query`), y estado de la pila de capas (`get_layer_stack_status`).
  - `USDController` (`IUSDController`): transformaciones 3D matriciales (`transform_prim`), enlace de materiales MDL (`bind_material`), y agrupación jerárquica de prims (`group_prims`).
  - Transacciones atómicas de mutación USD encapsuladas en `omni.kit.undo` con soporte total para `Ctrl+Z` y `Ctrl+Y`.
- **Modos Duales de Ejecución (Inmediato vs Planificación y Confirmación):**
  - Selector interactivo en cabecera de chat: ⚡ Inmediato vs 📝 Plan.
  - Generación de tarjetas estructuradas de previsualización de cambios USD (`PlanCard`) con botones de acción `[✓ Ejecutar en Stage]` y `[✕ Cancelar]`.
  - Verificación previa del Stage antes de cualquier mutación destructiva.
- **Políticas de Seguridad Espacial (Spatial Security Policies):**
  - `SpatialSecurityPolicy` (`IAgentPolicy`): análisis estático de código Python mediante AST.
  - Bloqueo preventivo de módulos peligrosos (`subprocess`, `socket`, `shutil`, `pty`, etc.).
  - Límites de iteración para bucles `for` y `while` previniendo cuelgues del bucle de renderizado a 60 FPS.
  - Protección de rutas críticas reservadas del escenario (`/OmniverseKit_Root`, `/Render`, etc.).
- **Modo Turbo & Arquitectura de Herramientas MCP:**
  - Micro-lotes de tokens streaming en bucle asíncrono para maximizar rendimiento sin bloquear el renderizado Kit a 60 FPS.
  - Registro dinámico y configuración de servidores Model Context Protocol (`MCPServerConfig`).
- **Ventana de Ajustes Multi-Proveedor y Diagnóstico Avanzado:**
  - Ventana modal `SettingsWindow` para configuración de credenciales y endpoints (LM Studio, Ollama, Gemini, OpenAI, Claude).
  - Descubrimiento dinámico de modelos en caliente (`fetch_remote_models`).
  - Motor de diagnósticos inteligentes (`DiagnosticsEngine`) y registro circular estructurado (`LMStructuredLogger`).
- **Alineación de Catálogo Octubre 2026:**
  - Integración de Gemini 3.8 / 3.7 Flash, Claude Opus 5.5 / Sonnet 5.5, OpenAI GPT-6 Astra / Sol, DeepSeek V4 / R1, Llama 4, Qwen 3.6 y Nemotron 3.5.

### Corregido (Fixes)
- Resiliencia en lectura de sesiones de historial ante bloqueos transitorios de archivos en Windows (`PermissionError [WinError 13]`).
- Limpieza de corrutinas asíncronas huérfanas en cierre de ventana de ajustes.
- Validación de esquemas URL no HTTP en cliente de red.
- Aislamiento estricto del entorno de ejecución dinámica OpenUSD con enlace explícito de `__builtins__` en `USDController`.
- Optimización de búsqueda de historial de chat a una sola pasada en disco y persistencia JSON compacta sin sobrecoste de formato.
- Sanitización de rutas e identificadores de sesión en importación JSON previniendo directory traversal, con permisos restrictivos `0o600`/`0o700`.
- Incorporación de botón para liberación de VRAM en LM Studio y selector de balanceo de carga para clústeres locales.

## [1.0.0] - 2026-09-14

### Añadido (Features)
- **Marca Comercial LM-Chat™:** Estandarización de la marca comercial y del ID técnico oficial `omni.lm_chat` para NVIDIA Omniverse Kit.
- **Configuración de Extensión Kit:** Creación de `config/extension.toml` compatible con Omniverse Kit SDK 105, 106 y 107+.
- **CLI Empresarial LM-Chat:** Implementación de `cli/lmchat_cli.py` con consola interactiva REPL, comandos slash (`/switch`, `/model`, `/url`, `/key`, `/status`, `/clear`, `/exit`) y ejecución directa *headless*.
- **Router Multi-Proveedor de Inferencia:** Soporte streaming asíncrono para LM Studio (`:1234`), Ollama (`:11434`), vLLM (`:8000`) y APIs Cloud (Google Gemini 3.6 Flash/Pro, OpenAI, Anthropic).
- **Serializador de Contexto Espacial OpenUSD:** Extracción en tiempo real de jerarquías de prims, matrices de transformación, propiedades de iluminación y materiales MDL.
- **Bucle ReAct y Self-Healing:** Intercepción de excepciones (`Sdf.PathError`, `Tf.DiagnosticMark`) con autorreflexión y autocorrección automática del código Python.
- **Registro de Herramientas MCP (Model Context Protocol):** Cliente JSON-RPC 2.0 para lectura de especificaciones de diseño y documentos externos.
- **Suite de Pruebas Unitarias:** 37 pruebas automatizadas de caja blanca y de integración cubriendo interfaz gráfica, router, MCP y OpenUSD.
- **Documentación de Producto:** Especificación oficial en Markdown (`docs/PRODUCT_BRANDING.md`) y formato Word (`docs/LM_Chat_Product_Specification.docx`).

### Corregido (Fixes)
- Soporte para codificación UTF-8 en terminales de Windows 11 sin errores por emojis o caracteres multilingües.
- Corrección de la aplicación de masa dinámica en PhysX (`UsdPhysics.MassAPI`).
- Mocks aislados de Omniverse para ejecución multiplataforma sin depender del entorno 3D abierto.

## v1.2.0 (2026-10-14)

### Feat

- **engine**: implement reasoning models, usd inspector, execution modes, turbo mode, and v1.1.0 release (#118)
- **history**: implement local persistent chat history manager with GUI and CLI integration (#89)
- **security**: add input validation and DoS protection to USDController (#58)
- **versioning**: install professional automated SemVer release pipeline (#47)
- **branding**: standardize commercial trademark LM-Chat and omni.lm_chat extension ID (#46)
- **demo**: add autonomous industrial robotics manufacturing cell script (#45)
- **usd_context**: implement StageContextSerializer for OpenUSD JSON spatial context (#43)
- **mcp**: implement Omniverse MCP Client Registry (#42)
- **ui**: implement primary native omni.ui chat GUI and MDV architecture (#41)
- implement asynchronous multi-provider InferenceRouter and CLI Harness (#36)
- **core**: introduce interface contracts for parallel Jules swarm execution (#37)
- **infra**: add AGENTS.md, Jules CI suite with Omniverse mocks, and architecture diagram (#34)

### Fix

- **security**: validate URL scheme in NetworkClient to prevent SSRF and local file access
- **security**: sanitize router inputs, validate URL schemes and strip CRLF (#57)
- **ci**: adapt release pipeline push step for GitHub branch protection rules (#50)
- **test**: eliminate race conditions and 10s artificial sleep in MCP tests (#49)
- **cli**: enforce UTF-8 stream encoding for Windows consoles (#44)

### Perf

- **usd**: optimize OpenUSD stage hierarchy depth calculation and visibility lookup
- **mcp**: break stdout reader loop on stream EOF in MCP server connection
- **ci**: optimize workflow execution, add pip caching and path filters (#66)
- **usd**: optimize USD context serialization and pre-compile regexes (#56)

## v0.0.37 (2026-05-08)

### Feat

- implement self-healing loop for AI code generation in omniverse extension
- Implement Omniverse Spatial Agent logic
