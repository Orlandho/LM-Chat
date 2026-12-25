# LM Chat on a Linux server

The command line (`lmchat`) and the MCP server (`lmchat-mcp`) run without Omniverse, a graphics card or
a screen, on x64 and ARM64. Together, with their libraries, they take about 280 MB of disk. The server takes
about 170 MB of memory with a small scene. [CLI.md](CLI.md) and [MCP_SERVER.md](MCP_SERVER.md) say what they
do; this page is about installing and running them.
[CI](https://github.com/Orlandho/LM-Chat/actions/workflows/test.yml) installs the package on a clean Ubuntu
24.04, builds the image and uses both.

## Install

On Ubuntu 24.04, install `pipx` once: `sudo apt update && sudo apt install -y pipx`. It gives LM Chat a
Python environment of its own; Ubuntu refuses a plain `pip install` outside one. Another system needs
Python 3.11 to 3.14 with glibc 2.28 or later, so not Alpine.

Each [release](https://github.com/Orlandho/LM-Chat/releases) from 2.1.0 has the package
`omni_lm_chat-X.Y.Z-py3-none-any.whl`. Install it for every user of the server, with the version you want:

```bash
sudo PIPX_HOME=/opt/pipx PIPX_BIN_DIR=/usr/local/bin pipx install \
  https://github.com/Orlandho/LM-Chat/releases/download/vX.Y.Z/omni_lm_chat-X.Y.Z-py3-none-any.whl
```

- **Newest code,** or before 2.1.0 is out: `git+https://github.com/Orlandho/LM-Chat.git@develop` in place
  of the address. It needs `git`.
- **Only for you,** without `sudo`: leave out the two `PIPX_` variables. The commands are then in
  `~/.local/bin`, which may not be in the `PATH` of a service or of SSH: write their full path there.
- **Another version:** the same command with `--force` after `install`. **Remove it:**
  `sudo PIPX_HOME=/opt/pipx PIPX_BIN_DIR=/usr/local/bin pipx uninstall omni-lm-chat`.

Try it with the example scene. No model is needed: the server opens the scene, writes the names of its
tools and ends, because nobody is connected.

```bash
curl -fLO https://raw.githubusercontent.com/Orlandho/LM-Chat/main/examples/stages/gemini_industrial_cell.usda
lmchat-mcp --stage gemini_industrial_cell.usda < /dev/null
```

With a model, the command line reads the scene and answers. This one is in LM Studio on another computer;
[CONFIGURATION.md](CONFIGURATION.md#providers) has the other providers.

```bash
export LM_CHAT_PROVIDER=lm_studio LM_CHAT_BASE_URL=http://192.0.2.10:1234/v1 LM_CHAT_MODEL="<model id>"
lmchat --stage gemini_industrial_cell.usda --prompt "What is in this scene?"
```

**LM Studio answers only its own computer** until you turn on "Serve on Local Network" in its server settings,
or start it with `lms server start --bind 0.0.0.0`. Then anyone on that network can use it, so turn on
"Require Authentication" too. The `lm_studio` profile sends no key: use `LM_CHAT_PROVIDER=openai`, with the
same address, and the token of LM Studio in `OPENAI_API_KEY`.

**With LM Chat in WSL and LM Studio in Windows,** on the same computer, `localhost` in WSL is not Windows and
the address of Windows does not answer either, for the reason above. There are two ways, from the
documentation of [WSL](https://learn.microsoft.com/en-us/windows/wsl/networking) and
[LM Studio](https://lmstudio.ai/docs/developer/core/server/serve-on-network), not tried yet with LM Chat:

- **Windows 11 22H2 or later:** put the lines below in `.wslconfig`, in your Windows user folder, and run
  `wsl --shutdown`, which stops every WSL system that is running. After that,
  `LM_CHAT_BASE_URL=http://127.0.0.1:1234/v1` reaches LM Studio, which stays closed to the network.

  ```ini
  [wsl2]
  networkingMode=mirrored
  ```

- **Any other:** open LM Studio to the network as above, and use the address that
  `ip route show default | awk '{print $3}'` writes in WSL. The Windows firewall may ask for permission.

## Use the MCP server from another computer

`lmchat-mcp` is not a service that stays running: the MCP client starts one for each session and talks to
it over stdin and stdout. It opens no port. On another computer, the client starts it through SSH. This was
tried with the client of the MCP Python SDK, not yet with Claude Desktop or Claude Code:

```json
{
  "mcpServers": {
    "lm-chat": {
      "command": "ssh",
      "args": ["-T", "-o", "BatchMode=yes", "user@server", "lmchat-mcp --stage /srv/scenes/scene.usda"]
    }
  }
}
```

- Connect once by hand before, with `ssh user@server`, to accept the key of the server. The client cannot
  answer questions, so SSH has to work with a key and without a password.
- The server ends when the client or the connection does. Changes that were not saved are lost, unless you
  use [`--save-on-exit`](MCP_SERVER.md).

**Whoever can start the server has the rights of its user:** it opens any scene that this user can read.
Keep it behind SSH, and do not put a program in front of it that opens a port. For somebody who only needs
one scene, use a key that can only start this command, in `~/.ssh/authorized_keys` on the server. With
`--read-only` it stays so whatever the [settings file](MCP_SERVER.md#for-a-usd-file) of that user says:

```text
restrict,command="/usr/local/bin/lmchat-mcp --stage /srv/scenes/scene.usda --read-only" ssh-ed25519 AAAA... name
```

## Run the command line as a service

`lmchat --prompt` does its turns and ends, so systemd can run it at fixed times. This example asks about a
scene every day. Put the key and the model in a file that only root can read, never in the command, where
every user can see it:

```bash
sudo install -d -m 755 /etc/lm-chat
sudo install -m 600 /dev/null /etc/lm-chat/env
sudoedit /etc/lm-chat/env
```

```ini
LM_CHAT_PROVIDER=anthropic
LM_CHAT_MODEL=<model id>
ANTHROPIC_API_KEY=<key>
```

`/etc/systemd/system/lm-chat.service`:

```ini
[Unit]
Description=LM Chat checks a scene
Wants=network-online.target
After=network-online.target

[Service]
Type=oneshot
# A user that exists only while it runs, without a home folder, that cannot write on the disk.
DynamicUser=yes
EnvironmentFile=/etc/lm-chat/env
ExecStart=/usr/local/bin/lmchat --stage /srv/scenes/scene.usda --prompt "Which files are missing?"
# How lmchat ends when systemd stops it.
SuccessExitStatus=143
```

`/etc/systemd/system/lm-chat.timer`:

```ini
[Unit]
Description=LM Chat checks a scene every day

[Timer]
OnCalendar=daily
Persistent=true

[Install]
WantedBy=timers.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now lm-chat.timer
sudo systemctl start lm-chat.service   # run it now
journalctl -u lm-chat.service
```

- The scene must be readable by every user, or by a group that you add with `SupplementaryGroups=`.
- Nobody is there to approve changes, so they are denied, unless the settings file has
  [`stage_changes`](CONFIGURATION.md#stage-changes-without-asking) `approve-writes`: `--ask` in the command keeps them
  denied then too. To let the model change a copy, add
  `StateDirectory=lm-chat` to the unit and
  `--approve-writes --save-as /var/lib/lm-chat/out.usda --overwrite` to the command.
- A turn that fails makes the unit fail: see the [exit codes](CLI.md).

## Docker

One image has both commands. It has no home folder, runs as a user without rights or as any other, and works
with a disk that is read-only. Build it from the code of a branch or of a release from 2.1.0, or with
`docker build -t lm-chat .` in a clone:

```bash
docker build -t lm-chat "https://github.com/Orlandho/LM-Chat.git#develop"
```

It takes about 400 MB of disk. Mount the folder of your scenes in `/scenes`, and run it as yourself so that it can
read them:

```bash
docker run --rm -i --init --read-only --network none --user "$(id -u):$(id -g)" \
  -v "$PWD:/scenes:ro" lm-chat lmchat-mcp --stage scene.usda
docker run --rm -it --init --read-only --env-file lm-chat.env --user "$(id -u):$(id -g)" \
  -v "$PWD:/scenes:ro" lm-chat lmchat --stage scene.usda
```

- The first is what an MCP client starts. It needs no network. Take `:ro` away to save next to the scene.
- The second opens a chat. `lm-chat.env` has the same lines as `/etc/lm-chat/env` above: make it readable
  only by you, with `chmod 600`. A model on the same machine needs `--network host`.
- `--init` lets `docker stop` end a container that is still opening a scene. After that it is not needed.

## Know what it did

With `LM_CHAT_ACTIVITY_LOG=json` in the environment file, `lmchat` writes one line on stderr for each turn and each
tool call: when, how long, the tokens, which tool, who or what approved it and how it ended. The journal of systemd
and `docker logs` keep them. They have no keys and nothing of the conversation or the scene.
[Every field](CONFIGURATION.md#what-the-agent-did). For example:

```bash
journalctl -u lm-chat.service -o cat | grep '^{"type": "turn"' | jq '{started, outcome, input_tokens, output_tokens}'
```

## Test the extension in Omniverse Kit

This part is for contributors with a Kit SDK and a server that has an NVIDIA RTX graphics card. The tests of
the window and of the scene run inside Kit, and `scripts/run_kit_tests.sh` starts them. **Nobody has run it on
Linux with a real Kit yet:** CI tries the script with a program that prints what Kit prints. If you run it,
please send a
[compatibility report](https://github.com/Orlandho/LM-Chat/issues/new?template=compatibility_report.yml), also
if everything passed.

What the server needs:

- **Ubuntu 22.04 or later and NVIDIA's driver,** in a version that
  [NVIDIA lists for Kit](https://docs.omniverse.nvidia.com/dsx/latest/common/technical-requirements.html).
  `nvidia-smi` has to show the card. No display, desktop or X server.
- **Libraries that a small Ubuntu lacks.** We found no list for Kit. These are the ones that NVIDIA installs in
  [its image of Isaac Sim](https://github.com/isaac-sim/IsaacSim/blob/main/tools/docker/Dockerfile), a Kit app,
  on Ubuntu 24.04:
  `sudo apt install libatomic1 libegl1 libgl1 libglib2.0-0 libglu1-mesa libglx0 libgomp1 libnghttp2-14 libsm6 libxi6 libxrandr2 libxt6`.
- **A Kit SDK.** [kit-app-template](https://docs.omniverse.nvidia.com/kit/docs/kit-app-template/latest/docs/kit_sdk_overview.html)
  downloads it when you build an app with it. The program is then `_build/linux-x86_64/release/kit/kit`.
- **A normal user.** Kit does not start as root, and the script says so. In a container where root is the only
  user, `OMNI_KIT_ALLOW_ROOT=1` allows it.
- **Internet the first time,** for the extensions that the SDK does not bring.

```bash
git clone --branch develop https://github.com/Orlandho/LM-Chat.git
cd LM-Chat
./scripts/run_kit_tests.sh --kit ~/kit-app-template/_build/linux-x86_64/release/kit/kit
```

The last line is `Passed.`, or says why not:

| Exit code | Meaning |
|---|---|
| 0 | Every test process passed, and as many tests ran as `kit/tests/` has |
| 2 | Wrong call: nothing was started |
| 3 | Kit found no failure, but tests are missing. With `--filter`, none ran |
| 124 | Kit was still running after the time limit, 30 minutes unless you give `--time-limit SECONDS` |
| 129, 130, 143 | You closed the terminal, pressed Ctrl+C or stopped the script |
| Another one | The code of Kit: a test failed, or Kit crashed |

When the script ends, it also ends Kit and every process that Kit started. The data, the logs
and the downloaded extensions stay in `~/.cache/lm_chat_kit_tests`, or in the folder that you give with
`--portable-root`. The script refuses the folders where Omniverse keeps your own data. `--help` shows the
other options.
