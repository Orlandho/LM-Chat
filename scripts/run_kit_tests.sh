#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
#
# Runs the LM-Chat Kit tests in a real, windowless Kit process on Linux. It needs no display.
#
# The twin of run_kit_tests.ps1, which says what the launch does: omni.kit.test starts one child
# Kit process for each [[test]] of exts/orlandodorival.lm_chat/config/extension.toml, and missing
# extensions come from the registry into a cache under the portable root. Keep both launches equal.
# This script also has a time limit, after which nothing of the run is left running.
#
# It needs bash 4.4, coreutils, grep and sed, which every Linux with glibc has.

set -euo pipefail

usage() {
    cat << 'END'
Usage: scripts/run_kit_tests.sh --kit PATH [options]

  --kit PATH            The kit program of a Kit SDK, or kit/kit in a kit-app-template build.
                        Default: the environment variable KIT_EXE.
  --portable-root PATH  Folder for the data, logs and registry cache of Kit. Reused between runs,
                        so downloads happen once. Default: lm_chat_kit_tests in ~/.cache.
  --log FILE            Where to save the console output. Default: kit-tests.log in the portable root.
  --filter TEXT         Run only the tests whose name contains TEXT, such as test_smoke.
  --time-limit SECONDS  Stop everything after this time. Default: 1800.
  -h, --help            Show this help.

Exit code: 0 when every test process passed and every test ran, 2 for a wrong call, 3 when Kit found
no failure but fewer tests ran than kit/tests has, 124 after the time limit, and Kit's own code when
Kit fails. The last line says which.
END
}

fail() {
    printf 'run_kit_tests.sh: %s\n' "$1" >&2
    exit 2
}

kit=${KIT_EXE:-}
portable_root=
log=
filter=
time_limit=1800
while (($# > 0)); do
    case $1 in
        -h | --help)
            usage
            exit 0
            ;;
        --kit | --portable-root | --log | --filter | --time-limit) (($# > 1)) || fail "$1 needs a value." ;;
        *) fail "Unknown option: $1. See --help." ;;
    esac
    case $1 in
        --kit) kit=$2 ;;
        --portable-root) portable_root=$2 ;;
        --log) log=$2 ;;
        --filter) filter=$2 ;;
        --time-limit) time_limit=$2 ;;
    esac
    shift 2
done
[[ $time_limit =~ ^[1-9][0-9]{0,8}$ ]] || fail "--time-limit needs a number of seconds, not '$time_limit'."
if [[ ! -f $kit || ! -x $kit ]]; then
    fail "No kit program there. Pass --kit or set KIT_EXE (current value: '$kit')."
fi
# Kit ends at once as root, so that it leaves no files that only root can open. Whether to go on is
# for whoever runs this to say, with Kit's own variable.
if [[ $(id -u) == 0 && ${OMNI_KIT_ALLOW_ROOT:-0} == 0 ]]; then
    fail "Kit does not start as root. Use a normal user, or set OMNI_KIT_ALLOW_ROOT=1 to accept it."
fi

kit=$(realpath -s -- "$kit") # not through links: a build can have kit/ as one
kit_dir=$(dirname -- "$kit")
repo_root=$(dirname -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")")
home=~ # also without HOME
portable_root=$(realpath -m -- "${portable_root:-${XDG_CACHE_HOME:-$home/.cache}/lm_chat_kit_tests}")

# The run writes and caches extensions under the portable root. Refuse the data folders that Kit and
# its apps share, so a run can never write to, or prune, them. An omniverse.toml can move them
# (https://docs.omniverse.nvidia.com/kit/docs/kit-manual/latest/guide/tokens.html).
kit_data=(
    "$home/.local/share/ov" "$home/.cache/ov" "$home/.nvidia-omniverse" "$home/Documents/Kit"
    ${XDG_DATA_HOME:+"$XDG_DATA_HOME/ov"} ${XDG_CACHE_HOME:+"$XDG_CACHE_HOME/ov"}
)
omniverse_toml=${OMNI_CONFIG_PATH:-$home/.nvidia-omniverse/config}/omniverse.toml
if [[ -r $omniverse_toml ]]; then
    moved="s/^[[:space:]]*(paths\.)?(data|cache|logs)_root[[:space:]]*=[[:space:]]*[\"']([^\"']+)[\"'].*/\3/p"
    mapfile -t -O "${#kit_data[@]}" kit_data < <(sed -nE "$moved" "$omniverse_toml")
fi
# What is in the portable root counts too: a link, or a data folder that was moved there.
mapfile -t -d '' used < <(realpath -mz -- "$portable_root" "$portable_root"/*)
for folder in "${kit_data[@]}"; do
    folder=$(realpath -m -- "$folder")
    for path in "${used[@]}"; do
        if [[ $path/ == "$folder"/* ]]; then
            fail "--portable-root must not be inside $folder, or lead there (Kit's shared data and extension cache)."
        fi
    done
done

# One line for each test: a method of a test class. tests/test_run_kit_tests.py checks this rule.
tests_dir=$repo_root/exts/orlandodorival.lm_chat/orlandodorival/lm_chat/kit/tests
expected=$(cat -- "$tests_dir"/test*.py | grep -cE '^    (async )?def test_') || fail "No tests in $tests_dir."

mkdir -p -- "$portable_root" || fail "Cannot make the folder $portable_root."
log=${log:-$portable_root/kit-tests.log}
: > "$log" || fail "Cannot write $log."

# The registry settings must reach the child test processes too (testExtArgs).
registry_settings=(
    "--/exts/omni.kit.registry.nucleus/cachePath=$portable_root/registry-cache"
    "--/exts/omni.kit.registry.nucleus/cachePrune/enabled=false"
)
kit_args=(
    --no-window
    --enable omni.kit.test
    --enable omni.kit.loop-default
    "--/app/enableStdoutOutput=0"
    "--/exts/omni.kit.test/testExts/0='orlandodorival.lm_chat'"
    "--/exts/omni.kit.test/testExtOutputPath=$portable_root/testoutput"
    --portable-root "$portable_root"
    "--/telemetry/mode=test"
    "${registry_settings[@]}"
)
for i in "${!registry_settings[@]}"; do
    kit_args+=("--/exts/omni.kit.test/testExtArgs/$i=${registry_settings[i]}")
done
if [[ -n $filter ]]; then
    kit_args+=("--/exts/omni.kit.test/runTestsFilter=$filter")
fi
# Extension folders of the SDK (kit-sdk layout) or of a kit-app-template build
# (kit in <build>/kit, extensions next to it in <build>).
kit_args+=(--ext-folder "$repo_root/exts")
for base in "$kit_dir" "$(dirname -- "$kit_dir")"; do
    for name in exts extscache apps; do
        if [[ -d $base/$name ]]; then
            kit_args+=(--ext-folder "$base/$name")
        fi
    done
done

# Kit starts more processes, which can outlive it or leave its process group. So each run has a mark
# in the environment, which they all inherit.
kit_pid=
run_id=$$-$RANDOM$RANDOM

# Send a signal to all that is left of the run. Fails when nothing is left; 0 only asks.
signal_run() {
    local targets
    mapfile -t targets < <(grep -lszx -- "LM_CHAT_KIT_TESTS_RUN=$run_id" /proc/[0-9]*/environ | cut -d / -f 3)
    kill -s "$1" -- "-$kit_pid" "${targets[@]}" 2> /dev/null
}

# End all that is left of the run: five seconds to do it in order, and then by force.
stop_run() {
    local i
    trap '' HUP INT TERM # a second Ctrl+C must not leave Kit running
    if [[ -z $kit_pid ]] || ! signal_run TERM; then
        return 0
    fi
    for ((i = 0; i < 25; i++)); do
        sleep 0.2
        signal_run 0 || return 0
    done
    for ((i = 0; i < 25; i++)); do
        signal_run KILL || return 0
        sleep 0.2
    done
    echo "Some processes of this run could not be ended: ps -e shows them." >&2
    kit_pid= # do not try again at the exit
}
trap stop_run EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

# Kit adds its summary to this file, which keeps the older runs.
results=$portable_root/testoutput/ext_test_results.txt
older_bytes=0
if [[ -f $results ]]; then
    older_bytes=$(wc -c < "$results")
fi

printf '%-14s %s\n' "Kit:" "$kit" "Portable root:" "$portable_root" "Log:" "$log"
SECONDS=0
set -m # Kit gets a process group of its own
LM_CHAT_KIT_TESTS_RUN=$run_id "$kit" "${kit_args[@]}" < /dev/null >> "$log" 2>&1 &
kit_pid=$!
set +m
# Kit writes to the file, not to a pipe: a process that it leaves behind cannot keep this one waiting.
tail -n +1 -s 0.2 -f --pid="$kit_pid" -- "$log" &
tail_pid=$!

while kill -0 "$kit_pid" 2> /dev/null; do
    if ((SECONDS >= time_limit)); then
        stop_run
        kill "$tail_pid" 2> /dev/null || true # Kit can be stuck in the driver, where nothing ends it
        echo "Failed: Kit was still running after $time_limit seconds (--time-limit), and was stopped."
        exit 124
    fi
    sleep 0.2
done
kit_code=0
wait "$kit_pid" 2> /dev/null || kit_code=$?
wait "$tail_pid" || true

# The summary has a line for each test process, "[   ok   ] [ 18.6s] orlandodorival.lm_chat (Count: 97)".
# Kit 107 also prints it, and Kit 110 has it only in the file: a line in both counts once. A line with a bar
# comes from a test process itself.
declare -A counts=()
summary='^[^|]*orlandodorival\.lm_chat(-[^ ]+)? \(Count: ([0-9]+)\)'
while IFS= read -r line; do
    if [[ $line =~ $summary ]]; then
        counts[name${BASH_REMATCH[1]}]=${BASH_REMATCH[2]}
    fi
done < <({
    cat -- "$log"
    [[ ! -f $results ]] || tail -c "+$((older_bytes + 1))" -- "$results"
} | LC_ALL=C sed -E 's/\x1b\[[0-9;]*m//g' | grep -aF '(Count: ')
ran=0
for count in "${counts[@]}"; do
    ran=$((ran + count))
done

echo "Kit exit code: $kit_code (per-process logs in $portable_root/testoutput)"
echo "Tests: $ran ran, $expected in the source"
if ((kit_code != 0)); then
    echo "Failed: Kit reported a failure or crashed."
    exit "$kit_code"
fi
if ((ran < (${#filter} > 0 ? 1 : expected))); then
    echo "Failed: Kit found no failure, but tests are missing."
    exit 3
fi
echo "Passed."
