#!/usr/bin/env bash
# Runs thor_tests as gtest shards in parallel processes that share the GPU, then the few tests that need most of the
# GPU's memory on their own. Used by the check-cpp-parallel target:
#
#   cmake --build . --target check-cpp-parallel
#
# Settings (environment):
#   THOR_TEST_JOBS     processes at a time (default 8)
#   THOR_TEST_SHARDS   shards (default 3 x jobs: smaller shards balance better, since a few tests are much slower than
#                      the rest; each shard pays one process start)
#   THOR_TEST_FILTER   a positive gtest filter (default: every test). With a filter, the memory-hungry tests are not
#                      split out; they run in the shards like any other test.
#   THOR_TEST_LOG_DIR  where the shard logs go (default ./thor_tests_logs, emptied at the start)
#   THOR_TEST_HANG_SECONDS  a process whose log has not grown for this long is taken to be hung (default 300)
#
# Every shard gets its own TMPDIR (tests write their scratch files to std::filesystem::temp_directory_path(); see
# test/TestTempDirectory.h), so tests in different shards never share a file.
#
# Tests that fail in the shards run again afterwards, one process, nothing else on the GPU: shards share the GPU's
# memory, and a launch can fail for want of it (CUDA_ERROR_OUT_OF_MEMORY from cuLaunchKernelEx, 1762) where the test
# alone passes. A test that passes on that rerun is listed as failing only under parallel load, with its first error,
# and does not fail the run. Exits nonzero if a test fails on its rerun or any process died.
#
# A hung test (a process whose log stops growing for THOR_TEST_HANG_SECONDS; gtest flushes a line as each test starts
# and ends) does not stall the run: its log gets a [  HUNG    ] line and its threads' stacks where gdb may attach
# (otherwise each thread's name and wait channel), the process is stopped, and the summary names the test.

set -uo pipefail

binary=${1:?usage: run_thor_tests_parallel.sh <path to thor_tests> [extra gtest arguments...]}
shift
jobs=${THOR_TEST_JOBS:-8}
shards=${THOR_TEST_SHARDS:-$((3 * jobs))}
filter=${THOR_TEST_FILTER:-}
logs=${THOR_TEST_LOG_DIR:-$PWD/thor_tests_logs}
hang_seconds=${THOR_TEST_HANG_SECONDS:-300}

# Tests that skip, or could fail to allocate, unless they have most of the GPU's memory, and tests that measure the
# GPU's free memory (which the other shards change): they run after the shards, one at a time.
serial='Tensor.fillAndFillRandomGpuPast2To32Elements'
serial+=':StridedRReduction.SpansBeyondFourGiBUse64BitAddresses'
serial+=':ReducerViewPhysical.RowsPastTheCubIntLimitReduceExactly'
serial+=':ReducerViewPhysical.ArgRowsPastTheCubIntLimitFindTheirIndices'
serial+=':TensorSharedTailPage.PageFillingTensorsCostOnlyTheirOwnPages'

if [[ -n "$filter" ]]; then
    shard_filter=$filter
    serial=''
else
    shard_filter="*-$serial"
fi

scratch=$(mktemp -d "${TMPDIR:-/tmp}/thor_tests.XXXXXX") || exit 1
trap 'rm -rf "$scratch"' EXIT
rm -rf "$logs"
mkdir -p "$logs" || exit 1

# Where a hung process waits: each thread's stack from gdb, where it may attach (kernel.yama.ptrace_scope 0, or
# root), else each thread's name and kernel wait channel.
dump_threads() {
    local pid=$1
    if command -v gdb >/dev/null 2>&1 &&
        gdb -p "$pid" -batch -ex 'thread apply all bt' 2>/dev/null | grep -v -e '^\[New LWP' -e '^$' >"$scratch/stacks.$pid" &&
        grep -q '^Thread ' "$scratch/stacks.$pid"; then
        cat "$scratch/stacks.$pid"
        return
    fi
    echo "(no stacks: gdb could not attach; run with kernel.yama.ptrace_scope=0 to get them)"
    local task
    for task in /proc/"$pid"/task/*; do
        echo "  thread $(basename "$task") $(cat "$task/comm" 2>/dev/null) waiting in $(cat "$task/wchan" 2>/dev/null)"
    done
}

# watch_for_hang <pid> <log>: stops the process if its log stops growing for hang_seconds. The process is not this
# one's child: its parent reaps it as it exits, so kill -0 fails as soon as it is gone.
watch_for_hang() {
    local pid=$1 log=$2 size last_size=-1 idle_since=$SECONDS
    while kill -0 "$pid" 2>/dev/null; do
        sleep 1
        size=$(stat -c %s "$log" 2>/dev/null || echo 0)
        if [[ "$size" != "$last_size" ]]; then
            last_size=$size
            idle_since=$SECONDS
        elif ((SECONDS - idle_since >= hang_seconds)) && kill -0 "$pid" 2>/dev/null; then
            {
                echo
                echo "[  HUNG    ] no output for $hang_seconds s: the last test started above did not finish. Its threads:"
                dump_threads "$pid"
            } >>"$log" 2>&1
            kill -TERM "$pid" 2>/dev/null
            sleep 10
            kill -KILL "$pid" 2>/dev/null
            return
        fi
    done
}

# run_watched <log> <status file> <command...>: runs the command with its output in the log, under watch_for_hang, and
# writes its exit status to the status file.
run_watched() {
    local log=$1 status_file=$2
    shift 2
    "$@" >"$log" 2>&1 &
    local pid=$!
    watch_for_hang "$pid" "$log" </dev/null >/dev/null 2>&1 &
    local watcher=$!
    wait "$pid"
    local code=$?
    kill "$watcher" 2>/dev/null
    wait "$watcher" 2>/dev/null
    echo "$code" >"$status_file"
}

run_shard() {
    local index=$1
    shift
    mkdir -p "$scratch/shard_$index"
    run_watched "$logs/shard_$index.log" "$logs/shard_$index.status" \
        env GTEST_TOTAL_SHARDS=$shards GTEST_SHARD_INDEX=$index TMPDIR="$scratch/shard_$index" \
        "$binary" --gtest_color=no "--gtest_filter=$shard_filter" "$@"
}

start=$(date +%s)
echo "thor_tests: $shards shards, $jobs at a time; logs in $logs"
running=0
for ((index = 0; index < shards; ++index)); do
    run_shard "$index" "$@" &
    if ((++running >= jobs)); then
        wait -n
        ((--running))
    fi
done
wait
echo "thor_tests: shards finished in $(($(date +%s) - start)) s"

if [[ -n "$serial" ]]; then
    mkdir -p "$scratch/serial"
    run_watched "$logs/serial.log" "$logs/serial.status" \
        env TMPDIR="$scratch/serial" "$binary" --gtest_color=no "--gtest_filter=$serial" "$@"
fi
elapsed=$(($(date +%s) - start))

# The summary: tests run and passed, the failures (gtest prints a failed test's line with its time once, as it fails),
# any process that exited nonzero without a failed test (a crash), and the slowest tests.
ran=$(grep -h '^\[==========\] [0-9]* tests\? from .* ran\.' "$logs"/*.log | awk '{n += $2} END {print n + 0}')
passed=$(grep -h '^\[  PASSED  \] [0-9]* test' "$logs"/*.log | awk '{n += $4} END {print n + 0}')
skipped=$(grep -h '^\[  SKIPPED \] [0-9]* test' "$logs"/*.log | awk '{n += $4} END {print n + 0}')
failures=$(grep -h '^\[  FAILED  \] .* ([0-9]* ms)$' "$logs"/*.log | sed 's/^\[  FAILED  \] //' | sort)

# The rerun: every test that failed in the shards, serially.
rerun_failures=''
parallel_only=''
if [[ -n "$failures" ]]; then
    rerun_filter=$(echo "$failures" | sed 's/ ([0-9]* ms)$//' | paste -sd: -)
    mkdir -p "$scratch/rerun"
    run_watched "$logs/rerun.log" "$logs/rerun.status" \
        env TMPDIR="$scratch/rerun" "$binary" --gtest_color=no "--gtest_filter=$rerun_filter" "$@"
    rerun_failures=$(grep -h '^\[  FAILED  \] .* ([0-9]* ms)$' "$logs/rerun.log" | sed 's/^\[  FAILED  \] //' | sort)
    while IFS= read -r line; do
        name=${line% (* ms)}
        if grep -q "^\[       OK \] $name (" "$logs/rerun.log"; then
            parallel_only+="$name"$'\n'
        fi
    done <<<"$failures"
fi
elapsed=$(($(date +%s) - start))

status=0
echo
echo "Slowest tests:"
grep -h '^\[       OK \] .* ([0-9]* ms)$' "$logs"/*.log | sed -E 's/^\[       OK \] (.*) \(([0-9]+) ms\)$/\2 \1/' |
    sort -rn | head -15 | awk '{printf "  %8.1f s  %s\n", $1 / 1000, $2}'
echo
hung=0
for status_file in "$logs"/*.status; do
    code=$(cat "$status_file")
    log=${status_file%.status}.log
    if grep -q '^\[  HUNG    \]' "$log"; then
        echo "HUNG: $(grep '^\[ RUN      \]' "$log" | tail -n 1 | sed 's/^\[ RUN      \] //') ($(basename "$log") stopped" \
            "after $hang_seconds s without output; its threads are at the end of the log)"
        hung=$((hung + 1))
        status=1
    elif [[ "$code" != 0 ]] && ! grep -q '^\[  FAILED  \] .* ([0-9]* ms)$' "$log"; then
        echo "$(basename "$log") exited with status $code and no failed test (a crash?). Its last lines:"
        tail -n 20 "$log" | sed 's/^/    /'
        status=1
    fi
done
if [[ -n "$parallel_only" ]]; then
    echo "Failed only under parallel load (passed when rerun alone):"
    while IFS= read -r name; do
        [[ -z "$name" ]] && continue
        echo "  $name"
        # The first two lines gtest printed for its failure in its shard (the location, then the message).
        grep -h -A4 "^\[ RUN      \] $name\$" "$logs"/shard_*.log "$logs"/serial.log 2>/dev/null |
            grep -v '^\[ RUN' | grep -v '^$' | head -2 | cut -c1-200 | sed 's/^/      /'
    done <<<"$parallel_only"
fi
if [[ -n "$rerun_failures" ]]; then
    echo "FAILED tests (failed again when rerun alone):"
    echo "$rerun_failures" | sed 's/^/  /'
    status=1
fi
echo "thor_tests: $ran tests ran, $passed passed, $skipped skipped, $(echo -n "$failures" | grep -c '^') failed" \
    "($(echo -n "$parallel_only" | grep -c '^') only under parallel load, $(echo -n "$rerun_failures" | grep -c '^')" \
    "on rerun), $hung hung; $elapsed s in all. Logs: $logs"
exit $status
