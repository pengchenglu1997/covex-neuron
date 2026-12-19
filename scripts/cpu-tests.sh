#!/usr/bin/env bash
# One entry point for the tests that need no Neuron device ("T0"). The local runner, the device scripts and CI call
# this file, so the test list exists once.
#
#   scripts/cpu-tests.sh [options] [group ...] [-- extra pytest args]
#
# Groups (default: all). Each group is one pytest process; the summary has one line per group.
#   ergo    Ergo model unit tests + sliding-window DCP tests
#   fp8     FP8 KV skip-layers and DCP bucket-stride tests
#   sched   scheduler tests: prefill/decode interleave, interleave + speculative decode, TTFT guard
#   dspark  DSpark drafter and DSpark V1 policy tests
#   diag    scheduler diagnostics: diag trace, eviction log, step trace
#   offload CPU KV offloading with DCP: worker, registration, scheduler, platform, CPU-mode sync, transfer totals
#   all     ergo fp8 sched dspark diag offload (the T0 set of the device scripts)
#   e2e     tiny end-to-end FP8 test through the real engine (marker "slow"; minutes; not part of "all")
#   lint    ruff check on the python files changed against a base ref (not part of "all": the box has no ruff)
#
# Which device script runs which groups (T0 today):
#   run_fp8_fix.sh / run_fp8_u8.sh   ergo fp8 sched
#   run_dspark_serve.sh (G0)         ergo dspark sched
#   run_diag.sh                      diag
#
# Options:
#   --list            print the groups and their files, then exit
#   --strict          a listed test file that is missing in this tree is a failure (default: it is reported and
#                     skipped, because the groups are the union over several branches); same as CPU_TESTS_STRICT=1
#   --base REF        base ref for the lint group (default $CPU_TESTS_BASE, else origin/main)
#   -h, --help        this text
# Environment (all optional):
#   NEURON_VENV          venv to activate when no venv is active (default: the box's, same path locally in WSL)
#   CPU_TESTS_LOG_DIR    where the per-group logs go (default: a new temp directory; printed in the summary)
#   CPU_TESTS_TIMEOUT    seconds per group (default 2400; e2e 5400)
#   CPU_TESTS_LOCK       lock file; the e2e group runs under flock on it (the shared local machine uses /root/heavy.lock)
#   CPU_TESTS_REQUIRE_RUFF=1   lint fails, instead of being skipped, when ruff is not installed (CI sets it)
#   RUFF                 ruff command (default: ruff on PATH, else python3 -m ruff)
#   CPU_TESTS_RUFF_SELECT  rules for lint (default E4,E7,E9,F: syntax errors, undefined names F821, unused imports);
#                        the settings in pyproject.toml (G004, per-file ignores) still apply
#
# What it sets itself: VLLM_NEURON_CPU_MODE=1, NEURON_LOGICAL_NC_CONFIG=2, NEURON_PLATFORM_TARGET_OVERRIDE=trn2 (unless
# the caller set another target; without a device nki would simulate trn3, not the served chip), and a PYTHONPATH on which `ergo_neuron`
# resolves to contrib/models/ergo/src (when the package is not installed). Exit status: 0 only if every selected
# group passed (skipped groups do not fail, unless --strict).
# Default pytest selection (pyproject.toml): tests marked "device" or "slow" are left out.
set -uo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT" || exit 2

declare -A FILES
FILES[ergo]="contrib/models/ergo/test/unit test/unit/vllm/test_dcp_sliding_window.py"
FILES[fp8]="test/unit/vllm/test_kv_cache_dtype_skip_layers.py test/unit/vllm/core/test_dcp_bucket_stride.py test/unit/vllm/test_split_kv_pool.py test/unit/test_segmented_cp_heads.py"
FILES[sched]="test/unit/core/test_scheduler_prefill_decode_interleave.py test/unit/core/test_scheduler_interleave_spec_decode.py test/unit/core/test_scheduler_ttft_guard.py test/unit/core/test_scheduler_dcp_prefix_align_spec.py"
FILES[dspark]="test/unit/model/test_dspark_drafter.py test/unit/model/test_probabilistic_rejection_sampler.py test/unit/vllm/test_dspark_v1_policy.py test/unit/vllm/test_dcp_prefill_alignment.py test/unit/vllm/test_dcp_spec_headroom.py"
FILES[offload]="test/unit/vllm/test_offloading_dcp_worker.py test/unit/vllm/test_offloading_dcp_registration.py test/unit/vllm/test_offloading_dcp_scheduler.py test/unit/vllm/test_offloading_dcp_platform.py test/unit/vllm/test_offloading_cpu_mode_sync.py test/unit/vllm/test_offloading_transfer_stats.py"
FILES[diag]="test/unit/core/test_scheduler_diag_trace.py test/unit/core/test_scheduler_eviction_log.py test/unit/core/test_scheduler_step_trace.py"
FILES[e2e]="contrib/models/ergo/test/unit/test_tiny_e2e_fp8.py"
ALL_GROUPS="ergo fp8 sched dspark diag offload"
KNOWN_GROUPS="$ALL_GROUPS e2e lint"

STRICT=${CPU_TESTS_STRICT:-0}
BASE=${CPU_TESTS_BASE:-origin/main}
groups=()
extra=()
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) sed -n '2,/^set -uo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0;;
    --list) for g in $ALL_GROUPS e2e; do printf '%-7s %s\n' "$g" "${FILES[$g]}"; done
            printf '%-7s %s\n' lint "python files changed against the base ref"; exit 0;;
    --strict) STRICT=1;;
    --base) BASE=${2:?--base needs a ref}; shift;;
    --) shift; extra=("$@"); break;;
    all) groups+=($ALL_GROUPS);;
    *) case " $KNOWN_GROUPS " in
         *" $1 "*) groups+=("$1");;
         *) echo "cpu-tests: unknown group '$1' (known: all $KNOWN_GROUPS)" >&2; exit 2;;
       esac;;
  esac
  shift
done
[ ${#groups[@]} -gt 0 ] || groups=($ALL_GROUPS)

# ---- environment ---------------------------------------------------------------------------------------------
if [ -z "${VIRTUAL_ENV:-}" ]; then
  V=${NEURON_VENV:-/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0}
  # shellcheck disable=SC1091
  [ -f "$V/bin/activate" ] && . "$V/bin/activate"
fi
export VLLM_NEURON_CPU_MODE=1 NEURON_LOGICAL_NC_CONFIG=2
export NEURON_PLATFORM_TARGET_OVERRIDE=${NEURON_PLATFORM_TARGET_OVERRIDE:-trn2}
echo "[cpu-tests] target $NEURON_PLATFORM_TARGET_OVERRIDE"
LOGDIR=${CPU_TESTS_LOG_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/cpu-tests.XXXXXX")}
mkdir -p "$LOGDIR"
PP=$ROOT
if ! python3 -c 'import ergo_neuron' >/dev/null 2>&1; then
  mkdir -p "$LOGDIR/path" && ln -sfn "$ROOT/contrib/models/ergo/src" "$LOGDIR/path/ergo_neuron"
  PP=$LOGDIR/path:$ROOT
fi
export PYTHONPATH=$PP${PYTHONPATH:+:$PYTHONPATH}

# ---- one pytest group ----------------------------------------------------------------------------------------
fail=0; npass=0; nskip=0
summary=()

line() { summary+=("$(printf '[cpu-tests] %-7s %-5s %s' "$1" "$2" "$3")"); echo "${summary[-1]}"; }

run_pytest_group() {
  local g=$1 present=() absent=() f
  for f in ${FILES[$g]}; do
    if [ -e "$f" ]; then present+=("$f"); else absent+=("$f"); fi
  done
  local note=""
  [ ${#absent[@]} -gt 0 ] && note=" (absent in this tree: ${absent[*]})"
  if [ ${#present[@]} -eq 0 ] || { [ "$STRICT" = 1 ] && [ ${#absent[@]} -gt 0 ]; }; then
    if [ "$STRICT" = 1 ]; then line "$g" FAIL "test files missing$note"; fail=$((fail+1))
    else line "$g" SKIP "no test file in this tree$note"; nskip=$((nskip+1)); fi
    return
  fi
  local log=$LOGDIR/$g.log t=${CPU_TESTS_TIMEOUT:-2400} margs=() pre=()
  if [ "$g" = e2e ]; then
    margs=(-m slow); t=${CPU_TESTS_TIMEOUT:-5400}
    export ERGO_E2E_OUT=${ERGO_E2E_OUT:-$LOGDIR/e2e_out}; mkdir -p "$ERGO_E2E_OUT"
    [ -n "${CPU_TESTS_LOCK:-}" ] && pre=(flock "$CPU_TESTS_LOCK")
  fi
  local t0=$SECONDS rc
  "${pre[@]}" timeout "$t" python3 -m pytest -q -p no:cacheprovider -W ignore -rfE "${margs[@]}" "${present[@]}" \
      "${extra[@]}" >"$log" 2>&1
  rc=$?
  # pytest's own result line; when pytest died before printing one (import error in a conftest), the last log line
  local res; res=$(grep -E '^=* *[0-9]+ (passed|failed|error|skipped|deselected|xfailed)|no tests ran' "$log" | tail -n 1)
  [ -n "$res" ] || res=$(grep -v '^\s*$' "$log" | tail -n 1 | cut -c1-120)
  res=$(echo "$res" | sed 's/^=* *//; s/ *=*$//')
  if [ $rc = 0 ]; then
    line "$g" PASS "$res [$((SECONDS-t0))s]$note"; npass=$((npass+1))
  else
    [ $rc = 124 ] && res="timed out after ${t}s; $res"
    line "$g" FAIL "exit $rc: $res; log $log$note"; fail=$((fail+1))
    # pytest's short summary: "FAILED path::test - reason", "ERROR path.py - reason" (not the captured log lines)
    grep -E '^(FAILED|ERROR) [^ ]+(::| - )' "$log" | head -n 20 | cut -c1-200 | sed 's/^/           /'
    # a crash before collection (conftest import error) has no such line: show its error lines
    grep -qE '^(FAILED|ERROR) [^ ]+(::| - )' "$log" || grep -E '^(E  |ImportError|ModuleNotFoundError)' "$log" | head -n 5 \
      | cut -c1-200 | sed 's/^/           /'
  fi
}

# ---- lint: ruff on the python files changed against the base ref ---------------------------------------------
run_lint() {
  local ruff=()
  if [ -n "${RUFF:-}" ]; then read -r -a ruff <<<"$RUFF"
  elif command -v ruff >/dev/null 2>&1; then ruff=(ruff)
  elif python3 -m ruff --version >/dev/null 2>&1; then ruff=(python3 -m ruff)
  else
    if [ "${CPU_TESTS_REQUIRE_RUFF:-0}" = 1 ]; then line lint FAIL "ruff is not installed"; fail=$((fail+1))
    else line lint SKIP "ruff is not installed (pip install ruff)"; nskip=$((nskip+1)); fi
    return
  fi
  local mb files
  if ! mb=$(git merge-base "$BASE" HEAD 2>/dev/null); then
    line lint FAIL "base ref '$BASE' not found (use --base REF)"; fail=$((fail+1)); return
  fi
  files=$({ git diff --name-only --diff-filter=ACMR "$mb" -- '*.py'
            git ls-files --others --exclude-standard -- '*.py'; } | sort -u)
  if [ -z "$files" ]; then line lint PASS "no python file changed against $BASE"; npass=$((npass+1)); return; fi
  local n; n=$(echo "$files" | wc -l)
  local log=$LOGDIR/lint.log
  # shellcheck disable=SC2086
  if "${ruff[@]}" check --no-cache --select "${CPU_TESTS_RUFF_SELECT:-E4,E7,E9,F}" $files >"$log" 2>&1; then
    line lint PASS "$n file(s) clean against $BASE ($("${ruff[@]}" --version))"; npass=$((npass+1))
  else
    line lint FAIL "$(tail -n 1 "$log"); log $log"; fail=$((fail+1))
    head -n 30 "$log" | sed 's/^/           /'
  fi
}

for g in "${groups[@]}"; do
  if [ "$g" = lint ]; then run_lint; else run_pytest_group "$g"; fi
done

echo "[cpu-tests] SUMMARY: $npass passed, $fail failed, $nskip skipped of ${#groups[@]} group(s); logs in $LOGDIR"
[ $fail -eq 0 ]
