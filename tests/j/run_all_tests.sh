#!/usr/bin/env bash
# Master test runner - fresh J process per suite, unified report with timing
#   run_all_tests.sh                 every suite
#   run_all_tests.sh gemma kernels   suites whose name or file holds a word
#   LLM_OFFLINE=1 run_all_tests.sh   no downloads: a suite that needs a model
#                                    not in ~user/models is reported as skipped
#   LLM_PM=1 run_all_tests.sh        every suite under the performance monitor
set -euo pipefail

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
JINSTALL="$( "$BASE/scripts/jfind.sh" )"
# Runner uses the raw binary (NOT jconsole.sh, which cds to the J install dir)
# so J's working directory stays at the checkout root — test files use
# ./-relative paths.
J="${J:-$JINSTALL/bin/jconsole}"

# Run suites from the checkout root so ./ paths in test files resolve.
cd "$BASE"

# Fresh-install the checkout runtime files into ~addons before any suite, so
# tests exercise the CURRENT checkout (not a stale installed copy). The
# checkout inference.ijs resolves require 'llm/inference/...' against
# ~addons, so a stale install makes tests look wrong. This removes the manual
# "re-run install_local.sh --force after editing" step from the dev cycle.
echo "################################################################"
echo "#  Fresh-installing runtime files (install_local.sh --force)   #"
echo "################################################################"
echo ""
"$BASE/scripts/install_local.sh" --force
echo ""

TOTAL_TC=0 TOTAL_PC=0 TOTAL_FC=0
TOTAL_TIME=0
TOTAL_SKIP=0
# One "name<TAB>total<TAB>pass<TAB>fail<TAB>time" row per suite (bash 3.2 on
# macOS has no associative arrays).
ROWS=()
ONLY=("$@")

# Milliseconds since the epoch (BSD date has no %N).
now_ms() { perl -MTime::HiRes=time -e 'printf "%d\n", time * 1000'; }

# The last number after "Label:" in the text on stdin (BSD grep has no -P).
last_count() { sed -nE "s/.*($1):[[:space:]]+([0-9]+).*/\2/p" | tail -1; }

# Is this suite asked for? With no words on the command line, all are.
wanted() {
  [ "${#ONLY[@]}" -eq 0 ] && return 0
  local hay word
  hay="$(printf '%s %s' "$1" "$(basename "$2")" | tr '[:upper:]' '[:lower:]')"
  for word in "${ONLY[@]}"; do
    word="$(printf '%s' "$word" | tr '[:upper:]' '[:lower:]')"
    case "$hay" in *"$word"*) return 0 ;; esac
  done
  return 1
}

run_suite() {
  local name="$1" file="$2"
  local output tc pc fc suite_time
  wanted "$name" "$file" || return 0
  local start_time=$(now_ms)
  
  # A J that dies (signal, out of memory) must not end the runner: the suite
  # then has no summary and is reported as a crash below.
  output=$($J <<EOFILE 2>&1
load '$file'
EOFILE
  ) || true
  local end_time=$(now_ms)
  suite_time=$(( end_time - start_time ))
  
  # Parse summary - handles both harness format and inline format
  tc=$(echo "$output" | last_count 'Total|total')
  pc=$(echo "$output" | last_count 'Pass|Passed')
  fc=$(echo "$output" | last_count 'Fail|Failed')
  tc=${tc:-0}; pc=${pc:-0}; fc=${fc:-0}

  echo "$output"

  # Display timing
  if [ "$suite_time" -ge 1000 ]; then
    time_str="$(echo "scale=1; $suite_time / 1000" | bc)s"
  else
    time_str="${suite_time}ms"
  fi
  
  echo "  ⏱  ${time_str}"
  echo ""

  # A suite that ran 0 tests almost certainly crashed before its summary
  # (error output has no Total line) — treat it as a failure, not "OK 0/0".
  if [ "$tc" -eq 0 ] && echo "$output" | grep -q 'model not cached'; then
    time_str="skipped"
    TOTAL_SKIP=$((TOTAL_SKIP + 1))
    echo "  SKIPPED $name: its model is not cached (LLM_OFFLINE is set)"
  elif [ "$tc" -eq 0 ]; then
    fc=1
    echo "  WARNING $name: no tests executed (possible crash)"
  elif [ "$fc" -gt 0 ]; then
    echo "  WARNING $name: $fc failure(s)"
  else
    echo "  OK $name: all passed"
  fi
  echo ""

  ROWS+=("$name"$'\t'"$tc"$'\t'"$pc"$'\t'"$fc"$'\t'"$time_str")
  TOTAL_TC=$((TOTAL_TC + tc))
  TOTAL_PC=$((TOTAL_PC + pc))
  TOTAL_FC=$((TOTAL_FC + fc))
  TOTAL_TIME=$((TOTAL_TIME + suite_time))
}

echo "################################################################"
echo "#          LLM-IN-J - FULL TEST SUITE                        #"
echo "################################################################"
echo ""
echo "################################################################"
echo "#  !!!! WARNING: THIS SUITE DOWNLOADS MANY MANY GB !!!!      #"
echo "#  Model tests resolve catalog ids / HF specs via model_path #"
echo "#  and fetch any GGUF not already cached in ~user/models.   #"
echo "#  First run can pull tens of GB of weights.                #"
echo "#  Ensure disk space + bandwidth before running.            #"
echo "################################################################"
echo ""

run_suite "Kernels"         "$BASE/tests/j/test_kernels.ijs"
run_suite "Tensor Decoders" "$BASE/tests/j/test_quant.ijs"
run_suite "llm_core Helpers" "$BASE/tests/j/test_llm_core.ijs"
run_suite "KV Cache"        "$BASE/tests/j/test_kv_cache.ijs"
run_suite "Tokenizer"       "$BASE/tests/j/test_tokenizer_llama3.ijs"
run_suite "BPE Pre-tokenizer" "$BASE/tests/j/test_tokenizer_pre.ijs"
run_suite "GGUF Parser"     "$BASE/tests/j/test_gguf.ijs"
run_suite "Model Catalog"   "$BASE/tests/j/test_models.ijs"
run_suite "Chat Template"   "$BASE/tests/j/test_chat.ijs"
run_suite "Chat Session"    "$BASE/tests/j/test_chat_session.ijs"
run_suite "Sampler"         "$BASE/tests/j/test_sampler.ijs"
run_suite "Multi-Arch"      "$BASE/tests/j/test_multiach.ijs"
run_suite "Gemma3 Model"    "$BASE/tests/j/test_gemma3_all.ijs"
run_suite "SWA Boundary"    "$BASE/tests/j/test_swa.ijs"
run_suite "Tiny Llama"      "$BASE/tests/j/test_tinyllama.ijs"
run_suite "Gradients"       "$BASE/tests/j/test_grad.ijs"
run_suite "Llama Arch"      "$BASE/tests/j/test_llama.ijs"
run_suite "Llama-3.2 1B"    "$BASE/tests/j/test_llama32.ijs"
run_suite "Qwen2 Coder"     "$BASE/tests/j/test_qwen2.ijs"
run_suite "Qwen3 0.6B"      "$BASE/tests/j/test_qwen3.ijs"
run_suite "Qwen3.5 0.8B"    "$BASE/tests/j/test_qwen35.ijs"
run_suite "Granite 350M"    "$BASE/tests/j/test_granite.ijs"
run_suite "ERNIE 0.3B"      "$BASE/tests/j/test_ernie.ijs"
run_suite "LFM2 350M"       "$BASE/tests/j/test_lfm2.ijs"
run_suite "LFM2.5 230M"     "$BASE/tests/j/test_lfm25.ijs"
run_suite "LFM2 700M"       "$BASE/tests/j/test_lfm2700.ijs"
run_suite "Batched Decode"  "$BASE/tests/j/test_batched.ijs"
run_suite "Minja Value"     "$BASE/tests/j/test_minja.ijs"
run_suite "Minja Render"    "$BASE/tests/j/test_minja_render.ijs"
run_suite "Minja Syntax"    "$BASE/tests/j/test_minja_syntax.ijs"
run_suite "ChatTemplate Engine"   "$BASE/tests/j/test_chat_template.ijs"
run_suite "ChatTemplate Goldens"  "$BASE/tests/j/test_chat_template_goldens.ijs"
run_suite "HTTP Server"   "$BASE/tests/j/test_http_server.ijs"

echo "################################################################"
echo "#              MASTER TEST SUMMARY                           #"
echo "################################################################"
echo ""
printf "  %-25s %6s %6s %6s %8s\n" "Suite" "Total" "Pass" "Fail" "Time"
printf "  %-25s %6s %6s %6s %8s\n" "-------------------------" "------" "------" "------" "--------"
SORTED="$(printf '%s\n' ${ROWS[@]+"${ROWS[@]}"} | sort)"
while IFS=$'\t' read -r name tc pc fc time_str; do
  [ -n "$name" ] || continue
  printf "  %-25s %6s %6s %6s %8s\n" "$name" "$tc" "$pc" "$fc" "$time_str"
done <<< "$SORTED"
printf "  %-25s %6s %6s %6s %8s\n" "-------------------------" "------" "------" "------" "--------"
if [ "$TOTAL_TIME" -ge 1000 ]; then
  total_time_str="$(echo "scale=1; $TOTAL_TIME / 1000" | bc)s"
else
  total_time_str="${TOTAL_TIME}ms"
fi
printf "  %-25s %6s %6s %6s %8s\n" "TOTAL" "$TOTAL_TC" "$TOTAL_PC" "$TOTAL_FC" "$total_time_str"
echo ""

if [ "$TOTAL_FC" -gt 0 ]; then
  echo "SOME TEST SUITES FAILED."
  while IFS=$'\t' read -r name tc pc fc time_str; do
    [ -n "$name" ] || continue
    if [ "$fc" -gt 0 ]; then
      echo "  - $name ($time_str, $fc failures)"
    fi
  done <<< "$SORTED"
fi
if [ "$TOTAL_SKIP" -gt 0 ]; then
  echo "$TOTAL_SKIP suite(s) skipped: model not cached."
fi
echo ""
echo "################################################################"
echo "#              J LINT CHECK (jlinter / debug/lint)          #"
echo "#  Headless lint over the checkout's runtime .ijs files.   #"
echo "#  debug/lint \"undefined name\" findings are expected for a #"
echo "#  multi-file addon (each file checked standalone); the    #"
echo "#  LOAD-PROBE is the gate — a runtime file that fails to   #"
echo "#  load (real syntax/load regression) fails this step.     #"
echo "#  Requires addons/tmcguire/jlinter installed.             #"
echo "################################################################"
echo ""
LINT_EXIT=0
LINT_CODE=0
"$BASE/scripts/lint.sh" || LINT_CODE=$?
echo ""
if [ "$LINT_CODE" -eq 0 ]; then
  echo "  OK lint: all runtime files load"
elif [ "$LINT_CODE" -eq 3 ]; then
  echo "  SKIPPED lint: the linter is not installed"
else
  LINT_EXIT=1
  echo "  WARNING lint: a runtime file failed to load"
fi
echo ""

echo "################################################################"
echo "#              MASTER SUMMARY                                 #"
echo "################################################################"
echo ""
if [ "$TOTAL_FC" -gt 0 ] || [ "$LINT_EXIT" -gt 0 ]; then
  echo "SOME CHECKS FAILED."
  if [ "$TOTAL_FC" -gt 0 ]; then echo "  - test suites: $TOTAL_FC failure(s)"; fi
  if [ "$LINT_EXIT" -gt 0 ]; then echo "  - lint: a runtime file failed to load"; fi
elif [ "$TOTAL_SKIP" -gt 0 ]; then
  echo "TESTS + LINT PASSED; $TOTAL_SKIP suite(s) skipped (model not cached)."
else
  echo "ALL TESTS + LINT PASSED."
fi
echo ""
echo "################################################################"
