#!/usr/bin/env bash
# Run from repository root. Never overwrite a previous measurement directory.
set -euo pipefail

model_path="${1:?Usage: bash analysis/member3_rerun_lab01.sh MODEL NEW_OUTPUT_DIR [smoke|layer35|full]}"
task_output="${2:?Provide a new output directory}"
task_mode="${3:-layer35}"
measured_commit=298c53c586476eb73c92157e342f2a565bcad3ed
model_revision=1cfa9a7208912126459214e8b04321603b3df60c

test -f pyproject.toml
test -f "$model_path/config.json"
if [[ -e "$task_output" ]]; then
  echo "Output already exists; select a new directory: $task_output" >&2
  exit 1
fi
case "$task_mode" in
  smoke) task_options=(--smoke --layers 0 --repeats 1) ;;
  layer35) task_options=(--layers 35 --repeats 3) ;;
  full) task_options=(--layers 0 18 35 --repeats 3) ;;
  *) echo "Mode must be smoke, layer35, or full" >&2; exit 1 ;;
esac

# Match computation and measurement code to the recorded experiment.
for task_file in src/inference_labs/lab01_quant.py src/inference_labs/kv_cases.py src/inference_labs/inference_lab_tools.py src/inference_labs/cli.py; do
  expected_blob=$(git rev-parse "$measured_commit:$task_file")
  actual_blob=$(git hash-object --path="$task_file" "$task_file")
  if [[ "$expected_blob" != "$actual_blob" ]]; then
    echo "Code differs from measured version: $task_file" >&2
    exit 1
  fi
done

mkdir -p "$task_output"
git rev-parse HEAD > "$task_output/git-commit.txt"
git status --short > "$task_output/git-status.txt"
git diff > "$task_output/code.diff"
nvidia-smi > "$task_output/nvidia-smi.txt"
gpu_processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$gpu_processes" ]]; then
  printf 'GPU compute processes found; coordinate the slot first:\n%s\n' "$gpu_processes" >&2
  exit 1
fi

# Verify actual local inference files, instead of merely labelling an unknown snapshot.
python - "$model_path" <<'PY' | tee "$task_output/model-verification.log"
import hashlib
from pathlib import Path
import sys
from analysis.member3_analyze_lab01 import WEIGHT_SHA256, CONFIG
import json
root = Path(sys.argv[1])
for name, expected in WEIGHT_SHA256.items():
    h = hashlib.sha256()
    with (root / name).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError('Weight SHA256 mismatch: ' + name)
if json.loads((root / 'config.json').read_text()) != CONFIG:
    raise ValueError('Config differs from pinned snapshot')
print('Pinned weight files and config verified')
PY

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -m student -v tests/student/test_lab01.py tests/student/test_lab01_edges.py -ra 2>&1 | tee "$task_output/tests.log"

task_command=(python -m inference_labs 01 --model "$model_path" --model-revision "$model_revision"
  --queries 4 --seed 42 --fp8 float8_e4m3fn "${task_options[@]}" --output "$task_output/result.json")
printf '%q ' env "PYTHONPATH=$PYTHONPATH" "${task_command[@]}" > "$task_output/command.txt"
printf '\n' >> "$task_output/command.txt"
task_start=$(date +%s)
set +e
"${task_command[@]}" 2>&1 | tee "$task_output/console.log"
task_status=${PIPESTATUS[0]}
set -e
printf 'exit_code=%s\nelapsed_s=%s\n' "$task_status" "$(( $(date +%s) - task_start ))" | tee "$task_output/run-summary.txt"
exit "$task_status"
