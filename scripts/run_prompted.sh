#!/bin/bash
#zero-shot mistral on the same questions and conditions as the fine-tuned reader (notebook sections 3 and 4)
#bash scripts/run_prompted.sh 5      #quick test
#bash scripts/run_prompted.sh 200    #the shared run
#bash scripts/run_prompted.sh 200 mistral-small-2603   #another model
#safe to stop and rerun: finished calls come from the cache
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
N=${1:-5}
MODEL=${2:-ministral-3b-2512}   #3B like the fine-tuned qwen reader

run() {
  echo "--- $1"
  $PY scripts/run_reader.py --name "${MODEL}_zeroshot_$1" --model "$MODEL" --limit "$N" --workers 2 --skip-done "${@:2}"
}

run hotpot
run clean --condition clean
for k in 2 4 8; do run "noisy$k" --condition noisy --k $k; done
run missing_hop8 --condition missing_hop --k 8
