#!/bin/bash
#untrained reader on the same questions and conditions as the fine-tuned reader (notebook sections 3 and 4):
#Qwen2.5-3B-Instruct with no adapter, on the gpu (the same runs as C's results/qwen3b_zeroshot_*)
#bash scripts/run_prompted.sh 5      #quick test
#bash scripts/run_prompted.sh 200    #the shared run
#PASSAGES=outputs/passages_bm25_train_dev.json K=10 bash scripts/run_prompted.sh 200   #only A's retrieved top K
#safe to stop and rerun: finished calls come from the cache
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
N=${1:-5}

run() {
  echo "--- $1"
  $PY scripts/run_reader.py --name "qwen3b_zeroshot_$1" --backend local --limit "$N" --skip-done "${@:2}"
}

if [ -n "${PASSAGES:-}" ]; then
  run "bm25k${K:?set K too}" --condition passages --passages "$PASSAGES" --k "$K"
  exit 0
fi

run hotpot
run clean --condition clean
for k in 2 4 8; do run "noisy$k" --condition noisy --k $k; done
run missing_hop8 --condition missing_hop --k 8
