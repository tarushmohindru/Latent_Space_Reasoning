#!/bin/bash
# Run configs sequentially. Usage: scripts/run_queue.sh research/configs/a.yaml research/configs/b.yaml ...
# Skips runs whose final.json already says status=done.
source /root/latent_research/scripts/env.sh
cd /root/latent_research
for c in "$@"; do
  rid=$(basename "$c" .yaml)
  if grep -q '"status": "done"' "research/results/$rid/final.json" 2>/dev/null; then echo "skip $rid (done)"; continue; fi
  echo "=== $rid $(date)"
  python src/train.py "$c" > "research/results/${rid}.stdout" 2>&1 || echo "FAILED $rid (exit $?)"
  grep FINAL "research/results/$rid/log.txt" | tail -1
done
echo "QUEUE DONE $(date)"
