#!/bin/bash
# When the pre-D16 p3-prosqa-nocot-s0 run finishes, keep it as reference run p3pre-prosqa-nocot-s0 and free the id for the D16 rerun.
cd /root/latent_research
until grep -q '"status": "done"' research/results/p3-prosqa-nocot-s0/final.json 2>/dev/null; do sleep 120; done
sleep 30
mv research/results/p3-prosqa-nocot-s0 research/results/p3pre-prosqa-nocot-s0
mv research/results/p3-prosqa-nocot-s0.stdout research/results/p3pre-prosqa-nocot-s0/stdout.txt 2>/dev/null
mv checkpoints/p3-prosqa-nocot-s0 checkpoints/p3pre-prosqa-nocot-s0
rm -r research/results/.claims/p3-prosqa-nocot-s0
echo "archived pre-D16 nocot s0 at $(date)"
