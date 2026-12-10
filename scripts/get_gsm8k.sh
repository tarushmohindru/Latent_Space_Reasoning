#!/bin/bash
# Rebuild data/gsm8k/{train,valid,test}.json exactly as coconut/preprocessing/gsm_icot.{bash,py} (iCoT augmented GSM8K @ e06a32e).
set -e
cd /root/latent_research && mkdir -p data/gsm8k/raw
B=da03/Internalize_CoT_Step_by_Step/e06a32ee5e4cd117171daeb4755d2a97ece62761/data/gsm8k
curl -sL -o data/gsm8k/raw/train.txt https://media.githubusercontent.com/media/$B/train.txt
for s in valid test; do curl -sL -o data/gsm8k/raw/$s.txt https://raw.githubusercontent.com/$B/$s.txt; done
python3 -I -c '
import json
for split in ["train","valid","test"]:
    data=[{"question": d.split("||")[0], "steps": d.split("||")[1].split("##")[0].strip().split(" "), "answer": d.split("##")[-1].strip()}
          for d in open(f"data/gsm8k/raw/{split}.txt").readlines()]
    json.dump(data, open(f"data/gsm8k/{split}.json","w"))'
cd data/gsm8k && md5sum -c MD5
