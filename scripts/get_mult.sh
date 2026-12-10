#!/bin/bash
# Rebuild data/mult{5x5,7x7}/{train,valid,test}.json from the iCoT repo (Deng et al.) at commit e06a32e.
# test = test_bigbench. Steps = partial products split on " + " (each with its running sum); answer after "####".
set -e
cd /root/latent_research
B=da03/Internalize_CoT_Step_by_Step/e06a32ee5e4cd117171daeb4755d2a97ece62761/data
for n in 5 7; do
  d=data/mult${n}x${n}/raw; mkdir -p $d
  curl -sL --retry 3 -o $d/train.txt https://media.githubusercontent.com/media/$B/${n}_by_${n}_mult/train.txt
  for s in valid test_bigbench; do curl -sL --retry 3 -o $d/$s.txt https://raw.githubusercontent.com/$B/${n}_by_${n}_mult/$s.txt; done
done
python3 -I -c '
import json
for n in (5,7):
    d=f"data/mult{n}x{n}"
    for src,dst in (("train","train"),("valid","valid"),("test_bigbench","test")):
        out=[]
        for line in open(f"{d}/raw/{src}.txt"):
            q, rest = line.strip().split("||"); cot, ans = rest.split("####")
            out.append({"question": q.strip(), "steps": [s.strip() for s in cot.strip().split(" + ")], "answer": ans.strip()})
        assert all(len(o["steps"])==n for o in out)
        json.dump(out, open(f"{d}/{dst}.json","w"))'
for n in 5 7; do (cd data/mult${n}x${n} && md5sum -c MD5); done
