"""Job pool worker. Usage: python scripts/pool.py <queue_file> <worker_name>

Repeatedly re-reads <queue_file> (one config path per line, priority order, '#' comments), claims the first config that
is not done/claimed and whose `init_from` checkpoint exists (atomic mkdir in research/results/.claims/), and runs it.
Exits when nothing is left to run or pending. Start several workers to share the GPU.
"""
import os
import subprocess
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLAIMS = os.path.join(ROOT, "research", "results", ".claims")


def main(queue_file, name):
    os.makedirs(CLAIMS, exist_ok=True)
    env = dict(os.environ)
    while True:
        lines = [l.split("#")[0].strip() for l in open(queue_file)]
        cfgs = [l for l in lines if l]
        pending, ran = 0, False
        for c in cfgs:
            rid = os.path.splitext(os.path.basename(c))[0]
            if os.path.exists(os.path.join(CLAIMS, rid)):
                continue
            cfg = yaml.safe_load(open(os.path.join(ROOT, c)))
            dep = cfg.get("init_from")
            if dep and not os.path.exists(os.path.join(ROOT, dep)):
                pending += 1
                continue
            try:
                os.mkdir(os.path.join(CLAIMS, rid))
            except FileExistsError:
                continue
            open(os.path.join(CLAIMS, rid, "worker"), "w").write(f"{name} {time.strftime('%F %T')}\n")
            print(f"[{name}] {time.strftime('%F %T')} START {rid}", flush=True)
            out = open(os.path.join(ROOT, "research", "results", f"{rid}.stdout"), "w")
            rc = subprocess.call([sys.executable, os.path.join(ROOT, "src", "train.py"), os.path.join(ROOT, c)],
                                 stdout=out, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
            print(f"[{name}] {time.strftime('%F %T')} END {rid} rc={rc}", flush=True)
            ran = True
            break  # re-read the queue: priorities may have changed
        if not ran:
            if pending == 0:
                print(f"[{name}] nothing left; exiting", flush=True)
                return
            time.sleep(60)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
