# -*- coding: utf-8 -*-
"""Re-run CONSTR, TNK, OSY for all algorithms and all 30 seeds, saving every
final front so a pooled all-seed reference can be built. Checkpointed."""
import os, sys, glob, time, numpy as np
import algos
from config import SEEDS, ALGOS
BASE = "/sessions/friendly-festive-planck/mnt/outputs"
FR = BASE + "/results/fronts_con"
PROBS = ["constr", "tnk", "osy"]
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 38.0
t0 = time.time(); n = 0
jobs = [(pr, a, si) for pr in PROBS for a in ALGOS for si in range(len(SEEDS))]
done = set(os.path.basename(f)[:-4] for f in glob.glob(FR + "/*.npz"))
for (pr, a, si) in jobs:
    key = "%s__%s__%d" % (pr, a, si)
    if key in done:
        continue
    if time.time() - t0 > budget:
        break
    try:
        r = algos.run(pr, a, int(SEEDS[si]))
        np.savez(FR + "/" + key + ".npz", F=r["F"])
        n += 1
    except Exception as e:
        print("ERR", key, str(e)[:60], flush=True)
tot = len(glob.glob(FR + "/*.npz"))
print("saved=%d  total=%d/%d" % (n, tot, len(jobs)), flush=True)
print("ALL DONE" if tot >= len(jobs) else "MORE", flush=True)
