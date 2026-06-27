# -*- coding: utf-8 -*-
"""Checkpointed campaign runner. Each invocation runs pending (problem, algo,
seed) jobs until a wall-clock budget, appending final metrics to runs.csv and
convergence curves to curves.csv. Re-run until ALL DONE. Final fronts saved for
ETC (all seeds) and for seed index 0 of every problem (for plotting)."""
import os, sys, time, csv, numpy as np
import algos
from config import ALGOS, SEEDS
import problems as PB

BASE = PB.BASE
RUNS = BASE + "/results/runs.csv"
CURV = BASE + "/results/curves.csv"
FR = BASE + "/results/fronts"
os.makedirs(FR, exist_ok=True)
RUN_HDR = ["problem", "algo", "seed_idx", "seed", "HV", "IGD", "GD", "SP", "n_nd", "n_eval", "time_s"]


def manifest(which):
    if which == "bench":
        probs = PB.BENCH_ALL
    elif which == "etc":
        probs = ["etc_primary", "etc_robust"]
    else:
        probs = PB.BENCH_ALL + ["etc_primary", "etc_robust"]
    jobs = []
    for pr in probs:
        for ai in ALGOS:
            for si in range(len(SEEDS)):
                jobs.append((pr, ai, si))
    return jobs


def done_keys():
    d = set()
    if os.path.exists(RUNS):
        with open(RUNS) as f:
            r = csv.reader(f)
            next(r, None)
            for row in r:
                if len(row) >= 3:
                    d.add((row[0], row[1], int(row[2])))
    return d


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 37.0
    jobs = manifest(which)
    done = done_keys()
    pending = [j for j in jobs if j not in done]
    if not os.path.exists(RUNS):
        with open(RUNS, "w", newline="") as f:
            csv.writer(f).writerow(RUN_HDR)
    if not os.path.exists(CURV):
        with open(CURV, "w", newline="") as f:
            csv.writer(f).writerow(["problem", "algo", "seed_idx", "ms", "ne", "hv", "igd"])
    t0 = time.time(); n_run = 0
    rf = open(RUNS, "a", newline=""); rw = csv.writer(rf)
    cf = open(CURV, "a", newline=""); cw = csv.writer(cf)
    for (pr, ai, si) in pending:
        if time.time() - t0 > budget:
            break
        seed = int(SEEDS[si])
        try:
            res = algos.run(pr, ai, seed)
        except Exception as e:
            print("ERR %s %s s%d: %s" % (pr, ai, si, str(e)[:80]), flush=True)
            continue
        fin = res["final"]
        rw.writerow([pr, ai, si, seed, fin["HV"], fin["IGD"], fin["GD"], fin["SP"],
                     fin["n_nd"], fin["n_eval"], round(fin["time_s"], 3)])
        for (ms, ne, hv, igd) in res["curve"]:
            cw.writerow([pr, ai, si, ms, ne, hv, igd])
        rf.flush(); cf.flush()
        if pr.startswith("etc") or si == 0:
            np.savez(FR + "/%s__%s__%d.npz" % (pr, ai, si), F=res["F"], X=res["X"])
        n_run += 1
    rf.close(); cf.close()
    done2 = done_keys()
    rem = len([j for j in jobs if j not in done2])
    print("ran=%d  done=%d/%d  remaining=%d  (%.1fs)" %
          (n_run, len(jobs) - rem, len(jobs), rem, time.time() - t0), flush=True)
    print("ALL DONE" if rem == 0 else "MORE", flush=True)


if __name__ == "__main__":
    main()
