# -*- coding: utf-8 -*-
"""Shared experiment configuration."""
import numpy as np
import problems as PB
from pymoo.util.ref_dirs import get_reference_directions

MASTER_SEED = 42
N_TRIALS = 30
SEEDS = (np.random.default_rng(MASTER_SEED).integers(1, 2**31 - 1, size=N_TRIALS)).tolist()

ALGOS = ["nsga2", "nsga3", "moead", "spea2", "moedo", "mompa", "mogndo",
         "amh_nsga3", "amh_moedo"]
ALGO_LABEL = {"nsga2": "NSGA-II", "nsga3": "NSGA-III", "moead": "MOEA/D",
              "spea2": "SPEA2", "moedo": "MOEDO-archive", "mompa": "MOMPA-archive",
              "mogndo": "MOGNDO-archive", "amh_nsga3": "AMH-NSGA-III", "amh_moedo": "AMH-MOEDO"}

MAXFE = {"zdt1": 10000, "zdt2": 10000, "zdt3": 10000, "zdt4": 10000, "zdt6": 10000,
         "dtlz1": 12000, "dtlz2": 12000, "dtlz3": 12000, "dtlz4": 12000,
         "constr": 10000, "tnk": 10000, "osy": 12000,
         "etc_primary": 6000, "etc_robust": 6000}


def ref_dirs(n_obj):
    if n_obj == 2:
        return get_reference_directions("das-dennis", 2, n_partitions=99)
    return get_reference_directions("das-dennis", 3, n_partitions=13)


def problem_setup(name):
    p = PB.make_problem(name)
    rd = ref_dirs(p.n_obj)
    pop = len(rd)
    maxfe = MAXFE[name]
    ms = np.unique(np.linspace(pop, maxfe, 25).astype(int)).tolist()
    return p, rd, pop, maxfe, ms


def load_ref(name):
    d = np.load(PB.BASE + "/results/refs/" + name + ".npz")
    return d["pf_norm"], d["zmin"], d["zmax"]
