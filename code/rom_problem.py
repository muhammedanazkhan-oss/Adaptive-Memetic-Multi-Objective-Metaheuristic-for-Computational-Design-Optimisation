# -*- coding: utf-8 -*-
"""ROM-evaluated ETC problem (exact continuous physics) for confirmatory
optimisation, and a confirmatory AMH-NSGA-III run compared to the exact grid."""
import numpy as np
from pymoo.core.problem import Problem
import rom
from problems import HYBRIDS, BASEFLUIDS, OPS, RE_MIN, RE_MAX

class ETCProblemROM(Problem):
    def __init__(self, op="primary"):
        self.cond = OPS[op]
        xl=np.array([0.,0.,0.25,25.,0.5]); xu=np.array([2.9999,2.9999,3.0,75.,6.0])
        super().__init__(n_var=5,n_obj=3,n_ieq_constr=2,xl=xl,xu=xu)
        self.cat_dims=(0,1); self.n_cat=3
    def _evaluate(self,X,out,*a,**k):
        X=np.atleast_2d(X); h=np.clip(np.floor(X[:,0]).astype(int),0,2); b=np.clip(np.floor(X[:,1]).astype(int),0,2)
        pr=np.array([HYBRIDS[i] for i in h]); bf=np.array([BASEFLUIDS[i] for i in b])
        r=rom.rom_eval(pr,bf,X[:,2],X[:,3],X[:,4],self.cond["Ti_C"],self.cond["Is_Wm2"],self.cond["Ta_C"])
        out["F"]=np.column_stack([-r["eta"],r["Wp"],-r["Nu"]])
        out["G"]=np.column_stack([RE_MIN-r["Re"],r["Re"]-RE_MAX])

if __name__=="__main__":
    import time
    from pymoo.algorithms.moo.nsga3 import NSGA3
    from pymoo.termination.max_eval import MaximumFunctionCallTermination
    from pymoo.core.population import Population
    from pymoo.util.ref_dirs import get_reference_directions
    from metrics import norm, nd_mask
    from pymoo.indicators.hv import Hypervolume
    from pymoo.indicators.igd import IGD
    import moh
    d=np.load("/sessions/friendly-festive-planck/mnt/outputs/results/refs/etc_primary.npz")
    pf,zmin,zmax=d["pf_norm"],d["zmin"],d["zmax"]
    rd=get_reference_directions("das-dennis",3,n_partitions=13); pop=len(rd); maxfe=6000
    p=ETCProblemROM("primary")
    HVs=[];IGDs=[];minwp=[]
    t0=time.time()
    for seed in [42,1,2]:
        algo=NSGA3(ref_dirs=rd); algo.setup(p,termination=MaximumFunctionCallTermination(maxfe),seed=seed)
        rng=np.random.default_rng(seed+99); it=0; gen=maxfe//pop; aX=aF=aCV=None
        while algo.has_next():
            off=algo.ask(); algo.evaluator.eval(p,off)
            G=off.get("G"); CV=np.sum(np.maximum(0,G),1)
            aX,aF,aCV=moh.archive_update(aX,aF,aCV,off.get("X"),off.get("F"),CV,pop)
            opt=algo.opt
            if opt is not None and len(opt)>0:
                T=max(1e-3,1-it/gen); Xo=opt.get("X"); ls=min(len(Xo),15); idx=rng.choice(len(Xo),ls,replace=False)
                pert=np.clip(Xo[idx]+T*rng.normal(0,1,(ls,5))*0.1*(p.xu-p.xl),p.xl,p.xu)
                lp=Population.new(X=pert); algo.evaluator.eval(p,lp)
                G2=lp.get("G"); CV2=np.sum(np.maximum(0,G2),1)
                aX,aF,aCV=moh.archive_update(aX,aF,aCV,lp.get("X"),lp.get("F"),CV2,pop)
                algo.tell(infills=Population.merge(off,lp))
            else: algo.tell(infills=off)
            it+=1
        Fn=norm(aF,zmin,zmax); HVs.append(float(Hypervolume(ref_point=np.full(3,1.1))(Fn))); IGDs.append(float(IGD(pf)(Fn)))
        wp=aF[:,1]; i=np.argmin(wp); minwp.append((float(-aF[i,0]),float(wp[i]),aX[i,2],aX[i,4]))
    print("ROM-driven AMH-NSGA-III (primary OP, 3 seeds, %.0fs):"%(time.time()-t0))
    print("  HV=%.4f+-%.4f  IGD=%.4f+-%.4f"%(np.mean(HVs),np.std(HVs),np.mean(IGDs),np.std(IGDs)))
    print("  (surrogate-screened ROM-corrected front: HV~0.908, IGD~0.0039)")
    print("  min-Wp design (eta,Wp,w,V):", [tuple(round(x,3) for x in m) for m in minwp])
