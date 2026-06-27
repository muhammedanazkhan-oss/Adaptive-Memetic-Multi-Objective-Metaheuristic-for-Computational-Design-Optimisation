# -*- coding: utf-8 -*-
"""Leave-one-group-out (LOGO) surrogate generalisation. Checkpointed by
(scheme,target). Trains on all-but-one group, tests on the held-out group."""
import os, sys, json, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
BASE="/sessions/friendly-festive-planck/mnt/outputs"
NUM=["w_pct","comp1_share_pct","V_Lmin","Ti_C","Is_Wm2","Ta_C"]; CAT=["hybrid_pair","base_fluid"]
HP={"eta_thermal":300,"Wp_W":450,"Nu":350,"Re":300}
def pipe(t):
    return Pipeline([("pre",ColumnTransformer([("n",StandardScaler(),NUM),("c",OneHotEncoder(handle_unknown="ignore"),CAT)])),
                     ("m",HistGradientBoostingRegressor(random_state=42,max_iter=HP[t],max_leaf_nodes=63,learning_rate=0.08))])
def mape(y,p): return float(np.mean(np.abs((y-p)/np.clip(np.abs(y),1e-9,None)))*100)
def main():
    scheme, t = sys.argv[1], sys.argv[2]
    df=pd.read_csv(BASE+"/results/model_data.csv")
    out=BASE+"/results/logo.json"; data=json.load(open(out)) if os.path.exists(out) else {}
    groups=sorted(df[scheme].unique().tolist()); r2s=[]; mps=[]
    for gval in groups:
        tr=df[df[scheme]!=gval]; te=df[df[scheme]==gval]
        p=pipe(t); p.fit(tr[NUM+CAT],tr[t].values); pred=p.predict(te[NUM+CAT])
        r2s.append(float(r2_score(te[t].values,pred))); mps.append(mape(te[t].values,pred))
    data.setdefault(scheme,{})[t]=dict(mean_R2=float(np.mean(r2s)),worst_R2=float(np.min(r2s)),mean_MAPE=float(np.mean(mps)))
    json.dump(data,open(out,"w"),indent=2)
    print("%s | %-12s meanR2=%.3f worstR2=%.3f meanMAPE=%.2f%%"%(scheme,t,np.mean(r2s),np.min(r2s),np.mean(mps)),flush=True)
if __name__=="__main__": main()
