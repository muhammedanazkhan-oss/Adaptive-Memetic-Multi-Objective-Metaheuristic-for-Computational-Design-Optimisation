import json, time, numpy as np, pandas as pd, joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
SEED=42; BASE="/sessions/friendly-festive-planck/mnt/outputs"
NUM=["w_pct","comp1_share_pct","V_Lmin","Ti_C","Is_Wm2","Ta_C"]; CAT=["hybrid_pair","base_fluid"]
HP={"eta_thermal":dict(max_iter=300,max_leaf_nodes=63,learning_rate=0.08),
    "Wp_W":dict(max_iter=450,max_leaf_nodes=63,learning_rate=0.08),
    "Nu":dict(max_iter=350,max_leaf_nodes=63,learning_rate=0.08),
    "Re":dict(max_iter=300,max_leaf_nodes=63,learning_rate=0.08)}
df=pd.read_csv(BASE+"/results/model_data.csv"); X=df[NUM+CAT]
idx=np.arange(len(df)); tr,te=train_test_split(idx,test_size=0.30,random_state=SEED); va,te=train_test_split(te,test_size=0.50,random_state=SEED)
met={}
for t in ["eta_thermal","Wp_W","Nu","Re"]:
    pre=ColumnTransformer([("num",StandardScaler(),NUM),("cat",OneHotEncoder(handle_unknown="ignore"),CAT)])
    est=HistGradientBoostingRegressor(random_state=SEED,l2_regularization=1e-3,early_stopping=False,**HP[t])
    pipe=Pipeline([("pre",pre),("m",est)]); pipe.fit(X.iloc[tr],df[t].values[tr])
    pr=pipe.predict(X.iloc[te]); y=df[t].values[te]
    mape=float(np.mean(np.abs((y-pr)/np.clip(np.abs(y),1e-9,None)))*100)
    met[t]=dict(test_R2=float(r2_score(y,pr)),test_MAPE=mape,n_test=int(len(te)),max_iter=HP[t]["max_iter"])
    joblib.dump(pipe,BASE+"/models/surr_%s.joblib"%t)
    print("%-12s R2=%.6f MAPE=%.3f%%"%(t,met[t]["test_R2"],mape),flush=True)
json.dump(met,open(BASE+"/results/surrogate_metrics.json","w"),indent=2)
print("RETRAIN DONE")
