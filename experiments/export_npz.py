# Converts big pickles to small .npz files so they can be run in the cloud.
import pandas as pd, numpy as np, os
D="data/derived/"
def ex(name, kind):
    o=pd.read_pickle(D+name+".pkl")
    if not isinstance(o,pd.DataFrame):
        print(name,"not a DataFrame:",type(o)); return
    idx=o.index.to_numpy().astype("datetime64[s]").astype("int64")  # seconds since 1970 (UTC), unit-safe
    cols=np.array([str(c) for c in o.columns])
    a=o.to_numpy()
    if kind=="bins":
        u=np.where(np.isnan(a.astype("float32")),255,a.astype("float32")).astype("uint8")
        np.savez_compressed(D+name+".npz",x=u,t=idx,c=cols)
    else:
        np.savez_compressed(D+name+".npz",x=a.astype("float32"),t=idx,c=cols)
    print(name,o.shape,os.path.getsize(D+name+".npz")//10**6,"MB",o.index[0],o.index[-1])
for n,k in [("nline_ghana_bins","bins"),("accra_volt","volt"),("sierra_leone_volt","volt"),("uttar_pradesh_volt","volt")]:
    try: ex(n,k)
    except Exception as e: print(n,"ERR",repr(e)[:300])
print("EXPORT FINISHED")
