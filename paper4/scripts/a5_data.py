"""T1: data sets. Per fleet: monitoring points, record length (days), share of cells observed, sites with >=90 observed days, and the scored sets
(sites that enter the E14 / E30 runs) split by the regularity index (median split inside each scored set). Writes results/data_table.csv.
Bins: UP and SL from the cloud pickles; Accra from the repaired-axis npz (availability uint8, 255 = missing; start 2018-08-01 00:00 UTC, 30-min grid, per D81)."""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "derived")
rows = []
for name, pkl, e14, e30 in [("Uttar Pradesh (ESMI)", "esmi_uttar_pradesh_bins.pkl", "uttar_pradesh_up_e14_24h_sites.csv", "e30_up_e30_24h_sites.csv"),
                            ("Sierra Leone (nLine)", "nline_sierra-leone_bins.pkl", "sierra_leone_up_e14_24h_sites.csv", "e30_sl_e30_24h_sites.csv")]:
    df = pd.read_pickle(f"{D}/{pkl}"); obs = df.notna()
    d14 = rd(e14); d30 = rd(e30)
    rows.append(dict(fleet=name, points=df.shape[1], days=round(len(df) / 48), start=str(df.index[0].date()), share_observed=float(obs.to_numpy().mean()),
                     sites_90d=int((obs.sum() / 48 >= 90).sum()), scored_e14=len(d14), e14_irregular=int((d14.stratum == "irregular").sum()), e14_regular=int((d14.stratum == "regular").sum()),
                     scored_e30=d30.site.nunique(), e30_irregular=int(d30[d30.stratum == "irregular"].site.nunique()), e30_regular=int(d30[d30.stratum == "regular"].site.nunique())))
z = np.load(f"{D}/nline_ghana_bins.npz", allow_pickle=True); x = z["x"]; ob = x != 255
d14 = rd("accra_sub_up_e14_24h_sites.csv")
rows.append(dict(fleet="Accra (nLine)", points=x.shape[1], days=round(x.shape[0] / 48), start="2018-08-01", share_observed=float(ob.mean()), sites_90d=int((ob.sum(0) / 48 >= 90).sum()),
                 scored_e14=len(d14), e14_irregular=int((d14.stratum == "irregular").sum()), e14_regular=int((d14.stratum == "regular").sum()), scored_e30=np.nan, e30_irregular=np.nan, e30_regular=np.nan))
t = pd.DataFrame(rows); t.to_csv(f"{OUT}/data_table.csv", index=False); print(t.round(3).to_string())
