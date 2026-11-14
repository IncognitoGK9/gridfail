"""Gradient-boosting worker, run in its own process so LightGBM never shares a process with torch (D49: on the
user's Mac, torch + lightgbm in one process segfaults, exit 139).  Usage: python gbm_worker.py <in.npz> <out.npz>
in.npz: mode ('fit'|'final'), backend ('lightgbm'|'sklearn'), Xtr, ytr, [Xva, yva], [rounds], [Xte], params json.
out.npz: rounds (fit) or pred (final)."""
import json, sys
import numpy as np

d = np.load(sys.argv[1], allow_pickle=False)
mode, backend, P = str(d["mode"]), str(d["backend"]), json.loads(str(d["params"]))
Xtr, ytr = d["Xtr"], d["ytr"]
if backend == "lightgbm":
    import lightgbm as lgb
    if mode == "fit":
        b = lgb.train(P, lgb.Dataset(Xtr, ytr), 500, valid_sets=[lgb.Dataset(d["Xva"], d["yva"])],
                      callbacks=[lgb.early_stopping(30, verbose=False)])
        np.savez(sys.argv[2], rounds=max(int(b.best_iteration), 1))
    else:
        b = lgb.train(P, lgb.Dataset(Xtr, ytr), int(d["rounds"]))
        np.savez(sys.argv[2], pred=b.predict(d["Xte"]))
else:
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    kw = dict(learning_rate=P["learning_rate"], max_leaf_nodes=P["num_leaves"], min_samples_leaf=P["min_data_in_leaf"],
              l2_regularization=P["lambda_l2"], random_state=0)
    if mode == "fit":
        m = H(max_iter=500, early_stopping=True, n_iter_no_change=30, validation_fraction=0.1, **kw).fit(Xtr, ytr)
        np.savez(sys.argv[2], rounds=max(int(m.n_iter_), 1))
    else:
        m = H(max_iter=int(d["rounds"]), early_stopping=False, **kw).fit(Xtr, ytr)
        np.savez(sys.argv[2], pred=m.predict_proba(d["Xte"])[:, 1])
