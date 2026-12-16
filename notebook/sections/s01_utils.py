# Helpers: compact LightGBM export that the browser evaluates with ~20 lines of JavaScript.
# Each tree is stored as flat arrays: f (feature index, -1 = leaf), t (threshold),
# l / r (child indices), v (leaf value). Rule: go left when x <= t (no NaNs reach the model).
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, mean_squared_error

def export_lgb(booster, feature_names, digits=6):
    trees = []
    for ti in booster.dump_model()["tree_info"]:
        f, t, l, r, v = [], [], [], [], []
        def walk(node):
            i = len(f)
            f.append(-1); t.append(0.0); l.append(-1); r.append(-1); v.append(0.0)
            if "split_feature" not in node:
                v[i] = round(float(node["leaf_value"]), digits)
                return i
            assert node["decision_type"] == "<=", node["decision_type"]
            f[i] = int(node["split_feature"]); t[i] = float(node["threshold"])
            l[i] = walk(node["left_child"]); r[i] = walk(node["right_child"])
            return i
        walk(ti["tree_structure"])
        trees.append({"f": f, "t": t, "l": l, "r": r, "v": v})
    return {"features": list(feature_names), "trees": trees}

def eval_export(model, X):
    """Pure-Python twin of the app's JavaScript evaluator, used to prove parity."""
    X = np.asarray(X, dtype=np.float64)
    out = np.zeros(len(X))
    for tr in model["trees"]:
        f, t, l, r, v = tr["f"], tr["t"], tr["l"], tr["r"], tr["v"]
        for k in range(len(X)):
            i = 0
            while f[i] >= 0:
                i = l[i] if X[k, f[i]] <= t[i] else r[i]
            out[k] += v[i]
    return out

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def calib_table(y, p, bins=10):
    q = pd.qcut(p, bins, duplicates="drop")
    return pd.DataFrame({"pred": p, "obs": y}).groupby(q, observed=True).mean().round(3)
