# Photo models: (a) Pawpularity regression (photo appeal, from page-view statistics),
# (b) classifiers for the human-labelled photo problems the coach explains (blur, too far, etc.).
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import Ridge

yP = paw.Pawpularity.values.astype(float)
pfolds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(XP, pd.qcut(yP, 10, labels=False, duplicates="drop")))
FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]
P_PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_child_samples=60,
                feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=SEED)
rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))
oofP = {k: np.zeros(len(yP)) for k in ["mean baseline", "ridge (photo features)", "LightGBM (photo features)",
                                       "LightGBM (12 human-labelled flags)"]}
p_iters = []
for tr, va in pfolds:
    oofP["mean baseline"][va] = yP[tr].mean()
    rd = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(XP.iloc[tr], yP[tr]); oofP["ridge (photo features)"][va] = rd.predict(XP.iloc[va])
    m = lgb.train(P_PARAMS, lgb.Dataset(XP.iloc[tr], yP[tr]), 3000, valid_sets=[lgb.Dataset(XP.iloc[va], yP[va])],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    p_iters.append(m.best_iteration); oofP["LightGBM (photo features)"][va] = m.predict(XP.iloc[va], num_iteration=m.best_iteration)
    mf = lgb.train(P_PARAMS, lgb.Dataset(paw[FLAGS].iloc[tr], yP[tr]), 300)
    oofP["LightGBM (12 human-labelled flags)"][va] = mf.predict(paw[FLAGS].iloc[va])
paw_scores = pd.DataFrame([{"model": k, "RMSE": rmse(yP, p), "Spearman": pd.Series(p).corr(pd.Series(yP), method="spearman") if np.std(p) > 0 else 0}
                           for k, p in oofP.items()]).round(3)
print("Pawpularity, 5-fold out-of-fold:"); print(paw_scores.to_string(index=False))
print("Honest reading: photo appeal is a noisy target (page views depend on much more than the photo);"
      " the features rank photos better than chance but explain only a small share of variance.")
pP = oofP["LightGBM (photo features)"]
top, bot = yP[pP >= np.quantile(pP, 0.8)].mean(), yP[pP <= np.quantile(pP, 0.2)].mean()
print(f"Mean real Pawpularity of photos the model ranks top-20%: {top:.1f} vs bottom-20%: {bot:.1f}")

P_ITERS = int(np.mean(p_iters))
paw_model = lgb.train(P_PARAMS, lgb.Dataset(XP, yP), P_ITERS)
paw_export = export_lgb(paw_model, PHOTO_FEATURES)
assert np.abs(eval_export(paw_export, XP.values[:300]) - paw_model.predict(XP.iloc[:300])).max() < 1e-4

# Photo-problem classifiers: only those that clear AUC 0.70 out-of-fold are used for coaching tips.
F_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=7, min_child_samples=60, feature_fraction=0.8,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=SEED)
flag_rows, flag_exports = [], {}
for fl in FLAGS:
    y = paw[fl].values
    if y.mean() < 0.02 or y.mean() > 0.98:
        continue
    o = np.zeros(len(y))
    for tr, va in pfolds:
        mm = lgb.train(F_PARAMS, lgb.Dataset(XP.iloc[tr], y[tr]), 200); o[va] = mm.predict(XP.iloc[va])
    auc = roc_auc_score(y, o)
    flag_rows.append({"flag": fl, "prevalence": y.mean(), "OOF AUC": auc, "used by coach": auc >= 0.70})
    if auc >= 0.70:
        mm = lgb.train(F_PARAMS, lgb.Dataset(XP, y), 200)
        e = export_lgb(mm, PHOTO_FEATURES); e["auc"] = round(auc, 3); e["prevalence"] = round(float(y.mean()), 3)
        e["threshold"] = float(np.quantile(o[y == 0], 0.9))  # flag a problem when riskier than 90% of clean photos
        flag_exports[fl] = e
flag_table = pd.DataFrame(flag_rows).round(3)
print("\nPhoto-problem detectors:"); print(flag_table.to_string(index=False))

# Robustness: browsers resize images differently from PIL. Recompute features with two other
# resampling filters and check how much the app's outputs would move.
sample = paths[:300]
def feats_with(p, rs):
    a, w, h = load_small(p, rs); return photo_features_from_rgb(a, w, h)
base_pred = paw_model.predict(XP.iloc[:300])
for name, rs in [("bicubic", Image.BICUBIC), ("lanczos", Image.LANCZOS)]:
    Xa = pd.DataFrame([feats_with(p, rs) for p in sample], columns=PHOTO_FEATURES)
    print(f"resampling={name}: mean |change| in predicted Pawpularity = {np.abs(paw_model.predict(Xa) - base_pred).mean():.2f} points")
paw_pct = np.quantile(pP, np.linspace(0, 1, 101)).round(3).tolist()  # app shows "better than X% of photos"
