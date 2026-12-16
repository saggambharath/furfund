# 1) WHO NEEDS FUNDING MOST: predicting long-stay pets (not adopted within 100 days)
# A long stay costs the rescuer months of food and vet bills, so these pets get priority
# in Stayless's sponsor campaigns. Only fields a rescuer types into a listing form are used,
# so the same model runs on brand-new pets in the browser.
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ad = pd.read_csv(ADOPT_CSV)
breeds = pd.read_csv(os.path.join(ADOPT_DIR, "breed_labels.csv"))
print(ad.shape, "long-stay rate:", round((ad.AdoptionSpeed == 4).mean(), 3))
print(ad.AdoptionSpeed.value_counts().sort_index().rename("pets per AdoptionSpeed class").to_dict())

breed_share = (ad.groupby(["Type", "Breed1"]).size() / ad.groupby("Type").size()).rename("share")
def adoption_features(df):
    d = pd.DataFrame(index=df.index)
    d["is_cat"] = (df.Type == 2).astype(int)
    d["age_months"] = df.Age.clip(0, 120)
    d["is_mixed"] = ((df.Breed1 == 307) | ((df.Breed2 > 0) & (df.Breed2 != df.Breed1))).astype(int)
    d["breed_share"] = [breed_share.get((a, b), 0.0) for a, b in zip(df.Type, df.Breed1)]
    d["gender"] = df.Gender
    d["n_colors"] = (df[["Color1", "Color2", "Color3"]] > 0).sum(1)
    d["color1"] = df.Color1
    d["maturity_size"] = df.MaturitySize
    d["fur_length"] = df.FurLength
    d["vaccinated"] = df.Vaccinated
    d["dewormed"] = df.Dewormed
    d["sterilized"] = df.Sterilized
    d["health"] = df.Health
    d["quantity"] = df.Quantity.clip(1, 20)
    d["fee"] = df.Fee.clip(0, 3000)
    d["photos"] = df.PhotoAmt.clip(0, 30)
    d["videos"] = df.VideoAmt.clip(0, 8)
    desc = df.Description.fillna("").astype(str)
    d["desc_chars"] = desc.str.len().clip(0, 6000)
    d["desc_words"] = desc.str.split().str.len().fillna(0).clip(0, 1000)
    name = df.Name.fillna("").astype(str).str.lower()
    d["has_name"] = (~name.str.contains(r"^\s*$|no name|unnamed|not named|nameless")).astype(int)
    return d.astype(float)

XA = adoption_features(ad); yA = (ad.AdoptionSpeed == 4).astype(int).values
groups = ad.RescuerID.values  # same rescuer never appears in both train and validation
folds = list(GroupKFold(n_splits=5).split(XA, yA, groups))

A_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_child_samples=40,
                feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                verbose=-1, seed=SEED)
oof = {"base rate": np.zeros(len(yA)), "logistic regression": np.zeros(len(yA)), "LightGBM": np.zeros(len(yA))}
best_iters = []
for tr, va in folds:
    oof["base rate"][va] = yA[tr].mean()
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    lr.fit(XA.iloc[tr], yA[tr]); oof["logistic regression"][va] = lr.predict_proba(XA.iloc[va])[:, 1]
    m = lgb.train(A_PARAMS, lgb.Dataset(XA.iloc[tr], yA[tr]), 2000,
                  valid_sets=[lgb.Dataset(XA.iloc[va], yA[va])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    best_iters.append(m.best_iteration); oof["LightGBM"][va] = m.predict(XA.iloc[va], num_iteration=m.best_iteration)

rows = []
for k, p in oof.items():
    rows.append({"model": k, "ROC AUC": roc_auc_score(yA, p) if p.std() > 0 else 0.5,
                 "log loss": log_loss(yA, p), "Brier": brier_score_loss(yA, p)})
adopt_scores = pd.DataFrame(rows).round(4)
print("5-fold GroupKFold (by rescuer) out-of-fold results:"); print(adopt_scores.to_string(index=False))

pA = oof["LightGBM"]
print("\nCalibration (deciles of predicted risk):"); print(calib_table(yA, pA).to_string())
print("\nTop-decile precision: share of truly long-stay pets among the 10% the model ranks riskiest:",
      round(yA[pA >= np.quantile(pA, 0.9)].mean(), 3), "vs base rate", round(yA.mean(), 3))

# Error analysis: where is the model weak?
ea = pd.DataFrame({"y": yA, "p": pA, "type": np.where(XA.is_cat == 1, "cat", "dog"),
                   "age": pd.cut(XA.age_months, [-1, 3, 12, 36, 200], labels=["0-3m", "4-12m", "1-3y", "3y+"]),
                   "photos": pd.cut(XA.photos, [-1, 0, 2, 5, 100], labels=["0", "1-2", "3-5", "6+"])})
for col in ["type", "age", "photos"]:
    g = ea.groupby(col, observed=True).apply(lambda s: pd.Series({"n": len(s), "long_stay_rate": s.y.mean(),
                                                                  "AUC": roc_auc_score(s.y, s.p) if s.y.nunique() > 1 else np.nan}))
    print(f"\nBy {col}:"); print(g.round(3).to_string())

A_ITERS = int(np.mean(best_iters))
adopt_model = lgb.train(A_PARAMS, lgb.Dataset(XA, yA), A_ITERS)
imp = pd.Series(adopt_model.feature_importance("gain"), XA.columns).sort_values(ascending=False)
print("\nFeature importance (gain share):"); print((imp / imp.sum()).round(3).head(12).to_string())

# What a rescuer can change today: model-estimated risk if a listing adds photos and a longer story.
# These are associations learned from historical listings, not causal effects; the app words them as tips.
low = XA[(XA.photos <= 1) & (XA.desc_words < 30)]
what_if = XA.loc[low.index].copy(); what_if["photos"] = 5; what_if["desc_words"] = 80; what_if["desc_chars"] = 450
delta = adopt_model.predict(what_if) - adopt_model.predict(low)
print(f"\nListings with <=1 photo and <30 words: {len(low)}; mean modelled change in long-stay risk "
      f"after 5 photos + 80-word story: {delta.mean():+.3f}")
adopt_export = export_lgb(adopt_model.booster_ if hasattr(adopt_model, "booster_") else adopt_model, XA.columns)
parity = np.abs(sigmoid(eval_export(adopt_export, XA.values[:500])) - adopt_model.predict(XA.iloc[:500])).max()
print("export parity max abs diff:", parity); assert parity < 1e-5
