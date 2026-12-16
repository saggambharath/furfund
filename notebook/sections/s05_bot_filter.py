# 3) ABUSE SAFEGUARD: sponsors pay per verified engagement ("RM1 per 100 real cheers"),
# so fake engagement must be filtered. No public labelled data exists for this product, so we
# simulate documented session logs and, importantly, hold out a smarter bot type at test time.
def simulate_sessions(n, kind, rng):
    rows = []
    for _ in range(n):
        if kind == "human":
            ev = int(rng.lognormal(2.0, 0.7)) + 1
            gaps = rng.lognormal(1.6, 0.9, ev)            # seconds; bursty, heavy-tailed
            moves = rng.poisson(rng.uniform(4, 25), ev).sum()
            scroll = rng.beta(2.5, 1.5); distinct = rng.uniform(0.3, 1.0)
            dwell = rng.lognormal(1.8, 0.6)
        elif kind == "naive_bot":
            ev = int(rng.integers(30, 400))
            gaps = np.full(ev, rng.uniform(0.2, 2.0)) + rng.normal(0, 0.01, ev)
            moves = 0; scroll = rng.uniform(0, 0.05); distinct = rng.uniform(0.0, 0.2); dwell = rng.uniform(0.1, 0.6)
        elif kind == "jitter_bot":
            ev = int(rng.integers(20, 200))
            gaps = rng.uniform(0.5, 4.0, ev)
            moves = rng.poisson(1, ev).sum(); scroll = rng.uniform(0, 0.3); distinct = rng.uniform(0.1, 0.6); dwell = rng.uniform(0.5, 2.0)
        else:  # mimic_bot: NOT seen in training. Human-like timing, but scripted pointer and scroll.
            ev = int(rng.lognormal(2.6, 0.5)) + 1
            gaps = rng.lognormal(1.2, 0.5, ev)
            moves = rng.poisson(3, ev).sum(); scroll = rng.uniform(0.2, 0.6); distinct = rng.uniform(0.6, 1.0); dwell = rng.lognormal(1.0, 0.3)
        gaps = np.clip(gaps, 0.05, 600)
        dur = gaps.sum()
        rows.append({"log_events": math.log1p(ev), "events_per_min": ev / max(dur / 60, 1e-3),
                     "gap_cv": gaps.std() / gaps.mean(), "log_min_gap": math.log10(gaps.min()),
                     "moves_per_event": moves / ev, "scroll_depth": scroll, "distinct_ratio": distinct,
                     "log_dwell": math.log10(dwell), "kind": kind})
    return pd.DataFrame(rows)

BOT_FEATURES = ["log_events", "events_per_min", "gap_cv", "log_min_gap", "moves_per_event", "scroll_depth", "distinct_ratio", "log_dwell"]
r = np.random.default_rng(7)
train_s = pd.concat([simulate_sessions(6000, "human", r), simulate_sessions(1500, "naive_bot", r), simulate_sessions(1500, "jitter_bot", r)])
test_s = pd.concat([simulate_sessions(3000, "human", r), simulate_sessions(500, "naive_bot", r),
                    simulate_sessions(500, "jitter_bot", r), simulate_sessions(1000, "mimic_bot", r)])
ytr = (train_s.kind != "human").astype(int).values
bot_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(train_s[BOT_FEATURES], ytr)
p_tr_h = bot_lr.predict_proba(train_s.loc[train_s.kind == "human", BOT_FEATURES])[:, 1]
BOT_THRESHOLD = float(np.quantile(p_tr_h, 0.99))  # block at most ~1% of real people
pt = bot_lr.predict_proba(test_s[BOT_FEATURES])[:, 1]
bot_report = test_s.assign(flagged=pt >= BOT_THRESHOLD).groupby("kind").flagged.mean().rename("share flagged").round(3)
print("Held-out sessions, threshold set for <=1% false blocks on humans:"); print(bot_report.to_string())
print("mimic_bot was never seen in training: its catch rate is the honest estimate for new attackers."
      " Server-side caps (max cheers per device per day, payout only after 48h review) cover the rest.")
sc, lrm = bot_lr.named_steps["standardscaler"], bot_lr.named_steps["logisticregression"]
bot_export = {"features": BOT_FEATURES, "mean": sc.mean_.round(6).tolist(), "scale": sc.scale_.round(6).tolist(),
              "coef": lrm.coef_[0].round(6).tolist(), "intercept": round(float(lrm.intercept_[0]), 6),
              "threshold": round(BOT_THRESHOLD, 6), "heldout": bot_report.to_dict()}
