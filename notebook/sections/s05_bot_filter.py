# 3) ABUSE SAFEGUARD: sponsors pay per verified cheer, so fake engagement must be filtered.
# No public labelled logs exist for this product, so sessions are simulated from documented behaviour.
# v2: (a) per-cheer pointer evidence (path straightness, speed variation, where on the button the click lands,
# pause before the click), (b) phone and keyboard users modelled explicitly so they are not mistaken for bots,
# (c) three attacker types held out of training, plus a paid click farm, and (d) a sweep that makes the
# held-out bot steadily more human to show where the filter stops working.
MODES = ["mouse", "touch", "key"]

def _cheers(kind, rng):
    """One simulated visit: a list of cheers, each with what the browser can observe about it."""
    if kind.startswith("human"):
        mode = {"human_mouse": "mouse", "human_touch": "touch", "human_key": "key"}[kind]
        n = int(rng.lognormal(1.6, 0.6)) + 1
        gaps = rng.lognormal(1.6, 0.9, n); first = rng.lognormal(1.8, 0.7)
        scroll = rng.beta(2.5, 1.5); pets = rng.integers(1, 7, n)
        out = []
        for i in range(n):
            c = dict(mode=mode, gap=gaps[i])
            if mode == "mouse":
                c.update(moves=rng.poisson(rng.uniform(6, 30)), straight=rng.beta(7, 2.2), speed_cv=rng.lognormal(-0.2, 0.35),
                         offset=abs(rng.normal(0.22, 0.12)), pause=rng.lognormal(np.log(0.22), 0.5))
            elif mode == "touch":
                c.update(moves=rng.poisson(2), straight=np.nan, speed_cv=np.nan, offset=abs(rng.normal(0.30, 0.15)), pause=np.nan)
            else:
                c.update(moves=0, straight=np.nan, speed_cv=np.nan, offset=np.nan, pause=np.nan)
            out.append(c)
        return out, first, scroll, pets
    if kind == "click_farm":  # real people paid to cheer: human hands, abnormal volume on few pets
        n = int(rng.integers(40, 160)); gaps = rng.lognormal(0.6, 0.5, n)
        out = [dict(mode="touch", gap=g, moves=rng.poisson(1), straight=np.nan, speed_cv=np.nan, offset=abs(rng.normal(0.28, 0.14)), pause=np.nan) for g in gaps]
        return out, rng.lognormal(1.0, 0.5), rng.uniform(0.0, 0.3), rng.integers(1, 3, n)
    if kind == "spread_farm":  # the same farm, spread thin: a few cheers per visit from many phones
        n = int(rng.integers(3, 10)); gaps = rng.lognormal(1.4, 0.7, n)
        out = [dict(mode="touch", gap=g, moves=rng.poisson(2), straight=np.nan, speed_cv=np.nan, offset=abs(rng.normal(0.30, 0.15)), pause=np.nan) for g in gaps]
        return out, rng.lognormal(1.6, 0.7), rng.beta(2.5, 1.5), rng.integers(1, 7, n)
    if kind == "naive_bot":
        n = int(rng.integers(30, 400)); g = rng.uniform(0.2, 2.0)
        out = [dict(mode="mouse", gap=g + rng.normal(0, 0.01), moves=0, straight=1.0, speed_cv=0.0, offset=0.0, pause=0.0) for _ in range(n)]
        return out, rng.uniform(0.1, 0.6), rng.uniform(0, 0.05), rng.integers(1, 2, n)
    if kind == "jitter_bot":
        n = int(rng.integers(20, 200))
        out = [dict(mode="mouse", gap=rng.uniform(0.5, 4.0), moves=rng.poisson(1), straight=1.0, speed_cv=0.0,
                    offset=rng.uniform(0, 0.05), pause=rng.uniform(0.0, 0.05)) for _ in range(n)]
        return out, rng.uniform(0.2, 3), rng.uniform(0, 0.3), rng.integers(1, 4, n)
    if kind == "scripted_pointer_bot":  # moves the mouse in straight, even-speed lines to the button centre
        n = int(rng.integers(10, 120))
        out = [dict(mode="mouse", gap=rng.lognormal(0.9, 0.3), moves=int(rng.integers(5, 15)), straight=rng.uniform(0.97, 1.0),
                    speed_cv=rng.uniform(0.0, 0.1), offset=rng.uniform(0.0, 0.06), pause=rng.uniform(0.0, 0.08)) for _ in range(n)]
        return out, rng.uniform(0.5, 3), rng.uniform(0.1, 0.5), rng.integers(1, 7, n)
    # ---- held out of training ----
    if kind == "mimic_bot":  # curved paths, random click spots, human-like timing
        n = int(rng.lognormal(2.6, 0.5)) + 1
        out = [dict(mode="mouse", gap=rng.lognormal(1.2, 0.5), moves=rng.poisson(10), straight=rng.beta(25, 2), speed_cv=rng.uniform(0.15, 0.5),
                    offset=rng.uniform(0.03, 0.18), pause=rng.uniform(0.05, 0.2)) for _ in range(n)]
        return out, rng.lognormal(1.2, 0.4), rng.uniform(0.2, 0.6), rng.integers(1, 7, n)
    if kind == "ai_agent":  # an LLM computer-use agent: slow, screenshot-paced, jumps straight to element centres
        n = int(rng.integers(8, 60))
        out = [dict(mode="mouse", gap=rng.uniform(2.5, 9.0), moves=int(rng.integers(0, 2)), straight=1.0, speed_cv=0.0,
                    offset=rng.uniform(0.0, 0.04), pause=rng.uniform(0.3, 1.2)) for _ in range(n)]
        return out, rng.uniform(3, 12), rng.uniform(0.3, 0.9), rng.integers(1, 7, n)
    if kind == "touch_spoof_bot":  # automation that fires touch events, so there is no pointer path to inspect
        n = int(rng.integers(20, 150)); g = rng.uniform(0.6, 2.5)
        out = [dict(mode="touch", gap=g * rng.uniform(0.9, 1.1), moves=0, straight=np.nan, speed_cv=np.nan, offset=rng.uniform(0.0, 0.08), pause=np.nan) for _ in range(n)]
        return out, rng.uniform(0.3, 2), rng.uniform(0, 0.2), rng.integers(1, 7, n)
    raise ValueError(kind)

# Neutral values used when a visit gives no evidence of a kind (no mouse cheers, or keyboard only).
NEUTRAL = {"straight": 0.78, "speed_cv": 0.85, "offset": 0.25, "log_pause": -0.65}

def visit_features(cheers, first, scroll, pets):
    """Must match sessionFeatures() in the app exactly (see tests/test_bot_parity.mjs)."""
    n = len(cheers); gaps = np.clip([first] + [c["gap"] for c in cheers[1:]], 0.05, 600)
    dur = gaps.sum(); m = gaps.mean()
    mouse = [c for c in cheers if c["mode"] == "mouse"]; aimed = [c for c in cheers if c["mode"] != "key"]
    traced = [c for c in mouse if min(c["moves"], 40) >= 3]   # a pointer path needs at least 3 samples to describe
    mean = lambda xs, k: float(np.mean(xs)) if len(xs) else NEUTRAL[k]
    return {
        "log_events": np.log1p(n), "events_per_min": n / max(dur / 60, 1e-3), "gap_cv": gaps.std() / m,
        "log_min_gap": np.log10(gaps.min()), "scroll_depth": min(1.0, scroll), "distinct_ratio": len(set(pets)) / n,
        "log_first_delay": np.log10(max(0.05, gaps[0])),
        "mouse_share": len(mouse) / n, "touch_share": sum(c["mode"] == "touch" for c in cheers) / n,
        "moves_per_mouse_cheer": float(np.mean([min(c["moves"], 40) for c in mouse])) if mouse else 0.0,
        "straightness": mean([c["straight"] for c in traced], "straight"),
        "speed_cv": mean([c["speed_cv"] for c in traced], "speed_cv"),
        "click_offset": mean([c["offset"] for c in aimed], "offset"),
        "log_pause": mean([np.log10(max(0.01, c["pause"])) for c in traced], "log_pause"),
    }

BOT_FEATURES = ["log_events", "events_per_min", "gap_cv", "log_min_gap", "scroll_depth", "distinct_ratio", "log_first_delay",
                "mouse_share", "touch_share", "moves_per_mouse_cheer", "straightness", "speed_cv", "click_offset", "log_pause"]

def simulate(spec, rng):
    rows = []
    for kind, n in spec:
        for _ in range(n):
            f = visit_features(*_cheers(kind, rng)); f["kind"] = kind; rows.append(f)
    return pd.DataFrame(rows)

HUMANS = [("human_mouse", 3500), ("human_touch", 5000), ("human_key", 500)]   # most PetFinder visitors are on phones
r = np.random.default_rng(7)
train_s = simulate(HUMANS + [("naive_bot", 1200), ("jitter_bot", 1200), ("scripted_pointer_bot", 1200)], r)
test_s = simulate([(k, n // 2) for k, n in HUMANS] + [("naive_bot", 400), ("jitter_bot", 400), ("scripted_pointer_bot", 400),
                  ("mimic_bot", 800), ("ai_agent", 800), ("touch_spoof_bot", 800), ("click_farm", 800), ("spread_farm", 800)], r)
is_bot = lambda d: (~d.kind.str.startswith("human")).astype(int).values
ytr = is_bot(train_s)

# Logistic model (what ships: 14 weights, readable) vs gradient boosting, both judged on held-out attackers.
bot_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=1.0)).fit(train_s[BOT_FEATURES], ytr)
bot_gb = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=40, verbose=-1).fit(train_s[BOT_FEATURES], ytr)

def at_1pct(model):
    # threshold: block at most ~0.5% of the training people in EACH group (mouse, phone, keyboard), so no group pays for another
    return max(float(np.quantile(model.predict_proba(g[BOT_FEATURES])[:, 1], 0.995))
               for _, g in train_s[ytr == 0].groupby("kind"))

rows = []
for name, mdl in [("logistic", bot_lr), ("boosted trees", bot_gb)]:
    thr = at_1pct(mdl); pt = mdl.predict_proba(test_s[BOT_FEATURES])[:, 1]
    rep = test_s.assign(flagged=pt >= thr).groupby("kind").flagged.mean()
    rows.append(rep.rename(name))
bot_compare = pd.concat(rows, axis=1).round(3)
held_out = ["mimic_bot", "ai_agent", "touch_spoof_bot", "click_farm", "spread_farm"]
bot_compare["seen in training"] = ["no" if k in held_out else ("people" if k.startswith("human") else "yes") for k in bot_compare.index]
print("Share of held-out visits flagged (threshold set to block at most 0.5% of each group of people in training):"); print(bot_compare.to_string())

BOT_THRESHOLD = at_1pct(bot_lr)
pt_lr = bot_lr.predict_proba(test_s[BOT_FEATURES])[:, 1]
bot_report = test_s.assign(flagged=pt_lr >= BOT_THRESHOLD).groupby("kind").flagged.mean().round(3)

# Sweep: make the mimic bot more human step by step (0 = mimic bot, 1 = indistinguishable from a mouse user).
def blend_visit(a, rng):
    ch, first, scroll, pets = _cheers("mimic_bot", rng)
    for c in ch:
        hc = _cheers("human_mouse", rng)[0][0]
        for k in ("straight", "speed_cv", "offset", "pause", "moves", "gap"):
            c[k] = (1 - a) * c[k] + a * hc[k]
    return visit_features(ch, first, scroll, pets)
sweep = []
for a in np.linspace(0, 1, 6):
    X = pd.DataFrame([blend_visit(a, r) for _ in range(600)])
    sweep.append({"how human the bot is": round(a, 1), "caught": round(float((bot_lr.predict_proba(X[BOT_FEATURES])[:, 1] >= BOT_THRESHOLD).mean()), 3)})
bot_sweep = pd.DataFrame(sweep); print(bot_sweep.to_string(index=False))
print("Behaviour alone cannot stop a perfect human imitation or a click farm on real phones. Payouts therefore also need"
      " server-side rules: a cap per device per day, payment only after a 48-hour review window, and per-sponsor budget caps.")

sc, lrm = bot_lr.named_steps["standardscaler"], bot_lr.named_steps["logisticregression"]
bot_export = {"features": BOT_FEATURES, "neutral": NEUTRAL, "mean": sc.mean_.round(6).tolist(), "scale": sc.scale_.round(6).tolist(),
              "coef": lrm.coef_[0].round(6).tolist(), "intercept": round(float(lrm.intercept_[0]), 6),
              "threshold": round(BOT_THRESHOLD, 6), "heldout": bot_report.to_dict(),
              "compare": bot_compare.reset_index().rename(columns={"index": "kind"}).to_dict("records"), "sweep": bot_sweep.to_dict("records")}
