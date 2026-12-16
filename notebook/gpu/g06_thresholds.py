# Stayless photo model, stage 6: when should the coach speak up?
# A tip that fires on a good photo costs trust, so pick each threshold for precision, out-of-fold.
# For "problem" flags (blur, collage...) the tip fires when p is high; for "good" flags (near, face, eyes)
# it fires when p is low, i.e. the photo looks unlike photos that have the quality.
TIP_FLAGS = ["Blur", "Occlusion", "Group", "Human", "Collage", "Info", "Near", "Face", "Eyes"]
GOOD_TIPS = {"Near", "Face", "Eyes"}
opt_rows = []
for fl in TIP_FLAGS:
    j = FLAGS.index(fl); y = Yf[:, j]; p = oof_f[:, j]
    target = (y == 0) if fl in GOOD_TIPS else (y == 1)          # photos that truly have the problem
    score = (1 - p) if fl in GOOD_TIPS else p                    # higher = more likely the problem
    for q in (0.90, 0.95, 0.975, 0.99):
        t = float(np.quantile(score[~target], q))                # fires on (1-q) of photos without the problem
        fire = score >= t
        opt_rows.append(dict(flag=fl, q=q, threshold=t, precision=(fire & target).sum() / max(fire.sum(), 1),
                             recall=(fire & target).sum() / max(target.sum(), 1), fires_on=fire.mean()))
opt = pd.DataFrame(opt_rows)
print(opt.round(3).to_string(index=False))
# Rule: the loosest setting whose tips are right at least 60% of the time; if none reaches 60%, the strictest.
chosen = {}
for fl, g in opt.groupby("flag", sort=False):
    ok = g[g.precision >= 0.60]
    chosen[fl] = (ok.iloc[0] if len(ok) else g.iloc[-1]).to_dict()
tip_table = pd.DataFrame([{"flag": fl, **{k: chosen[fl][k] for k in ("q", "precision", "recall", "fires_on")}} for fl in TIP_FLAGS]).round(3)
print(tip_table.to_string(index=False))
# How many tips would a typical photo get? (sum of firing rates; the old 90% rule gave ~1 false tip per clean photo)
print("expected tips per photo:", round(float(tip_table.fires_on.sum()), 2))
meta = json.load(open(f"{OUT}/stayless_photo_coach.json"))
meta["tip_rule"] = "score >= threshold; score = p for problem flags, 1 - p for Near/Face/Eyes"
meta["tip_thresholds"] = {fl: float(chosen[fl]["threshold"]) for fl in TIP_FLAGS}
meta["tip_table"] = tip_table.to_dict("records")
json.dump(meta, open(f"{OUT}/stayless_photo_coach.json", "w"), indent=1)
with zipfile.ZipFile(f"{OUT}/stayless_photo_v2b.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(f"{OUT}/stayless_photo_coach.json", "stayless_photo_coach.json")
print(json.dumps(meta["tip_thresholds"]))
