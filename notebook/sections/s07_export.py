# 5) EXPORT: one small JSON file holds every model the app runs in the browser.
breed_table = (breeds.assign(share=[breed_share.get((t, b), 0.0) for t, b in zip(breeds.Type, breeds.BreedID)])
               .query("share > 0").sort_values("share", ascending=False))
bundle = {
    "version": 1, "created": time.strftime("%Y-%m-%d"),
    "adoption": {**adopt_export, "metrics": adopt_scores.to_dict("records"),
                 "risk_deciles": np.quantile(pA, np.linspace(0, 1, 11)).round(4).tolist(),
                 "base_rate": round(float(yA.mean()), 4)},
    "breeds": [[int(b), int(t), n, round(float(s_), 5)] for b, t, n, s_ in
               breed_table[["BreedID", "Type", "BreedName", "share"]].itertuples(index=False)],
    "photo": {**paw_export, "metrics": paw_scores.to_dict("records"), "percentiles": paw_pct},
    "photo_flags": flag_exports, "photo_flag_table": flag_table.to_dict("records"),
    "bot": bot_export, "economics": econ_export,
}
path = os.path.join(OUT, "stayless_models.json")
with open(path, "w") as fh:
    json.dump(bundle, fh, separators=(",", ":"))
print(f"wrote {path}: {os.path.getsize(path) / 1024:.0f} KB; total runtime {time.time() - t0:.0f}s")
