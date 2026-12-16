# 6) Shrink the bundle: thresholds to 7 significant digits, then re-check every model against the originals.
def shrink(m):
    for tr in m["trees"]:
        tr["t"] = [float(f"{x:.7g}") for x in tr["t"]]
        tr["v"] = [float(f"{x:.6g}") for x in tr["v"]]
    return m
check = [("adoption", bundle["adoption"], XA.values[:3000], lambda X: adopt_model.predict(X, raw_score=True)),
         ("photo", bundle["photo"], XP.values[:3000], lambda X: paw_model.predict(X))]
for name, m, X, ref in check:
    shrink(m); print(name, "trees:", len(m["trees"]), "max |diff| vs original model:", np.abs(eval_export(m, X) - ref(X)).max())
for fl, m in bundle["photo_flags"].items():
    shrink(m); print("flag", fl, "trees:", len(m["trees"]))
for k, v in bundle.items():
    print(k, round(len(json.dumps(v, separators=(",", ":"))) / 1024), "KB")
with open(path, "w") as fh:
    json.dump(bundle, fh, separators=(",", ":"))
print(f"final {path}: {os.path.getsize(path) / 1024:.0f} KB")
print(adopt_scores.to_string(index=False)); print(paw_scores.to_string(index=False)); print(flag_table.to_string(index=False)); print(bot_report.to_string())
