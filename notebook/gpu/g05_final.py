# Stayless photo model, GPU stage 5: a better appeal head, then the final browser model.
# The MLP head (17.94) lost to plain ridge (17.84) and to an RBF-kernel SVR (17.61) on appeal, but SVRs are
# awkward to ship. Random Fourier features + ridge approximate the same kernel with two matrix products.
from sklearn.kernel_approximation import RBFSampler
D_RFF = 4096

def rff_oof(gamma, alpha):
    o = np.zeros(len(yP))
    for tr, va in pfolds:
        sc = StandardScaler().fit(E[tr]); a, b = sc.transform(E[tr]), sc.transform(E[va])
        rf = RBFSampler(gamma=gamma, n_components=D_RFF, random_state=SEED).fit(a)
        o[va] = Ridge(alpha=alpha).fit(rf.transform(a), yP[tr]).predict(rf.transform(b))
    return o

grid = []
for gm in (0.5, 1.0, 2.0):
    for al in (3.0, 10.0, 30.0):
        o = rff_oof(gm / E.shape[1], al); grid.append((rmse(yP, o), gm, al, o))
        print(f"RFF gamma={gm}/d alpha={al}: RMSE {grid[-1][0]:.3f}", flush=True)
best_rmse, G_BEST, A_BEST, oof_rff = min(grid, key=lambda t: t[0])
# Note: 9 settings are compared on the same folds that report the score, so the best one is slightly optimistic.
print(f"RFF grid spread: {min(t[0] for t in grid):.3f} to {max(t[0] for t in grid):.3f}")
blend_rows = []
for w in (0.0, 0.25, 0.5, 0.75, 1.0):
    o = w * oof_rff + (1 - w) * oof_a
    blend_rows.append({"RFF weight": w, "RMSE": round(rmse(yP, o), 3), "Spearman": round(sp(o), 3)})
blend_tab = pd.DataFrame(blend_rows); print(blend_tab.to_string(index=False))
W_RFF = float(blend_tab.loc[blend_tab.RMSE.idxmin(), "RFF weight"])
oof_final = W_RFF * oof_rff + (1 - W_RFF) * oof_a

dino_scores = pd.DataFrame([
    {"model": "mean baseline", "RMSE": rmse(yP, oof_mean), "Spearman": 0.0},
    {"model": "DINOv2-small + ridge", "RMSE": rmse(yP, oof_ridge), "Spearman": sp(oof_ridge)},
    {"model": "DINOv2-small + multi-task MLP head", "RMSE": rmse(yP, oof_a), "Spearman": sp(oof_a)},
    {"model": "DINOv2-small + RBF kernel ridge (RFF)", "RMSE": rmse(yP, oof_rff), "Spearman": sp(oof_rff)},
    {"model": f"Shipped: {W_RFF:.2f} kernel ridge + {1 - W_RFF:.2f} MLP", "RMSE": rmse(yP, oof_final), "Spearman": sp(oof_final)},
]).round(3)
print(dino_scores.to_string(index=False))
top, bot = yP[oof_final >= np.quantile(oof_final, 0.8)].mean(), yP[oof_final <= np.quantile(oof_final, 0.2)].mean()
print(f"Real Pawpularity of photos ranked top-20%: {top:.1f} vs bottom-20%: {bot:.1f}")
err = pd.DataFrame({"y": yP, "p": oof_final}); err["bucket"] = pd.cut(err.y, [0, 20, 40, 60, 80, 100], include_lowest=True)
err_tab = err.groupby("bucket", observed=False)[["y", "p"]].apply(lambda g: pd.Series({"photos": len(g), "mean abs error": np.abs(g.y - g.p).mean(), "mean prediction": g.p.mean()})).round(1)
print(err_tab.to_string())
paw_pct2 = np.quantile(oof_final, np.linspace(0, 1, 101)).round(3).tolist()

# Final appeal module on all photos.
sc_all = StandardScaler().fit(E)
rf_all = RBFSampler(gamma=G_BEST / E.shape[1], n_components=D_RFF, random_state=SEED).fit(sc_all.transform(E))
rd_all = Ridge(alpha=A_BEST).fit(rf_all.transform(sc_all.transform(E)), yP)

class AppealRFF(nn.Module):
    def __init__(self):
        super().__init__()
        f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        self.register_buffer("mu", f(sc_all.mean_)); self.register_buffer("sd", f(sc_all.scale_))
        self.register_buffer("W", f(rf_all.random_weights_)); self.register_buffer("b", f(rf_all.random_offset_))
        self.register_buffer("coef", f(rd_all.coef_)); self.register_buffer("icpt", f([rd_all.intercept_]))
    def forward(self, e):
        z = torch.cos(((e - self.mu) / self.sd) @ self.W + self.b) * float(np.sqrt(2.0 / D_RFF))
        return z @ self.coef + self.icpt

class PhotoCoach2(nn.Module):
    def __init__(self, bb, heads, rff, w):
        super().__init__(); self.bb = bb; self.heads = nn.ModuleList(heads); self.rff = rff; self.w = w
        self.register_buffer("mean", MEAN); self.register_buffer("std", STD)
    def forward(self, x):  # x: uint8 [N,224,224,3]
        x = (x.float().permute(0, 3, 1, 2) / 255.0 - self.mean) / self.std
        e = self.bb(x)
        outs = [h(e) for h in self.heads]
        mlp = torch.stack([o[0] for o in outs]).mean(0)
        appeal = torch.clamp(self.w * self.rff(e) + (1 - self.w) * mlp, 1.0, 100.0)
        return appeal, torch.stack([o[1] for o in outs]).mean(0)

coach2 = PhotoCoach2(bb, [h.cpu() for h in final_heads], AppealRFF(), W_RFF).eval()
with torch.no_grad():  # sanity: torch appeal on training embeddings path == sklearn pipeline
    e0 = torch.tensor(E[:50]); s_ref = rd_all.predict(rf_all.transform(sc_all.transform(E[:50])))
    assert np.abs(coach2.rff(e0).numpy() - s_ref).max() < 1e-2

fp32_2 = f"{OUT}/photo_coach2_fp32.onnx"
torch.onnx.export(coach2, (dummy,), fp32_2, input_names=["image"], output_names=["appeal", "flags"],
                  dynamic_axes={"image": {0: "n"}, "appeal": {0: "n"}, "flags": {0: "n"}}, opset_version=17, dynamo=False)
pre2 = f"{OUT}/photo_coach2_pre.onnx"; quant_pre_process(fp32_2, pre2, skip_symbolic_shape=True)
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
m2 = onnx.load(pre2)
# keep the kernel-feature projection in full precision: cos() of a large product amplifies weight rounding
dims = {i.name: list(i.dims) for i in m2.graph.initializer}
rff_nodes = [n.name for n in m2.graph.node if n.op_type == "MatMul" and any(dims.get(i) == [E.shape[1], D_RFF] for i in n.input)]
print("kept in fp32:", rff_nodes)
q = MatMulNBitsQuantizer(m2, block_size=32, is_symmetric=True, bits=8, nodes_to_exclude=rff_nodes); q.process()
final_path = f"{OUT}/stayless_photo_coach.onnx"; q.model.save_model_to_file(final_path, use_external_data_format=False)

fs2 = ort.InferenceSession(fp32_2, providers=["CPUExecutionProvider"]); fa2, ff2 = fs2.run(None, {"image": X})
sess = ort.InferenceSession(final_path, providers=["CPUExecutionProvider"]); oa, of = sess.run(None, {"image": X})
quant_check = {"MB": round(os.path.getsize(final_path) / 1e6, 1), "appeal mean |change|": round(float(np.abs(oa - fa2).mean()), 3),
               "appeal max |change|": round(float(np.abs(oa - fa2).max()), 3), "flag prob max |change|": round(float(np.abs(of - ff2).max()), 3)}
print("8-bit browser model vs fp32:", quant_check)
robust = {}
for name, kw in [("bilinear resize", dict(resample=Image.BILINEAR)), ("lanczos resize", dict(resample=Image.LANCZOS)),
                 ("box resize", dict(resample=Image.BOX)), ("JPEG quality 70", dict(jpeg_q=70))]:
    ra, _ = sess.run(None, {"image": np.stack([load_uint8(paths[i], **kw) for i in chk])})
    robust[name] = round(float(np.abs(ra - oa).mean()), 2)
print("mean |appeal change| under browser-like variations:", robust)
t = time.time(); [sess.run(None, {"image": X[i:i + 1]}) for i in range(20)]
lat = (time.time() - t) / 20 * 1000; print(f"CPU latency per photo: {lat:.0f} ms")

meta = {
    "model_file": "stayless_photo_coach.onnx", "backbone": BACKBONE, "input": "uint8 [N,224,224,3] RGB, centre square crop",
    "flags": FLAGS, "percentiles": paw_pct2, "threshold_high": thr, "threshold_low": thr_low,
    "metrics": dino_scores.to_dict("records"), "flag_table": flag_table2.to_dict("records"),
    "backbone_bench": bench.fillna("").to_dict("records"), "blend": blend_tab.to_dict("records"),
    "rff": {"gamma_x_d": G_BEST, "alpha": A_BEST, "D": D_RFF}, "quant_check": quant_check, "robustness": robust,
    "latency_ms_cpu": round(lat), "top20_vs_bottom20": [round(float(top), 1), round(float(bot), 1)],
    "error_by_bucket": err_tab.reset_index().astype(str).to_dict("records"),
}
json.dump(meta, open(f"{OUT}/stayless_photo_coach.json", "w"), indent=1)
np.savez_compressed(f"{OUT}/parity_ref.npz", X=X[:8], appeal=oa[:8], flags=of[:8])
with zipfile.ZipFile(f"{OUT}/stayless_photo_v2.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for fn in ["stayless_photo_coach.onnx", "stayless_photo_coach.json", "backbone_bench.csv", "parity_ref.npz"]:
        z.write(f"{OUT}/{fn}", fn)
print("zip MB:", round(os.path.getsize(f"{OUT}/stayless_photo_v2.zip") / 1e6, 1))
