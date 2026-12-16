# Stayless photo model, GPU stage 2: DINOv2-small (frozen) + a small multi-task head, exported to ONNX
# so the whole photo coach still runs in the shelter's browser (no server, no per-photo cost).
# Expects stage 1 (g01_bench.py) to have run in the same session: paw, paths, yP, pfolds, FLAGS, rmse, EMB, bench.
import torch.nn as nn, torch.nn.functional as F

BACKBONE = "vit_small_patch14_dinov2.lvd142m"
E = EMB[BACKBONE].astype(np.float32)
Yf = paw[FLAGS].values.astype(np.float32)

class Head(nn.Module):
    """Standardise the embedding, then one hidden layer shared by photo appeal and the 12 photo-problem flags."""
    def __init__(self, d, mu, sd, hidden=256, n_flags=len(FLAGS)):
        super().__init__()
        self.register_buffer("mu", torch.tensor(mu)); self.register_buffer("sd", torch.tensor(sd))
        self.body = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, hidden), nn.GELU(), nn.Dropout(0.3))
        self.appeal = nn.Linear(hidden, 1); self.flags = nn.Linear(hidden, n_flags)
    def forward(self, e):
        h = self.body((e - self.mu) / self.sd)
        return 100 * torch.sigmoid(self.appeal(h)).squeeze(-1), torch.sigmoid(self.flags(h))

def fit_head(Etr, ytr, ftr, epochs=40, seed=SEED):
    torch.manual_seed(seed)
    mu, sd = Etr.mean(0), Etr.std(0) + 1e-6
    h = Head(Etr.shape[1], mu, sd).to(DEV)
    opt = torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * int(np.ceil(len(Etr) / 128)))
    X, y, f = (torch.tensor(a, device=DEV) for a in (Etr, ytr.astype(np.float32), ftr))
    for ep in range(epochs):
        h.train()
        for idx in torch.randperm(len(X), device=DEV).split(128):
            a, fl = h(X[idx])
            # appeal: BCE on Pawpularity/100 (well-known to beat MSE on this target); flags: plain BCE
            loss = F.binary_cross_entropy(a / 100, y[idx] / 100) + 0.3 * F.binary_cross_entropy(fl, f[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return h.eval()

@torch.no_grad()
def head_predict(h, Ex):
    a, fl = h(torch.tensor(Ex, device=DEV)); return a.cpu().numpy(), fl.cpu().numpy()

# Out-of-fold comparison on the same five folds as the CPU notebook (3 seeds averaged per fold).
oof_mean = np.zeros(len(yP)); oof_a = np.zeros(len(yP)); oof_f = np.zeros_like(Yf); oof_ridge = np.zeros(len(yP)); oof_lr = np.zeros_like(Yf)
for k, (tr, va) in enumerate(pfolds):
    oof_mean[va] = yP[tr].mean()
    preds = [head_predict(fit_head(E[tr], yP[tr], Yf[tr], seed=SEED + s), E[va]) for s in range(3)]
    oof_a[va] = np.mean([p[0] for p in preds], 0); oof_f[va] = np.mean([p[1] for p in preds], 0)
    sc = StandardScaler().fit(E[tr]); a, b = sc.transform(E[tr]), sc.transform(E[va])
    oof_ridge[va] = Ridge(alpha=E.shape[1] * 2.0).fit(a, yP[tr]).predict(b)
    for j in range(len(FLAGS)):
        oof_lr[va, j] = LogisticRegression(C=0.05, max_iter=2000).fit(a, Yf[tr, j]).predict_proba(b)[:, 1]
    print(f"fold {k}: head RMSE {rmse(yP[va], oof_a[va]):.3f}  ridge {rmse(yP[va], oof_ridge[va]):.3f}", flush=True)

sp = lambda p: pd.Series(p).corr(pd.Series(yP), method="spearman")
dino_scores = pd.DataFrame([
    {"model": "mean baseline", "RMSE": rmse(yP, oof_mean), "Spearman": 0.0},
    {"model": "DINOv2-small + ridge", "RMSE": rmse(yP, oof_ridge), "Spearman": sp(oof_ridge)},
    {"model": "DINOv2-small + multi-task head (shipped)", "RMSE": rmse(yP, oof_a), "Spearman": sp(oof_a)},
]).round(3)
print(dino_scores.to_string(index=False))
top, bot = yP[oof_a >= np.quantile(oof_a, 0.8)].mean(), yP[oof_a <= np.quantile(oof_a, 0.2)].mean()
print(f"Real Pawpularity of photos ranked top-20%: {top:.1f} vs bottom-20%: {bot:.1f}")
# Error analysis: where is the model weakest?
err = pd.DataFrame({"y": yP, "p": oof_a})
err["bucket"] = pd.cut(err.y, [0, 20, 40, 60, 80, 100], include_lowest=True)
print(err.groupby("bucket").apply(lambda g: pd.Series({"n": len(g), "mean |error|": np.abs(g.y - g.p).mean(), "mean pred": g.p.mean()})).round(1))

flag_rows2 = []
for j, fl in enumerate(FLAGS):
    y = Yf[:, j]
    flag_rows2.append({"flag": fl, "prevalence": y.mean(), "AUC head": roc_auc_score(y, oof_f[:, j]),
                       "AUC logistic": roc_auc_score(y, oof_lr[:, j])})
flag_table2 = pd.DataFrame(flag_rows2).round(3)
flag_table2["used by coach"] = flag_table2["AUC head"] >= 0.70
print(flag_table2.to_string(index=False))

# Final head on all photos (3 seeds averaged into one by averaging weights is not valid for MLPs, so keep 3 heads).
final_heads = [fit_head(E, yP, Yf, seed=SEED + s) for s in range(3)]
paw_pct2 = np.quantile(oof_a, np.linspace(0, 1, 101)).round(3).tolist()
thr = {fl: float(np.quantile(oof_f[Yf[:, j] == 0, j], 0.9)) for j, fl in enumerate(FLAGS)}  # same rule as v1
# "Good" flags (near, face, eyes, clear subject): warn when the photo looks less like one that has it than 90% of photos that do.
GOOD_FLAGS = ["Near", "Face", "Eyes", "Subject Focus"]
thr_low = {fl: float(np.quantile(oof_f[Yf[:, FLAGS.index(fl)] == 1, FLAGS.index(fl)], 0.1)) for fl in GOOD_FLAGS}
