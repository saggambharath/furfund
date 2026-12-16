# Stayless photo model, GPU stage 3: one ONNX file the browser runs (onnxruntime-web, WebAssembly).
# Input: a 224x224 RGB photo as uint8 [N,224,224,3] (centre square crop, as the app draws it on a canvas).
# Outputs: photo appeal (0-100, Pawpularity scale) and 12 photo-problem probabilities.
import zipfile, onnx
from timm.layers import set_fused_attn
set_fused_attn(False)  # plain attention ops export cleanly to ONNX

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime", "onnxscript"], check=False)
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

bb = timm.create_model(BACKBONE, pretrained=True, num_classes=0, img_size=224).eval()
cfg = timm.data.resolve_data_config({}, model=bb)
MEAN, STD = torch.tensor(cfg["mean"]).view(1, 3, 1, 1), torch.tensor(cfg["std"]).view(1, 3, 1, 1)

class PhotoCoach(nn.Module):
    def __init__(self, bb, heads):
        super().__init__(); self.bb = bb; self.heads = nn.ModuleList(heads)
        self.register_buffer("mean", MEAN); self.register_buffer("std", STD)
    def forward(self, x):  # x: uint8 [N,224,224,3]
        x = (x.float().permute(0, 3, 1, 2) / 255.0 - self.mean) / self.std
        e = self.bb(x)
        outs = [h(e) for h in self.heads]
        return torch.stack([o[0] for o in outs]).mean(0), torch.stack([o[1] for o in outs]).mean(0)

coach = PhotoCoach(bb, [h.cpu() for h in final_heads]).eval()

def load_uint8(p, resample=Image.BICUBIC, jpeg_q=None):
    im = Image.open(p).convert("RGB"); w, h = im.size; s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((224, 224), resample)
    if jpeg_q:
        import io; buf = io.BytesIO(); im.save(buf, "JPEG", quality=jpeg_q); im = Image.open(buf).convert("RGB")
    return np.asarray(im, dtype=np.uint8)

fp32_path, int8_path = f"{OUT}/photo_coach_fp32.onnx", f"{OUT}/stayless_photo_coach.onnx"
dummy = torch.from_numpy(np.stack([load_uint8(paths[0])]))
torch.onnx.export(coach, (dummy,), fp32_path, input_names=["image"], output_names=["appeal", "flags"],
                  dynamic_axes={"image": {0: "n"}, "appeal": {0: "n"}, "flags": {0: "n"}}, opset_version=17, dynamo=False)
onnx.checker.check_model(fp32_path)
quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)
print(f"ONNX sizes: fp32 {os.path.getsize(fp32_path)/1e6:.1f} MB, int8 {os.path.getsize(int8_path)/1e6:.1f} MB")

# Checks: the int8 browser model vs the PyTorch model, and vs how browsers may resize or compress photos.
sess = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])
chk = rng_idx = np.random.default_rng(SEED).choice(len(paths), 300, replace=False)
X = np.stack([load_uint8(paths[i]) for i in chk])
with torch.no_grad():
    ta, tf_ = coach(torch.from_numpy(X)); ta, tf_ = ta.numpy(), tf_.numpy()
oa, of = sess.run(None, {"image": X})
print(f"int8 vs fp32: mean |appeal change| {np.abs(oa - ta).mean():.2f} pts, max {np.abs(oa - ta).max():.2f}; "
      f"max |flag prob change| {np.abs(of - tf_).max():.3f}")
robust = {}
for name, kw in [("bilinear resize", dict(resample=Image.BILINEAR)), ("lanczos resize", dict(resample=Image.LANCZOS)),
                 ("box resize", dict(resample=Image.BOX)), ("JPEG quality 70", dict(jpeg_q=70))]:
    Xa = np.stack([load_uint8(paths[i], **kw) for i in chk])
    ra, _ = sess.run(None, {"image": Xa})
    robust[name] = round(float(np.abs(ra - oa).mean()), 2)
print("mean |appeal change| under browser-like variations:", robust)
t = time.time(); [sess.run(None, {"image": X[i:i + 1]}) for i in range(20)]
print(f"CPU latency per photo (1 thread-pool, Kaggle CPU): {(time.time() - t) / 20 * 1000:.0f} ms")

meta = {
    "model_file": "stayless_photo_coach.onnx", "backbone": BACKBONE, "input": "uint8 [N,224,224,3] RGB, centre square crop",
    "flags": FLAGS, "percentiles": paw_pct2, "threshold_high": thr, "threshold_low": thr_low,
    "metrics": dino_scores.to_dict("records"), "flag_table": flag_table2.to_dict("records"),
    "backbone_bench": bench.fillna("").to_dict("records"),
    "int8_vs_fp32_mean_abs": round(float(np.abs(oa - ta).mean()), 3), "robustness": robust,
    "top20_vs_bottom20": [round(float(top), 1), round(float(bot), 1)],
}
json.dump(meta, open(f"{OUT}/stayless_photo_coach.json", "w"), indent=1)
with zipfile.ZipFile(f"{OUT}/stayless_photo_v2.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(int8_path, "stayless_photo_coach.onnx"); z.write(f"{OUT}/stayless_photo_coach.json", "stayless_photo_coach.json")
    z.write(f"{OUT}/backbone_bench.csv", "backbone_bench.csv")
# Reference outputs for the JavaScript parity test (first 8 checked photos, uint8 pixels + expected outputs)
np.savez_compressed(f"{OUT}/parity_ref.npz", X=X[:8], appeal=oa[:8], flags=of[:8])
with zipfile.ZipFile(f"{OUT}/stayless_photo_v2.zip", "a") as z:
    z.write(f"{OUT}/parity_ref.npz", "parity_ref.npz")
print("zip:", os.path.getsize(f"{OUT}/stayless_photo_v2.zip") / 1e6, "MB")
