# 2) PHOTO COACH: 14 image-quality features that the browser computes with identical math
# (canvas pixels -> same formulas in JavaScript), so no image ever leaves the user's phone
# and inference costs nothing.
from PIL import Image
from concurrent.futures import ProcessPoolExecutor

PHOTO_FEATURES = ["brightness", "contrast", "dark_frac", "bright_frac", "saturation", "colorfulness",
                  "sharpness_log", "center_focus", "edge_density", "entropy", "center_bright_diff",
                  "aspect", "min_side_log", "warmth"]

def photo_features_from_rgb(a, orig_w, orig_h):
    """a: HxWx3 float array in [0,1] (image resized so the long side is 256 px)."""
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    g = 0.299 * R + 0.587 * G + 0.114 * B
    mx, mn = a.max(-1), a.min(-1)
    sat = (mx - mn) / (mx + 1e-6)
    rg, yb = R - G, 0.5 * (R + G) - B
    lap = (g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1])
    h, w = lap.shape
    cy0, cy1, cx0, cx1 = h // 4, h - h // 4, w // 4, w - w // 4
    center = lap[cy0:cy1, cx0:cx1]
    gc = g[1:-1, 1:-1]
    border_mask = np.ones_like(gc, bool); border_mask[cy0:cy1, cx0:cx1] = False
    hist = np.histogram(g, bins=32, range=(0, 1))[0] / g.size
    ent = -(hist[hist > 0] * np.log2(hist[hist > 0])).sum()
    var_all = lap.var() + 1e-8
    return [g.mean(), g.std(), (g < 0.08).mean(), (g > 0.92).mean(), sat.mean(),
            math.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * math.sqrt(rg.mean() ** 2 + yb.mean() ** 2),
            math.log10(var_all), center.var() / var_all, (np.abs(lap) > 0.1).mean(), ent,
            gc[~border_mask].mean() - gc[border_mask].mean(),
            orig_w / orig_h, math.log10(min(orig_w, orig_h)), (R - B).mean()]

def load_small(path, resample=Image.BILINEAR):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = 256 / max(w, h)
    small = im.resize((max(8, round(w * s)), max(8, round(h * s))), resample)
    return np.asarray(small, dtype=np.float64) / 255.0, w, h

def feats_for(path):
    a, w, h = load_small(path)
    return photo_features_from_rgb(a, w, h)

paw = pd.read_csv(PAW_CSV)
paths = [os.path.join(PAW_DIR, "train", f"{i}.jpg") for i in paw.Id]
t1 = time.time()
with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
    XP = pd.DataFrame(list(ex.map(feats_for, paths, chunksize=64)), columns=PHOTO_FEATURES)
print(f"photo features for {len(XP)} images in {time.time() - t1:.0f}s")
print(XP.describe().T[["mean", "std", "min", "max"]].round(3).to_string())
