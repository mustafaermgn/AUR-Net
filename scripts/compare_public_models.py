"""VinDr-CXR'da hazır TorchXRayVision modelleri ile AUR-Net karşılaştırması (publication_analysis_v4_public_models).

Kullanım (D:\\Datasets\\AUR-Net dizininden):
    .\\envs\\aur-net\\python.exe project/scripts/compare_public_models.py
Çıktı: project/outputs/reports/public_models/ (tahminler, metrikler, özet)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchxrayvision as xrv
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
ARGS = argparse.ArgumentParser()
ARGS.add_argument("--preprocessing", choices=["shared", "native"], default="shared",
                  help="shared: AUR-Net ile aynı kare dolgulu görüntüler (önceden kayıtlı); "
                       "native: TorchXRayVision'ın kendi merkezden kırpma geometrisi (sonradan eklenen duyarlılık analizi)")
ARGS = ARGS.parse_args()
OUT = PROJECT / "outputs/reports/public_models" / ("" if ARGS.preprocessing == "shared" else "native_preprocessing")
CLASSES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Pneumonia", "Pneumothorax", "Pleural Effusion"]
TXV_NAME = {"Pleural Effusion": "Effusion"}
WEIGHTS = ["densenet121-res224-all", "densenet121-res224-mimic_ch", "densenet121-res224-mimic_nb",
           "densenet121-res224-chex", "densenet121-res224-nih", "densenet121-res224-pc"]
AURNET = {42: "e07_aur_net", 43: "e07_aur_net_s43", 44: "e07_aur_net_s44"}
BASELINE = {42: "e00_baseline", 43: "e00_baseline_s43", 44: "e00_baseline_s44"}
N_BOOT, SEED = 2000, 20261217


def metrics(y, p):
    """Sınıf başına AUROC/AP; tahmini olmayan (NaN) sınıflar atlanır."""
    out = {}
    for k, c in enumerate(CLASSES):
        if np.isnan(p[:, k]).any():
            continue
        out[c] = {"auroc": roc_auc_score(y[:, k], p[:, k]), "ap": average_precision_score(y[:, k], p[:, k])}
    return out


def macro(m, key):
    return float(np.mean([v[key] for v in m.values()]))


def load_run(run):
    d = np.load(PROJECT / "outputs/evaluation" / run / "external/predictions.npz")
    return d["targets"].astype(int), d["probabilities"], d["record_ids"]


# 1) Kendi metrik hesabımızı kayıtlı AUR-Net sonuçlarıyla doğrula
y_ref, _, ids_ref = load_run(AURNET[42])
for run in list(AURNET.values()) + list(BASELINE.values()):
    y, p, ids = load_run(run)
    assert (ids == ids_ref).all() and (y == y_ref).all(), run
    saved = json.loads((PROJECT / "outputs/evaluation" / run / "external/metrics.json").read_text(encoding="utf-8"))["flat_metrics"]
    m = metrics(y, p)
    assert abs(macro(m, "auroc") - saved["macro_auroc"]) < 1e-9, (run, "auroc")
    assert abs(macro(m, "ap") - saved["macro_average_precision"]) < 1e-9, (run, "ap")
print("Metrik hesabı kayıtlı AUR-Net sonuçlarıyla birebir aynı (6 çalıştırma).")

# 2) Hazır modellerin tahminleri (aynı önişlenmiş VinDr görüntüleri)
manifest = [l.split(",")[1] for l in (PROJECT.parent / "vindr_external_v1/vindr_test_manifest.csv").read_text(encoding="utf-8").splitlines()[1:]]
assert np.array_equal(np.array(manifest), ids_ref), "Manifest order differs from evaluation order"
if ARGS.preprocessing == "shared":
    images = np.load(PROJECT / "outputs/preprocessing/vindr/images.npy")
else:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "images_native.npy"
    if not cache.exists():
        import pydicom
        import skimage.transform
        from pydicom.pixels import apply_modality_lut
        rows = [l.split(",") for l in (PROJECT.parent / "vindr_external_v1/vindr_test_manifest.csv").read_text(encoding="utf-8").splitlines()[1:]]
        out = np.zeros((len(rows), 224, 224), dtype=np.float32)
        for n, r in enumerate(rows):
            ds = pydicom.dcmread(Path("D:/Datasets/VinDr-CXR") / r[3])
            raw = ds.pixel_array
            valid = np.ones(raw.shape, dtype=bool)
            if "PixelPaddingValue" in ds:
                pad = int(ds.PixelPaddingValue); limit = int(getattr(ds, "PixelPaddingRangeLimit", pad))
                valid = (raw < min(pad, limit)) | (raw > max(pad, limit))
            data = apply_modality_lut(raw, ds)
            lo, hi = np.percentile(data[valid], [0.5, 99.5])
            img = np.clip((data.astype(np.float32) - lo) / (hi - lo), 0, 1)
            if ds.PhotometricInterpretation == "MONOCHROME1":
                img = 1 - img
            img[~valid] = 0
            h, w = img.shape; c = min(h, w)                      # TorchXRayVision XRayCenterCrop
            img = img[h // 2 - c // 2:h // 2 - c // 2 + c, w // 2 - c // 2:w // 2 - c // 2 + c]
            out[n] = skimage.transform.resize(img, (224, 224), mode="constant", preserve_range=True)  # XRayResizer
            if n % 500 == 0:
                print(f"  native önişleme {n}/{len(rows)}", flush=True)
        np.save(cache, out * 255)
    images = np.load(cache)
x_all = torch.from_numpy(xrv.datasets.normalize(images.astype(np.float32), 255)[:, None])
OUT.mkdir(parents=True, exist_ok=True)
device = "cuda:0" if torch.cuda.is_available() else "cpu"
preds = {}
for w in WEIGHTS:
    path = OUT / f"{w}.npy"
    if not path.exists():
        model = xrv.models.DenseNet(weights=w).to(device).eval()
        cols = [model.pathologies.index(TXV_NAME.get(c, c)) if TXV_NAME.get(c, c) in model.pathologies else None for c in CLASSES]
        outs = []
        with torch.no_grad():
            for i in range(0, len(x_all), 64):
                outs.append(model(x_all[i:i + 64].to(device)).float().cpu().numpy())
        raw = np.concatenate(outs)
        p = np.full((len(raw), len(CLASSES)), np.nan)
        for k, j in enumerate(cols):
            if j is not None:
                p[:, k] = raw[:, j]
        np.save(path, p)
    preds[w] = np.load(path)

# 3) Metrikler ve eşleştirilmiş görüntü bootstrap (AUR-Net tohumu - hazır model)
rng = np.random.default_rng(SEED)
boot = [rng.integers(0, len(y_ref), len(y_ref)) for _ in range(N_BOOT)]


def paired(pa, pb, classes):
    ka = [CLASSES.index(c) for c in classes]
    diffs = []
    for idx in boot:
        y = y_ref[idx]
        if any(y[:, k].min() == y[:, k].max() for k in ka):
            continue
        diffs.append(np.mean([roc_auc_score(y[:, k], pa[idx, k]) for k in ka]) - np.mean([roc_auc_score(y[:, k], pb[idx, k]) for k in ka]))
    point = np.mean([roc_auc_score(y_ref[:, k], pa[:, k]) for k in ka]) - np.mean([roc_auc_score(y_ref[:, k], pb[:, k]) for k in ka])
    return point, np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), len(diffs)


report = {"amendment": "publication_analysis_v4_public_models.json", "n_bootstrap": N_BOOT, "bootstrap_seed": SEED, "models": {}}
aur = {s: load_run(r)[1] for s, r in AURNET.items()}
base = {s: load_run(r)[1] for s, r in BASELINE.items()}
lines = [f"Önişleme: {ARGS.preprocessing}", "=== VinDr-CXR (n=3000): makro AUROC / AP; hazır modeller tek çalıştırma, AUR-Net ve M0 üç tohum ortalaması ± SS"]
for name, runs in [("AUR-Net (M7)", aur), ("Temel model (M0)", base)]:
    ms = [metrics(y_ref, p) for p in runs.values()]
    au, ap = [macro(m, "auroc") for m in ms], [macro(m, "ap") for m in ms]
    lines.append(f"{name:30s} AUROC {np.mean(au):.4f} ± {np.std(au, ddof=1):.4f}   AP {np.mean(ap):.4f} ± {np.std(ap, ddof=1):.4f}   (6/6 sınıf)")
for w in WEIGHTS:
    m = metrics(y_ref, preds[w])
    classes = list(m)
    entry = {"classes": classes, "macro_auroc": macro(m, "auroc"), "macro_ap": macro(m, "ap"), "per_class": m, "contrast_vs_aurnet": {}}
    for s in AURNET:
        pt, lo, hi, n = paired(aur[s], preds[w], classes)
        entry["contrast_vs_aurnet"][s] = {"diff": pt, "lower": lo, "upper": hi, "valid_replicates": n}
    report["models"][w] = entry
    flag = "" if len(classes) == 6 else f"  [yalnızca {len(classes)} sınıf: {', '.join(classes)}]"
    lines.append(f"{w:30s} AUROC {entry['macro_auroc']:.4f}            AP {entry['macro_ap']:.4f}{flag}")
lines += ["", "=== AUR-Net − hazır model, makro AUROC (aynı sınıflar üzerinde), eşleştirilmiş görüntü bootstrap %95 GA"]
for w, e in report["models"].items():
    c = e["contrast_vs_aurnet"]
    lines.append(f"{w:30s} " + "  ".join(f"s{s}: {v['diff']:+.4f} [{v['lower']:+.4f}; {v['upper']:+.4f}]" for s, v in c.items())
                 + f"   ortalama {np.mean([v['diff'] for v in c.values()]):+.4f}")
lines += ["", "=== Sınıf bazında AUROC"]
lines.append(f"{'model':30s} " + " ".join(f"{c[:11]:>11s}" for c in CLASSES))
for name, runs in [("AUR-Net (M7, ort.)", aur), ("M0 (ort.)", base)]:
    ms = [metrics(y_ref, p) for p in runs.values()]
    lines.append(f"{name:30s} " + " ".join(f"{np.mean([m[c]['auroc'] for m in ms]):11.4f}" for c in CLASSES))
for w, e in report["models"].items():
    lines.append(f"{w:30s} " + " ".join(f"{e['per_class'][c]['auroc']:11.4f}" if c in e["per_class"] else f"{'--':>11s}" for c in CLASSES))
(OUT / "comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
