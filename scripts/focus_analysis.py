"""Keşif amaçlı odak analizi (makale RQ1/RQ3: "anatomik bölgelere odaklanma davranışı").

Her model için doğrulama kümesinde, açık pozitif etiketli her (görüntü, sınıf) çiftinde sınıf aktivasyon
haritası (CAM; global ortalama havuzlama + doğrusal başlıkta Grad-CAM'e eşdeğer, VinDr lokalizasyonundaki
yöntemle aynı) hesaplanır ve haritanın toplam ağırlığının CheXmask akciğer + kalp birleşim maskesi içinde
kalan oranı ölçülür. Karşılaştırma için maskenin görüntüdeki alan oranı da raporlanır.

Yalnızca doğrulama kümesi kullanılır; test ve VinDr-CXR kümelerine erişilmez. Önceden kayıtlı analiz planında
olmadığı için sonuçlar keşif amaçlıdır.

Kullanım:  .\\envs\\aur-net\\python.exe project/scripts/focus_analysis.py
Çıktı:     project/outputs/reports/focus/focus_validation.json
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "project"
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from aur_net.data.masks import decode_masks
from aur_net.data.transforms import image_to_tensor
from aur_net.engine.seeds import experiment_registry, load_experiment, seeded_name
from aur_net.models.densenet import AURNet

CLASSES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Pneumonia", "Pneumothorax", "Pleural Effusion"]
EXPS = ["e00_baseline", "e01_anatomy", "e02_uncertainty", "e03_robustness", "e04_anatomy_uncertainty",
        "e05_anatomy_robustness", "e06_uncertainty_robustness", "e07_aur_net"]
SEEDS = [42, 43, 44]
OUT = PROJECT / "outputs/reports/focus"


@torch.inference_mode()
def analyse(model, images, masks, targets, emask, device, batch=32):
    inside = {c: [] for c in CLASSES}
    zero = {c: 0 for c in CLASSES}
    w = model.classifier.weight  # [6, 1024]
    for s in range(0, len(images), batch):
        x = torch.stack([image_to_tensor(np.ascontiguousarray(im)) for im in images[s:s + batch]]).to(device)
        feats = model.features(x).relu()                               # [B, 1024, 7, 7]
        cams = torch.einsum("kc,bchw->bkhw", w, feats).relu()          # [B, 6, 7, 7]
        cams = F.interpolate(cams, size=(224, 224), mode="bilinear", align_corners=False).cpu().numpy()
        for b in range(cams.shape[0]):
            i = s + b
            for k, c in enumerate(CLASSES):
                if not (emask[i, k] and targets[i, k] == 1):
                    continue
                total = cams[b, k].sum()
                if total <= 0:
                    zero[c] += 1
                    continue
                inside[c].append(float((cams[b, k] * masks[i]).sum() / total))
    return inside, zero


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    meta_split = np.load(ROOT / "labels_v1/validate_indices.npy")
    images_all = np.load(ROOT / "processed_224_v1/images.npy", mmap_mode="r")
    packed = np.load(ROOT / "processed_224_v1/masks_packed.npy", mmap_mode="r")
    targets_all = np.load(ROOT / "labels_v1/evaluation_targets.npy", mmap_mode="r")
    emask_all = np.load(ROOT / "labels_v1/evaluation_mask.npy", mmap_mode="r")
    idx = np.asarray(meta_split)
    images = np.asarray(images_all[idx])
    masks = np.stack([decode_masks(np.asarray(packed[i])).any(axis=0) for i in idx]).astype(np.float32)
    targets, emask = np.asarray(targets_all[idx]), np.asarray(emask_all[idx]).astype(bool)
    area = masks.reshape(len(idx), -1).mean(axis=1)
    pos_area = {c: float(np.mean(area[(emask[:, k]) & (targets[:, k] == 1)])) for k, c in enumerate(CLASSES)}
    registry = experiment_registry(PROJECT)
    runs = []
    for e in EXPS:
        for seed in SEEDS:
            t0 = time.time()
            run = seeded_name(e, seed)
            config = load_experiment(registry[e], seed, check_files=False)
            model = AURNet(config, pretrained=False)
            model.load_state_dict(torch.load(PROJECT / "outputs/evaluation" / run / "best.pt", map_location="cpu",
                                             weights_only=True))
            model.to(device).eval()
            inside, zero = analyse(model, images, masks, targets, emask, device)
            per_class = {c: {"n": len(v), "zero_activation": zero[c], "inside_fraction": float(np.mean(v)) if v else None,
                             "anatomy_area_fraction": pos_area[c]} for c, v in inside.items()}
            allv = [x for v in inside.values() for x in v]
            runs.append({"experiment": e, "seed": seed, "run": run, "pairs": len(allv),
                         "inside_fraction": float(np.mean(allv)),
                         "macro_inside_fraction": float(np.mean([p["inside_fraction"] for p in per_class.values()
                                                                 if p["inside_fraction"] is not None])),
                         "per_class": per_class})
            print(f"{run:32s} odak içi oran {runs[-1]['inside_fraction']:.4f}  ({len(allv)} çift, {time.time()-t0:.0f} sn)",
                  flush=True)
            del model
            torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"analysis": "exploratory_cam_mass_inside_chexmask_union", "split": "validate",
              "images": int(len(idx)), "mean_anatomy_area_fraction": float(area.mean()),
              "method": "CAM = ReLU(classifier weight · post-ReLU final features), bilinear upsampled to 224; "
                        "fraction of CAM mass inside CheXmask left lung ∪ right lung ∪ heart; explicit positive labels only",
              "runs": runs}
    (OUT / "focus_validation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), "utf-8")
    print("yazıldı:", OUT / "focus_validation.json")


if __name__ == "__main__":
    main()
