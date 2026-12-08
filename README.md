# AUR-Net

Anatomy-Uncertainty-Robustness Network

Research framework for reliable multi-label
chest X-ray classification.

## Research datasets

- MIMIC-CXR-JPG: development and internal evaluation
- CheXmask: anatomical supervision
- VinDr-CXR: independent external evaluation

## Target classes

1. Atelectasis
2. Cardiomegaly
3. Consolidation
4. Pneumonia
5. Pneumothorax
6. Pleural Effusion

## Development status

All eight registered configurations have completed training and MIMIC internal and expert-report evaluation.
The internal test covers 2,000 radiographs from 275 patients. On that set, full AUR-Net achieved macro
average precision of 0.8052 and the baseline achieved 0.7769 (paired difference +0.0283, 95% CI +0.0092 to +0.0521).
On 596 studies scored against strict expert report labels, the corresponding values were 0.7344 and 0.7451.
This second analysis shares 257 patients with the internal test.

The [internal manuscript](outputs/reports/manuscript/aur_net_internal_analysis.pdf) includes all eight
configurations, class-specific label counts, sensitivity analyses and study limitations.
Its source is [build_internal_manuscript.py](scripts/build_internal_manuscript.py) (Python 3.11+ and ReportLab).
The [analysis specification](configs/publication_analysis_v1.json) defines endpoints, populations and uncertainty estimates.
The [VinDr verification report](outputs/preprocessing/vindr/integrity.json) gives the most recent count of readable
images against the 3,000-image official test manifest. External performance and lesion localization await the complete cohort.

Completed training runs reuse their checkpoints and validate their stored protocol. Evaluation
checksums protect existing predictions. The historical training versions of
`metrics/ranking.py` and `engine/experiment.py` are archived in the dataset root's `environment_reports`
directory as `ranking_training_v1.py.bak` and `experiment_training_v1.py.bak`.
An evaluation correction bounds floating-point roundoff at the theoretical limits of AP and AUROC.
The independent statistical check is available in [verify_primary_statistics.py](scripts/verify_primary_statistics.py).

## Projeyi mevcut ortamda yeniden çalıştırma

Aşağıdaki PowerShell komutlarının başlangıç dizini `D:\Datasets\AUR-Net` dizinidir.
Bu çalışmada Python 3.11, CUDA destekli PyTorch ve RTX 4050 Laptop GPU kullanıldı.
Sekiz kayıtlı deney 224 × 224 görüntü, sekiz görüntülük mini grup ve iki adımda
gradyan biriktirme ile çalıştırıldı. Etkin grup büyüklüğü 16'dır.

~~~powershell
$py = '.\envs\aur-net\python.exe'
& $py project/scripts/prepare_vindr_test.py --source 'D:\Datasets\VinDr-CXR'
& $py project/scripts/build_calibration_report.py
~~~

İlk komut, resmi 3.000 satırlık test manifestosunu ve DICOM piksellerini denetler.
`project/outputs/preprocessing/vindr/integrity.json` sayıları,
`retry_manifest.csv` ise o tarama anındaki eksik veya okunamayan dosyaların yollarını,
resmi indirme adreslerini ve varsa hata türünü içerir. İndirme veya dosya
onarımından sonra komut yeniden çalıştırılabilir. Sınıflandırma ve lokalizasyon
aynı doğrulanmış görüntü dizisini ve görüntü geometrisini kullanır.

İkinci komut, kayıtlı MIMIC değerlendirmelerinden
`project/outputs/reports/kalibrasyon/` altında iki sınıf bazlı şekil ve
`kalibrasyon.tex` üretir. Tablo sekiz modelin makro Brier ve ECE değerlerini,
şekiller M0, M2 ve M7'yi gösterir. M7 ile M0 farkları için hasta bazlı eşleştirilmiş
güven aralıkları yer alır. LNCS ana dosyasına eklemek için üç dosyayı ana dosyanın
dizinine kopyalayın ve `\input{kalibrasyon}` kullanın. Şekiller için
`graphicx` paketi gerekir.

VinDr bütünlük raporunda `complete` alanı `true` olduğunda dış analizin komutları aşağıdadır.

~~~powershell
$models = (Get-ChildItem project/configs/experiments/e*.json).BaseName
& $py project/scripts/evaluate_experiments.py evaluate @models --cohorts external --external 'D:\Datasets\VinDr-CXR'
& $py project/scripts/evaluate_experiments.py intervals e00_baseline e07_aur_net --cohorts external
& $py project/scripts/evaluate_experiments.py compare e07_aur_net e00_baseline --cohorts external
& $py project/scripts/verify_primary_statistics.py external
~~~

Dış sınıflandırma sonuçları her modelin `outputs/evaluation/<model>/external/`
dizininde, temel model ile tam modelin beş sınıflık lokalizasyon sonuçları aynı
modellerin `external_localization.json` dosyalarında oluşur. VinDr protokolü,
görüntüler arası hasta bağlantısı doğrulanmadığında görüntü bazında yeniden örnekleme kullanır.

Anatomik gözetimin lokalizasyona katkısını incelemek için yalnızca anatomi
bileşeni farklı olan M1/M0 ve M7/M6 çiftleri keşifsel olarak karşılaştırılabilir.
M0 ve M7'nin lokalizasyonu yukarıdaki değerlendirmede üretilir. Diğer iki modelin
aynı anotasyonlar üzerindeki sınıf bazlı isabet oranı ve IoU değerlerini aşağıdaki komut üretir.

~~~powershell
& $py project/scripts/evaluate_experiments.py evaluate e01_anatomy e06_uncertainty_robustness --cohorts external --localize
~~~

Mevcut sekiz eğitim tek tohumla yapıldı. M2 hem etiket ağırlıklandırmasını hem
stokastik çıkarımı değiştirir. Etiket stratejilerinin tek başına etkisini ölçmek
için diğer model ayarları sabit tutularak ayrı eğitimler gerekir. Mevcut dayanıklılık
analizleri AP/PA projeksiyonu, gama dönüşümü ve eklenen gürültüyü kapsar.

~~~powershell
& $py -m pytest project/tests/integration/test_vindr_publication.py project/tests/unit/test_calibration_report.py
~~~

## Paired model comparison

Use the prediction records and verification inputs prepared for
`run_validated_paired_bootstrap`. The report contains all 88 contrasts,
their original estimates, paired differences, nominal 95% intervals and
valid replicate counts. The prespecified primary contrast is macro average
precision for `e07_aur_net` versus `e00_baseline`.

```python
import json
from pathlib import Path

from aur_net.metrics.paired_bootstrap_engine import run_validated_paired_bootstrap
from aur_net.metrics.paired_comparison import build_paired_comparison_report

run = run_validated_paired_bootstrap(canonical, candidate=candidate, reference=reference)
report = build_paired_comparison_report(
    run, candidate=candidate["record"], reference=reference["record"]
)
Path("paired_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
```

From the project directory, run
`python scripts/plot_paired_comparison.py paired_report.json macro_intervals.png`
to plot all 11 macro differences. The generated example in
`outputs/reports/paired_comparison_fixture_v1.json` uses synthetic predictions.

## Data privacy

Medical images, patient-level metadata, credentials
and restricted datasets must not be committed
to public repositories.

Dataset access is subject to the applicable
data use agreements.

## Intended use

Retrospective academic research only.

Not a validated clinical diagnostic system.
