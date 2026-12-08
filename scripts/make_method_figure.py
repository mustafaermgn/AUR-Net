"""Makale Yöntem bölümü için AUR-Net mimari şeması (PDF + PNG), siyah-beyaz baskıya uygun.

Şekil doğrudan LNCS metin genişliğinde (12,2 cm = 4,8 inç) üretilir; makalede küçültülmeden
basıldığından yazılar gerçek boyutlarıyla (yaklaşık 6,5 pt) okunur.

Görsel kurallar:
  - beyaz kutu: temel model (M0) bileşenleri; gri kutu: AUR-Net bileşenleri
  - kutu köşesindeki harf: ilgili bileşen (A: anatomi, B: belirsizlik, D: dayanıklılık)
  - düz ok: çıkarım yolu; kesikli ok: yalnızca eğitimde kullanılan yol

Kullanım:  .\\envs\\aur-net\\python.exe project/scripts/make_method_figure.py
Çıktı:     paper/figures/sekil_yontem_mimari.pdf ve .png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures"

INK = "black"
COMP = "#e2e2e2"      # bileşen kutusu dolgusu (gri)
BASE = "white"        # temel model kutusu dolgusu
FS = 6.5              # basılı punto

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "font.size": FS, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(4.8, 2.6))
ax.set_xlim(0, 100)
ax.set_ylim(0, 54)
ax.axis("off")


def box(x, y, w, h, text, tag=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.6",
                                linewidth=0.6, edgecolor=INK, facecolor=COMP if tag else BASE))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK, linespacing=1.1)
    if tag:   # bileşen harfi: kutunun sağ üst köşesinin hemen üstünde
        bw, bh = 2.6, 2.9
        ax.add_patch(Rectangle((x + w - bw, y + h + 0.3), bw, bh, linewidth=0.5,
                               edgecolor=INK, facecolor="white", zorder=5))
        ax.text(x + w - bw / 2, y + h + 0.3 + bh / 2, tag, ha="center", va="center",
                fontsize=FS - 1.0, fontweight="bold", color=INK, zorder=6)


def arrow(p, q, train=False, conn="arc3,rad=0"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=5.5, linewidth=0.6,
                                 color=INK, linestyle=(0, (3, 2)) if train else "-",
                                 connectionstyle=conn, shrinkA=0, shrinkB=0))


# --- çıkarım yolu (orta sıra, y = 24..32) ---
box(0.5, 24, 11, 8, "Röntgen $x$\n224×224")
box(14.3, 22, 14.4, 12, "DenseNet-121\nkodlayıcı")
box(31.5, 24, 13, 8, "Özellikler\n7×7×1024")
box(48, 24, 7, 8, "GAP")
box(58.5, 24, 11, 8, "Dropout\n(0,2)", tag="B")
box(72.4, 24, 11.2, 8, "Doğrusal\nkatman")
box(86.5, 24, 13, 8, "6 logit $z$")
arrow((11.5, 28), (14.3, 28))
arrow((28.7, 28), (31.5, 28))
arrow((44.5, 28), (48, 28))
arrow((55, 28), (58.5, 28))
arrow((69.5, 28), (72.4, 28))
arrow((83.6, 28), (86.5, 28))

# --- anatomi dalı (üst sıra, y = 38..45) ---
box(31.5, 38, 13, 7, "Organ\nbaşlığı", tag="A")
box(48, 38, 13, 7, "Organ\nmaskeleri", tag="A")
box(64.5, 38, 14, 7, r"$\mathcal{L}_{\mathrm{anat}}$" + "\n(BCE + Dice)", tag="A")
box(82, 38, 17.5, 7, "CheXmask\nmaskeleri")
arrow((24, 34), (31.5, 41.5), train=True)
arrow((38, 32), (38, 38), train=True)
arrow((44.5, 41.5), (48, 41.5), train=True)
arrow((61, 41.5), (64.5, 41.5), train=True)
arrow((82, 41.5), (78.5, 41.5), train=True)

# --- dayanıklılık dalı (alt-orta sıra, y = 11..18) ---
box(0.5, 10, 13, 9, "Bozulmuş\ngörünüm\n$\\tilde{x}=\\mathcal{T}(x)$", tag="D")
box(18, 11, 17, 7, "Aynı kodlayıcı\n(ortak ağırlıklar)", tag="D")
box(39, 11, 11, 7, "logit $\\tilde{z}$", tag="D")
box(54, 11, 16, 7, r"$\mathcal{L}_{\mathrm{rob}}$" + "\n(tutarlılık)", tag="D")
arrow((6, 24), (6, 19), train=True)
arrow((13.5, 14.5), (18, 14.5), train=True)
arrow((35, 14.5), (39, 14.5), train=True)
arrow((50, 14.5), (54, 14.5), train=True)
arrow((90, 24), (70, 14.5), train=True, conn="angle,angleA=90,angleB=0,rad=0")

# --- etiketler ve sınıflandırma kaybı (alt sıra, y = 1..7) ---
box(0.5, 0.8, 13, 6.5, "Rapor\netiketleri")
box(18, 0.8, 14, 6.5, "Etiket\neşlemesi", tag="B")
box(79, 0.8, 20.5, 6.5, r"$\mathcal{L}_{\mathrm{cls}}$" + "\n(ağırlıklı BCE)")
arrow((13.5, 4), (18, 4), train=True)
arrow((32, 4), (79, 4), train=True)
arrow((96, 24), (96, 7.3), train=True)

# --- toplam kayıp ve çıkarım notu ---
ax.text(55.5, 5.4, r"$\mathcal{L}=\mathcal{L}_{\mathrm{cls}}+\lambda_A\,\mathcal{L}_{\mathrm{anat}}"
                   r"+\lambda_D\,\mathcal{L}_{\mathrm{rob}}$", ha="center", va="center", color=INK,
        fontsize=FS + 0.5)
ax.text(93, 33.3, "MC dropout +\nsıcaklık (B)", ha="center", va="bottom", color=INK,
        fontsize=FS - 0.8, style="italic", linespacing=1.05)

# --- açıklama (lejant) ---
y0 = 51.3
ax.add_patch(Rectangle((0.5, y0 - 1.2), 3.0, 2.4, facecolor=BASE, edgecolor=INK, linewidth=0.5))
ax.text(4.3, y0, "temel model", va="center")
ax.add_patch(Rectangle((22, y0 - 1.2), 3.0, 2.4, facecolor=COMP, edgecolor=INK, linewidth=0.5))
ax.text(25.8, y0, "bileşen (A/B/D)", va="center")
arrow((50, y0), (55, y0))
ax.text(56, y0, "çıkarım yolu", va="center")
arrow((73, y0), (78, y0), train=True)
ax.text(79, y0, "yalnızca eğitim", va="center")

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "sekil_yontem_mimari.pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig(OUT / "sekil_yontem_mimari.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
print("yazıldı:", OUT / "sekil_yontem_mimari.pdf")
