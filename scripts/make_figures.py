#!/usr/bin/env python3
"""Figures 1-3 for the report (usage: make_figures.py <project_dir>). Writes report/fig1.png..fig3.png."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects  # noqa: F401
import matplotlib.ticker  # noqa: F401
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from mpl_toolkits.axes_grid1 import make_axes_locatable

ROOT = sys.argv[1]
OUT = os.path.join(ROOT, "report")
V1, V2 = os.path.join(ROOT, "out", "v1"), os.path.join(ROOT, "out", "v2")
plt.rcParams.update({"font.family": "DejaVu Sans"})

# ---------------------------------------------------------------- Figure 1: model stages
steps = [("1. Izgara", "Türkiye ~1 km\nhücrelere bölünür"),
         ("2. Ölçütler", "16 açık veri\nkatmanından\n10 ölçüt"),
         ("3. Kesin eleme", "Eğim >15°, korunan\nalan veya taşkın\nalanı elenir"),
         ("4. Puanlama", "Min-maks\nölçekleme,\nağırlıklı toplam"),
         ("5. Karar", "Türkiye içi\nyüzdelik ve\n50 km komşu farkı"),
         ("6. Uygulama", "Mevcut veri\nmerkezleri ve\nen iyi adaylar")]
fig, ax = plt.subplots(figsize=(17, 4), dpi=100)
ax.set_xlim(0, 17); ax.set_ylim(0, 4); ax.axis("off")
for i, (t, b) in enumerate(steps):
    x = 0.2 + i * 2.84
    ax.add_patch(FancyBboxPatch((x, 0.5), 2.5, 3.0, boxstyle="round,pad=0,rounding_size=0.2",
                                fc="#edf2f7" if i % 2 == 0 else "#f4f4f4", ec="#2f4a66", lw=2))
    ax.text(x + 1.25, 2.95, t, ha="center", va="center", fontsize=14, weight="bold", color="#1b2733")
    ax.text(x + 1.25, 1.65, b, ha="center", va="center", fontsize=12.5, color="#1b2733")
    if i < 5:
        ax.annotate("", xy=(x + 2.8, 2.0), xytext=(x + 2.52, 2.0),
                    arrowprops=dict(arrowstyle="-|>", color="#2f4a66", lw=2, mutation_scale=20))
fig.savefig(os.path.join(OUT, "fig1.png"), bbox_inches="tight", dpi=100)
plt.close(fig)

# Figures 2-3 match the report's typography: serif font, Turkish number format.
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"]})
tr_num = lambda d: matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", "."))

# ---------------------------------------------------------------- Figure 2: score distributions
r1, r2 = json.load(open(f"{V1}/results.json")), json.load(open(f"{V2}/results.json"))
g1, g2 = np.load(f"{V1}/score_grid.npy"), np.load(f"{V2}/score_grid.npy")
s1, s2 = g1[~np.isnan(g1)], g2[~np.isnan(g2)]
fig, ax = plt.subplots(figsize=(7.0, 3), dpi=200)  # same proportions as the figure frame in the report
bins = np.arange(20, 84, 0.5)
ax.hist(s2, bins=bins, color="#8d95a0", label="10 ölçütlü model")
ax.hist(s1, bins=bins, histtype="step", color="#1b2733", lw=1.2, label="6 ölçütlü fiziksel model")
ax.set_ylim(0, ax.get_ylim()[1] * 1.12)  # headroom so the threshold labels clear the curves
for v, c, lab, side in [(r2["national"]["score_p60"], "#b2182b", "60. yüzdelik", "right"),
                        (r2["national"]["score_p90"], "#1a6b3a", "90. yüzdelik", "left")]:
    ax.axvline(v, color=c, ls="--", lw=1.2)
    ax.text(v + (-0.4 if side == "right" else 0.4), ax.get_ylim()[1] * 0.97,
            f"{lab}: " + f"{v:.1f}".replace(".", ","), color=c, fontsize=8.5, va="top", ha=side)
ax.set_xlabel("Uygunluk puanı"); ax.set_ylabel("Hücre sayısı")
ax.yaxis.set_major_formatter(tr_num(0))
ax.legend(fontsize=8.5, loc="center left", frameon=False)
ax.set_xlim(35, 84)
fig.savefig(os.path.join(OUT, "fig2.png"), bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3: national map, model v2
ex = np.load(f"{V2}/excluded.npy")
F = pd.read_csv(f"{V2}/facilities.csv")
top = pd.read_csv(f"{V2}/top10.csv")
ext = (25.5, 45.0, 35.5, 42.5)
fig, ax = plt.subplots(figsize=(6.67, 3.6), dpi=200)
ax.imshow(np.where(ex, 1, np.nan), extent=ext, cmap=matplotlib.colors.ListedColormap(["#c4c4c4"]), interpolation="nearest")
im = ax.imshow(g2, extent=ext, cmap="YlGnBu", interpolation="nearest", vmin=45, vmax=80)  # colour-blind safe
cax = make_axes_locatable(ax).append_axes("right", size="2.5%", pad=0.08)  # colour bar as tall as the map
cb = fig.colorbar(im, cax=cax, extend="both"); cb.set_label("Uygunluk puanı (0–100)")
style = {"OPTIMAL": ("o", "#1a9641", "optimal"), "ACCEPTABLE": ("s", "#fdae61", "kabul edilebilir"),
         "SUBOPTIMAL": ("v", "#d7191c", "ulusal %60 diliminin altında"), "EXCLUDED": ("x", "black", "elenmiş")}
for v, (mk, c, lab) in style.items():
    sub = F[F.verdict == v]
    if len(sub):
        ax.scatter(sub.lon, sub.lat, s=22, marker=mk, c=c, edgecolors="#222", linewidths=0.5, zorder=3,
                   label=f"Veri merkezi: {lab} ({len(sub)})")
ax.scatter(top.lon, top.lat, marker="*", s=110, c="#6a3d9a", edgecolors="white", linewidths=0.6, zorder=4,
           label="En iyi 10 aday (Tablo 7 sırası)")
for r in top.itertuples():
    ax.annotate(str(r.rank), (r.lon, r.lat), xytext=(4, 4), textcoords="offset points", fontsize=8,
                weight="bold", color="#4a1f6e", zorder=5,
                path_effects=[matplotlib.patheffects.withStroke(linewidth=2, foreground="white")])
ax.scatter([], [], marker="s", s=60, c="#c4c4c4", label="Elenen hücreler")
ax.set_xlabel("Boylam (°D)"); ax.set_ylabel("Enlem (°K)")
ax.xaxis.set_major_formatter(tr_num(1)); ax.yaxis.set_major_formatter(tr_num(0))
ax.set_xlim(25.6, 45); ax.set_ylim(35.7, 42.3); ax.set_xticks(np.arange(27.5, 45, 2.5))
ax.legend(loc="upper center", bbox_to_anchor=(0.55, -0.22), ncol=3, fontsize=7, frameon=False)
fig.savefig(os.path.join(OUT, "fig3.png"), bbox_inches="tight")
plt.close(fig)
print("figures written")
