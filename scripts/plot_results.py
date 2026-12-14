import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from bench.config import FIGURES_DIR as OUT
from bench.config import RESULTS_CSV as CSV

METRICS = ["nDCG@10", "MRR@10", "R@1", "R@5", "R@10"]
HIGHLIGHT = "bilge"
DATASET_STYLE = {
    "xquad-tr": ("XQuAD-tr", "#257de0", "o"),
    "belebele-tr": ("Belebele-tr", "#f2a600", "s"),
    "turhistquad": ("TurHistQuAD", "#008a17", "D"),
    "webfaq-tr": ("WebFAQ-tr", "#ee7fac", "^"),
}
FALLBACK_STYLE = [("#257de0", "o"), ("#f2a600", "s"), ("#008a17", "D"), ("#ee7fac", "^")]
BLUE, GRAY = "#257de0", "#b4b4b4"
INK, INK_2, GRID, SURFACE, BAND = "#191919", "#666666", "#e6e6e6", "#ffffff", "#eef5fe"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#eef5fe", "#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "xtick.color": INK_2, "ytick.color": INK, "xtick.labelsize": 9, "ytick.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURFACE, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def style(dataset, i):
    if dataset in DATASET_STYLE:
        return DATASET_STYLE[dataset]
    color, marker = FALLBACK_STYLE[i % len(FALLBACK_STYLE)]
    return dataset, color, marker


def model_order(df):
    return df.groupby("model")["nDCG@10"].mean().sort_values(ascending=False).index.tolist()


def row_labels(df, order):
    params = df.drop_duplicates("model").set_index("model")["params"]
    return [f"{m}  ({params[m]})" for m in order]


def emphasize(ax, order):
    for tick, m in zip(ax.get_yticklabels(), order):
        if m == HIGHLIGHT:
            tick.set_fontweight("bold")


def titles(fig, title, note):
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.01, -0.01, note, ha="left", va="top", fontsize=8.5, color=INK_2)


def draw_heatmap(ax, mat, order, lo):
    ax.imshow(mat, cmap=BLUES, vmin=lo, vmax=100, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isnan(v):
                continue
            dark = (v - lo) / (100 - lo) > 0.6
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9,
                    color=SURFACE if dark else INK,
                    fontweight="bold" if order[i] == HIGHLIGHT else "normal")
    ax.set_xticks(range(len(METRICS)), METRICS)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, len(METRICS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_heatmap(df, order, datasets, filename="1_metrik_isi_haritasi.png",
                fig_title="Türkçe retrieval: tüm metrikler"):
    df = df[df.dataset.isin(datasets)]
    order = sorted(order, key=lambda m: -df[df.model == m]["nDCG@10"].mean())
    panels = []
    for i, d in enumerate(datasets):
        panels.append((style(d, i)[0], df[df.dataset == d]))
    complete = df.groupby("model")["dataset"].nunique() == len(datasets)
    avg = df[df.model.isin(complete[complete].index)].groupby("model", as_index=False)[METRICS].mean()
    panels.append((f"Ortalama ({len(datasets)} veri seti)", avg))
    lo = np.floor(df[METRICS].min().min() / 10) * 10
    ncols = min(3, len(panels))
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, layout="constrained", squeeze=False,
                             figsize=(4.4 * ncols + 1.6, (0.42 * len(order) + 1.1) * nrows + 0.6))
    for k, ax in enumerate(axes.flat):
        if k >= len(panels):
            ax.axis("off")
            continue
        title, sub = panels[k]
        mat = sub.set_index("model").reindex(order)[METRICS].to_numpy(dtype=float)
        draw_heatmap(ax, mat, order, lo)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
        if k % ncols == 0:
            ax.set_yticks(range(len(order)), row_labels(df, order))
            emphasize(ax, order)
        else:
            ax.set_yticks([])
    titles(fig, fig_title,
           f"Değerler 0–100, yüksek daha iyi · renk ölçeği {lo:.0f}–100 · "
           "satırlar ortalama nDCG@10'a göre sıralı")
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


def fig_metric_panels(df, order, datasets):
    y = np.arange(len(order))
    lo = np.floor(df[METRICS].min().min() / 10) * 10
    fig, axes = plt.subplots(1, len(METRICS), sharey=True, layout="constrained",
                             figsize=(17, 0.55 * len(order) + 2.0))
    for ax, metric in zip(axes, METRICS):
        piv = df.pivot(index="model", columns="dataset", values=metric).reindex(order)
        if HIGHLIGHT in order:
            k = order.index(HIGHLIGHT)
            ax.axhspan(k - 0.42, k + 0.42, color=BAND, zorder=0)
        ax.hlines(y, piv.min(axis=1), piv.max(axis=1), color=GRID, linewidth=2, zorder=1)
        for i, d in enumerate(datasets):
            name, color, marker = style(d, i)
            ax.scatter(piv[d], y, s=58, color=color, marker=marker, edgecolor=SURFACE,
                       linewidth=1.5, zorder=2, label=name)
        ax.set_title(metric, fontsize=11, fontweight="bold")
        ax.set_xlim(lo, 102)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, row_labels(df, order))
    axes[0].invert_yaxis()
    emphasize(axes[0], order)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(datasets),
               frameon=False, labelcolor=INK, fontsize=9.5)
    titles(fig, "Metrik ve veri setine göre sonuçlar",
           f"Her işaret bir veri seti · gri çizgi en kolay ile en zor veri seti arası fark · "
           f"eksen {lo:.0f}'dan başlıyor")
    fig.savefig(os.path.join(OUT, "2_metrik_panelleri.png"))
    plt.close(fig)


def fig_dataset_difficulty(df, order, datasets):
    names = [style(d, i)[0] for i, d in enumerate(datasets)]
    piv = df.pivot(index="model", columns="dataset", values="nDCG@10").reindex(order)[datasets]
    x = np.arange(len(datasets))
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for m in order:
        hl = m == HIGHLIGHT
        vals = piv.loc[m].to_numpy(dtype=float)
        ax.plot(x, vals, color=BLUE if hl else GRAY, linewidth=2.5 if hl else 1.5,
                marker="o", markersize=7 if hl else 5, markeredgecolor=SURFACE,
                markeredgewidth=1.5, zorder=3 if hl else 2)
    last = piv.iloc[:, -1].dropna().sort_values()
    positions = []
    for m, v in last.items():
        pos = v if not positions else max(v, positions[-1] + 2.6)
        positions.append(pos)
        hl = m == HIGHLIGHT
        ax.annotate(m, (x[-1], v), xytext=(x[-1] + 0.12, pos), textcoords="data",
                    va="center", fontsize=9, color=INK, fontweight="bold" if hl else "normal",
                    arrowprops=dict(arrowstyle="-", color=GRID, linewidth=0.8))
    ax.set_xticks(x, names)
    ax.set_xlim(-0.2, len(datasets) - 1 + 0.9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("nDCG@10")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, labelsize=10)
    titles(fig, "Veri seti zorluğu: modeller nerede ayrışıyor?",
           "Soldan sağa: çeviri veri setleri (kolay) → özgün Türkçe veri setleri (zor) · "
           "Bilge mavi · eksen 0'dan başlıyor")
    fig.savefig(os.path.join(OUT, "3_veri_seti_zorlugu.png"))
    plt.close(fig)


def fig_speed_quality(df, datasets):
    complete = df.groupby("model")["dataset"].nunique() == len(datasets)
    sub = df[df.model.isin(complete[complete].index)]
    agg = sub.groupby(["model", "params"]).agg(
        ndcg=("nDCG@10", "mean"), r1=("R@1", "mean"),
        sec=("sec", "sum"), vram=("vram_gb", "max")).reset_index()
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for _, r in agg.iterrows():
        hl = r["model"] == HIGHLIGHT
        ax.scatter(r["sec"], r["ndcg"], s=60 + r["vram"] * 140, color=BLUE if hl else GRAY,
                   edgecolor=SURFACE, linewidth=2, zorder=3 if hl else 2)
        ax.annotate(f"{r['model']} ({r['params']})\nR@1 {r['r1']:.1f} · {r['vram']:.1f} GB",
                    (r["sec"], r["ndcg"]), xytext=(12, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK, fontweight="bold" if hl else "normal")
    ax.set_xlim(0, agg["sec"].max() * 1.45)
    ax.set_xlabel(f"Toplam encode süresi (sn, {len(datasets)} veri seti) · sola doğru daha hızlı")
    ax.set_ylabel(f"Ortalama nDCG@10 ({len(datasets)} veri seti)")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    titles(fig, "Kalite ve hız",
           "Sol üst en iyi · nokta boyutu = tepe VRAM · RTX 4060 Laptop, fp16/bf16")
    fig.savefig(os.path.join(OUT, "4_kalite_hiz.png"))
    plt.close(fig)


HARD_DATASETS = ["turhistquad", "webfaq-tr"]


def fig_overall(df, datasets):
    complete = df.groupby("model")["dataset"].nunique() == len(datasets)
    sub = df[df.model.isin(complete[complete].index)]
    params = sub.drop_duplicates("model").set_index("model")["params"]
    overall = sub.groupby("model")["nDCG@10"].mean().sort_values()
    panels = [(f"Tüm veri setleri ({len(datasets)})", overall)]
    hard = [d for d in HARD_DATASETS if d in datasets]
    if hard:
        hard_avg = sub[sub.dataset.isin(hard)].groupby("model")["nDCG@10"].mean()
        panels.append((f"Özgün Türkçe veri setleri ({len(hard)})", hard_avg.reindex(overall.index)))
    fig, axes = plt.subplots(1, len(panels), sharey=True, layout="constrained",
                             figsize=(5.2 * len(panels) + 1.6, 0.6 * len(overall) + 1.6))
    axes = np.atleast_1d(axes)
    labels = [f"{m}  ({params[m]})" for m in overall.index]
    for ax, (title, values) in zip(axes, panels):
        best = values.max()
        colors = [BLUE if m == HIGHLIGHT else GRAY for m in values.index]
        bars = ax.barh(labels, values.to_numpy(), color=colors, height=0.62)
        for bar, m, v in zip(bars, values.index, values.to_numpy()):
            gap = v - best
            text = f"{v:.1f}" if gap == 0 else f"{v:.1f}  ({gap:+.1f})"
            ax.text(v + 1, bar.get_y() + bar.get_height() / 2, text, va="center", fontsize=9,
                    color=INK, fontweight="bold" if m == HIGHLIGHT else "normal")
        ax.set_xlim(0, 112)
        ax.set_xticks(range(0, 101, 20))
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Ortalama nDCG@10")
    emphasize(axes[0], list(overall.index))
    titles(fig, "Genel performans",
           "Ortalama nDCG@10, yüksek daha iyi · parantez içi: en iyi modele fark · eksen 0'dan başlıyor")
    fig.savefig(os.path.join(OUT, "0_genel_performans.png"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(CSV)
    known = [d for d in DATASET_STYLE if d in set(df["dataset"])]
    datasets = known + [d for d in dict.fromkeys(df["dataset"]) if d not in known]
    order = model_order(df)
    fig_overall(df, datasets)
    fig_heatmap(df, order, datasets)
    native = [d for d in HARD_DATASETS if d in datasets]
    translated = [d for d in datasets if d not in HARD_DATASETS]
    if native:
        fig_heatmap(df, order, native, "5_ozgun_turkce.png", "Özgün Türkçe veri setleri: tüm metrikler")
    if translated:
        fig_heatmap(df, order, translated, "6_ceviri.png", "Çeviri veri setleri: tüm metrikler")
    fig_metric_panels(df, order, datasets)
    fig_dataset_difficulty(df, order, datasets)
    fig_speed_quality(df, datasets)
    print(f"Grafikler kaydedildi: {OUT}")
