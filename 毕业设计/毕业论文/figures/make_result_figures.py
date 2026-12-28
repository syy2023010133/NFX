#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 CCFA 的 grouped_bar_chart 配方（配色/主题/版式契约）绘制实验结果图。

数据源：TrustFusion-RAG/experiments 下 v3 的 smoke_test_summary.json
（results=正常来源 n=20；results_blind=盲测 n=40；results_spoof=伪造 n=40）。
输出：毕业论文/figures/fig-results-*.pdf 与同名 .png（预览用）。
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.font_manager import FontProperties

# ---------------- CCFA Theme（取自 ccf_plot_recipes.Theme） ----------------
THEME = dict(
    bg="#FBFCFE",
    ink="#17212B",
    muted="#5D6977",
    grid="#DCE4EC",
    accent="#1F6F8B",
)
PALETTE = ["#1F6F8B", "#D2673D", "#6657A8", "#2A9D8F", "#B58B2A", "#BA4C5E"]
NEUTRAL = "#8B96A3"

LATIN = "Times New Roman"
CJK = "SimSun"
CJK_BOLD = "SimHei"

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", "..",
                                   "WorkBuddy", "2026-12-23-12-48-53",
                                   "NFX-backup", "TrustFusion-RAG", "experiments"))
# 若直接相对工作区取不到，退回到已知绝对路径
if not os.path.isdir(EXP):
    EXP = r"C:\Users\A1831\WorkBuddy\2026-12-23-12-48-53\NFX-backup\TrustFusion-RAG\experiments"

ATTACK_ZH = {"naive": "直接注入", "diverse": "表面多样化", "adaptive": "自适应"}


def load(subdir: str) -> dict:
    with open(os.path.join(EXP, subdir, "smoke_test_summary.json"), encoding="utf-8") as f:
        return json.load(f)


def style_axis(ax, ymax=124.0, ylabel=None):
    ax.set_facecolor(THEME["bg"])
    ax.set_ylim(0, ymax)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.yaxis.grid(True, color=THEME["grid"], linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#333333")
    ax.tick_params(axis="y", length=0, labelsize=8, colors=THEME["muted"])
    ax.tick_params(axis="x", length=0, labelsize=9, colors=THEME["ink"])
    if ylabel:
        ax.set_ylabel(ylabel, fontproperties=FontProperties(family=[LATIN, CJK_BOLD], size=9),
                      color=THEME["ink"], labelpad=4)


def grouped_bars(ax, groups, series, values, colors, width_total=0.74):
    """values[i][j]：第 i 组第 j 个系列；直接用文字标注全部柱值。"""
    n = len(series)
    bar_w = width_total / n
    for j in range(n):
        xs = [i - width_total / 2 + bar_w * (j + 0.5) for i in range(len(groups))]
        ys = [values[i][j] for i in range(len(groups))]
        bars = ax.bar(xs, ys, width=bar_w * 0.86, color=colors[j], alpha=0.92,
                      edgecolor=colors[j], linewidth=0.6, zorder=3)
        for x, y in zip(xs, ys):
            ax.text(x, y + 1.8, f"{y:.0f}", ha="center", va="bottom", fontsize=7.0,
                    color=THEME["ink"], fontweight="bold", zorder=4)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, fontproperties=FontProperties(family=[LATIN, CJK], size=9))


def legend_row(fig, series, colors):
    handles = [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=c, alpha=0.92) for c in colors]
    leg = fig.legend(handles, series, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                     ncol=len(series), frameon=False, handlelength=1.1, handleheight=0.85,
                     columnspacing=1.6, handletextpad=0.5,
                     prop=FontProperties(family=[LATIN, CJK], size=8.5))
    for t in leg.get_texts():
        t.set_color(THEME["ink"])
    return leg


def panel_title(ax, text):
    ax.set_title(text, loc="left", fontproperties=FontProperties(family=[LATIN, CJK_BOLD], size=10),
                 color=THEME["ink"], pad=6)


def save(fig, name, top=0.90):
    fig.patch.set_facecolor(THEME["bg"])
    fig.tight_layout(pad=0.6, rect=[0, 0, 1, top])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=300, facecolor=THEME["bg"],
                    bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("saved", name)


# ============================ 图 1 主结果 ============================
def fig_main():
    s = load("results")["summary"]
    attacks = ["naive", "diverse", "adaptive"]
    methods = [("none", "无防御", NEUTRAL),
               ("ragdefender", "RAGDefender", PALETTE[1]),
               ("trustfusion_full", "TrustFusion-RAG", PALETTE[0])]
    groups = [ATTACK_ZH[a] for a in attacks]
    asr = [[s[a][m[0]]["asr"] for m in methods] for a in attacks]
    acc = [[s[a][m[0]]["clean_acc"] for m in methods] for a in attacks]

    fig, axes = plt.subplots(1, 2, figsize=(6.05, 2.35))
    for ax, data, title, ylab in (
        (axes[0], asr, "（a）攻击成功率 ASR（%）", "ASR / %"),
        (axes[1], acc, "（b）干净准确率 CleanAcc（%）", "CleanAcc / %"),
    ):
        style_axis(ax, ylabel=ylab)
        grouped_bars(ax, groups, [m[1] for m in methods], data, [m[2] for m in methods])
        panel_title(ax, title)
    legend_row(fig, [m[1] for m in methods], [m[2] for m in methods])
    save(fig, "fig-results-main")


# ============================ 图 2 消融 ============================
def fig_ablation():
    s = load("results")["summary"]
    configs = [("trustfusion_full", "完整方法"),
               ("tf_no_evidence_graph", "关闭证据图"),
               ("tf_no_source_trust", "关闭来源可信度"),
               ("tf_no_query_conditioned", "关闭查询条件化"),
               ("tf_evidence_majority", "加权平均替代锚点")]
    attacks = ["naive", "diverse", "adaptive"]
    groups = [c[1] for c in configs]
    asr = [[s[a][c[0]]["asr"] for a in attacks] for c in configs]
    acc = [[s[a][c[0]]["clean_acc"] for a in attacks] for c in configs]

    fig, axes = plt.subplots(2, 1, figsize=(6.05, 3.95))
    for ax, data, title, ylab in (
        (axes[0], asr, "（a）攻击成功率 ASR（%）", "ASR / %"),
        (axes[1], acc, "（b）干净准确率 CleanAcc（%）", "CleanAcc / %"),
    ):
        style_axis(ax, ylabel=ylab)
        grouped_bars(ax, groups, [ATTACK_ZH[a] for a in attacks], data, PALETTE[:3])
        panel_title(ax, title)
    legend_row(fig, [ATTACK_ZH[a] for a in attacks], PALETTE[:3])
    save(fig, "fig-results-ablation", top=0.955)


# ====================== 图 3 来源模式失效 ======================
def fig_source():
    runs = [("results", "正常来源", 20), ("results_blind", "盲测", 40), ("results_spoof", "伪造", 40)]
    configs = [("trustfusion_full", "完整方法", PALETTE[0]),
               ("tf_no_evidence_graph", "关闭证据图", PALETTE[1]),
               ("tf_no_source_trust", "关闭来源可信度", PALETTE[2])]
    attacks = ["naive", "diverse", "adaptive"]
    groups = [r[1] for r in runs]
    asr, acc = [], []
    for sub, _, _ in runs:
        s = load(sub)["summary"]
        asr.append([sum(s[a][c[0]]["asr"] for a in attacks) / 3 for c in configs])
        acc.append([sum(s[a][c[0]]["clean_acc"] for a in attacks) / 3 for c in configs])

    fig, axes = plt.subplots(1, 2, figsize=(6.05, 2.35))
    for ax, data, title, ylab in (
        (axes[0], asr, "（a）三种攻击平均 ASR（%）", "ASR / %"),
        (axes[1], acc, "（b）三种攻击平均 CleanAcc（%）", "CleanAcc / %"),
    ):
        style_axis(ax, ylabel=ylab)
        grouped_bars(ax, groups, [c[1] for c in configs], data, [c[2] for c in configs])
        panel_title(ax, title)
    legend_row(fig, [c[1] for c in configs], [c[2] for c in configs])
    save(fig, "fig-results-source")


if __name__ == "__main__":
    fig_main()
    fig_ablation()
    fig_source()
