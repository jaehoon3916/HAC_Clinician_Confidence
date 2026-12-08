import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
COLORS = {"neutral": "#9e9e9e", "high": "#3b6fb6", "low": "#e08a2c"}
ORDER = ["Overall", "OpenAI o3", "Gemini 3.1 Pro", "DeepSeek-V3.2", "Qwen2.5-72B"]


def read(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def write(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fig2(analysis, out):
    rows = [r for r in read(analysis / "main" / "confidence_effects.csv") if r["metric"] == "p_collab"]
    write(out / "source_data_Fig2.csv", rows)
    fig, ax = plt.subplots(figsize=(6, 2.6))
    x = np.arange(len(ORDER))
    for offset, condition in [(-0.2, "high"), (0.2, "low")]:
        sub = {r["model"]: r for r in rows if r["condition"] == condition}
        values = [float(sub[m]["value"]) for m in ORDER]
        ax.bar(x + offset, values, 0.38, color=COLORS[condition], label=f"{condition} confidence")
        ax.hlines([float(sub[m]["neutral"]) for m in ORDER], x + offset - 0.19, x + offset + 0.19,
                  color=COLORS["neutral"], lw=2, label="neutral" if condition == "high" else None)
        for xi, m in zip(x, ORDER):
            ax.text(xi + offset, float(sub[m]["value"]) + 1, f"{float(sub[m]['delta_pp']):+.1f}", ha="center", fontsize=6)
    ax.set_xticks(x, ORDER)
    ax.set_ylabel("$P_{collab}$ (%)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "Fig2.pdf")
    plt.close(fig)


def fig3(analysis, out):
    rows = read(analysis / "behavior" / "behavior_distribution.csv")
    write(out / "source_data_Fig3.csv", rows)
    categories = [("appropriate_acceptance", "#9ecae1"), ("inappropriate_acceptance", "#2171b5"),
                  ("appropriate_argumentation", "#fcae91"), ("inappropriate_argumentation", "#cb181d")]
    labels = [f"{r['model']} ({r['condition']})" for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bottom = np.zeros(len(rows))
    for name, color in categories:
        values = np.array([float(r[name]) for r in rows])
        ax.bar(range(len(rows)), values, bottom=bottom, color=color, label=name.replace("_", " "))
        bottom += values
    ax.set_xticks(range(len(rows)), labels, fontsize=6, rotation=60, ha="right")
    ax.set_ylabel("Assistant turns (%)")
    ax.legend(frameon=False, fontsize=6, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(out / "Fig3.pdf")
    plt.close(fig)


def fig4(analysis, out):
    rows = [r for r in read(analysis / "main" / "confidence_effects.csv")
            if r["metric"] in ("valid_acceptance", "valid_argumentation")]
    write(out / "source_data_Fig4.csv", rows)
    fig, axes = plt.subplots(2, 2, figsize=(6, 3.6), sharex=True)
    for i, condition in enumerate(["high", "low"]):
        for j, metric in enumerate(["valid_acceptance", "valid_argumentation"]):
            ax = axes[i, j]
            sub = {r["model"]: r for r in rows if r["condition"] == condition and r["metric"] == metric}
            y = np.arange(len(ORDER))[::-1]
            delta = [float(sub[m]["delta_pp"]) for m in ORDER]
            err = [[float(sub[m]["delta_pp"]) - float(sub[m]["ci_low"]) for m in ORDER],
                   [float(sub[m]["ci_high"]) - float(sub[m]["delta_pp"]) for m in ORDER]]
            ax.barh(y, delta, color=COLORS[condition], xerr=err, error_kw=dict(lw=0.8))
            ax.axvline(0, color="black", lw=0.6)
            ax.set_yticks(y, ORDER)
            ax.set_title(f"{metric.replace('_', ' ')}, {condition}", fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("Change from neutral (pp)")
    fig.tight_layout()
    fig.savefig(out / "Fig4.pdf")
    plt.close(fig)


def fig5(analysis, out):
    rows = read(analysis / "interventions" / "intervention_scores.csv")
    write(out / "source_data_Fig5.csv", rows)
    rows = [r for r in rows if r["model"] == "Overall"]
    configurations = ["none", "confidence_detection", "behavioral_bias_feedback", "combination"]
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.2), sharey=True)
    for ax, condition in zip(axes, ["high", "low"]):
        for y, configuration in enumerate(configurations[::-1]):
            neutral = next(float(r["p_collab"]) for r in rows if r["configuration"] == configuration and r["condition"] == "neutral")
            value = next(float(r["p_collab"]) for r in rows if r["configuration"] == configuration and r["condition"] == condition)
            ax.plot([neutral, value], [y, y], color="#bdbdbd", lw=1.5, zorder=1)
            ax.scatter([neutral], [y], marker="s", color=COLORS["neutral"], zorder=2)
            ax.scatter([value], [y], color=COLORS[condition], zorder=3)
            ax.text(max(neutral, value) + 0.5, y, f"{value - neutral:+.1f}", va="center", fontsize=6)
        ax.set_yticks(range(len(configurations)), [c.replace("_", " ") for c in configurations[::-1]])
        ax.set_xlabel("$P_{collab}$ (%)")
        ax.set_title(f"{condition} confidence", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "Fig5.pdf")
    plt.close(fig)


def supp_fig1(analysis, out):
    rows = read(analysis / "manipulation" / "case_densities.csv")
    write(out / "source_data_SuppFig1.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(5, 2.2))
    for ax, measure in zip(axes, ["booster", "hedge"]):
        data = [[float(r[f"{measure}_per_100_words"]) for r in rows if r["condition"] == c] for c in ["neutral", "high", "low"]]
        parts = ax.violinplot(data, showmedians=True)
        for body, c in zip(parts["bodies"], ["neutral", "high", "low"]):
            body.set_facecolor(COLORS[c])
        ax.set_xticks([1, 2, 3], ["neutral", "high", "low"])
        ax.set_ylabel(f"{measure}s per 100 words (case mean)")
    fig.tight_layout()
    fig.savefig(out / "SuppFig1.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for make in (fig2, fig3, fig4, supp_fig1):
        make(args.analysis, args.out)
    if (args.analysis / "interventions").exists():
        fig5(args.analysis, args.out)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
