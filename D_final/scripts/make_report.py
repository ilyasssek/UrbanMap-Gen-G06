"""Build result tables (Markdown + CSV) and figures from MEASURED evaluation outputs only.

Usage: python scripts/make_report.py --test results/test --ablation results/ablation_test --external results/ext_mass \
          --runs runs --out report
Writes report/results_tables.md (pasted into the article), report/fig_*.png. Never fabricates a number:
missing inputs produce a 'not run' line.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COLS = [("iou", "IoU"), ("f1", "F1"), ("precision", "Précision"), ("recall", "Rappel"),
        ("conn_recall", "Rappel connex."), ("conn_precision", "Préc. connex."),
        ("ruptures_per_100px", "Ruptures /100px"), ("false_road_len_px", "Fausses routes (px)"),
        ("n_comp_pred", "Composantes"), ("sec_per_image", "s / image")]
PCT = {"iou", "f1", "precision", "recall", "conn_recall", "conn_precision"}


def table(summary: Path, title: str) -> str:
    if not summary.exists():
        return f"### {title}\n\n_Non exécuté : {summary} introuvable._\n"
    df = pd.read_csv(summary)
    head = "| Modèle | " + " | ".join(c for _, c in COLS) + " |\n|---|" + "---:|" * len(COLS) + "\n"
    lines = []
    for _, r in df.iterrows():
        cells = []
        for k, _ in COLS:
            if k not in r or pd.isna(r[k]):
                cells.append("–")
            elif k in PCT:
                cells.append(f"{100*r[k]:.2f} [{100*r[k+'_lo']:.2f}–{100*r[k+'_hi']:.2f}]" if k + "_lo" in r else f"{100*r[k]:.2f}")
            else:
                cells.append(f"{r[k]:.2f}")
        lines.append(f"| {r['model']} | " + " | ".join(cells) + " |")
    n = int(df["n_images"].iloc[0]) if "n_images" in df else "?"
    return f"### {title}\n\n{n} images ; moyenne par image et IC 95 % bootstrap entre crochets.\n\n" + head + "\n".join(lines) + "\n"


def paired(p: Path) -> str:
    if not p.exists():
        return ""
    df = pd.read_csv(p)
    out = ["| Modèle | Réf. | Métrique | Δ | IC 95 % | p |", "|---|---|---|---:|---|---:|"]
    for _, r in df.iterrows():
        k = 100 if r.metric in PCT else 1
        out.append(f"| {r.model} | {r.reference} | {r.metric} | {k*r['diff']:+.2f} | [{k*r.lo:+.2f}, {k*r.hi:+.2f}] | {r.p:.3f} |")
    return "\n#### Comparaisons appariées (bootstrap sur les mêmes images)\n\n" + "\n".join(out) + "\n"


def bar(summary: Path, out: Path, title: str):
    if not summary.exists():
        return
    df = pd.read_csv(summary)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = range(len(df))
    for j, (k, lab) in enumerate((("iou", "IoU"), ("f1", "F1"), ("conn_recall", "Rappel connex."))):
        vals = 100 * df[k]
        err = [100 * (df[k] - df[k + "_lo"]), 100 * (df[k + "_hi"] - df[k])]
        ax.bar([i + 0.27 * (j - 1) for i in x], vals, 0.27, yerr=err, capsize=2, label=lab)
    ax.set_xticks(list(x)); ax.set_xticklabels(df.model, rotation=20, ha="right")
    ax.set_ylabel("%"); ax.set_title(title); ax.legend(frameon=False, ncol=3); ax.grid(axis="y", alpha=.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def curves(runs: Path, out: Path):
    hs = sorted(runs.glob("*/history.csv"))
    if not hs:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for h in hs:
        try:
            df = pd.read_csv(h)
        except Exception as e:  # noqa: BLE001
            print(f"skip {h}: {e}")
            continue
        ax[0].plot(df.epoch, df.loss_l1, label=h.parent.name)
        if "val_select" in df:
            d = df.dropna(subset=["val_select"])
            ax[1].plot(d.epoch, d.val_select, marker="o", ms=3, label=h.parent.name)
    ax[0].set_title("L1 (train)"); ax[1].set_title("Score de sélection (validation)")
    for a in ax:
        a.set_xlabel("epoch"); a.grid(alpha=.3); a.spines[["top", "right"]].set_visible(False)
    ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="results/test")
    ap.add_argument("--ablation", default="results/ablation_test")
    ap.add_argument("--external", nargs="*", default=[])
    ap.add_argument("--hsv-validation", default="configs/hsv_validation.csv")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    md = ["# Résultats mesurés (générés automatiquement)\n"]
    hv = Path(a.hsv_validation)
    if hv.exists():
        md.append("### Validation de l'extraction HSV (tuiles annotées manuellement)\n\n" + pd.read_csv(hv, index_col=0).round(4).to_markdown() + "\n")
    else:
        md.append("### Validation HSV\n\n_Non exécutée : annotations manuelles absentes._\n")
    md.append(table(Path(a.test) / "summary.csv", "Test officiel Maps (val officiel)"))
    md.append(paired(Path(a.test) / "paired.csv"))
    md.append(table(Path(a.ablation) / "summary.csv", "Ablations (test Maps)"))
    md.append(paired(Path(a.ablation) / "paired.csv"))
    for e in a.external:
        md.append(table(Path(e) / "summary.csv", f"Externe : {Path(e).name}"))
    bar(Path(a.test) / "summary.csv", out / "fig_test_bars.png", "Test Maps — moyenne et IC 95 %")
    curves(Path(a.runs), out / "fig_training_curves.png")
    gpu = {}
    for s in Path(a.runs).glob("*/train_summary.json"):
        gpu[s.parent.name] = json.loads(s.read_text())
    if gpu:
        md.append("### Budget d'entraînement réellement consommé\n\n| Run | Epochs | Meilleure epoch | Heures GPU | Arrêt |\n|---|---:|---:|---:|---|\n" +
                  "\n".join(f"| {k} | {v['epochs_done']} | {v['best_epoch']} | {v['gpu_hours']} | {v['stop_reason']} |" for k, v in gpu.items()) + "\n")
    (out / "results_tables.md").write_text("\n".join(md), encoding="utf-8")
    print("written", out / "results_tables.md")


if __name__ == "__main__":
    main()
