"""Tables and figures for the quiver paper.

Inputs: results/churn-*.jsonl (bench_churn, one JSON object per round) and results/static.jsonl.
The headline metric is throughput at matched recall: QPS at recall@10 = R, interpolated (log-QPS
linear in recall) along each round's ef sweep, divided by the QPS of a fresh rebuild of the same live
set (same dataset, regime, seed and round). Recall at a fixed ef is reported too but is misleading
on its own: tombstones make every search expand more nodes, which raises recall and lowers speed.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

POLICIES = ["tombstone", "avoid", "reuse", "consolidate", "rebuild"]
NAMES = {
    "tombstone": "Tombstone",
    "avoid": "Tombstone-avoid",
    "reuse": "Slot reuse",
    "consolidate": "Batch repair",
    "rebuild": "Rebuild",
}
DATASETS = {"glove25": "GloVe-25 (cos)", "sift128": "SIFT-128 (L2)", "synth64": "Synth-64 drift (L2)"}
COLORS = {"tombstone": "#C44E52", "avoid": "#DD8452", "reuse": "#8172B3", "consolidate": "#4C72B0", "rebuild": "#55A868"}


def qps_at(rec: list[float], qps: list[float], target: float) -> float:
    rec_a, qps_a = np.asarray(rec), np.log(np.asarray(qps))
    ok = np.where(rec_a >= target)[0]
    if len(ok) == 0:
        return float("nan")
    i = ok[0]
    if i == 0:
        return float(np.exp(qps_a[0]))
    t = (target - rec_a[i - 1]) / (rec_a[i] - rec_a[i - 1])
    return float(np.exp(qps_a[i - 1] + t * (qps_a[i] - qps_a[i - 1])))


def load(pattern: str) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(pattern)):
        rows += [json.loads(line) for line in open(f)]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--churn", default="results/churn-*.jsonl")
    ap.add_argument("--static", default="results/static.jsonl")
    ap.add_argument("--tables", default="paper/tables")
    ap.add_argument("--figures", default="paper/figures")
    ap.add_argument("--target", type=float, default=0.95)
    a = ap.parse_args()
    T, F = Path(a.tables), Path(a.figures)
    T.mkdir(parents=True, exist_ok=True)
    F.mkdir(parents=True, exist_ok=True)
    rows = load(a.churn)
    print(f"{len(rows)} churn rows")
    key = lambda r: (r["dataset"], r["regime"], r["seed"], r["round"])  # noqa: E731
    by = {(key(r), r["policy"]): r for r in rows}
    for r in rows:
        r["qps90"] = qps_at(r["recall"], r["qps"], 0.90)
        r["qps95"] = qps_at(r["recall"], r["qps"], 0.95)
        r["rec64"] = r["recall"][r["ef"].index(64)]
    for r in rows:
        reb = by.get((key(r), "rebuild"))
        for t in ("qps90", "qps95"):
            r[t + "_rel"] = r[t] / reb[t] if reb and reb[t] == reb[t] and reb[t] > 0 else float("nan")

    datasets = [d for d in DATASETS if any(r["dataset"] == d for r in rows)]
    regimes = ["random", "window"]
    rounds = sorted({r["round"] for r in rows})
    last = max(rounds)
    tgt = "qps95_rel" if a.target == 0.95 else "qps90_rel"

    # ---------------- main table: final round, mean +- sd over seeds
    lines, summary = [], {}
    # synth64 under the sliding window has a recall ceiling below the targets even after a fresh
    # rebuild (disconnected clusters), so matched-recall throughput is undefined there; it is reported
    # in the ceiling table instead.
    ill = {("synth64", "window")}
    for d in datasets:
        for reg in regimes:
            if (d, reg) in ill:
                continue
            lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{DATASETS[d]}, {reg} churn}}}} \\\\")
            for p in POLICIES:
                fin = [r for r in rows if r["dataset"] == d and r["regime"] == reg and r["policy"] == p and r["round"] == last]
                mid = [r for r in rows if r["dataset"] == d and r["regime"] == reg and r["policy"] == p and r["round"] > 0]
                if not fin:
                    continue
                rel90 = np.array([r["qps90_rel"] for r in fin])
                rel = np.array([r[tgt] for r in fin])
                st = {
                    "rel90": np.nanmean(rel90),
                    "rel90_sd": np.nanstd(rel90),
                    "rel": np.nanmean(rel),
                    "rel_n": int(np.isfinite(rel).sum()),
                    "rec64": np.mean([r["rec64"] for r in fin]),
                    "mem": np.mean([r["slots"] / r["window"] for r in fin]),
                    "maint": np.mean([r["maint_s"] for r in mid]),
                    "unreach": np.mean([r["unreachable"] for r in fin]),
                    "self": np.mean([r["self_recall"] for r in fin]),
                    "dead": np.mean([r["dead_edge_frac"] for r in fin]),
                    "n": len(fin),
                }
                summary[f"{d}/{reg}/{p}"] = st
                rel_s = f"{st['rel']:.2f}" if st["rel_n"] == len(fin) else ("n/r" if st["rel_n"] == 0 else f"{st['rel']:.2f}$^*$")
                lines.append(
                    f"{NAMES[p]} & {st['rel90']:.2f}$\\pm${st['rel90_sd']:.2f} & {rel_s} & {st['rec64']:.3f} & "
                    f"{st['mem']:.1f}$\\times$ & {st['maint']:.2f} & {st['unreach']:.0f} & {st['self']:.3f} \\\\"
                )
    hdr = "Policy & QPS@.90 rel. & QPS@.95 rel. & R@10 (ef 64) & slots & maint. s/round & unreach. & self-recall"
    (T / "churn_final.tex").write_text(
        "\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
        + hdr
        + " \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    json.dump(summary, open(T / "churn_summary.json", "w"), indent=1, default=float)

    # ---------------- recall ceiling (recall@10 at the largest ef) for the synthetic stream
    clines, ceiling = [], {}
    for reg in regimes:
        cells = []
        for p in POLICIES:
            fin = [r for r in rows if r["dataset"] == "synth64" and r["regime"] == reg and r["policy"] == p and r["round"] == last]
            if not fin:
                cells = []
                break
            c = np.array([max(r["recall"]) for r in fin])
            ceiling[f"synth64/{reg}/{p}"] = {"mean": float(c.mean()), "min": float(c.min()), "max": float(c.max())}
            cells.append(f"{c.mean():.3f} [{c.min():.2f}, {c.max():.2f}]")
        if cells:
            clines.append(f"{reg} & " + " & ".join(cells) + " \\\\")
    if clines:
        (T / "ceiling.tex").write_text(
            "\\begin{tabular}{l"
            + "c" * len(POLICIES)
            + "}\n\\toprule\nChurn & "
            + " & ".join(NAMES[p] for p in POLICIES)
            + " \\\\\n\\midrule\n"
            + "\n".join(clines)
            + "\n\\bottomrule\n\\end{tabular}\n"
        )
        json.dump(ceiling, open(T / "ceiling.json", "w"), indent=1)

    # ---------------- consistency across seeds: how often does batch repair beat tombstones?
    comp = []
    for d in datasets:
        for reg in regimes:
            for pa, pb in [("consolidate", "tombstone"), ("consolidate", "reuse"), ("avoid", "tombstone")]:
                wins = n = 0
                for s in sorted({r["seed"] for r in rows}):
                    ra, rb = by.get(((d, reg, s, last), pa)), by.get(((d, reg, s, last), pb))
                    if ra and rb and np.isfinite(ra["qps90"]) and np.isfinite(rb["qps90"]):
                        n += 1
                        wins += ra["qps90"] > rb["qps90"]
                comp.append({"dataset": d, "regime": reg, "a": pa, "b": pb, "wins": wins, "n": n})
    json.dump(comp, open(T / "churn_pairwise.json", "w"), indent=1)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    # ---------------- figure: QPS@0.90 relative to rebuild over rounds
    fig, axes = plt.subplots(len(regimes), len(datasets), figsize=(7.0, 4.2), sharex=True, squeeze=False)
    for j, d in enumerate(datasets):
        for i, reg in enumerate(regimes):
            ax = axes[i][j]
            for p in POLICIES:
                ys = [
                    [
                        r["qps90_rel"]
                        for r in rows
                        if r["dataset"] == d and r["regime"] == reg and r["policy"] == p and r["round"] == k
                    ]
                    for k in rounds
                ]
                m = [np.nanmean(y) if y else np.nan for y in ys]
                ax.plot(rounds, m, color=COLORS[p], label=NAMES[p], lw=1.4)
            ax.axhline(1, color="#999999", lw=0.6, ls=":")
            ax.set_title(f"{DATASETS[d]} / {reg}", fontsize=8)
            if j == 0:
                ax.set_ylabel("QPS at R@10=0.90\n(rel. to rebuild)")
            if i == len(regimes) - 1:
                ax.set_xlabel("churn round (10% of window each)")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, ncol=5, loc="upper center", fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(F / "qps_rounds.pdf")
    plt.close(fig)

    # ---------------- figure: memory and maintenance
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for p in POLICIES:
        ys = [np.mean([r["slots"] / r["window"] for r in rows if r["policy"] == p and r["round"] == k]) for k in rounds]
        axes[0].plot(rounds, ys, color=COLORS[p], label=NAMES[p], lw=1.4)
        ms = [
            np.mean([r["maint_s"] for r in rows if r["policy"] == p and r["round"] == k and r["dataset"] == "sift128"] or [np.nan])
            for k in rounds[1:]
        ]
        axes[1].plot(rounds[1:], ms, color=COLORS[p], lw=1.4)
    axes[0].set_ylabel("graph slots / live window")
    axes[0].set_xlabel("churn round")
    axes[1].set_ylabel("maintenance s/round (SIFT, 1 thread)")
    axes[1].set_xlabel("churn round")
    axes[1].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(F / "memory_maint.pdf")
    plt.close(fig)

    # ---------------- mechanism: throughput loss vs. fraction of live edges that point at tombstones
    from scipy.stats import spearmanr

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    mech = {}
    for d, mk in zip(["glove25", "sift128", "synth64"], ["o", "s", "^"]):
        pts = [
            (r["dead_edge_frac"], r["qps90_rel"])
            for r in rows
            if r["dataset"] == d
            and r["policy"] in ("tombstone", "avoid")
            and r["round"] > 0
            and np.isfinite(r["qps90_rel"])
            and (d, r["regime"]) not in ill
        ]
        if not pts:
            continue
        x, y = np.array(pts).T
        rho = spearmanr(x, y).statistic
        mech[d] = {"spearman": float(rho), "n": len(x)}
        ax.scatter(x, y, s=4, alpha=0.35, marker=mk, label=f"{DATASETS[d]} ($\\rho$={rho:.2f})")
    ax.axhline(1, color="#999999", lw=0.6, ls=":")
    ax.set_xlabel("fraction of live level-0 edges to tombstones")
    ax.set_ylabel("QPS@0.90 rel. to rebuild")
    ax.legend(frameon=False, fontsize=6, markerscale=2)
    fig.tight_layout()
    fig.savefig(F / "mechanism.pdf")
    plt.close(fig)
    json.dump(mech, open(T / "mechanism.json", "w"), indent=1)
    print("mechanism", mech)

    # ---------------- static comparison
    if Path(a.static).exists():
        st = [json.loads(line) for line in open(a.static)]
        dss = sorted({r["dataset"] for r in st})
        fig, axes = plt.subplots(1, len(dss), figsize=(7.0, 2.5), squeeze=False)
        sty = {"quiver": ("#4C72B0", "o"), "faiss": ("#DD8452", "s"), "hnswlib": ("#55A868", "^")}
        blines = []
        for j, d in enumerate(dss):
            ax = axes[0][j]
            for s in ["quiver", "faiss", "hnswlib"]:
                pts = sorted([(r["recall"], r["qps"]) for r in st if r["dataset"] == d and r["system"] == s])
                if not pts:
                    continue
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=sty[s][1], color=sty[s][0], ms=3, lw=1.2, label=s)
                b = next(r for r in st if r["dataset"] == d and r["system"] == s)
                q95 = qps_at([p[0] for p in pts], [p[1] for p in pts], 0.95)
                q99 = qps_at([p[0] for p in pts], [p[1] for p in pts], 0.99)
                blines.append(f"{DATASETS.get(d, d)} & {s} & {b['build_s']:.0f} & {q95:,.0f} & {q99:,.0f} \\\\")
            ax.set_yscale("log")
            ax.set_xlabel("recall@10")
            ax.set_ylabel("queries/s (1 thread)")
            ax.set_title(f"{DATASETS.get(d, d)}, n={st[[r['dataset'] for r in st].index(d)]['n']:,}", fontsize=8)
            ax.legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(F / "static.pdf")
        plt.close(fig)
        (T / "static.tex").write_text(
            "\\begin{tabular}{llrrr}\n\\toprule\nDataset & System & build s (4 thr.) & QPS@.95 & QPS@.99 \\\\\n"
            "\\midrule\n" + "\n".join(blines) + "\n\\bottomrule\n\\end{tabular}\n"
        )
        for b in blines:
            print(b)
    for k, v in summary.items():
        print(
            f"{k:32s} rel90 {v['rel90']:.2f}±{v['rel90_sd']:.2f} rel95 {v['rel']:.2f} rec64 {v['rec64']:.3f} mem {v['mem']:.1f}x "
            f"maint {v['maint']:.2f}s unreach {v['unreach']:.0f} self {v['self']:.3f} dead {v['dead']:.2f}"
        )
    for c in comp:
        print(f"{c['dataset']}/{c['regime']}: {c['a']} > {c['b']} in {c['wins']}/{c['n']} seeds (QPS@0.90, final round)")


if __name__ == "__main__":
    main()
