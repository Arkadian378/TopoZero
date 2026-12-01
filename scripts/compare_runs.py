"""Confronto fra condizioni (passo 3): successo in eval, accuratezza next-state del world
model e gate F1 del grafo immaginato, in funzione delle iterazioni di training.

    python scripts/compare_runs.py --runs lightzero/data_lz/four_rooms_*explore* --out results/step3

Per ogni run serve results/lz_<nome_run>/topology_over_training.json (prodotto da
analyze_lightzero.py con --out results/lz_<nome_run>). La condizione e' il nome del run
senza _seedN; i seed vengono aggregati (media +- dev. std).
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np


def eval_curve(exp):
    """(train_iter, eval_episode_return_mean) dal log dell'evaluator LightZero."""
    f = os.path.join(exp, "log", "evaluator", "evaluator_logger.txt")
    lines = open(f, encoding="utf-8").read().splitlines()
    out, it = [], None
    for i, l in enumerate(lines):
        m = re.search(r"\|\s*Value\s*\|\s*([\d.]+)\s*\|\s*iteration_\d+\.pth\.tar", l)
        if m:
            it = int(float(m.group(1)))
        if "eval_episode_return_mean" in l and it is not None:
            v = float(lines[i + 2].split("|")[2])
            out.append((it, v))
            it = None
    return np.array(out) if out else np.zeros((0, 2))


def topo_curve(res_dir):
    rows = json.load(open(os.path.join(res_dir, "topology_over_training.json")))
    it = np.array([r["train_iter"] for r in rows])
    acc = np.array([r["imagined"]["next_state_acc"] for r in rows])
    f1i = np.array([r["imagined"]["gate_f1"] for r in rows])
    f1l = np.array([r["landmark"]["gate_f1"] for r in rows])
    return it, acc, f1i, f1l


def late(it, y, frac=0.5):
    m = it >= it.max() * (1 - frac)
    return float(np.mean(y[m])) if m.any() else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="cartelle lightzero/data_lz/<run>")
    p.add_argument("--results", default="results", help="dove stanno results/lz_<run>")
    p.add_argument("--out", default="results/step3")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cond = defaultdict(list)
    for exp in sorted(a.runs):
        name = os.path.basename(os.path.normpath(exp))
        res = os.path.join(a.results, f"lz_{name}")
        if not os.path.exists(os.path.join(res, "topology_over_training.json")):
            print(f"[salto] manca {res}/topology_over_training.json: lancia analyze_lightzero.py --out {res}")
            continue
        c = re.sub(r"_seed\d+$", "", name)
        cond[c].append(dict(name=name, ev=eval_curve(exp), topo=topo_curve(res)))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(18, 4))
    titles = ["successo in eval", "accuratezza next-state (world model)",
              "gate F1 grafo immaginato", "gate F1 landmark (latente + replay)"]
    table = ["| condizione | seed | successo (2a meta') | acc. next-state (2a meta') | acc. next-state max | "
             "gate F1 immaginato (2a meta') | frac. ckpt F1 imm. >= 0.8 (2a meta') | gate F1 landmark (2a meta') |",
             "|---|---|---|---|---|---|---|---|"]
    for ci, (c, runs) in enumerate(sorted(cond.items())):
        col = f"C{ci}"
        S, A, AM, FI, FG, FL = [], [], [], [], [], []
        for r in runs:
            ev = r["ev"]
            it, acc, f1i, f1l = r["topo"]
            lab = c if r is runs[0] else None
            if len(ev):
                axs[0].plot(ev[:, 0], ev[:, 1], color=col, alpha=.7, label=lab)
                S.append(late(ev[:, 0], ev[:, 1]))
            axs[1].plot(it, acc, color=col, alpha=.7, label=lab)
            axs[2].plot(it, f1i, color=col, alpha=.7, label=lab)
            axs[3].plot(it, f1l, color=col, alpha=.7, label=lab)
            A.append(late(it, acc)); AM.append(float(acc.max()))
            FI.append(late(it, f1i)); FL.append(late(it, f1l))
            FG.append(late(it, (f1i >= 0.8).astype(float)))  # robusto ai salti della scelta di scala
        ms = lambda x: f"{np.nanmean(x):.2f} ± {np.nanstd(x):.2f}" if len(x) else "-"
        table.append(f"| {c} | {len(runs)} | {ms(S)} | {ms(A)} | {ms(AM)} | {ms(FI)} | {ms(FG)} | {ms(FL)} |")
    for ax, t in zip(axs, titles):
        ax.set_title(t, fontsize=10); ax.set_xlabel("train iter"); ax.set_ylim(-0.05, 1.05)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "step3_curves.png"), dpi=110)
    md = "\n".join(table)
    open(os.path.join(a.out, "step3_summary.md"), "w", encoding="utf-8").write(md + "\n")
    print(md)
    print(f"\nFigura: {a.out}/step3_curves.png")


if __name__ == "__main__":
    main()
