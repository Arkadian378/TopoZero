"""Valutazione accurata dei checkpoint finali: un episodio da OGNI cella libera
(103 partenze su four_rooms) invece degli 8 episodi casuali dell'evaluator di
LightZero. Opzionalmente a piu' budget di simulazioni: e' gia' la curva R(B) del passo 4.

    python -W ignore scripts/eval_final.py --runs lightzero/data_lz/four_rooms_gmz_ns8_ssl2.0_explore*_seed? \
        --sims 2 4 8 16 --out results/final_eval [--cuda]

Policy deterministica come nell'evaluator (azione = argmax della improved policy).
Output: results/final_eval/final_eval.json e final_eval.md (media +- std sui seed).
"""
import argparse
import glob
import importlib
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from topozero.envs.gridworld import GridWorld  # noqa: E402


def last_ckpt(exp):
    cks = glob.glob(os.path.join(exp, "ckpt", "iteration_*.pth.tar"))
    if not cks:
        return None, None
    it = lambda f: int(re.findall(r"iteration_(\d+)", f)[0])
    f = max(cks, key=it)
    return f, it(f)


def load_policy(exp, ckpt, sims, device):
    from ding.policy import create_policy
    from easydict import EasyDict
    ns = {}
    exec(open(os.path.join(exp, "total_config.py"), encoding="utf-8").read(), ns)
    pcfg = EasyDict(ns["exp_config"]["policy"])
    for m in pcfg.get("import_names", []):
        importlib.import_module(m)
    pcfg.num_simulations = sims
    pcfg.cuda = device == "cuda"
    pcfg.device = device
    layout = ns["exp_config"]["env"].get("layout", "four_rooms")
    policy = create_policy(pcfg, model=None, enable_field=["learn", "collect", "eval"])
    sd = torch.load(ckpt, map_location=device, weights_only=False)
    policy.learn_mode.load_state_dict(sd)
    return policy, layout


@torch.no_grad()
def evaluate(policy, layout, max_steps=100, device="cpu"):
    """Un episodio per ogni cella di partenza, tutti in parallelo (batch)."""
    proto = GridWorld(layout, max_steps)
    starts = [c for c in proto.cells if c != proto.goal]
    envs = [GridWorld(layout, max_steps) for _ in starts]
    obs = [e.reset(start=s)[0] for e, s in zip(envs, starts)]
    done = np.zeros(len(envs), bool)
    success = np.zeros(len(envs), bool)
    steps = np.zeros(len(envs), int)
    policy.eval_mode.reset()
    t = 0
    while not done.all():
        ids = np.where(~done)[0]
        x = torch.as_tensor(np.stack([obs[i] for i in ids])).float().to(device)
        out = policy.eval_mode.forward(x, action_mask=[np.ones(4, "int8") for _ in ids],
                                       to_play=[-1] * len(ids), ready_env_id=ids,
                                       timestep=[t] * len(ids))
        for i in ids:
            o, r, d, tr, _ = envs[i].step(int(out[i]["action"]))
            obs[i] = o
            steps[i] += 1
            if d:
                success[i] = True
            if d or tr:
                done[i] = True
        t += 1
    opt = np.array([proto.shortest_path_len(s) for s in starts])
    ratio = steps[success] / np.maximum(opt[success], 1)
    return dict(success=float(success.mean()), n_episodes=len(starts),
                path_ratio=float(ratio.mean()) if success.any() else float("nan"))


def wilson(k, n, z=1.96):
    """IC 95% di Wilson per una proporzione (episodi aggregati su tutti i seed)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--sims", nargs="+", type=int, default=[8])
    p.add_argument("--out", default="results/final_eval")
    p.add_argument("--cuda", action="store_true")
    a = p.parse_args()
    device = "cuda" if a.cuda and torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for exp in sorted(a.runs):
        name = os.path.basename(os.path.normpath(exp))
        ck, it = last_ckpt(exp)
        if ck is None:
            print(f"[salto] {name}: nessun checkpoint")
            continue
        for s in a.sims:
            policy, layout = load_policy(exp, ck, s, device)
            r = evaluate(policy, layout, device=device)
            row = dict(run=name, condition=re.sub(r"_seed\d+$", "", name), train_iter=it, sims=s, **r)
            rows.append(row)
            print(json.dumps(row), flush=True)
    json.dump(rows, open(os.path.join(a.out, "final_eval.json"), "w"), indent=1)

    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        agg[r["condition"]][r["sims"]].append(r)
    sims = sorted({r["sims"] for r in rows})
    lines = ["| condizione | seed | " + " | ".join(f"successo B={s}" for s in sims) +
             f" | IC95 aggregato B={sims[-1]} | path ratio B={sims[-1]} |", "|---|---|" + "---|" * (len(sims) + 2)]
    for c in sorted(agg):
        cells = []
        for s in sims:
            v = [r["success"] for r in agg[c][s]]
            cells.append(f"{np.mean(v):.2f} ± {np.std(v):.2f}" if v else "-")
        pr = [r["path_ratio"] for r in agg[c][sims[-1]]]
        n = len(agg[c][sims[0]])
        k = sum(round(r["success"] * r["n_episodes"]) for r in agg[c][sims[-1]])
        tot = sum(r["n_episodes"] for r in agg[c][sims[-1]])
        lo, hi = wilson(k, tot)
        lines.append(f"| {c} | {n} | " + " | ".join(cells) + f" | [{lo:.2f}, {hi:.2f}] | {np.nanmean(pr):.2f} |")
    lines.append("\nsuccesso = media ± std sui seed (un episodio da ogni cella libera); "
                 "IC95 = Wilson sugli episodi di tutti i seed (ignora la varianza fra seed, va letto insieme alla std).")
    md = "\n".join(lines)
    open(os.path.join(a.out, "final_eval.md"), "w", encoding="utf-8").write(md + "\n")
    print("\n" + md)


if __name__ == "__main__":
    main()
