"""Sanity check dello slow loop senza agente: replay da random walk, grafo tabulare,
PH H0/H1, gate vs porte vere su tutti i layout.  python scripts/sanity_random_walk.py"""
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from topozero.envs.gridworld import LAYOUTS, GridWorld  # noqa: E402
from topozero.topology.metrics import gate_cells_from_transitions, gate_f1, region_purity  # noqa: E402
from topozero.topology.persistence import analyze_graph  # noqa: E402
from topozero.topology.replay_graph import tabular_graph  # noqa: E402


def random_walk(env, episodes, seed):
    rng = np.random.default_rng(seed)
    I, J = [], []
    for _ in range(episodes):
        _, info = env.reset()
        i = env.cell_id[info["pos"]]
        for _ in range(env.max_steps):
            _, _, d, _, info = env.step(rng.integers(4))
            j = env.cell_id[info["pos"]]
            I.append(i); J.append(j); i = j
            if d:
                break
    return np.array(I), np.array(J)


rows = []
for lay in LAYOUTS:
    for episodes in [10, 50, 200]:
        for seed in range(5):
            env = GridWorld(lay, seed=seed)
            I, J = random_walk(env, episodes, seed)
            G = tabular_graph(I, J, env.n_cells)
            r = analyze_graph(G)
            g = gate_f1(gate_cells_from_transitions(r, G, I, J, env.n_cells), env)
            rows.append(dict(layout=lay, episodes=episodes, seed=seed, transitions=len(I),
                             coverage=G.n / env.n_cells, beta0=r.beta0_persistent,
                             beta1=r.beta1_persistent, beta1_q=r.beta1_quotient,
                             true_betti=env.true_betti, n_doors=len(env.doors),
                             gate_f1=float(g["f1"]), purity=float(region_purity(r, G, env)),
                             t_ph=r.t_ph))
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
json.dump(rows, open(os.path.join(ROOT, "results", "sanity_random_walk.json"), "w"), indent=1)
print(f"{'layout':11s} {'ep':>4s} {'cov':>5s} {'b0(rooms)':>9s} {'b1':>4s} {'gateF1':>6s} {'purity':>6s} {'tPH ms':>6s}")
for lay in LAYOUTS:
    for ep in [10, 50, 200]:
        R = [r for r in rows if r["layout"] == lay and r["episodes"] == ep]
        m = lambda k: np.mean([r[k] for r in R])
        b0 = "/".join(str(r["beta0"]) for r in R)
        b1 = "/".join(str(r["beta1"]) for r in R)
        print(f"{lay:11s} {ep:4d} {m('coverage'):5.2f} {b0:>9s} {b1:>9s} {m('gate_f1'):6.2f} {m('purity'):6.2f} {1000*m('t_ph'):6.1f}"
              f"   (vero: b1={R[0]['true_betti'][1]}, porte={R[0]['n_doors']})")
