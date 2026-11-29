"""Gumbel MuZero minimale in PyTorch puro (senza LightZero): utile per leggere/modificare
la search (hook `root_logit_bias` per il prior topologico del passo 4) e per test rapidi.
    python scripts/train_minimal.py --layout four_rooms --sims 8 --steps 20000
Salva il replay come npz per scripts/analyze_minimal.py-like analisi."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from topozero.agent.muzero import Config, Trainer  # noqa: E402
from topozero.envs.gridworld import GridWorld  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--layout", default="four_rooms")
p.add_argument("--sims", type=int, default=8)
p.add_argument("--steps", type=int, default=20000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--consistency", type=float, default=2.0)
p.add_argument("--out", default="results/minimal")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
env = GridWorld(a.layout, seed=a.seed)
cfg = Config(layout=a.layout, seed=a.seed, total_steps=a.steps, num_simulations=a.sims,
             consistency_weight=a.consistency, out_dir=a.out)


def snapshot(tr):
    P, A, Q, I, J = tr.replay.transitions()
    np.savez(os.path.join(a.out, f"snapshot_{tr.steps}.npz"), I=I, J=J, A=A,
             Z=tr.all_cell_latents())


tr = Trainer(cfg, env)
log = tr.train(callback=snapshot)
json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
