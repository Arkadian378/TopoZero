"""Slow loop offline su un run LightZero: per ogni checkpoint costruisce il grafo
di reachability dal replay (transizioni raccolte fino a quel momento), calcola
H0/H1 e confronta gate trovati con le porte vere.

    python scripts/analyze_lightzero.py lightzero/data_lz/four_rooms_gmz_ns8_ssl2.0_seed0 \
        --layout four_rooms --out results/lz_four_rooms_ns8

Tre pipeline:
  tabular   grafo sugli stati osservati (oracolo dell'identita' di stato)
  imagined  grafo dai rollout immaginati a 1 passo del world model (g + proiezione SSL)
  replay+imagined  unione dei due (il grafo di reachability "replay + rollout immaginati")
  landmark  landmark FPS nel latente del TARGET encoder + archi di transizione  <- metodo
  latent    Rips euclideo sul latente grezzo (controllo che il report sconsiglia)
"""
import argparse
import glob
import inspect
import json
import os
import re
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from topozero.envs.gridworld import ACTIONS, GridWorld  # noqa: E402
from topozero.topology.metrics import gate_cells_from_transitions, gate_f1, region_purity  # noqa: E402
from topozero.topology.persistence import analyze_graph, latent_rips_control  # noqa: E402
from topozero.topology.replay_graph import landmark_graph, tabular_graph  # noqa: E402


def load_model(exp):
    from lzero.model.muzero_model_mlp import MuZeroModelMLP
    ns = {}
    exec(open(os.path.join(exp, "total_config.py"), encoding="utf-8").read().split("create_config")[0], ns)
    mcfg = ns["exp_config"]["policy"]["model"]
    sig = inspect.signature(MuZeroModelMLP.__init__).parameters
    model = MuZeroModelMLP(**{k: v for k, v in mcfg.items() if k in sig})
    return model


def load_transitions(exp, env, until=None):
    rows = [np.load(f) for f in glob.glob(os.path.join(exp, "transitions", "collect_*.npy"))]
    T = np.concatenate([r for r in rows if len(r)])
    if until is not None:
        T = T[T[:, 6] <= until]
    cid = lambda r, c: np.array([env.cell_id[(int(a), int(b))] for a, b in zip(r, c)])
    return cid(T[:, 0], T[:, 1]), cid(T[:, 3], T[:, 4]), len(T)


@torch.no_grad()
def cell_latents(model, env):
    model.eval()
    obs = torch.as_tensor(np.stack([env.obs(c) for c in env.cells]))
    return model._representation(obs).numpy() if hasattr(model, "_representation") else \
        model.representation_network(obs).numpy()


def geodesic_matrix(env):
    from collections import deque
    D = np.full((env.n_cells, env.n_cells), np.inf)
    for s in env.cells:
        i = env.cell_id[s]; D[i, i] = 0; q = deque([s])
        while q:
            c = q.popleft()
            for d in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                n = (c[0] + d[0], c[1] + d[1])
                if n in env.cell_id and np.isinf(D[i, env.cell_id[n]]):
                    D[i, env.cell_id[n]] = D[i, env.cell_id[c]] + 1; q.append(n)
    return D


@torch.no_grad()
def imagined_transitions(model, env, visited):
    """Rollout immaginati a 1 passo: per ogni stato visitato e ogni azione,
    s' = g(h(o), a); lo stato successivo e' il visitato con proiezione SSL piu' vicina
    (coseno fra project(s', grad) e project(h(o'), no-grad), come nella loss EfficientZero).
    Restituisce (I, J) immaginati e l'accuratezza next-state contro l'ambiente vero."""
    model.eval()
    obs = torch.as_tensor(np.stack([env.obs(env.cells[c]) for c in visited]))
    z = model._representation(obs)
    tgt = torch.nn.functional.normalize(model.project(z, with_grad=False), dim=-1)
    I, J, ok = [], [], []
    for a in range(env.num_actions):
        s2, _ = model._dynamics(z, torch.full((len(visited),), a))
        pr = torch.nn.functional.normalize(model.project(s2, with_grad=True), dim=-1)
        nxt = visited[(pr @ tgt.T).argmax(1).numpy()]
        for c, c2 in zip(visited, nxt):
            pos = env.cells[c]
            tp = (pos[0] + ACTIONS[a][0], pos[1] + ACTIONS[a][1])
            true_next = env.cell_id[tp] if tp in env.cell_id else c
            I.append(c); J.append(int(c2)); ok.append(int(c2) == true_next)
    return np.array(I), np.array(J), float(np.mean(ok))


def run_pipelines(env, I, J, Z, n_landmarks, model_online=None):
    out = {}
    if model_online is not None:
        vis = np.unique(np.concatenate([I, J]))
        Ii, Ji, acc = imagined_transitions(model_online, env, vis)
        Gi = tabular_graph(Ii, Ji, env.n_cells)
        ri = analyze_graph(Gi)
        out["imagined"] = dict(res=ri, G=Gi, gates=gate_cells_from_transitions(ri, Gi, Ii, Ji, env.n_cells),
                               next_state_acc=acc)
        Ih, Jh = np.concatenate([I, Ii]), np.concatenate([J, Ji])
        Gh = tabular_graph(Ih, Jh, env.n_cells)
        rh = analyze_graph(Gh)
        out["replay+imagined"] = dict(res=rh, G=Gh, gates=gate_cells_from_transitions(rh, Gh, Ih, Jh, env.n_cells))
    G = tabular_graph(I, J, env.n_cells)
    r = analyze_graph(G)
    out["tabular"] = dict(res=r, G=G, gates=gate_cells_from_transitions(r, G, I, J, env.n_cells))
    G2 = landmark_graph(Z, I, J, n_landmarks=n_landmarks)
    r2 = analyze_graph(G2)
    out["landmark"] = dict(res=r2, G=G2, gates=gate_cells_from_transitions(r2, G2, I, J, env.n_cells))
    vis = np.unique(np.concatenate([I, J]))
    c = latent_rips_control(Z[vis])
    c["gates"] = [[int(vis[x]) for x in g] for g in c["gates"]]
    out["latent"] = dict(res=c, gates=c["gates"])
    return out


def summarize(env, out, Z, Dgeo):
    row = {}
    for name, o in out.items():
        r = o["res"]
        g = gate_f1(o["gates"], env)
        get = (lambda k: r[k]) if isinstance(r, dict) else (lambda k: getattr(r, k))
        row[name] = dict(beta0=int(get("beta0_persistent")), beta1=int(get("beta1_persistent")),
                         gate_precision=round(g["precision"], 3), gate_recall=round(g["recall"], 3),
                         gate_f1=round(float(g["f1"]), 3), n_gates=g["n_pred"],
                         t_ph=round(get("t_ph"), 4))
        if name != "latent":
            row[name]["beta1_quotient"] = int(r.beta1_quotient)
            row[name]["region_purity"] = round(float(region_purity(r, o["G"], env)), 3)
            row[name]["n_nodes"] = int(r.n_nodes)
            row[name]["n_components"] = int(r.n_components)
            row[name]["lcc_frac"] = round(float(r.lcc_frac), 3)
        if "next_state_acc" in o:
            row[name]["next_state_acc"] = round(o["next_state_acc"], 3)
    iu = np.triu_indices(env.n_cells, 1)
    Dz = np.linalg.norm(Z[:, None] - Z[None], axis=-1)[iu]
    row["latent_vs_geodesic_spearman"] = round(float(spearmanr(Dz, Dgeo[iu]).statistic), 3)
    return row


def plot(env, out, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [k for k in ["tabular", "imagined", "replay+imagined", "landmark", "latent"] if k in out]
    fig, axs = plt.subplots(1, len(names), figsize=(4 * len(names), 4.2))
    cells = np.array(env.cells)
    for ax, name in zip(axs, names):
        img = np.full(env.grid.shape, np.nan)
        o = out[name]
        if name != "latent":
            r, G = o["res"], o["G"]
            for k, mem in enumerate(G.members):
                for c in mem:
                    img[tuple(cells[c])] = r.labels[k] if r.labels[k] > -2 else np.nan
        else:
            for c in range(env.n_cells):
                img[tuple(cells[c])] = 0
        ax.imshow(np.where(env.grid == "#", np.nan, img), cmap="tab10", vmin=-1, vmax=9)
        ax.imshow(np.where(env.grid == "#", 1.0, np.nan), cmap="Greys", vmin=0, vmax=1)
        for d in env.doors:
            ax.add_patch(plt.Rectangle((d[1] - .5, d[0] - .5), 1, 1, fill=False, ec="k", lw=2.5))
        for g in o["gates"]:
            pts = cells[np.array(g, int)]
            ax.scatter(pts[:, 1], pts[:, 0], marker="x", c="red", s=40)
        b0 = o["res"]["beta0_persistent"] if name == "latent" else o["res"].beta0_persistent
        b1 = o["res"]["beta1_persistent"] if name == "latent" else o["res"].beta1_persistent
        ax.set_title(f"{name}: b0={b0} b1={b1} gate={len(o['gates'])}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title + "  (riquadro nero = porta vera, x rossa = gate trovato)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("exp")
    p.add_argument("--layout", default="four_rooms")
    p.add_argument("--out", required=True)
    p.add_argument("--landmarks", type=int, default=48)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env = GridWorld(a.layout)
    Dgeo = geodesic_matrix(env)
    model = load_model(a.exp)
    model_online = load_model(a.exp)
    ckpts = sorted(glob.glob(os.path.join(a.exp, "ckpt", "iteration_*.pth.tar")),
                   key=lambda f: int(re.findall(r"iteration_(\d+)", f)[0]))
    rows = []
    for ck in ckpts:
        it = int(re.findall(r"iteration_(\d+)", ck)[0])
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(sd["target_model"])   # target encoder (lento), come da cap. 6.1
        model_online.load_state_dict(sd["model"])   # dynamics online per i rollout immaginati
        I, J, n = load_transitions(a.exp, env, until=os.path.getmtime(ck))
        if n < 200:
            continue
        Z = cell_latents(model, env)
        out = run_pipelines(env, I, J, Z, a.landmarks, model_online)
        row = dict(train_iter=it, env_steps=n, **summarize(env, out, Z, Dgeo))
        rows.append(row)
        print(json.dumps(row), flush=True)
        last = (out, it, n)
    json.dump(rows, open(os.path.join(a.out, "topology_over_training.json"), "w"), indent=1)
    out, it, n = last
    plot(env, out, os.path.join(a.out, "gates_final.png"),
         f"{a.layout}  iter {it}, {n} transizioni")


if __name__ == "__main__":
    main()
