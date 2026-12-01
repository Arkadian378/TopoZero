"""Diagnosi: perche' piu' simulazioni (B=16) fanno peggio di B=4?

Tre misure sull'ultimo checkpoint di ogni run:

  A. world model a k passi (k = 1..K, training con unroll 5): sequenze di azioni casuali
     da ogni cella, confronto fra latente immaginato g^k(h(o), a_1..a_k) e cella vera.
       - acc  : la cella piu' vicina (coseno sulla proiezione SSL) e' quella vera
       - vMAE : |v(g^k) - v(h(o_vera))|   (deriva del valore dovuta al modello)
       - v*MAE: |v(g^k) - V*(cella vera)|  con V* = gamma^(d-1), d = cammino minimo
       - rew  : reward predetto medio quando si entra nel goal / quando no
  B. qualita' della decisione alla radice, da ogni cella, per ogni budget B:
       frazione di azioni ottime (che accorciano il cammino minimo) per
       prior (argmax policy), Q a 1 passo del modello (r + gamma v(g(h,a))) e search a B.
  C. episodi da ogni cella per ogni B e tipo di fallimento negli ultimi 20 passi:
       muro (1 cella), oscillazione (2 celle), ciclo (3+ celle).

    python -W ignore scripts/diagnose_search.py --runs lightzero/data_lz/four_rooms_gmz_ns8_ssl2.0_explore*_seed? \
        --sims 4 8 16 32 --out results/diagnose --cuda
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from eval_final import last_ckpt, load_policy  # noqa: E402
from topozero.envs.gridworld import ACTIONS, GridWorld  # noqa: E402


def env_tables(layout, discount):
    env = GridWorld(layout)
    cells = list(env.cells)
    d = np.array([0 if c == env.goal else env.shortest_path_len(c) for c in cells])
    vstar = np.where(d > 0, discount ** (np.maximum(d, 1) - 1), 0.0)

    def nxt(c, a):
        p = (c[0] + ACTIONS[a][0], c[1] + ACTIONS[a][1])
        return p if p in env.cell_id else c
    return env, cells, d, vstar, nxt


def scalar(handle, x):
    return handle(x).detach().cpu().numpy().reshape(-1)


@torch.no_grad()
def model_kstep(policy, layout, K, n_seq, discount, device, seed=0):
    env, cells, d, vstar, nxt = env_tables(layout, discount)
    m = policy._model.eval()
    vh = policy.value_inverse_scalar_transform_handle
    rh = policy.reward_inverse_scalar_transform_handle
    obs_all = torch.as_tensor(np.stack([env.obs(c) for c in cells])).float().to(device)
    z_all = m._representation(obs_all)
    tgt = torch.nn.functional.normalize(m.project(z_all, with_grad=False), dim=-1)
    v_true_lat = scalar(vh, m._prediction(z_all)[1])           # v(h(o)) per ogni cella

    rng = np.random.default_rng(seed)
    starts = [i for i, c in enumerate(cells) if c != env.goal]
    S = np.repeat(starts, n_seq)
    A = rng.integers(0, 4, size=(len(S), K))
    true = np.zeros((len(S), K), int)
    valid = np.zeros((len(S), K), bool)
    rtrue = np.zeros((len(S), K))
    for n, s in enumerate(S):
        c, alive = cells[s], True
        for k in range(K):
            if not alive:
                break
            c = nxt(c, A[n, k])
            true[n, k], valid[n, k] = env.cell_id[c], True
            if c == env.goal:
                rtrue[n, k], alive = 1.0, False

    z = z_all[torch.as_tensor(S, device=device)]
    out = []
    for k in range(K):
        z, r = m._dynamics(z, torch.as_tensor(A[:, k], device=device))
        v = scalar(vh, m._prediction(z)[1])
        r = scalar(rh, r)
        pr = torch.nn.functional.normalize(m.project(z, with_grad=True), dim=-1)
        pred = (pr @ tgt.T).argmax(1).cpu().numpy()
        ok = valid[:, k]
        t = true[ok, k]
        nong = ok & (rtrue[:, k] == 0)
        out.append(dict(
            k=k + 1,
            acc=float(np.mean(pred[ok] == t)),
            vMAE=float(np.mean(np.abs(v[nong] - v_true_lat[true[nong, k]]))),
            vstarMAE=float(np.mean(np.abs(v[nong] - vstar[true[nong, k]]))),
            vstar_spearman=float(spearmanr(v[nong], vstar[true[nong, k]])[0]),
            rew_goal=float(r[ok & (rtrue[:, k] == 1)].mean()) if (ok & (rtrue[:, k] == 1)).any() else float("nan"),
            rew_nongoal=float(r[nong].mean()),
        ))
    v0 = [i for i, c in enumerate(cells) if c != env.goal]
    base = dict(vMAE_h=float(np.mean(np.abs(v_true_lat[v0] - vstar[v0]))))  # errore della value net sul vero
    return out, base


@torch.no_grad()
def root_decisions(policy, layout, sims_list, discount, device):
    """Frazione di azioni ottime alla radice: prior, Q a 1 passo, search a B."""
    env, cells, d, vstar, nxt = env_tables(layout, discount)
    m = policy._model.eval()
    vh, rh = policy.value_inverse_scalar_transform_handle, policy.reward_inverse_scalar_transform_handle
    idx = [i for i, c in enumerate(cells) if c != env.goal]
    opt = np.zeros((len(idx), 4), bool)
    for j, i in enumerate(idx):
        for a in range(4):
            opt[j, a] = d[env.cell_id[nxt(cells[i], a)]] == d[i] - 1
    obs = torch.as_tensor(np.stack([env.obs(cells[i]) for i in idx])).float().to(device)
    z = m._representation(obs)
    prior = m._prediction(z)[0].cpu().numpy().argmax(1)
    q = np.zeros((len(idx), 4))
    for a in range(4):
        z2, r = m._dynamics(z, torch.full((len(idx),), a, device=device))
        q[:, a] = scalar(rh, r) + discount * scalar(vh, m._prediction(z2)[1])
    rows = dict(prior=float(opt[np.arange(len(idx)), prior].mean()),
                q1=float(opt[np.arange(len(idx)), q.argmax(1)].mean()))
    return rows, (idx, opt, prior, obs)


@torch.no_grad()
def search_at(policy, roots_info, B, device):
    idx, opt, prior, obs = roots_info
    policy.eval_mode.reset()
    ids = np.arange(len(idx))
    out = policy.eval_mode.forward(obs, action_mask=[np.ones(4, "int8")] * len(ids),
                                   to_play=[-1] * len(ids), ready_env_id=ids, timestep=[0] * len(ids))
    act = np.array([out[i]["action"] for i in ids])
    over = act != prior
    return dict(search=float(opt[ids, act].mean()),
                override=float(over.mean()),
                override_good=float(opt[ids[over], act[over]].mean()) if over.any() else float("nan"),
                override_bad_prior_good=float((over & opt[ids, prior] & ~opt[ids, act]).mean()))


@torch.no_grad()
def episodes(policy, layout, device, max_steps=100, tail=20):
    proto = GridWorld(layout, max_steps)
    starts = [c for c in proto.cells if c != proto.goal]
    envs = [GridWorld(layout, max_steps) for _ in starts]
    obs = [e.reset(start=s)[0] for e, s in zip(envs, starts)]
    traj = [[s] for s in starts]
    done = np.zeros(len(envs), bool)
    succ = np.zeros(len(envs), bool)
    policy.eval_mode.reset()
    t = 0
    while not done.all():
        ids = np.where(~done)[0]
        x = torch.as_tensor(np.stack([obs[i] for i in ids])).float().to(device)
        out = policy.eval_mode.forward(x, action_mask=[np.ones(4, "int8")] * len(ids),
                                       to_play=[-1] * len(ids), ready_env_id=ids, timestep=[t] * len(ids))
        for i in ids:
            o, r, dn, tr, info = envs[i].step(int(out[i]["action"]))
            obs[i] = o
            traj[i].append(info["pos"])
            if dn:
                succ[i] = True
            if dn or tr:
                done[i] = True
        t += 1
    kinds = defaultdict(int)
    for i in np.where(~succ)[0]:
        n = len(set(traj[i][-tail:]))
        kinds["muro" if n == 1 else "oscillazione" if n == 2 else "ciclo"] += 1
    nf = max(int((~succ).sum()), 1)
    return dict(success=float(succ.mean()), **{f"fail_{k}": kinds[k] / nf for k in ["muro", "oscillazione", "ciclo"]})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--sims", nargs="+", type=int, default=[4, 8, 16, 32])
    p.add_argument("--K", type=int, default=10, help="passi di unroll del modello (training: 5)")
    p.add_argument("--n_seq", type=int, default=16, help="sequenze casuali per cella")
    p.add_argument("--no_episodes", action="store_true", help="salta la parte C (la piu' lenta)")
    p.add_argument("--out", default="results/diagnose")
    p.add_argument("--cuda", action="store_true")
    a = p.parse_args()
    device = "cuda" if a.cuda and torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    res = []
    for exp in sorted(a.runs):
        name = os.path.basename(os.path.normpath(exp))
        ck, it = last_ckpt(exp)
        if ck is None:
            print(f"[salto] {name}: nessun checkpoint")
            continue
        policy, layout = load_policy(exp, ck, a.sims[0], device)
        disc = policy._cfg.discount_factor
        ks, base = model_kstep(policy, layout, a.K, a.n_seq, disc, device)
        root, info = root_decisions(policy, layout, a.sims, disc, device)
        r = dict(run=name, condition=re.sub(r"_seed\d+$", "", name), train_iter=it,
                 kstep=ks, base=base, root=root, search={}, episodes={})
        for B in a.sims:
            pol, _ = load_policy(exp, ck, B, device)
            r["search"][B] = search_at(pol, info, B, device)
            if not a.no_episodes:
                r["episodes"][B] = episodes(pol, layout, device)
            print(name, B, r["search"][B], r["episodes"].get(B), flush=True)
        res.append(r)
    json.dump(res, open(os.path.join(a.out, "diagnose.json"), "w"), indent=1)

    cond = defaultdict(list)
    for r in res:
        cond[r["condition"]].append(r)
    ms = lambda x: f"{np.nanmean(x):.2f} ± {np.nanstd(x):.2f}"
    L = ["## A. World model a k passi (training: unroll 5)\n",
         "| condizione | k | acc. stato | |v(g^k) - v(h(o))| | |v(g^k) - V*| | Spearman v vs V* | r predetto (goal / non goal) |",
         "|---|---|---|---|---|---|---|"]
    for c, rs in sorted(cond.items()):
        for k in range(a.K):
            g = lambda key: [r["kstep"][k][key] for r in rs]
            L.append(f"| {c} | {k + 1} | {ms(g('acc'))} | {ms(g('vMAE'))} | {ms(g('vstarMAE'))} | "
                     f"{ms(g('vstar_spearman'))} | {np.nanmean(g('rew_goal')):.2f} / {np.nanmean(g('rew_nongoal')):.3f} |")
        L.append(f"| {c} | rif. | value net su stato vero: |v(h(o)) - V*| = {ms([r['base']['vMAE_h'] for r in rs])} | | | | |")
    L += ["\n## B. Azioni ottime alla radice (da ogni cella)\n",
          "| condizione | prior | Q 1 passo | " + " | ".join(f"search B={B}" for B in a.sims) +
          f" | override B={a.sims[-1]} | override che rompe un prior ottimo B={a.sims[-1]} |",
          "|---|---|---|" + "---|" * (len(a.sims) + 2)]
    for c, rs in sorted(cond.items()):
        L.append(f"| {c} | {ms([r['root']['prior'] for r in rs])} | {ms([r['root']['q1'] for r in rs])} | " +
                 " | ".join(ms([r["search"][B]["search"] for r in rs]) for B in a.sims) +
                 f" | {ms([r['search'][a.sims[-1]]['override'] for r in rs])} | "
                 f"{ms([r['search'][a.sims[-1]]['override_bad_prior_good'] for r in rs])} |")
    if not a.no_episodes:
        L += ["\n## C. Episodi da ogni cella: successo e tipo di fallimento (quota sui fallimenti)\n",
              "| condizione | B | successo | muro | oscillazione | ciclo |", "|---|---|---|---|---|---|"]
        for c, rs in sorted(cond.items()):
            for B in a.sims:
                g = lambda key: [r["episodes"][B][key] for r in rs]
                L.append(f"| {c} | {B} | {ms(g('success'))} | {ms(g('fail_muro'))} | "
                         f"{ms(g('fail_oscillazione'))} | {ms(g('fail_ciclo'))} |")
    md = "\n".join(L)
    open(os.path.join(a.out, "diagnose.md"), "w", encoding="utf-8").write(md + "\n")
    print("\n" + md)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for ci, (c, rs) in enumerate(sorted(cond.items())):
        col, lab = f"C{ci}", c.split("explore")[-1].strip("_") or "base"
        ks = np.arange(1, a.K + 1)
        for j, key in enumerate(["acc", "vMAE"]):
            y = np.array([[r["kstep"][k][key] for k in range(a.K)] for r in rs])
            ax[j].errorbar(ks, y.mean(0), y.std(0), color=col, label=lab, capsize=2)
        y = np.array([[r["search"][B]["search"] for B in a.sims] for r in rs])
        ax[2].errorbar(a.sims, y.mean(0), y.std(0), color=col, label=lab, capsize=2)
        ax[2].axhline(np.mean([r["root"]["prior"] for r in rs]), color=col, ls=":")
    for x in ax[:2]:
        x.axvline(5, color="gray", ls="--", lw=.8)
        x.set_xlabel("k (passi di unroll)")
    ax[0].set_title("accuratezza stato a k passi"); ax[1].set_title("|v(g^k) - v(h(o))|")
    ax[2].set_title("azioni ottime alla radice (puntini = prior)"); ax[2].set_xscale("log", base=2)
    ax[2].set_xlabel("B (simulazioni)"); ax[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "diagnose.png"), dpi=110)
    print(f"\nFigura: {a.out}/diagnose.png")


if __name__ == "__main__":
    main()
