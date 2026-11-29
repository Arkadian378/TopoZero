"""Training loop Gumbel MuZero (+ consistency loss stile EfficientZero) su GridWorld.

Componenti EfficientZero V2 presenti: Gumbel search a basso budget, latent
consistency (SimSiam), value prefix sostituito da reward per-step (episodi corti).
Assenti (non necessari a questa scala): reanalyze, value target da search
(SVE), off-policy correction, action embedding continuo.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .gumbel_search import GumbelSearch
from .networks import MuZeroNet


@dataclass
class Config:
    layout: str = "four_rooms"
    seed: int = 0
    total_steps: int = 30_000
    max_episode_steps: int = 100
    num_simulations: int = 16
    discount: float = 0.97
    unroll: int = 5
    td_steps: int = 10
    batch_size: int = 128
    lr: float = 3e-3
    weight_decay: float = 1e-4
    train_ratio: float = 0.25          # gradient step per env step
    consistency_weight: float = 2.0    # 0 => Gumbel MuZero puro
    latent: int = 64
    hidden: int = 128
    topo_every: int = 5_000            # snapshot per lo slow loop topologico
    eval_every: int = 5_000
    out_dir: str = "results/run"
    extra: dict = field(default_factory=dict)


class Replay:
    def __init__(self):
        self.eps = []

    def add(self, ep):
        self.eps.append({k: np.asarray(v) for k, v in ep.items()})

    def transitions(self):
        """(pos_t, a_t, pos_t+1, obs_id_t, obs_id_t+1) per lo slow loop."""
        P, A, Q, I, J = [], [], [], [], []
        for e in self.eps:
            P.append(e["pos"][:-1]); Q.append(e["pos"][1:]); A.append(e["actions"])
            I.append(e["obs_id"][:-1]); J.append(e["obs_id"][1:])
        return (np.concatenate(P), np.concatenate(A), np.concatenate(Q),
                np.concatenate(I), np.concatenate(J))

    def sample(self, B, K, n, gamma, A, rng):
        lens = np.array([len(e["actions"]) for e in self.eps])
        p = lens / lens.sum()
        obs, acts, tv, tr, tp, mask, nobs = [], [], [], [], [], [], []
        for _ in range(B):
            e = self.eps[rng.choice(len(self.eps), p=p)]
            T = len(e["actions"])
            t = rng.integers(T)
            obs.append(e["obs"][t])
            a_seq, v_seq, r_seq, p_seq, m_seq, o_seq = [], [], [], [], [], []
            for k in range(K + 1):
                i = t + k
                if i < T:
                    # n-step value target
                    end = min(i + n, T)
                    z = sum(gamma ** (j - i) * e["rewards"][j] for j in range(i, end))
                    if end < T or not e["terminal"]:
                        boot = e["root_values"][end] if end < T else e["root_values"][T - 1]
                        z += gamma ** (end - i) * boot
                    v_seq.append(z); p_seq.append(e["policies"][i]); m_seq.append(1.0)
                else:
                    v_seq.append(0.0); p_seq.append(np.ones(A) / A); m_seq.append(0.0)
                if k < K:
                    a_seq.append(e["actions"][i] if i < T else rng.integers(A))
                    r_seq.append(e["rewards"][i] if i < T else 0.0)
                    o_seq.append(e["obs"][min(i + 1, T)])
            acts.append(a_seq); tv.append(v_seq); tr.append(r_seq); tp.append(p_seq)
            mask.append(m_seq); nobs.append(o_seq)
        f = lambda x, dt=torch.float32: torch.as_tensor(np.array(x), dtype=dt)
        return (f(obs), f(acts, torch.long), f(tv), f(tr), f(tp), f(mask), f(nobs))


class Trainer:
    def __init__(self, cfg: Config, env):
        self.cfg, self.env = cfg, env
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.net = MuZeroNet(env.obs_dim, env.num_actions, cfg.latent, cfg.hidden)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.search = GumbelSearch(self.net, env.num_actions, cfg.discount)
        self.replay = Replay()
        self.steps = 0
        self.log = []

    # ------------------------------------------------------------------
    def play_episode(self, num_sims, gumbel_scale=1.0, start=None, record=True):
        env = self.env
        o, info = env.reset(start)
        ep = dict(obs=[o], obs_id=[env.cell_id[info["pos"]]], pos=[info["pos"]],
                  actions=[], rewards=[], policies=[], root_values=[])
        done = trunc = False
        while not (done or trunc):
            out = self.search.run(o, num_sims, self.rng, gumbel_scale)
            o, r, done, trunc, info = env.step(out["action"])
            ep["actions"].append(out["action"]); ep["rewards"].append(r)
            ep["policies"].append(out["policy"]); ep["root_values"].append(out["value"])
            ep["obs"].append(o); ep["obs_id"].append(env.cell_id[info["pos"]]); ep["pos"].append(info["pos"])
        ep["terminal"] = done
        if record:
            self.replay.add(ep)
        return ep

    def update(self):
        c = self.cfg
        obs, acts, tv, tr, tp, mask, nobs = self.replay.sample(
            c.batch_size, c.unroll, c.td_steps, c.discount, self.env.num_actions, self.rng)
        net = self.net
        s = net.represent(obs)
        lv = lr_ = lp = lc = 0.0
        with torch.no_grad():
            target_proj = net.proj(net.represent(nobs.reshape(-1, nobs.shape[-1]))).reshape(
                nobs.shape[0], nobs.shape[1], -1)
        for k in range(c.unroll + 1):
            logits, v = net.predict(s)
            m = mask[:, k]
            lv = lv + (m * (v - tv[:, k]) ** 2).mean()
            lp = lp + (m * -(tp[:, k] * F.log_softmax(logits, -1)).sum(-1)).mean()
            if k < c.unroll:
                s, r = net.dynamics(s, acts[:, k])
                lr_ = lr_ + ((r - tr[:, k]) ** 2).mean()
                if c.consistency_weight > 0:
                    pred = net.pred_head(net.proj(s))
                    cos = F.cosine_similarity(pred, target_proj[:, k], dim=-1)
                    lc = lc - (mask[:, k] * cos).mean()
                s.register_hook(lambda g: g * 0.5)  # gradient scaling come in MuZero
        loss = (lv + lr_ + lp + c.consistency_weight * lc) / (c.unroll + 1)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        self.opt.step()
        f = lambda x: float(x.detach()) if torch.is_tensor(x) else float(x)
        return dict(loss=f(loss), v=f(lv), r=f(lr_), p=f(lp), c=f(lc))

    # ------------------------------------------------------------------
    def evaluate(self, num_sims, n_starts=40, seed=123):
        env = self.env
        rng = np.random.default_rng(seed)
        starts = [env.cells[i] for i in rng.choice(env.n_cells, n_starts, replace=True)
                  if env.cells[i] != env.goal]
        succ, ratio = [], []
        for st in starts:
            ep = self.play_episode(num_sims, gumbel_scale=0.0, start=st, record=False)
            ok = bool(ep["terminal"])
            succ.append(ok)
            if ok:
                ratio.append(len(ep["actions"]) / max(1, env.shortest_path_len(st)))
        return dict(success=float(np.mean(succ)),
                    path_ratio=float(np.mean(ratio)) if ratio else float("nan"))

    @torch.no_grad()
    def all_cell_latents(self):
        obs = torch.as_tensor(np.stack([self.env.obs(c) for c in self.env.cells]))
        return self.net.represent(obs).numpy()

    def train(self, callback=None):
        c = self.cfg
        next_topo, next_eval = c.topo_every, c.eval_every
        debt = 0.0
        t0 = time.time()
        while self.steps < c.total_steps:
            ep = self.play_episode(c.num_simulations)
            T = len(ep["actions"])
            self.steps += T
            debt += c.train_ratio * T
            stats = None
            while debt >= 1 and len(self.replay.eps) >= 4:
                stats = self.update()
                debt -= 1
            if self.steps >= next_eval:
                ev = self.evaluate(c.num_simulations)
                row = dict(steps=self.steps, wall=time.time() - t0, **ev, **(stats or {}))
                self.log.append(row)
                print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
                next_eval += c.eval_every
            if callback and self.steps >= next_topo:
                callback(self)
                next_topo += c.topo_every
        return self.log
