"""Gumbel MuZero search (Danihelka et al., ICLR 2022), versione Python leggibile.

Root:  Gumbel-Top-k + Sequential Halving sulle azioni considerate.
Nodi interni: selezione deterministica  argmax_a  pi'(a) - N(a) / (1 + sum N)
con  pi' = softmax(logits + sigma(completedQ)).
Target di policy alla root:  softmax(logits + sigma(completedQ)).

Il punto chiave per il progetto: con Gumbel il miglioramento della policy e'
garantito anche con pochissime simulazioni (es. 2-16), quindi il budget MCTS
lascia spazio al "slow loop" topologico.

Hook topologico (per il passo 4, non usato in baseline): `root_logit_bias`
viene sommato ai logits della root prima di Gumbel-Top-k, cosi' un prior
topologico (gate/classi di percorso) entra solo li', a costo O(A).
"""
import math

import numpy as np
import torch


class Node:
    __slots__ = ("s", "logits", "prior", "v_net", "reward", "children", "N", "W")

    def __init__(self, reward=0.0):
        self.reward = reward
        self.children = {}
        self.N = 0
        self.W = 0.0
        self.s = None

    @property
    def expanded(self):
        return self.s is not None

    def value(self):
        return self.W / self.N if self.N else 0.0


def _softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


class GumbelSearch:
    def __init__(self, net, num_actions, discount=0.97, c_visit=50.0, c_scale=0.1,
                 max_considered=16):
        self.net, self.A, self.gamma = net, num_actions, discount
        self.c_visit, self.c_scale, self.max_considered = c_visit, c_scale, max_considered

    # --- utility -----------------------------------------------------------
    def _expand(self, node, s, logits, v):
        node.s, node.logits, node.v_net = s, logits, float(v)
        node.prior = _softmax(logits)

    def _completed_q(self, node):
        N = np.array([node.children[a].N if a in node.children else 0 for a in range(self.A)])
        q = np.zeros(self.A)
        for a, ch in node.children.items():
            if ch.N:
                q[a] = ch.reward + self.gamma * ch.value()
        visited = N > 0
        sumN = N.sum()
        if visited.any():
            pv = node.prior[visited]
            v_mix = (node.v_net + sumN * (pv * q[visited]).sum() / pv.sum()) / (1 + sumN)
        else:
            v_mix = node.v_net
        q[~visited] = v_mix
        lo, hi = q.min(), q.max()
        qn = (q - lo) / (hi - lo) if hi - lo > 1e-8 else np.zeros_like(q)
        return qn, N

    def _sigma(self, qn, N):
        return (self.c_visit + N.max()) * self.c_scale * qn

    def _improved_policy(self, node):
        qn, N = self._completed_q(node)
        return _softmax(node.logits + self._sigma(qn, N))

    # --- simulazione -------------------------------------------------------
    def _simulate(self, root, first_action):
        path, node, a = [root], root, first_action
        while True:
            if a not in node.children:
                node.children[a] = Node()
            child = node.children[a]
            if not child.expanded:
                s = torch.as_tensor(node.s)[None]
                s2, r, p, v = self.net.recurrent_inference(s, torch.tensor([a]))
                child.reward = float(r[0])
                self._expand(child, s2[0].numpy(), p[0].numpy(), v[0])
                path.append(child)
                value = child.v_net
                break
            path.append(child)
            node = child
            pi = self._improved_policy(node)
            N = np.array([node.children[b].N if b in node.children else 0 for b in range(self.A)])
            a = int(np.argmax(pi - N / (1 + N.sum())))
        # backup
        for n in reversed(path):
            n.N += 1
            n.W += value
            value = n.reward + self.gamma * value

    # --- API ---------------------------------------------------------------
    def run(self, obs, num_simulations, rng, gumbel_scale=1.0, root_logit_bias=None):
        o = torch.as_tensor(obs)[None]
        s, p, v = self.net.initial_inference(o)
        root = Node()
        logits = p[0].numpy().astype(np.float64)
        if root_logit_bias is not None:
            logits = logits + root_logit_bias
        self._expand(root, s[0].numpy(), logits, v[0])

        g = gumbel_scale * rng.gumbel(size=self.A)
        m = min(self.max_considered, self.A, max(1, num_simulations))
        considered = list(np.argsort(-(g + logits))[:m])
        phases = max(1, math.ceil(math.log2(m))) if m > 1 else 1
        used = 0
        for ph in range(phases):
            if used >= num_simulations:
                break
            per = max(1, num_simulations // (phases * len(considered)))
            for a in considered:
                for _ in range(per):
                    if used >= num_simulations:
                        break
                    self._simulate(root, a)
                    used += 1
            qn, N = self._completed_q(root)
            score = g + logits + self._sigma(qn, N)
            considered = sorted(considered, key=lambda a: -score[a])[: max(1, len(considered) // 2)]
        while used < num_simulations:  # budget residuo all'azione migliore
            self._simulate(root, considered[0])
            used += 1

        qn, N = self._completed_q(root)
        score = g + logits + self._sigma(qn, N)
        action = int(max(considered, key=lambda a: score[a]))
        return dict(action=action, policy=self._improved_policy(root).astype(np.float32),
                    value=root.value() if root.N else root.v_net, latent=root.s)
