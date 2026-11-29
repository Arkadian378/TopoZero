"""Slow loop, parte 1: grafo di reachability dal replay buffer.

Due costruzioni:
  * tabular_graph   nodi = stati osservati (identita' dell'osservazione). E' il
                    "sanity check / oracolo" del report (cap. 8.2).
  * landmark_graph  nodi = landmark nel latente del target encoder (FPS),
                    archi = transizioni del replay fra landmark. Non usa mai la
                    posizione vera: e' la costruzione che scala a pixel.

In entrambi i casi la metrica viene dagli ARCHI DI TRANSIZIONE (reachability),
non dalla geometria del vettore latente: il latente serve solo a decidere
"quali stati sono lo stesso nodo".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path


@dataclass
class ReplayGraph:
    n: int
    W: np.ndarray                       # (n, n) conteggi simmetrici di transizione
    members: list = field(default_factory=list)   # node -> lista di id osservazione
    kind: str = "tabular"

    def adjacency(self, min_count=1, binary=True):
        A = (self.W >= min_count).astype(float) if binary else self.W.astype(float)
        np.fill_diagonal(A, 0)
        return A

    def hop_distances(self, min_count=1):
        A = self.adjacency(min_count)
        D = shortest_path(sp.csr_matrix(A), unweighted=True, directed=False)
        return D

    def subgraph(self, keep):
        keep = np.asarray(keep)
        return ReplayGraph(len(keep), self.W[np.ix_(keep, keep)], [self.members[k] for k in keep], self.kind)

    def edges(self, min_count=1):
        A = self.adjacency(min_count)
        i, j = np.nonzero(np.triu(A, 1))
        return np.stack([i, j], 1)


def tabular_graph(obs_t, obs_t1, n_obs):
    """obs_t, obs_t1: id interi degli stati (es. cella one-hot)."""
    visited = np.unique(np.concatenate([obs_t, obs_t1]))
    idx = -np.ones(n_obs, int)
    idx[visited] = np.arange(len(visited))
    W = np.zeros((len(visited), len(visited)))
    np.add.at(W, (idx[obs_t], idx[obs_t1]), 1)
    W = W + W.T
    return ReplayGraph(len(visited), W, [[int(v)] for v in visited], "tabular")


def farthest_point_sampling(X, k, seed=0):
    rng = np.random.default_rng(seed)
    sel = [int(rng.integers(len(X)))]
    d = np.linalg.norm(X - X[sel[0]], axis=1)
    for _ in range(1, min(k, len(X))):
        nxt = int(np.argmax(d))
        sel.append(nxt)
        d = np.minimum(d, np.linalg.norm(X - X[nxt], axis=1))
    return np.array(sel)


def landmark_graph(latents, obs_t, obs_t1, n_landmarks=48, seed=0):
    """latents: (n_obs, d) latente del target encoder per ogni osservazione distinta.

    Landmark con FPS (copertura uniforme del latente), assegnazione al landmark
    piu' vicino, archi = transizioni replay fra landmark diversi.
    """
    visited = np.unique(np.concatenate([obs_t, obs_t1]))
    X = latents[visited]
    L = farthest_point_sampling(X, n_landmarks, seed)
    assign_v = np.argmin(((X[:, None, :] - X[L][None]) ** 2).sum(-1), 1)
    assign = -np.ones(len(latents), int)
    assign[visited] = assign_v
    k = len(L)
    W = np.zeros((k, k))
    np.add.at(W, (assign[obs_t], assign[obs_t1]), 1)
    W = W + W.T
    members = [visited[assign_v == c].tolist() for c in range(k)]
    keep = [c for c in range(k) if members[c]]
    W = W[np.ix_(keep, keep)]
    return ReplayGraph(len(keep), W, [members[c] for c in keep], "landmark")
