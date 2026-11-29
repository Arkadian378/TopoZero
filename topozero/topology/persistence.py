"""Slow loop, parte 2: persistent homology sul grafo di reachability.

Due filtrazioni, ciascuna per una domanda diversa:

(F1) Edge filtration per DIFFUSION DISTANCE  ->  H0  ->  stanze e gate.
     Vertici a 0, arco (i,j) del replay graph entra a d_t(i,j), la diffusion
     distance dopo t passi di random walk sul grafo (binario: riflette
     l'ambiente, non la policy di raccolta). Dentro una stanza i profili di
     diffusione di celle adiacenti coincidono; attraverso una porta no.
     Le barre H0 persistenti = regioni (stanze); gli archi che collegano regioni
     diverse a scala tau* = gate. I gate che chiudono un ciclo nel quotient non
     uccidono una barra H0 ma fanno nascere una classe H1 essenziale: per questo
     i gate si leggono dal taglio fra regioni, non solo dalle death edge.

(F2) Vietoris-Rips sulla metrica geodetica (hop) del grafo  ->  H1  ->
     classi di percorso intorno agli ostacoli. I quadrati della griglia
     muoiono a 1 hop (rumore); un anello intorno a un muro persiste.

Controllo (C) Rips sul latente euclideo grezzo: la configurazione che il
     report sconsiglia, perche' il latente MuZero e' value-equivalent e non
     geometricamente fedele.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from ripser import ripser


# ---------------------------------------------------------------------------
class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.p[rb] = ra
        return True


def h0_edge_filtration(n, edges, values):
    """H0 di un 1-complesso filtrato (vertici a 0). Restituisce barre (0, death),
    death edge di ciascuna barra, e gli archi che creano cicli (nascite H1)."""
    order = np.argsort(values, kind="stable")
    uf = UnionFind(n)
    bars, death_edges, cycle_edges = [], [], []
    for e in order:
        i, j = edges[e]
        if uf.union(i, j):
            bars.append(values[e]); death_edges.append(e)
        else:
            cycle_edges.append(e)
    return np.array(bars), np.array(death_edges, int), np.array(cycle_edges, int)


def diffusion_distance(A, t=8):
    """d_t(i,j) = || (P^t_i - P^t_j) / sqrt(pi) ||, random walk lazy su A."""
    deg = A.sum(1)
    deg[deg == 0] = 1
    P = 0.5 * (np.eye(len(A)) + A / deg[:, None])
    Pt = np.linalg.matrix_power(P, t)
    pi = deg / deg.sum()
    Y = Pt / np.sqrt(pi)[None]
    return Y


def components_at(n, edges, values, tau):
    uf = UnionFind(n)
    for (i, j), v in zip(edges, values):
        if v <= tau:
            uf.union(i, j)
    roots = np.array([uf.find(i) for i in range(n)])
    _, lab = np.unique(roots, return_inverse=True)
    return lab


def select_scale(bars, gap_min=1.5, ref=None, sig=2.0):
    """tau* nel gap relativo piu' largo fra le death H0 (ordinate decrescenti).
    Se nessun gap supera gap_min la struttura e' una sola regione (beta0=1).
    Restituisce (tau, numero di barre persistenti)."""
    d = np.sort(bars[bars > 0])[::-1]
    if len(d) < 2:
        return float("inf"), 0
    half = max(1, len(d) // 2)
    ratio = d[:half] / np.maximum(d[1:half + 1], 1e-12)
    if ref is not None:  # barra significativa solo se >> arco tipico
        ratio[d[:half] < sig * ref] = 0
    i = int(np.argmax(ratio))
    if ratio[i] < gap_min:
        return float("inf"), 0
    return float(np.sqrt(d[i] * d[i + 1])), i + 1


@dataclass
class TopoResult:
    n_nodes: int
    n_edges: int
    beta0_persistent: int        # numero di regioni (stanze) a tau*
    beta1_persistent: int        # classi H1 persistenti (Rips geodetico)
    beta1_quotient: int          # rango ciclico del quotient graph regioni/gate
    gates: list                  # lista di gate: ciascuno = lista di id nodo (coppie di archi)
    gate_pairs: list             # coppie di regioni connesse da ciascun gate
    labels: np.ndarray           # regione di ciascun nodo (-1 = nodo-porta)
    h0_bars: np.ndarray
    h1_bars: np.ndarray
    tau: float
    t_ph: float                  # secondi per (F1)+(F2)
    n_components: int = 1        # componenti connesse del replay graph (H0 essenziale)
    lcc_frac: float = 1.0


def analyze_graph(G, t_diff=None, gap_min=1.5, h1_min_persistence=2.5, min_count=1,
                  min_region_frac=0.05):
    """t_diff=None -> n/2: il random walk deve mescolarsi dentro una regione ma non
    attraversare un gate; e' il principale iperparametro di scala del metodo."""
    t0 = time.time()
    # H0 essenziale (componenti mai collegate nel replay) = lacune di copertura,
    # non stanze: l'analisi gira sulla componente connessa piu' grande (LCC).
    from scipy.sparse.csgraph import connected_components
    import scipy.sparse as sp
    full_n = G.n
    n_cc, cc = connected_components(sp.csr_matrix(G.adjacency(min_count)), directed=False)
    keep = np.where(cc == np.bincount(cc).argmax())[0]
    G_full, G = G, G.subgraph(keep)
    if t_diff is None:
        t_diff = max(8, G.n // 2)
    A = G.adjacency(min_count)
    E = G.edges(min_count)
    Y = diffusion_distance(A, t_diff)
    vals = np.linalg.norm(Y[E[:, 0]] - Y[E[:, 1]], axis=1)

    bars, death_e, cyc_e = h0_edge_filtration(G.n, E, vals)
    tau, n_pers = select_scale(bars, gap_min, ref=np.median(vals))
    lab0 = components_at(G.n, E, vals, tau)
    # regioni minuscole (< min_region_frac dei nodi) = celle-porta: diventano gate
    sizes = np.bincount(lab0)
    big = np.where(sizes >= max(2, min_region_frac * G.n))[0]
    lab = -np.ones(G.n, int)
    for k, b in enumerate(big):
        lab[lab0 == b] = k
    small = [r for r in range(len(sizes)) if r not in set(big)]
    groups = {}
    for (i, j) in E:                         # archi diretti fra regioni grandi
        if lab[i] >= 0 and lab[j] >= 0 and lab[i] != lab[j]:
            groups.setdefault(tuple(sorted((lab[i], lab[j]))), set()).update([i, j])
    for r in small:                          # regioni-porta fra regioni grandi
        nodes = set(np.where(lab0 == r)[0])
        nb = set()
        for (i, j) in E:
            if i in nodes and lab[j] >= 0: nb.add(lab[j])
            if j in nodes and lab[i] >= 0: nb.add(lab[i])
        nb = sorted(nb)
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                groups.setdefault((nb[a], nb[b]), set()).update(nodes)
        if len(nb) == 1:                     # vicolo cieco piccolo: riassorbilo
            lab[list(nodes)] = nb[0]
    gates, pairs = [], []
    for key, nodes in groups.items():
        gates.append(sorted(int(x) for x in nodes)); pairs.append(key)
    n_regions = len(big) if len(big) else 1
    lab[lab < 0] = -1  # nodi-porta: nessuna regione
    beta1_q = max(0, len(groups) - n_regions + 1) if n_regions > 1 else 0

    # (F2) Rips geodetico -> H1
    D = G.hop_distances(min_count)
    D[np.isinf(D)] = D[np.isfinite(D)].max() * 10
    dg = ripser(D, distance_matrix=True, maxdim=1)["dgms"]
    h1 = dg[1]
    pers = (h1[:, 1] - h1[:, 0]) if len(h1) else np.array([])
    beta1 = int((pers > h1_min_persistence).sum())
    # riporta etichette e gate sugli indici del grafo completo (-2 = fuori LCC)
    lab_full = -2 * np.ones(full_n, int)
    lab_full[keep] = lab
    gates = [[int(keep[k]) for k in g] for g in gates]
    return TopoResult(G.n, len(E), n_regions, beta1, beta1_q, gates, pairs, lab_full, bars, h1,
                      tau, time.time() - t0, n_cc, G.n / full_n)


def latent_rips_control(Z, gap_min=1.5, h1_rel=0.1):
    """Controllo: PH Rips direttamente sul latente euclideo (nessun grafo di replay).
    Stessa regola di scala (gap relativo H0) del metodo principale; H1 persistente se
    persistenza > h1_rel * diametro."""
    t0 = time.time()
    from scipy.spatial.distance import pdist, squareform
    D = squareform(pdist(Z))
    n = len(Z)
    iu = np.triu_indices(n, 1)
    E = np.stack(iu, 1)
    vals = D[iu]
    bars, death_e, _ = h0_edge_filtration(n, E, vals)
    nn = np.sort(D + np.eye(n) * 1e9, 1)[:, 0]
    tau, n_pers = select_scale(bars, gap_min, ref=np.median(nn))
    order = np.argsort(bars)[::-1][:n_pers]
    gates = [[int(x) for x in E[death_e[o]]] for o in order]
    dg = ripser(D, distance_matrix=True, maxdim=1)["dgms"]
    h1 = dg[1]
    pers = (h1[:, 1] - h1[:, 0]) if len(h1) else np.array([])
    return dict(beta0_persistent=n_pers + 1, beta1_persistent=int((pers > h1_rel * D.max()).sum()),
                gates=gates, h0_bars=bars, h1_bars=h1, t_ph=time.time() - t0)
