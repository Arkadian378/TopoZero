"""Valutazione contro la ground truth dell'ambiente (usata SOLO qui)."""
import numpy as np


def gate_cells_from_transitions(res, G, obs_t, obs_t1, n_obs):
    """Celle di ciascun gate: celle dei nodi-porta (regione -1) + celle delle
    transizioni del replay che attraversano direttamente la coppia di regioni."""
    node_of = -np.ones(n_obs, int)
    for k, mem in enumerate(G.members):
        node_of[mem] = k
    valid = (node_of[obs_t] >= 0) & (node_of[obs_t1] >= 0)
    a, b = obs_t[valid], obs_t1[valid]
    ra, rb = res.labels[node_of[a]], res.labels[node_of[b]]
    out = []
    for nodes, pair in zip(res.gates, res.gate_pairs):
        cells = [c for k in nodes if res.labels[k] == -1 for c in G.members[k]]
        m = ((ra == pair[0]) & (rb == pair[1])) | ((ra == pair[1]) & (rb == pair[0]))
        cells += a[m].tolist() + b[m].tolist()
        out.append(sorted(set(cells)))
    return out


def gate_f1(pred_gates_cells, env, tol=1):
    """pred_gates_cells: lista di gate, ciascuno lista di id cella.
    Un gate e' corretto se almeno una cella e' a distanza Chebyshev <= tol da una porta vera.
    """
    doors = np.array(env.doors).reshape(-1, 2)
    cells = np.array(env.cells)
    if len(doors) == 0:
        return dict(precision=1.0 if not pred_gates_cells else 0.0, recall=1.0,
                    f1=1.0 if not pred_gates_cells else 0.0, n_pred=len(pred_gates_cells), n_true=0)
    hit_door = np.zeros(len(doors), bool)
    correct = 0
    for g in pred_gates_cells:
        pos = cells[np.array(g, int)]
        d = np.abs(pos[:, None, :] - doors[None]).max(-1)  # (|g|, n_doors)
        near = (d <= tol).any(0)
        if near.any():
            correct += 1
            hit_door |= near
    P = correct / len(pred_gates_cells) if pred_gates_cells else 0.0
    R = hit_door.mean()
    F = 2 * P * R / (P + R) if P + R else 0.0
    return dict(precision=P, recall=float(R), f1=F, n_pred=len(pred_gates_cells), n_true=len(doors))


def region_purity(res, G, env):
    """Quanto le regioni trovate coincidono con le stanze vere (NMI-like via purezza)."""
    room = true_rooms(env)
    lab_cell = {}
    for k, mem in enumerate(G.members):
        for c in mem:
            if res.labels[k] >= 0:
                lab_cell[c] = res.labels[k]
    pairs = [(lab_cell[c], room[c]) for c in lab_cell if room[c] >= 0]
    if not pairs:
        return float("nan")
    pairs = np.array(pairs)
    pur = 0
    for r in np.unique(pairs[:, 0]):
        sub = pairs[pairs[:, 0] == r, 1]
        pur += np.bincount(sub).max()
    return pur / len(pairs)


def true_rooms(env):
    """Stanza vera di ogni cella: componenti connesse rimuovendo le porte (porte = -1)."""
    from collections import deque
    room = -np.ones(env.n_cells, int)
    doors = set(map(tuple, env.doors))
    r = 0
    for c in env.cells:
        i = env.cell_id[c]
        if room[i] >= 0 or c in doors:
            continue
        q = deque([c]); room[i] = r
        while q:
            x = q.popleft()
            for d in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                n = (x[0] + d[0], x[1] + d[1])
                if n in env.cell_id and n not in doors and room[env.cell_id[n]] < 0:
                    room[env.cell_id[n]] = r; q.append(n)
        r += 1
    return room
