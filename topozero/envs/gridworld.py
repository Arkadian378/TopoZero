"""Gridworld con topologia ground-truth nota (porte, beta0, beta1).

Legenda layout:  '#' muro, '.' libero, 'D' porta (libera, annotata come gate vero),
                 'G' goal (libero).  Lo start e' uniforme sulle celle libere (no goal).

L'osservazione e' one-hot della cella: MuZero deve comunque imparare h(o) -> s.
La posizione (riga, colonna) e' esposta in info['pos'] SOLO per la valutazione
(gate F1, mappe), mai usata dall'agente o dalla costruzione del grafo latente.
"""
from __future__ import annotations

import numpy as np

LAYOUTS = {
    # Sutton, Precup & Singh (1999): 4 stanze in anello -> beta0=1, beta1=1, 4 porte
    "four_rooms": dict(
        grid=[
            "#############",
            "#.....#.....#",
            "#.....#.....#",
            "#.....D.....#",
            "#.....#.....#",
            "#.....#.....#",
            "##D####.....#",
            "#.....###D###",
            "#.....#.....#",
            "#.....#.....#",
            "#.....D....G#",
            "#.....#.....#",
            "#############",
        ],
        betti=(1, 1),
    ),
    # 2 stanze, 1 porta -> beta0=1, beta1=0 (nessuna classe di percorso alternativa)
    "two_rooms": dict(
        grid=[
            "###########",
            "#....#....#",
            "#....#....#",
            "#....D....#",
            "#....#....#",
            "#....#...G#",
            "###########",
        ],
        betti=(1, 0),
    ),
    # stanza con pilastro centrale: beta1=1 ma nessuna porta (controllo negativo per i gate)
    "ring": dict(
        grid=[
            "###########",
            "#.........#",
            "#.........#",
            "#..#####..#",
            "#..#####..#",
            "#..#####..#",
            "#.........#",
            "#........G#",
            "###########",
        ],
        betti=(1, 1),
    ),
}

ACTIONS = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)])  # su, giu, sx, dx


class GridWorld:
    def __init__(self, layout: str = "four_rooms", max_steps: int = 100, seed: int = 0):
        spec = LAYOUTS[layout]
        self.layout = layout
        self.grid = np.array([list(r) for r in spec["grid"]])
        self.true_betti = spec["betti"]
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        free = np.argwhere(self.grid != "#")
        self.cells = [tuple(c) for c in free]
        self.cell_id = {c: i for i, c in enumerate(self.cells)}
        self.n_cells = len(self.cells)
        self.doors = [tuple(c) for c in np.argwhere(self.grid == "D")]
        self.goal = tuple(np.argwhere(self.grid == "G")[0])
        self.num_actions = 4
        self.obs_dim = self.n_cells

    def obs(self, pos):
        o = np.zeros(self.n_cells, dtype=np.float32)
        o[self.cell_id[pos]] = 1.0
        return o

    def reset(self, start=None):
        if start is None:
            starts = [c for c in self.cells if c != self.goal]
            start = starts[self.rng.integers(len(starts))]
        self.pos, self.t = tuple(start), 0
        return self.obs(self.pos), {"pos": self.pos}

    def step(self, a):
        nxt = (self.pos[0] + ACTIONS[a][0], self.pos[1] + ACTIONS[a][1])
        if self.grid[nxt] != "#":
            self.pos = nxt
        self.t += 1
        done = self.pos == self.goal
        r = 1.0 if done else 0.0
        trunc = self.t >= self.max_steps
        return self.obs(self.pos), r, done, trunc, {"pos": self.pos}

    # --- ground truth per la valutazione ---------------------------------
    def shortest_path_len(self, start):
        from collections import deque
        dist = {start: 0}
        q = deque([start])
        while q:
            c = q.popleft()
            for d in ACTIONS:
                n = (c[0] + d[0], c[1] + d[1])
                if self.grid[n] != "#" and n not in dist:
                    dist[n] = dist[c] + 1
                    q.append(n)
        return dist.get(self.goal)

    def render_ascii(self, marks=None):
        g = self.grid.copy()
        for (r, c), ch in (marks or {}).items():
            g[r, c] = ch
        return "\n".join("".join(row) for row in g)
