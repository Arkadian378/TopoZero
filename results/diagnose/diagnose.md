## A. World model a k passi (training: unroll 5)

| condizione | k | acc. stato | |v(g^k) - v(h(o))| | |v(g^k) - V*| | Spearman v vs V* | r predetto (goal / non goal) |
|---|---|---|---|---|---|---|
| four_rooms_gmz_ns8_ssl2.0_explore | 1 | 0.76 ± 0.16 | 0.04 ± 0.00 | 0.39 ± 0.03 | 0.84 ± 0.05 | 0.99 / -0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore | 2 | 0.73 ± 0.17 | 0.06 ± 0.01 | 0.38 ± 0.03 | 0.84 ± 0.05 | 0.99 / -0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore | 3 | 0.69 ± 0.18 | 0.07 ± 0.01 | 0.38 ± 0.03 | 0.83 ± 0.05 | 1.00 / -0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore | 4 | 0.68 ± 0.17 | 0.08 ± 0.02 | 0.37 ± 0.03 | 0.81 ± 0.06 | 1.00 / 0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore | 5 | 0.64 ± 0.16 | 0.10 ± 0.02 | 0.36 ± 0.04 | 0.78 ± 0.08 | 1.00 / 0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore | 6 | 0.61 ± 0.16 | 0.11 ± 0.03 | 0.35 ± 0.04 | 0.75 ± 0.09 | 1.00 / 0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore | 7 | 0.56 ± 0.17 | 0.12 ± 0.04 | 0.34 ± 0.05 | 0.71 ± 0.09 | 1.00 / 0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore | 8 | 0.52 ± 0.16 | 0.13 ± 0.05 | 0.33 ± 0.06 | 0.69 ± 0.11 | 0.92 / 0.001 |
| four_rooms_gmz_ns8_ssl2.0_explore | 9 | 0.46 ± 0.16 | 0.14 ± 0.05 | 0.33 ± 0.07 | 0.65 ± 0.12 | 0.88 / 0.002 |
| four_rooms_gmz_ns8_ssl2.0_explore | 10 | 0.39 ± 0.14 | 0.15 ± 0.06 | 0.32 ± 0.07 | 0.63 ± 0.13 | 0.66 / 0.003 |
| four_rooms_gmz_ns8_ssl2.0_explore | rif. | value net su stato vero: |v(h(o)) - V*| = 0.40 ± 0.02 | | | | |
| four_rooms_gmz_ns8_ssl2.0_explore_eps0.2 | 1 | 0.88 ± 0.06 | 0.03 ± 0.00 | 0.42 ± 0.05 | 0.91 ± 0.02 | 0.99 / -0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore_eps0.2 | 2 | 0.85 ± 0.07 | 0.05 ± 0.01 | 0.41 ± 0.05 | 0.90 ± 0.02 | 1.02 / -0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore_eps0.2 | 3 | 0.82 ± 0.08 | 0.06 ± 0.01 | 0.40 ± 0.05 | 0.89 ± 0.02 | 1.03 / -0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore_eps0.2 | 4 | 0.81 ± 0.08 | 0.08 ± 0.01 | 0.39 ± 0.05 | 0.87 ± 0.04 | 1.03 / 0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore_eps0.2 | 5 | 0.79 ± 0.09 | 0.09 ± 0.01 | 0.38 ± 0.05 | 0.85 ± 0.05 | 1.03 / 0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore_eps0.2 | 6 | 0.76 ± 0.08 | 0.11 ± 0.01 | 0.37 ± 0.06 | 0.82 ± 0.07 | 1.03 / 0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore_eps0.2 | 7 | 0.74 ± 0.09 | 0.12 ± 0.01 | 0.35 ± 0.06 | 0.79 ± 0.08 | 0.98 / 0.001 |
| four_rooms_gmz_ns8_ssl2.0_explore_eps0.2 | 8 | 0.69 ± 0.10 | 0.14 ± 0.02 | 0.34 ± 0.06 | 0.75 ± 0.11 | 0.95 / 0.002 |
| four_rooms_gmz_ns8_ssl2.0_explore_eps0.2 | 9 | 0.64 ± 0.11 | 0.16 ± 0.02 | 0.33 ± 0.06 | 0.71 ± 0.12 | 0.80 / 0.005 |
| four_rooms_gmz_ns8_ssl2.0_explore_eps0.2 | 10 | 0.58 ± 0.11 | 0.17 ± 0.02 | 0.32 ± 0.06 | 0.67 ± 0.14 | 1.01 / 0.006 |
| four_rooms_gmz_ns8_ssl2.0_explore_eps0.2 | rif. | value net su stato vero: |v(h(o)) - V*| = 0.43 ± 0.05 | | | | |
| four_rooms_gmz_ns8_ssl2.0_explore_reach1.0 | 1 | 1.00 ± 0.00 | 0.04 ± 0.00 | 0.41 ± 0.03 | 0.86 ± 0.03 | 1.02 / -0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore_reach1.0 | 2 | 1.00 ± 0.00 | 0.06 ± 0.00 | 0.40 ± 0.03 | 0.85 ± 0.03 | 1.02 / -0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore_reach1.0 | 3 | 0.99 ± 0.00 | 0.07 ± 0.00 | 0.40 ± 0.03 | 0.84 ± 0.03 | 1.03 / -0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore_reach1.0 | 4 | 0.98 ± 0.00 | 0.07 ± 0.00 | 0.40 ± 0.03 | 0.83 ± 0.03 | 1.03 / 0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore_reach1.0 | 5 | 0.96 ± 0.01 | 0.08 ± 0.01 | 0.40 ± 0.03 | 0.81 ± 0.03 | 1.03 / 0.000 |
| four_rooms_gmz_ns8_ssl2.0_explore_reach1.0 | 6 | 0.93 ± 0.02 | 0.09 ± 0.01 | 0.40 ± 0.02 | 0.76 ± 0.05 | 1.02 / 0.001 |
| four_rooms_gmz_ns8_ssl2.0_explore_reach1.0 | 7 | 0.88 ± 0.03 | 0.09 ± 0.01 | 0.41 ± 0.02 | 0.73 ± 0.06 | 0.88 / 0.002 |
| four_rooms_gmz_ns8_ssl2.0_explore_reach1.0 | 8 | 0.80 ± 0.04 | 0.10 ± 0.01 | 0.41 ± 0.02 | 0.69 ± 0.08 | 0.78 / 0.005 |
| four_rooms_gmz_ns8_ssl2.0_explore_reach1.0 | 9 | 0.73 ± 0.05 | 0.11 ± 0.01 | 0.41 ± 0.02 | 0.63 ± 0.09 | 0.69 / 0.010 |
| four_rooms_gmz_ns8_ssl2.0_explore_reach1.0 | 10 | 0.64 ± 0.05 | 0.12 ± 0.01 | 0.42 ± 0.03 | 0.55 ± 0.13 | 0.92 / 0.018 |
| four_rooms_gmz_ns8_ssl2.0_explore_reach1.0 | rif. | value net su stato vero: |v(h(o)) - V*| = 0.42 ± 0.02 | | | | |

## B. Azioni ottime alla radice (da ogni cella)

| condizione | prior | Q 1 passo | search B=4 | search B=8 | search B=16 | search B=32 | override B=32 | override che rompe un prior ottimo B=32 |
|---|---|---|---|---|---|---|---|---|
| four_rooms_gmz_ns8_ssl2.0_explore | 0.83 ± 0.02 | 0.96 ± 0.00 | 0.96 ± 0.01 | 0.97 ± 0.03 | 0.93 ± 0.05 | 0.89 ± 0.08 | 0.30 ± 0.04 | 0.07 ± 0.07 |
| four_rooms_gmz_ns8_ssl2.0_explore_eps0.2 | 0.91 ± 0.04 | 0.97 ± 0.01 | 0.96 ± 0.01 | 0.97 ± 0.02 | 0.89 ± 0.05 | 0.83 ± 0.04 | 0.23 ± 0.04 | 0.13 ± 0.04 |
| four_rooms_gmz_ns8_ssl2.0_explore_reach1.0 | 0.86 ± 0.03 | 0.97 ± 0.02 | 0.97 ± 0.02 | 0.94 ± 0.03 | 0.94 ± 0.02 | 0.90 ± 0.02 | 0.33 ± 0.04 | 0.07 ± 0.03 |

## C. Episodi da ogni cella: successo e tipo di fallimento (quota sui fallimenti)

| condizione | B | successo | muro | oscillazione | ciclo |
|---|---|---|---|---|---|
| four_rooms_gmz_ns8_ssl2.0_explore | 4 | 0.97 ± 0.02 | 0.67 ± 0.47 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| four_rooms_gmz_ns8_ssl2.0_explore | 8 | 0.91 ± 0.13 | 0.46 ± 0.41 | 0.20 ± 0.29 | 0.00 ± 0.00 |
| four_rooms_gmz_ns8_ssl2.0_explore | 16 | 0.50 ± 0.31 | 0.73 ± 0.38 | 0.27 ± 0.38 | 0.00 ± 0.00 |
| four_rooms_gmz_ns8_ssl2.0_explore | 32 | 0.29 ± 0.35 | 0.40 ± 0.36 | 0.60 ± 0.36 | 0.00 ± 0.00 |
| four_rooms_gmz_ns8_ssl2.0_explore_eps0.2 | 4 | 0.96 ± 0.01 | 0.75 ± 0.35 | 0.25 ± 0.35 | 0.00 ± 0.00 |
| four_rooms_gmz_ns8_ssl2.0_explore_eps0.2 | 8 | 0.80 ± 0.15 | 0.32 ± 0.42 | 0.35 ± 0.43 | 0.00 ± 0.00 |
| four_rooms_gmz_ns8_ssl2.0_explore_eps0.2 | 16 | 0.35 ± 0.07 | 0.47 ± 0.33 | 0.53 ± 0.33 | 0.00 ± 0.00 |
| four_rooms_gmz_ns8_ssl2.0_explore_eps0.2 | 32 | 0.23 ± 0.23 | 0.31 ± 0.29 | 0.69 ± 0.29 | 0.00 ± 0.00 |
| four_rooms_gmz_ns8_ssl2.0_explore_reach1.0 | 4 | 0.96 ± 0.05 | 0.00 ± 0.00 | 0.33 ± 0.47 | 0.00 ± 0.00 |
| four_rooms_gmz_ns8_ssl2.0_explore_reach1.0 | 8 | 0.82 ± 0.13 | 0.15 ± 0.18 | 0.52 ± 0.40 | 0.00 ± 0.00 |
| four_rooms_gmz_ns8_ssl2.0_explore_reach1.0 | 16 | 0.46 ± 0.31 | 0.41 ± 0.30 | 0.59 ± 0.30 | 0.00 ± 0.00 |
| four_rooms_gmz_ns8_ssl2.0_explore_reach1.0 | 32 | 0.10 ± 0.05 | 0.32 ± 0.11 | 0.68 ± 0.11 | 0.00 ± 0.00 |
