"""Tabella markdown da results/*/topology_over_training.json.  python scripts/summarize.py results/lz_*"""
import json
import os
import sys

PIPES = ["tabular", "imagined", "replay+imagined", "landmark", "latent"]
for d in sys.argv[1:]:
    rows = json.load(open(os.path.join(d, "topology_over_training.json")))
    print(f"\n### {os.path.basename(d)}\n")
    print("| iter | transizioni | pipeline | beta0 | beta1 | gate P/R/F1 | n gate | purezza | acc. next-state | tPH ms |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        for p in PIPES:
            if p not in r:
                continue
            x = r[p]
            print(f"| {r['train_iter']} | {r['env_steps']} | {p} | {x['beta0']} | {x['beta1']} | "
                  f"{x['gate_precision']:.2f}/{x['gate_recall']:.2f}/{x['gate_f1']:.2f} | {x['n_gates']} | "
                  f"{x.get('region_purity', '-')} | {x.get('next_state_acc', '-')} | {1000 * x['t_ph']:.1f} |")
    print(f"\nSpearman(dist. latente euclidea, dist. geodetica vera) all'ultimo checkpoint: "
          f"{rows[-1]['latent_vs_geodesic_spearman']}")
