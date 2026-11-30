"""Patch a LightZero (commit 003772d) per TopoZero.  Uso: python patches/patch_lightzero.py <cartella_LightZero>

1. numpy 2.x: pred_values (B,1) -> lista di scalari per il ctree.
2. Esplorazione in collect della Gumbel MuZero. Nell'originale l'azione di collect e'
   argmax(improved_policy): deterministica, e l'epsilon passato dal collector viene ignorato.
   Su four-rooms con reward sparso l'agente collassa contro i muri. La patch:
     - se policy.collect_sample_improved_policy=True campiona l'azione da improved_policy
       (equivalente stocastico della selezione Gumbel alla root);
     - applica eps-greedy con l'epsilon del collector (policy.eps.eps_greedy_exploration_in_collect).
   Il target di policy (improved_policy) non cambia. Idempotente.
"""
import pathlib
import sys

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
p = root / "lzero" / "policy" / "gumbel_muzero.py"
s = p.read_text(encoding="utf-8")
n0 = s
s = s.replace("list(pred_values)", "list(np.asarray(pred_values).reshape(-1))")
old = """                valid_value = np.where(action_mask[i] == 1.0, improved_policy_probs, 0.0)
                action = np.argmax([v for v in valid_value])
                roots_completed_value"""
new = """                valid_value = np.where(action_mask[i] == 1.0, improved_policy_probs, 0.0)
                if self._cfg.get('collect_sample_improved_policy', False):  # TOPOZERO_PATCH
                    _p = np.asarray(valid_value, dtype=np.float64)
                    _p = _p / _p.sum()
                    action = int(np.random.choice(len(_p), p=_p))
                else:
                    action = np.argmax([v for v in valid_value])
                if np.random.rand() < getattr(self, 'collect_epsilon', 0.0):  # TOPOZERO_PATCH
                    action = int(np.random.choice(np.where(action_mask[i] == 1.0)[0]))
                roots_completed_value"""
if "TOPOZERO_PATCH" not in s:
    if old not in s:
        sys.exit("ERRORE: blocco di collect non trovato (versione di LightZero diversa da 003772d?)")
    s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("patch applicata" if s != n0 else "patch gia' presente")
