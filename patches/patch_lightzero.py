"""Patch a LightZero (commit 003772d) per TopoZero.  Uso: python patches/patch_lightzero.py <cartella_LightZero>

1. numpy 2.x: pred_values (B,1) -> lista di scalari per il ctree.
2. Esplorazione in collect della Gumbel MuZero. Nell'originale l'azione di collect e'
   argmax(improved_policy): deterministica, e l'epsilon passato dal collector viene ignorato.
   Su four-rooms con reward sparso l'agente collassa contro i muri. La patch:
     - se policy.collect_sample_improved_policy=True campiona l'azione da improved_policy
       (equivalente stocastico della selezione Gumbel alla root);
     - applica eps-greedy con l'epsilon del collector (policy.eps.eps_greedy_exploration_in_collect).
   Il target di policy (improved_policy) non cambia.
3. Passo 3 (RQ1): loss contrastiva di reachability (policy.reach_loss_weight > 0).
   Per ogni passo di unroll k, q_i = project(g^k(h(o_t), a), grad) deve riconoscere
   k_i = project(h(o_{t+k}), no-grad) fra tutti i k_j del batch (InfoNCE, temperatura
   policy.reach_tau). Le osservazioni identiche nel batch contano come positivi
   (multi-positive InfoNCE), per non penalizzare falsi negativi in ambienti piccoli.
   La SSL a coppie di EfficientZero allinea solo i positivi; questa loss impone anche
   che stati DIVERSI restino distinguibili, cioe' che il grafo immaginato
   g(s,a) -> nearest(h(o')) coincida con quello vero. Logga reach_loss e reach_acc
   (top-1 in-batch, stessa misura di next_state_acc in analyze_lightzero.py).
Idempotente: si puo' rilanciare.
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

# --- 3. loss contrastiva di reachability -------------------------------------
if "TOPOZERO_REACH" not in s:
    old_cond = "                if self._cfg.ssl_loss_weight > 0:\n"
    new_cond = ("                if self._cfg.ssl_loss_weight > 0 or "
                "self._cfg.get('reach_loss_weight', 0) > 0:  # TOPOZERO_REACH\n")
    old_ssl = """                    temp_loss = negative_cosine_similarity(dynamic_proj, observation_proj) * mask_batch[:, step_k]
                    consistency_loss += temp_loss
"""
    new_ssl = old_ssl + """                    if self._cfg.get('reach_loss_weight', 0) > 0:  # TOPOZERO_REACH
                        _q = torch.nn.functional.normalize(dynamic_proj, dim=-1)
                        _k = torch.nn.functional.normalize(observation_proj, dim=-1).detach()
                        _logits = _q @ _k.T / self._cfg.get('reach_tau', 0.1)
                        _o = obs_target_batch[:, beg_index:end_index].reshape(_q.shape[0], -1).float()
                        _pos = (torch.cdist(_o, _o) < 1e-6).float()
                        _lse_all = torch.logsumexp(_logits, dim=1)
                        _lse_pos = torch.logsumexp(_logits.masked_fill(_pos == 0, -1e9), dim=1)
                        reach_loss = reach_loss + (_lse_all - _lse_pos) * mask_batch[:, step_k]
                        _hit = _pos.gather(1, _logits.argmax(1, keepdim=True)).squeeze(1)
                        reach_acc_num = reach_acc_num + (_hit * mask_batch[:, step_k]).sum()
                        reach_acc_den = reach_acc_den + mask_batch[:, step_k].sum()
"""
    old_init = "        consistency_loss = torch.zeros(self._cfg.batch_size, device=self._cfg.device)\n"
    new_init = old_init + ("        reach_loss = torch.zeros(self._cfg.batch_size, device=self._cfg.device)  # TOPOZERO_REACH\n"
                           "        reach_acc_num = torch.zeros((), device=self._cfg.device)\n"
                           "        reach_acc_den = torch.zeros((), device=self._cfg.device)\n")
    old_loss = "                self._cfg.ssl_loss_weight * consistency_loss + self._cfg.policy_loss_weight * policy_loss +\n"
    new_loss = ("                self._cfg.ssl_loss_weight * consistency_loss + self._cfg.policy_loss_weight * policy_loss +\n"
                "                self._cfg.get('reach_loss_weight', 0) * reach_loss +  # TOPOZERO_REACH\n")
    old_ret = "            'consistency_loss': consistency_loss.mean().item() / self._cfg.num_unroll_steps,\n"
    new_ret = old_ret + ("            'reach_loss': reach_loss.mean().item() / self._cfg.num_unroll_steps,  # TOPOZERO_REACH\n"
                         "            'reach_acc': (reach_acc_num / reach_acc_den.clamp(min=1)).item(),\n")
    old_mon = "            'consistency_loss',\n"
    new_mon = old_mon + "            'reach_loss',  # TOPOZERO_REACH\n            'reach_acc',\n"
    for o, n in [(old_cond, new_cond), (old_ssl, new_ssl), (old_init, new_init), (old_loss, new_loss),
                 (old_ret, new_ret), (old_mon, new_mon)]:
        if s.count(o) != 1:
            sys.exit(f"ERRORE: punto di aggancio non trovato o ambiguo:\n{o}")
        s = s.replace(o, n)

# --- 4. consistenza del valore lungo l'unroll (passo 3b) ----------------------
# v(g^k(h(o_t), a)) -> v(h(o_{t+k})) (no-grad): distillazione fra distribuzioni categoriche
# del valore. Misura anche vcons_mae = |v(g^k) - v(h(o))| in scala reale (come diagnose_search).
if "TOPOZERO_VCONS" not in s:
    old_cond = ("                if self._cfg.ssl_loss_weight > 0 or "
                "self._cfg.get('reach_loss_weight', 0) > 0:  # TOPOZERO_REACH\n")
    new_cond = ("                if self._cfg.ssl_loss_weight > 0 or self._cfg.get('reach_loss_weight', 0) > 0 "
                "or self._cfg.get('vcons_loss_weight', 0) > 0:  # TOPOZERO_REACH TOPOZERO_VCONS\n")
    old_ssl = "                    consistency_loss += temp_loss\n"
    new_ssl = old_ssl + """                    if self._cfg.get('vcons_loss_weight', 0) > 0:  # TOPOZERO_VCONS
                        _vt = torch.softmax(network_output.value.detach(), dim=-1)
                        vcons_loss = vcons_loss - (_vt * torch.log_softmax(value, dim=-1)).sum(-1) * mask_batch[:, step_k]
                        _vr = self.value_inverse_scalar_transform_handle(network_output.value.detach())
                        _d = (original_value.detach() - _vr).abs().reshape(-1)
                        vcons_mae_num = vcons_mae_num + (_d * mask_batch[:, step_k]).sum()
                        vcons_mae_den = vcons_mae_den + mask_batch[:, step_k].sum()
"""
    old_init = "        reach_acc_den = torch.zeros((), device=self._cfg.device)\n"
    new_init = old_init + ("        vcons_loss = torch.zeros(self._cfg.batch_size, device=self._cfg.device)  # TOPOZERO_VCONS\n"
                           "        vcons_mae_num = torch.zeros((), device=self._cfg.device)\n"
                           "        vcons_mae_den = torch.zeros((), device=self._cfg.device)\n")
    old_loss = "                self._cfg.get('reach_loss_weight', 0) * reach_loss +  # TOPOZERO_REACH\n"
    new_loss = old_loss + "                self._cfg.get('vcons_loss_weight', 0) * vcons_loss +  # TOPOZERO_VCONS\n"
    old_ret = "            'reach_acc': (reach_acc_num / reach_acc_den.clamp(min=1)).item(),\n"
    new_ret = old_ret + ("            'vcons_loss': vcons_loss.mean().item() / self._cfg.num_unroll_steps,  # TOPOZERO_VCONS\n"
                         "            'vcons_mae': (vcons_mae_num / vcons_mae_den.clamp(min=1)).item(),\n")
    old_mon = "            'reach_acc',\n"
    new_mon = old_mon + "            'vcons_loss',  # TOPOZERO_VCONS\n            'vcons_mae',\n"
    for o, n in [(old_cond, new_cond), (old_ssl, new_ssl), (old_init, new_init), (old_loss, new_loss),
                 (old_ret, new_ret), (old_mon, new_mon)]:
        if s.count(o) != 1:
            sys.exit(f"ERRORE (parte 4): punto di aggancio non trovato o ambiguo:\n{o}")
        s = s.replace(o, n)

p.write_text(s, encoding="utf-8")
print("patch applicata" if s != n0 else "patch gia' presente")
