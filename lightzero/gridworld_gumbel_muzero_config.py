"""Baseline passo 1: Gumbel MuZero (+ SSL consistency, il nucleo di EfficientZero V2)
in LightZero su GridWorld four-rooms/two-rooms/ring.

Nota: EfficientZero V2 non e' incluso in LightZero (codice separato, Wang et al. 2024).
Il suo nucleo per questo progetto (Gumbel search a basso budget + latent consistency)
e' riprodotto qui con policy `gumbel_muzero` + `self_supervised_learning_loss=True`.

Uso (da questa cartella, con LightZero installato):
    python gridworld_gumbel_muzero_config.py --layout four_rooms --sims 8 --seed 0
"""
import argparse
import os
import sys

from easydict import EasyDict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

p = argparse.ArgumentParser()
p.add_argument("--layout", default="four_rooms")
p.add_argument("--sims", type=int, default=8)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max_env_step", type=int, default=50_000)
p.add_argument("--ssl", type=float, default=2.0, help="peso consistency (0 = Gumbel MuZero puro)")
p.add_argument("--cuda", action="store_true")
p.add_argument("--explore", type=int, default=1,
               help="1 = campiona l'azione di collect dalla improved policy + eps-greedy (richiede patches/patch_lightzero.py); 0 = LightZero originale (argmax deterministico)")
p.add_argument("--eps_decay", type=int, default=50_000, help="passi di decadimento lineare eps 1.0 -> 0.05")
p.add_argument("--max_episode_steps", type=int, default=100)
p.add_argument("--eps_end", type=float, default=0.05, help="eps finale (controllo passo 3: 0.2)")
p.add_argument("--reach", type=float, default=0.0,
               help="peso loss contrastiva di reachability (passo 3; 0 = baseline). Richiede la patch.")
p.add_argument("--reach_tau", type=float, default=0.1)
p.add_argument("--vcons", type=float, default=0.0,
               help="peso consistenza del valore lungo l'unroll, v(g^k) -> v(h(o)) (passo 3b; richiede la patch)")
p.add_argument("--unroll", type=int, default=5, help="num_unroll_steps del training")
p.add_argument("--n_eval", type=int, default=8,
               help="episodi per valutazione periodica (8 = rumoroso; 32-64 consigliati, costa tempo)")
p.add_argument("--print_exp_name", action="store_true", help="stampa il nome del run ed esce")
args, _unknown = p.parse_known_args()
if any(u.startswith("--") for u in _unknown):
    sys.exit(f"ERRORE: argomenti non riconosciuti {_unknown}: config vecchio? Copia la versione aggiornata.")

from topozero.envs.gridworld import GridWorld  # noqa: E402

obs_dim = GridWorld(args.layout).obs_dim
exp_name = (f"data_lz/{args.layout}_gmz_ns{args.sims}_ssl{args.ssl}{'_explore' if args.explore else ''}"
            f"{f'_eps{args.eps_end}' if args.eps_end != 0.05 else ''}"
            f"{f'_reach{args.reach}' if args.reach > 0 else ''}"
            f"{f'_vcons{args.vcons}' if args.vcons > 0 else ''}"
            f"{f'_u{args.unroll}' if args.unroll != 5 else ''}_seed{args.seed}")
if args.print_exp_name:
    print(exp_name.split("/")[-1])
    sys.exit(0)
collector_env_num, evaluator_env_num = 4, 2

main_config = EasyDict(dict(
    exp_name=exp_name,
    env=dict(
        layout=args.layout,
        max_episode_steps=args.max_episode_steps,
        log_dir=os.path.abspath(os.path.join(exp_name, "transitions")),
        stop_value=int(1e6),
        collector_env_num=collector_env_num,
        evaluator_env_num=evaluator_env_num,
        n_evaluator_episode=args.n_eval,
        manager=dict(shared_memory=False),
    ),
    policy=dict(
        model=dict(
            observation_shape=obs_dim,
            action_space_size=4,
            model_type="mlp",
            latent_state_dim=64,
            self_supervised_learning_loss=args.ssl > 0 or args.reach > 0 or args.vcons > 0,
            discrete_action_encoding_type="one_hot",
            norm_type="BN",
        ),
        model_path=None,
        cuda=args.cuda,
        env_type="not_board_games",
        game_segment_length=50,
        update_per_collect=None,
        replay_ratio=0.25,
        batch_size=128,
        optim_type="Adam",
        learning_rate=0.003,
        piecewise_decay_lr_scheduler=False,
        max_num_considered_actions=4,
        collect_sample_improved_policy=bool(args.explore),
        eps=dict(eps_greedy_exploration_in_collect=bool(args.explore), type="linear",
                 start=1.0, end=args.eps_end, decay=args.eps_decay),
        reach_loss_weight=args.reach,
        reach_tau=args.reach_tau,
        vcons_loss_weight=args.vcons,
        num_simulations=args.sims,
        ssl_loss_weight=args.ssl,
        td_steps=10,
        discount_factor=0.97,
        num_unroll_steps=args.unroll,
        reanalyze_ratio=0,
        n_episode=collector_env_num,
        eval_freq=int(500),
        replay_buffer_size=int(1e6),
        collector_env_num=collector_env_num,
        evaluator_env_num=evaluator_env_num,
        # checkpoint periodici: servono allo slow loop topologico offline
        learn=dict(learner=dict(hook=dict(save_ckpt_after_iter=1000))),
    ),
))

create_config = EasyDict(dict(
    env=dict(type="topo_gridworld_lightzero", import_names=["gridworld_lightzero_env"]),
    env_manager=dict(type="base"),
    policy=dict(type="gumbel_muzero", import_names=["lzero.policy.gumbel_muzero"]),
))

if __name__ == "__main__":
    from lzero.entry import train_muzero
    train_muzero([main_config, create_config], seed=args.seed, max_env_step=args.max_env_step)
