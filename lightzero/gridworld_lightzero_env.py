"""Wrapper DI-engine/LightZero per topozero.envs.GridWorld.

Gli env di *collect* scrivono ogni transizione (pos_t, a_t, pos_t+1) in
`<log_dir>/collect_<pid>_<id>.npy` a fine episodio: e' esattamente il contenuto
del replay buffer di LightZero (buffer 1e6 >> passi totali, nessuna eviction),
ma letto senza toccare le GameSegment interne. Lo slow loop topologico
(scripts/analyze_lightzero.py) lo legge offline insieme ai checkpoint.
"""
import copy
import os
import sys
import time
from typing import List

import gymnasium as gym
import numpy as np
from ding.envs import BaseEnv, BaseEnvTimestep
from ding.utils import ENV_REGISTRY
from easydict import EasyDict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from topozero.envs.gridworld import GridWorld  # noqa: E402


@ENV_REGISTRY.register("topo_gridworld_lightzero")
class GridWorldLightZeroEnv(BaseEnv):
    config = dict(layout="four_rooms", max_episode_steps=100, log_dir=None, is_collect=True)

    @classmethod
    def default_config(cls):
        cfg = EasyDict(copy.deepcopy(cls.config))
        cfg.cfg_type = cls.__name__ + "Dict"
        return cfg

    def __init__(self, cfg):
        self._cfg = cfg
        self._init = False
        self._seed = 0
        probe = GridWorld(cfg.get("layout", "four_rooms"))
        self._observation_space = gym.spaces.Box(0, 1, (probe.obs_dim,), np.float32)
        self._action_space = gym.spaces.Discrete(4)
        self._reward_space = gym.spaces.Box(0.0, 1.0, (1,), np.float32)
        self._buf, self._all = [], []

    def _wrap(self, o):
        return {"observation": o, "action_mask": np.ones(4, "int8"), "to_play": -1, "timestep": self._env.t}

    def reset(self):
        if not self._init:
            self._env = GridWorld(self._cfg.get("layout", "four_rooms"),
                                  self._cfg.get("max_episode_steps", 100), seed=self._seed)
            self._init = True
        o, info = self._env.reset()
        self._ret, self._buf = 0.0, []
        return self._wrap(o)

    def step(self, action):
        a = int(np.asarray(action).reshape(-1)[0])
        p0 = self._env.pos
        o, r, done, trunc, info = self._env.step(a)
        self._ret += r
        self._buf.append((p0[0], p0[1], a, info["pos"][0], info["pos"][1], int(done), time.time()))
        info = {}
        if done or trunc:
            info["eval_episode_return"] = self._ret
            self._flush()
        return BaseEnvTimestep(self._wrap(o), r, done or trunc, info)

    def _flush(self):
        log_dir = self._cfg.get("log_dir")
        if not (log_dir and self._cfg.get("is_collect", True)):
            return
        self._all.extend(self._buf)
        os.makedirs(log_dir, exist_ok=True)
        np.save(os.path.join(log_dir, f"collect_{os.getpid()}_{self._seed}.npy"),
                np.array(self._all, dtype=np.float64))  # colonne: r0,c0,a,r1,c1,done,wallclock

    def seed(self, seed, dynamic_seed=True):
        self._seed = seed

    def close(self):
        self._init = False

    def random_action(self):
        return np.array([self._action_space.sample()])

    @property
    def observation_space(self):
        return self._observation_space

    @property
    def action_space(self):
        return self._action_space

    @property
    def reward_space(self):
        return self._reward_space

    @staticmethod
    def create_collector_env_cfg(cfg) -> List[dict]:
        n = cfg.pop("collector_env_num")
        cfg = copy.deepcopy(cfg)
        cfg.is_collect = True
        return [cfg for _ in range(n)]

    @staticmethod
    def create_evaluator_env_cfg(cfg) -> List[dict]:
        n = cfg.pop("evaluator_env_num")
        cfg = copy.deepcopy(cfg)
        cfg.is_collect = False
        return [cfg for _ in range(n)]

    def __repr__(self):
        return f"GridWorldLightZeroEnv({self._cfg.get('layout')})"
