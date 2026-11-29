"""Reti MuZero minimali (MLP) per osservazioni vettoriali.

h: o -> s        (representation)
g: (s, a) -> (r, s')   (dynamics)
f: s -> (p, v)   (prediction)
+ proiettore/predittore SimSiam per la consistency loss stile EfficientZero.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


def scale_latent(s):
    # min-max per vettore come in MuZero: stabilizza la scala del latente
    mn = s.min(-1, keepdim=True)[0]
    mx = s.max(-1, keepdim=True)[0]
    return (s - mn) / (mx - mn + 1e-5)


class MuZeroNet(nn.Module):
    def __init__(self, obs_dim, num_actions, latent=64, hidden=128):
        super().__init__()
        self.A = num_actions
        self.repr = mlp(obs_dim, hidden, latent)
        self.dyn = mlp(latent + num_actions, hidden, latent)
        self.rew = mlp(latent + num_actions, hidden, 1, n=1)
        self.pol = mlp(latent, hidden, num_actions, n=1)
        self.val = mlp(latent, hidden, 1, n=1)
        self.proj = mlp(latent, hidden, 64, n=1)
        self.pred_head = mlp(64, hidden, 64, n=1)

    def represent(self, obs):
        return scale_latent(self.repr(obs))

    def predict(self, s):
        return self.pol(s), self.val(s).squeeze(-1)

    def dynamics(self, s, a):
        x = torch.cat([s, F.one_hot(a, self.A).float()], -1)
        return scale_latent(s + self.dyn(x)), self.rew(x).squeeze(-1)

    @torch.no_grad()
    def initial_inference(self, obs):
        s = self.represent(obs)
        p, v = self.predict(s)
        return s, p, v

    @torch.no_grad()
    def recurrent_inference(self, s, a):
        s2, r = self.dynamics(s, a)
        p, v = self.predict(s2)
        return s2, r, p, v
