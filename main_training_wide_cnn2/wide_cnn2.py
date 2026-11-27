"""Wide action space with the Cnn2 body and fixed solid padding."""
import math
import sys

from pcgrl_runtime_io import WORK

sys.path.insert(0, str(WORK / "reproduction_binary"))

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from environment import make_env
from policies import PCGRLCNNPolicy, flatten_nhwc, init_layer


class FixedWidePadding(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        if env.observation_space.shape != (1, 14, 14) or env.action_space.n != 392:
            raise ValueError("Expected the original Wide wrapper")
        self.observation_space = gym.spaces.Box(0, 1, shape=(1, 28, 28), dtype=np.float32)

    def observation(self, observation):
        return np.pad(observation, ((0, 0), (7, 7), (7, 7)), constant_values=1)


def make_wide_cnn2_env():
    return FixedWidePadding(make_env("wide"))


class WideCnn2Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleDict({
            "c1": nn.Conv2d(1, 32, 3, stride=2),
            "c2": nn.Conv2d(32, 64, 3, stride=2),
            "c3": nn.Conv2d(64, 64, 3, stride=1),
        })
        self.fc = nn.Linear(1024, 512)
        self.pi = nn.Linear(512, 392)
        self.vf = nn.Linear(512, 1)
        for layer in (*self.convs.values(), self.fc):
            init_layer(layer, math.sqrt(2))
        init_layer(self.pi, .01)
        init_layer(self.vf, 1.0)

    def forward(self, obs):
        for layer in self.convs.values():
            obs = torch.relu(layer(obs))
        features = torch.relu(self.fc(flatten_nhwc(obs)))
        return self.pi(features), self.vf(features)


class WideCnn2Policy(PCGRLCNNPolicy):
    def __init__(self, *args, representation="wide", cnn_variant="wide_cnn2_fixed_padding", **kwargs):
        if (representation, cnn_variant) != ("wide", "wide_cnn2_fixed_padding"):
            raise ValueError("Invalid Wide–Cnn2 policy configuration")
        super().__init__(*args, representation=representation, cnn_variant=cnn_variant, **kwargs)

    def _build(self, lr_schedule):
        if self.observation_space.shape != (1, 28, 28) or self.action_space.n != 392:
            raise ValueError("Wide–Cnn2 requires one 28×28 channel and 392 actions")
        self.network = WideCnn2Network()
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
