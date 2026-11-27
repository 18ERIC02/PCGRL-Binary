"""SB3-compatible CNNs porting Cnn1/Cnn2/FullyConv2 topology from model.py."""
import math
import numpy as np
import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy


def flatten_nhwc(x):
    # Original TF conv_to_fc flattens NHWC: Wide categorical indices MUST be y,x,tile.
    return x.permute(0,2,3,1).reshape(x.shape[0],-1)


def init_layer(layer,gain):
    nn.init.orthogonal_(layer.weight,gain)
    nn.init.zeros_(layer.bias)


class DenseCNN(nn.Module):
    def __init__(self,n_actions,variant='snapshot'):
        super().__init__()
        if variant not in ('snapshot','paper_candidate'):raise ValueError(variant)
        strides=(2,2,1) if variant=='snapshot' else (1,1,1)
        self.convs=nn.ModuleDict()
        channels=(1,32,64,64)
        size=28
        for i,stride in enumerate(strides):
            layer=nn.Conv2d(channels[i],channels[i+1],3,stride=stride,padding=0)
            self.convs[f'c{i+1}']=layer
            init_layer(layer,math.sqrt(2))
            size=(size-3)//stride+1
        self.fc=nn.Linear(size*size*64,512)
        self.pi=nn.Linear(512,n_actions)
        self.vf=nn.Linear(512,1)
        # SB2 CategoricalDistributionType allocates an unused auxiliary Q head.
        # Retain its parameters for audit; PPO never consumes/optimizes this head.
        self.q=nn.Linear(512,n_actions)
        for layer,gain in ((self.fc,math.sqrt(2)),(self.pi,.01),(self.vf,1.0),(self.q,.01)):init_layer(layer,gain)
        self.variant=variant

    def features(self,x):
        for layer in self.convs.values():x=torch.relu(layer(x))
        return torch.relu(self.fc(flatten_nhwc(x)))

    def forward(self,x):
        x=self.features(x)
        return self.pi(x),self.vf(x)


class WideCNN(nn.Module):
    def __init__(self):
        super().__init__()
        channels=(1,32,64,64,64,64,64,64,2)
        self.convs=nn.ModuleDict()
        for i in range(8):
            layer=nn.Conv2d(channels[i],channels[i+1],3,stride=1,padding=1)
            self.convs[f'c{i+1}']=layer
            init_layer(layer,math.sqrt(2))
        self.critic=nn.ModuleDict({'v1':nn.Conv2d(2,64,3,stride=2,padding=0),
                                  'v2':nn.Conv2d(64,64,3,stride=2,padding=0),
                                  'v4':nn.Conv2d(64,64,1,stride=1,padding=0)})
        for name,layer in self.critic.items():init_layer(layer,math.sqrt(3) if name=='v2' else math.sqrt(2))
        self.vf=nn.Linear(2*2*64,1)
        init_layer(self.vf,1.0)

    def shared(self,x):
        for layer in self.convs.values():x=torch.relu(layer(x))
        return x

    def forward(self,x):
        x=self.shared(x)
        logits=flatten_nhwc(x)  # No dense actor head, exactly as NoDenseCategorical.
        for layer in self.critic.values():x=torch.relu(layer(x))
        return logits,self.vf(flatten_nhwc(x))


class PCGRLCNNPolicy(ActorCriticPolicy):
    def __init__(self,*args,representation='narrow',cnn_variant='snapshot',**kwargs):
        self.representation=representation
        self.cnn_variant=cnn_variant
        kwargs.update(normalize_images=False,ortho_init=False,net_arch=[],activation_fn=nn.ReLU)
        super().__init__(*args,**kwargs)

    def _build(self,lr_schedule):
        if self.representation=='wide':
            if self.action_space.n!=392:raise ValueError('Wide requires joint Discrete(392)')
            self.network=WideCNN()
        else:
            expected=3 if self.representation=='narrow' else 6
            if self.action_space.n!=expected:raise ValueError('Incorrect action head')
            self.network=DenseCNN(expected,self.cnn_variant)
        self.optimizer=self.optimizer_class(self.parameters(),lr=lr_schedule(1),**self.optimizer_kwargs)

    def _outputs(self,obs):return self.network(obs.float())

    def forward(self,obs,deterministic=False):
        logits,values=self._outputs(obs)
        dist=self.action_dist.proba_distribution(action_logits=logits)
        actions=dist.get_actions(deterministic=deterministic)
        return actions.reshape((-1,*self.action_space.shape)),values,dist.log_prob(actions)

    def get_distribution(self,obs):
        logits,_=self._outputs(obs)
        return self.action_dist.proba_distribution(action_logits=logits)

    def evaluate_actions(self,obs,actions):
        logits,values=self._outputs(obs)
        dist=self.action_dist.proba_distribution(action_logits=logits)
        return values,dist.log_prob(actions),dist.entropy()

    def predict_values(self,obs):return self._outputs(obs)[1]

    def _get_constructor_parameters(self):
        data=super()._get_constructor_parameters()
        data.update(representation=self.representation,cnn_variant=self.cnn_variant)
        return data


def policy_metadata(policy):
    total=sum(p.numel() for p in policy.parameters())
    unused=sum(p.numel() for p in policy.network.q.parameters()) if hasattr(policy.network,'q') else 0
    return {'representation':policy.representation,'cnn_variant':policy.cnn_variant,
            'parameters_total':total,'parameters_used_by_ppo':total-unused,'unused_aux_q_parameters':unused,
            'observation_shape':list(policy.observation_space.shape),'action_count':int(policy.action_space.n)}
