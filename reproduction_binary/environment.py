"""Binary PCGRL Gymnasium boundary with original core semantics."""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from ported.pcgrl_env import PcgrlEnv
from ported.helper import get_int_prob,get_string_map

REPRESENTATIONS=('narrow','turtle','wide')


class BinaryEnv(PcgrlEnv):
    metadata={'render_modes':['rgb_array'],'render_fps':10}

    def __init__(self,representation='narrow',change_percentage=.2,render_mode=None,warp=False,random_tile=True):
        if representation not in REPRESENTATIONS:raise ValueError(representation)
        if render_mode not in (None,'rgb_array'):raise ValueError(render_mode)
        if not 0<=change_percentage<=1:raise ValueError('change_percentage must be in [0,1]')
        self.representation=representation
        super().__init__(prob='binary',rep=representation)
        self.adjust_param(change_percentage=change_percentage,warp=warp,random_tile=random_tile)
        self.render_mode=render_mode
        self._needs_reset=True

    def _obs(self):
        obs=self._rep.get_observation()
        obs['heatmap']=self._heatmap.astype(np.uint8)
        return obs

    def _info(self):
        info=self._prob.get_debug_info(self._rep_stats,self._rep_stats)
        info.update(iterations=self._iteration,changes=self._changes,max_iterations=self._max_iterations,max_changes=self._max_changes)
        return {k:v.item() if isinstance(v,np.generic) else v for k,v in info.items()}

    def reset(self,*,seed=None,options=None):
        gym.Env.reset(self,seed=seed)
        options={} if options is None else dict(options)
        if set(options)-{'initial_map','cursor'}:raise ValueError('Unknown reset options')
        if seed is not None:
            self.seed(seed)
            self._prob._prob={'empty':.5,'solid':.5}
        self._changes=self._iteration=0
        self._rep.reset(14,14,get_int_prob(self._prob._prob,self._prob.get_tile_types()))
        if 'initial_map' in options:
            m=np.asarray(options['initial_map'])
            if m.shape!=(14,14) or not np.isin(m,[0,1]).all():raise ValueError('initial_map must be binary 14x14')
            self._rep._map=m.astype(np.uint8,copy=True)
            self._rep._old_map=self._rep._map.copy()
        if 'cursor' in options:
            if self.representation=='wide':raise ValueError('Wide has no cursor')
            cursor=np.asarray(options['cursor'])
            if cursor.shape!=(2,) or not np.isin(cursor,np.arange(14)).all():raise ValueError('Invalid cursor')
            self._rep._x,self._rep._y=map(int,cursor)
        self._rep_stats=self._prob.get_stats(get_string_map(self._rep._map,self._prob.get_tile_types()))
        self._prob.reset(self._rep_stats)
        self._heatmap=np.zeros((14,14))
        self._needs_reset=False
        return self._obs(),self._info()

    def step(self,action):
        if self._needs_reset:raise gym.error.ResetNeeded('Reset before stepping')
        if not self.action_space.contains(action):raise ValueError(f'Invalid {self.representation} action {action!r}')
        cleaned=np.asarray(action,dtype=np.int64) if self.representation=='wide' else int(action)
        _,reward,done,_=super().step(cleaned)
        info=self._info()
        info['goal_reached']=bool(self._prob.get_episode_over(self._rep_stats,self._rep_stats))
        info['change_budget_reached']=self._changes>=self._max_changes
        info['iteration_budget_reached']=self._iteration>=self._max_iterations
        self._needs_reset=bool(done)
        return self._obs(),float(reward),bool(done),False,info

    def render(self):
        if self._rep._map is None:raise gym.error.ResetNeeded('Reset before rendering')
        img=self._prob.render(get_string_map(self._rep._map,self._prob.get_tile_types()))
        return np.asarray(self._rep.render(img,self._prob._tile_size,self._prob._border_size).convert('RGB'))


class JointWideAction(gym.ActionWrapper):
    """Exact ActionMap mapping used for Wide: i <-> (y,x,tile)."""
    def __init__(self,env):
        if env.unwrapped.representation!='wide':raise ValueError('Wide only')
        super().__init__(env)
        self.action_space=spaces.Discrete(14*14*2)

    def action(self,index):
        if not self.action_space.contains(index):raise ValueError(index)
        y,x,tile=np.unravel_index(int(index),(14,14,2))
        return np.array([x,y,tile],dtype=np.int64)

    def reverse_action(self,action):
        x,y,tile=map(int,action)
        return int(np.ravel_multi_index((y,x,tile),(14,14,2)))


class BinaryCNNObservation(gym.ObservationWrapper):
    """Original binary map-only crop/padding, with CHW float32 transport."""
    def __init__(self,env):
        super().__init__(env)
        size=14 if env.unwrapped.representation=='wide' else 28
        self.observation_space=spaces.Box(0,1,shape=(1,size,size),dtype=np.float32)

    def observation(self,obs):
        m=obs['map']
        if self.unwrapped.representation!='wide':
            x,y=map(int,obs['pos'])
            m=np.pad(m,14,constant_values=1)[y:y+28,x:x+28]
        return m.astype(np.float32,copy=True)[None,:,:]


def make_env(representation='narrow',change_percentage=.2,**kwargs):
    env=BinaryEnv(representation,change_percentage,**kwargs)
    if representation=='wide':env=JointWideAction(env)
    return BinaryCNNObservation(env)


class ExplicitMapSequence(gym.Wrapper):
    """Controlled smoke/benchmark workload, not the default training distribution."""
    def __init__(self,env,maps):
        super().__init__(env)
        self.maps=np.asarray(maps,dtype=np.uint8).copy()
        self.index=0
        self.used_map_ids=[]
        self.current_map_id=None

    def reset(self,*,seed=None,options=None):
        if seed is not None:self.index=0
        options={} if options is None else dict(options)
        self.current_map_id=self.index%len(self.maps)
        options['initial_map']=self.maps[self.current_map_id]
        obs,info=self.env.reset(seed=seed,options=options)
        np.testing.assert_array_equal(self.unwrapped._rep._map,self.maps[self.current_map_id])
        self.used_map_ids.append(self.current_map_id);self.index+=1
        info['common_map_id']=self.current_map_id
        return obs,info

    def step(self,action):
        obs,reward,term,trunc,info=self.env.step(action)
        info['common_map_id']=self.current_map_id
        return obs,reward,term,trunc,info
