"""A Stable-Baselines3 VecEnv that runs several environments in each worker process.

SB3's SubprocVecEnv uses one process and one pipe round trip per environment per step. On this Mac (M1 Pro) the
main process's pipe traffic then caps training at ~11k steps/s, whatever the number of environments. Here each worker
steps its share of the environments one after another and answers with a single message, so 6 workers x 4
environments give roughly twice the throughput. Auto-reset and the terminal_observation / TimeLimit.truncated info
keys behave exactly as in SubprocVecEnv.
"""
import multiprocessing as mp

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import CloudpickleWrapper, VecEnv


def _worker(remote, parent_remote, fns):
    from stable_baselines3.common.env_util import is_wrapped
    parent_remote.close()
    envs = [fn() for fn in fns.var]
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == 'step':
                out = []
                for env, action in zip(envs, data):
                    obs, rew, term, trunc, info = env.step(action)
                    done = term or trunc
                    info['TimeLimit.truncated'] = trunc and not term
                    reset_info = {}
                    if done:
                        info['terminal_observation'] = obs
                        obs, reset_info = env.reset()
                    out.append((obs, rew, done, info, reset_info))
                remote.send(out)
            elif cmd == 'reset':
                out = []
                for env, (seed, options) in zip(envs, data):
                    out.append(env.reset(seed=seed, **({'options': options} if options else {})))
                remote.send(out)
            elif cmd == 'get_spaces':
                remote.send((envs[0].observation_space, envs[0].action_space))
            elif cmd == 'env_method':
                name, args, kwargs, idx = data
                remote.send([envs[i].get_wrapper_attr(name)(*args, **kwargs) for i in idx])
            elif cmd == 'get_attr':
                name, idx = data
                remote.send([envs[i].get_wrapper_attr(name) for i in idx])
            elif cmd == 'set_attr':
                name, value, idx = data
                for i in idx:
                    setattr(envs[i], name, value)
                remote.send([None] * len(idx))
            elif cmd == 'is_wrapped':
                cls, idx = data
                remote.send([is_wrapped(envs[i], cls) for i in idx])
            elif cmd == 'render':
                remote.send([env.render() for env in envs])
            elif cmd == 'close':
                for env in envs:
                    env.close()
                remote.close()
                break
            else:
                raise NotImplementedError(cmd)
    except (EOFError, KeyboardInterrupt):
        pass


class BatchedSubprocVecEnv(VecEnv):
    def __init__(self, env_fns, n_workers, start_method=None):
        n = len(env_fns)
        self.groups = [list(map(int, g)) for g in np.array_split(np.arange(n), min(n_workers, n))]
        if start_method is None:
            start_method = 'forkserver' if 'forkserver' in mp.get_all_start_methods() else 'spawn'
        ctx = mp.get_context(start_method)
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in self.groups])
        self.processes = []
        for work, remote, group in zip(work_remotes, self.remotes, self.groups):
            p = ctx.Process(target=_worker, args=(work, remote, CloudpickleWrapper([env_fns[i] for i in group])),
                            daemon=True)
            p.start()
            self.processes.append(p)
            work.close()
        self.waiting = self.closed = False
        self.remotes[0].send(('get_spaces', None))
        obs_space, act_space = self.remotes[0].recv()
        super().__init__(n, obs_space, act_space)

    def step_async(self, actions):
        for remote, group in zip(self.remotes, self.groups):
            remote.send(('step', actions[group]))
        self.waiting = True

    def step_wait(self):
        res = [x for remote in self.remotes for x in remote.recv()]
        self.waiting = False
        obs, rews, dones, infos, self.reset_infos = zip(*res)
        return np.stack(obs), np.array(rews, dtype=np.float32), np.array(dones), list(infos)

    def reset(self):
        for remote, group in zip(self.remotes, self.groups):
            remote.send(('reset', [(self._seeds[i], self._options[i]) for i in group]))
        res = [x for remote in self.remotes for x in remote.recv()]
        obs, self.reset_infos = zip(*res)
        self.reset_infos = list(self.reset_infos)
        self._reset_seeds()
        self._reset_options()
        return np.stack(obs)

    def _dispatch(self, cmd, make_data, indices):
        idx = list(self._get_indices(indices))
        sent = []
        for w, group in enumerate(self.groups):
            local = [group.index(i) for i in idx if i in group]
            if local:
                self.remotes[w].send((cmd, make_data(local)))
                sent.append(w)
        return [x for w in sent for x in self.remotes[w].recv()]

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return self._dispatch('env_method', lambda loc: (method_name, method_args, method_kwargs, loc), indices)

    def get_attr(self, attr_name, indices=None):
        return self._dispatch('get_attr', lambda loc: (attr_name, loc), indices)

    def set_attr(self, attr_name, value, indices=None):
        self._dispatch('set_attr', lambda loc: (attr_name, value, loc), indices)

    def has_attr(self, attr_name):
        try:
            self.get_attr(attr_name, indices=0)
            return True
        except AttributeError:
            return False

    def env_is_wrapped(self, wrapper_class, indices=None):
        return self._dispatch('is_wrapped', lambda loc: (wrapper_class, loc), indices)

    def get_images(self):
        for remote in self.remotes:
            remote.send(('render', None))
        return [x for remote in self.remotes for x in remote.recv()]

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(('close', None))
        for p in self.processes:
            p.join()
        self.closed = True
