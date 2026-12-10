"""Vector environments: many :class:`~clever.env.SingleAgentEnv` games stepped as a batch.

The engine is pure Python and single-threaded, so throughput scales with *processes*.
:class:`SubprocVectorEnv` hosts the envs in worker processes; :class:`SyncVectorEnv` has the same
API in this process (for debugging, tests, or when the inter-process traffic would cost more than
the games). As in ``wonders``:

* Gymnasium-style vector API with plain lists (NumPy optional): ``reset(seed) -> (observations,
  infos)`` and ``step(actions) -> (observations, rewards, terminated, truncated, infos)``.
* A finished game **resets automatically**: the env's observation is the next game's first, and its
  info carries the finished game under ``final_info`` (``scores`` and ``record``).
* With a seed, env ``i`` starts at ``seed + i`` and draws its later games' seeds from its own RNG,
  so a run is reproducible whatever the timing and the number of workers.
* Workers host ``envs_per_worker`` envs each and step them in lockstep rounds; use about one worker
  per core. The start method is the platform's, or ``forkserver`` once torch is loaded, and workers
  run single-threaded (:mod:`clever._mp`).
"""

from __future__ import annotations

import random
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from typing import Any

from clever._mp import get_context, init_worker
from clever.env.environment import EnvObs, SingleAgentEnv

EnvFn = Callable[[], SingleAgentEnv]
VecStep = tuple[list[EnvObs], list[float], list[bool], list[bool], list[dict[str, Any]]]

try:  # optional: arrays pickle far faster than lists of Python floats
    import numpy as np
except ImportError:  # pragma: no cover - NumPy comes with the [ml] extra, not with the core package
    np = None  # type: ignore[assignment]


@dataclass(frozen=True)
class SingleAgentEnvFactory:
    """A picklable recipe for a :class:`SingleAgentEnv` with fresh opponents (by registry name)."""

    opponents: tuple[str, ...] = ()
    learner: int = 0
    env_kwargs: dict[str, Any] = field(default_factory=dict, hash=False)

    def __call__(self) -> SingleAgentEnv:
        return SingleAgentEnv(list(self.opponents), learner=self.learner, **self.env_kwargs)


def _compact(obs: EnvObs) -> EnvObs:
    """Observation and mask as NumPy arrays (float32, bool), else as stdlib arrays (``f``, ``b``).

    Both pickle as raw bytes, far faster than lists of Python objects, and both expose the buffer
    protocol (``torch.frombuffer``, ``numpy.frombuffer``).
    """
    if not obs:
        return obs
    if np is None:
        return {'observation': array('f', obs['observation']), 'action_mask': array('b', obs['action_mask'])}
    return {
        'observation': np.asarray(obs['observation'], dtype=np.float32),
        'action_mask': np.asarray(obs['action_mask'], dtype=np.bool_),
    }


class _AutoResetEnv:
    """One env plus the auto-reset and seeding both vector envs share."""

    def __init__(self, env: SingleAgentEnv, compact: bool = False) -> None:
        self.env = env
        self.compact = compact
        self.rng: random.Random | None = None

    def reset(self, seed: int | None) -> tuple[EnvObs, dict[str, Any]]:
        self.rng = random.Random(seed) if seed is not None else None
        obs, info = self.env.reset(seed)
        return self._out(obs), info

    def step(self, action: int) -> tuple[EnvObs, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            seed = self.rng.randrange(2**31) if self.rng is not None else None
            obs, reset_info = self.env.reset(seed)
            info = {**reset_info, 'final_info': info}
        return self._out(obs), reward, terminated, truncated, info

    def _out(self, obs: EnvObs) -> EnvObs:
        return _compact(obs) if self.compact else obs


def _transpose(results: Sequence[tuple[Any, ...]]) -> VecStep:
    obs, rewards, terminated, truncated, infos = zip(*results, strict=True)
    return list(obs), list(rewards), list(terminated), list(truncated), list(infos)


class SyncVectorEnv:
    """Steps the envs one after another in this process.

    Args:
        env_fns: one zero-argument env factory per env (e.g. :class:`SingleAgentEnvFactory`).
        compact: observations and masks as arrays (NumPy's if installed, else the stdlib's), which
            pickle far faster: use it with :class:`SubprocVectorEnv`.
    """

    def __init__(self, env_fns: Sequence[EnvFn], compact: bool = False) -> None:
        self.envs = [_AutoResetEnv(fn(), compact) for fn in env_fns]
        self.num_envs = len(self.envs)
        self.action_space = self.envs[0].env.action_space
        self.observation_size = self.envs[0].env.observation_size
        self._pending: VecStep | None = None

    def reset(self, seed: int | None = None) -> tuple[list[EnvObs], list[dict[str, Any]]]:
        pairs = [env.reset(None if seed is None else seed + i) for i, env in enumerate(self.envs)]
        return [p[0] for p in pairs], [p[1] for p in pairs]

    def step(self, actions: Sequence[int]) -> VecStep:
        if len(actions) != self.num_envs:
            raise ValueError(f'expected {self.num_envs} actions, got {len(actions)}')
        return _transpose([env.step(a) for env, a in zip(self.envs, actions, strict=True)])

    def step_async(self, actions: Sequence[int]) -> None:
        """As :meth:`SubprocVectorEnv.step_async` (the step happens here, at once)."""
        self._pending = self.step(actions)

    def step_wait(self) -> VecStep:
        pending, self._pending = self._pending, None
        if pending is None:
            raise RuntimeError('step_wait() without step_async()')
        return pending

    def close(self) -> None:
        pass

    def __enter__(self) -> SyncVectorEnv:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _worker(remote: Connection, parent_remote: Connection, env_fns: Sequence[EnvFn], compact: bool) -> None:
    """Host a group of envs; every command carries one argument per hosted env."""
    parent_remote.close()
    init_worker()
    envs = [_AutoResetEnv(fn(), compact) for fn in env_fns]
    try:
        while True:
            cmd, args = remote.recv()
            if cmd == 'step':
                remote.send([env.step(a) for env, a in zip(envs, args, strict=True)])
            elif cmd == 'reset':
                remote.send([env.reset(seed) for env, seed in zip(envs, args, strict=True)])
            elif cmd == 'spaces':
                remote.send((envs[0].env.action_space, envs[0].env.observation_size))
            elif cmd == 'close':
                break
    except (EOFError, KeyboardInterrupt):  # the parent went away
        pass
    finally:
        remote.close()


class SubprocVectorEnv:
    """Runs the envs in worker processes and steps them in parallel.

    Every step is a lockstep round that lasts as long as the slowest worker; hosting several envs
    per worker (``envs_per_worker``) amortises the round trip and evens out the per-step cost (a step
    that ends a game and resets is slower).

    Args:
        env_fns: one zero-argument env factory per env, sent to the workers, so it must pickle under
            the start method: a :class:`SingleAgentEnvFactory` or a ``functools.partial``, not a lambda.
        compact: see :class:`SyncVectorEnv`.
        context: the multiprocessing start method (default: see :mod:`clever._mp`).
        envs_per_worker: how many consecutive envs each worker hosts.

    Use it as a context manager (or call :meth:`close`) to stop the workers.
    """

    def __init__(
        self,
        env_fns: Sequence[EnvFn],
        compact: bool = False,
        context: str | None = None,
        envs_per_worker: int = 1,
    ) -> None:
        if envs_per_worker < 1:
            raise ValueError('envs_per_worker must be at least 1')
        ctx = get_context(context)
        self.num_envs = len(env_fns)
        groups = [list(env_fns[k : k + envs_per_worker]) for k in range(0, self.num_envs, envs_per_worker)]
        self._sizes = [len(g) for g in groups]
        self._remotes: list[Connection] = []
        self._processes: list[Any] = []
        self._closed = False
        for group in groups:
            remote, child = ctx.Pipe()
            process = ctx.Process(  # type: ignore[attr-defined]  # typeshed types get_context() loosely
                target=_worker, args=(child, remote, group, compact), daemon=True
            )
            process.start()
            child.close()
            self._remotes.append(remote)
            self._processes.append(process)
        self._remotes[0].send(('spaces', None))
        self.action_space, self.observation_size = self._remotes[0].recv()

    def _split(self, values: Sequence[Any]) -> list[list[Any]]:
        out, k = [], 0
        for size in self._sizes:
            out.append(list(values[k : k + size]))
            k += size
        return out

    def reset(self, seed: int | None = None) -> tuple[list[EnvObs], list[dict[str, Any]]]:
        for remote, chunk in zip(
            self._remotes, self._split([None if seed is None else seed + i for i in range(self.num_envs)]), strict=True
        ):
            remote.send(('reset', chunk))
        pairs = [pair for remote in self._remotes for pair in remote.recv()]
        return [p[0] for p in pairs], [p[1] for p in pairs]

    def step(self, actions: Sequence[int]) -> VecStep:
        self.step_async(actions)
        return self.step_wait()

    def step_async(self, actions: Sequence[int]) -> None:
        """Send the actions and return at once; collect the results with :meth:`step_wait`."""
        if len(actions) != self.num_envs:
            raise ValueError(f'expected {self.num_envs} actions, got {len(actions)}')
        for remote, chunk in zip(self._remotes, self._split(actions), strict=True):
            remote.send(('step', chunk))

    def step_wait(self) -> VecStep:
        return _transpose([result for remote in self._remotes for result in remote.recv()])

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for remote in self._remotes:
            try:
                remote.send(('close', None))
            except (BrokenPipeError, OSError):
                pass
        for process in self._processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
        for remote in self._remotes:
            remote.close()

    def __enter__(self) -> SubprocVectorEnv:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # pragma: no cover - interpreter shutdown
            pass
