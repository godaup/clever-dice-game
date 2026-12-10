"""Proximal Policy Optimization on vector environments: solo games, tables with agents, a league.

The learner plays one seat of every env (:class:`~clever.env.SingleAgentEnv`). Env ``i`` is a table
of ``tables[i % len(tables)]`` players (1 = the solo game); the learner's seat rotates over the envs,
and the other seats are drawn from ``opponents`` (registry names or ``neural:<checkpoint>``). With
``league`` the learner's own snapshots join that pool as it trains (self-play against its recent
past). Rewards are the env's ``dense`` reward (the change of the own score minus the opponents'
mean; solo: of the own score) times :data:`~clever.ml.model.VALUE_SCALE`, so a game's return is its
final margin (solo: its score), the target the imitation value head learned. Games are short (about
35 decisions per seat), so ``gamma`` is 1.

Env groups are stepped in a pipeline: while one group of worker processes simulates, the learner
picks the actions of the other.
"""

from __future__ import annotations

import os
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Categorical

from clever.env import DEFAULT_ENCODER, EnvObs, SingleAgentEnvFactory, SubprocVectorEnv, SyncVectorEnv
from clever.env.environment import DEFAULT_SHEET
from clever.env.vector import np
from clever.ml.imitation import resolve_device
from clever.ml.model import VALUE_SCALE, PolicyValueNet, check_fit, save_checkpoint, variant_meta

VectorEnv = SyncVectorEnv | SubprocVectorEnv


@dataclass
class PPOConfig:
    """Training settings; see the module docstring."""

    tables: Sequence[int] = (1,)  # env i plays tables[i % len(tables)] players
    opponents: Sequence[str] = ('heuristic',)  # the pool the other seats are drawn from
    league: bool = False  # add the learner's snapshots to the pool
    snapshot_every: int = 0  # iterations between snapshots (0: none)
    league_size: int = 4  # the newest snapshots kept in the pool
    league_dir: str = 'league'
    sheet: str = DEFAULT_SHEET
    encoder: str = DEFAULT_ENCODER
    device: str = 'auto'  # the learner's: 'auto' (CUDA if available), 'cuda' or 'cpu'
    n_envs: int = 64
    envs_per_worker: int = 8  # 0: every env in this process
    pipeline: int = 2  # env groups stepped in turn
    rollout_steps: int = 128  # learner steps per env per iteration
    iterations: int = 100
    lr: float = 1e-4
    lr_schedule: str = 'constant'  # or 'linear': down to lr * lr_final at the last iteration
    lr_final: float = 0.1
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 2048
    value_coef: float = 0.5
    entropy_coef: float = 0.003
    max_grad_norm: float = 0.5
    seed: int = 0


def learning_rate(config: PPOConfig, iteration: int) -> float:
    """The learning rate of ``iteration`` (from 1) under ``config.lr_schedule``."""
    if config.lr_schedule == 'constant':
        return config.lr
    if config.lr_schedule == 'linear':
        progress = (iteration - 1) / max(1, config.iterations - 1)
        return config.lr * (1.0 - (1.0 - config.lr_final) * min(1.0, progress))
    raise ValueError(f"lr_schedule must be 'constant' or 'linear', not {config.lr_schedule!r}")


def env_layout(config: PPOConfig) -> list[tuple[int, int]]:
    """Per env: (players, the learner's seat)."""
    k = len(config.tables)
    return [(config.tables[i % k], (i // k) % config.tables[i % k]) for i in range(config.n_envs)]


def make_vector_env(config: PPOConfig, pool: Sequence[str], epoch: int, envs: Sequence[int]) -> VectorEnv:
    """The vector env over env indices ``envs``, opponents drawn from ``pool`` (seeded by ``epoch``)."""
    layout = env_layout(config)
    fns = []
    for i in envs:
        players, learner = layout[i]
        rng = random.Random(config.seed * 10_007 + epoch * 1_000_003 + i * 31)
        opponents = tuple(rng.choice(list(pool)) for _ in range(players - 1))
        env_kwargs = {'reward': 'dense', 'sheet': config.sheet, 'encoder': config.encoder}
        fns.append(SingleAgentEnvFactory(opponents, learner=learner, env_kwargs=env_kwargs))
    if config.envs_per_worker <= 0:
        return SyncVectorEnv(fns, compact=True)
    return SubprocVectorEnv(fns, compact=True, envs_per_worker=config.envs_per_worker)


def env_groups(config: PPOConfig) -> list[list[int]]:
    """Env indices per pipeline group."""
    k = max(1, min(config.pipeline, config.n_envs)) if config.envs_per_worker > 0 else 1
    bounds = [round(g * config.n_envs / k) for g in range(k + 1)]
    return [list(range(bounds[g], bounds[g + 1])) for g in range(k)]


def train_ppo(
    model: PolicyValueNet,
    config: PPOConfig,
    log: Callable[[str], None] | None = print,
    on_iteration: Callable[[int, dict[str, float]], None] | None = None,
) -> list[dict[str, float]]:
    """Improve ``model`` in place with PPO; returns the metrics of every iteration.

    Metrics: ``score`` (mean final score of the learner's solo games finished in the iteration),
    ``win_rate`` and ``margin`` (its table games: first place, shared wins counting fractionally,
    and the own score minus the best opponent's), ``games``, the losses, ``approx_kl``,
    ``steps_per_sec`` and ``lr``.
    """
    check_fit(model, variant_meta(config.sheet, config.encoder))
    torch.manual_seed(config.seed)
    device = resolve_device(config.device)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.lr, eps=1e-5)
    pool = list(config.opponents)
    history: list[dict[str, float]] = []
    rollouts = _Rollouts(config, pool, 0, device)
    steps_done = 0
    try:
        for iteration in range(1, config.iterations + 1):
            start = time.time()
            lr = learning_rate(config, iteration)
            for group in opt.param_groups:
                group['lr'] = lr
            model.eval()
            batch, next_value, stats = rollouts.collect(model)
            advantages = _gae(
                batch['reward'], batch['value'], batch['done'], next_value, config.gamma, config.gae_lambda
            )
            returns = advantages + torch.stack(batch['value'])
            losses = _update(
                model,
                opt,
                config,
                torch.cat(batch['x']),
                torch.cat(batch['mask']),
                torch.cat(batch['action']),
                torch.cat(batch['logp']),
                advantages.flatten(),
                returns.flatten(),
            )
            steps = config.rollout_steps * config.n_envs
            steps_done += steps
            solo, table = stats['solo_games'], stats['table_games']
            metrics = {
                'iteration': float(iteration),
                'steps': float(steps_done),
                'games': solo + table,
                'score': stats['score'] / solo if solo else float('nan'),
                'win_rate': stats['wins'] / table if table else float('nan'),
                'margin': stats['margin'] / table if table else float('nan'),
                'steps_per_sec': steps / (time.time() - start),
                'lr': lr,
                **losses,
            }
            history.append(metrics)
            if log is not None:
                parts = [f'iter {iteration}/{config.iterations}']
                if solo:
                    parts.append(f'solo {metrics["score"]:.1f} ({int(solo)})')
                if table:
                    parts.append(f'win {metrics["win_rate"]:.3f} margin {metrics["margin"]:+.1f} ({int(table)})')
                parts.append(
                    f'pi {losses["policy_loss"]:.3f} v {losses["value_loss"]:.4f} H {losses["entropy"]:.3f}'
                    f' kl {losses["approx_kl"]:.4f} | {metrics["steps_per_sec"]:.0f} steps/s'
                )
                log(' | '.join(parts))
            if on_iteration is not None:
                on_iteration(iteration, metrics)
            if config.league and config.snapshot_every and iteration % config.snapshot_every == 0:
                pool = _snapshot(model, config, iteration, pool)
                if iteration < config.iterations:  # new opponents: rebuild the envs
                    rollouts.close()
                    rollouts = _Rollouts(config, pool, iteration, device)
    finally:
        rollouts.close()
        model.cpu().eval()
    return history


class _Rollouts:
    """Collects rollouts from the env groups in a pipeline, reassembled in env order."""

    def __init__(self, config: PPOConfig, pool: Sequence[str], epoch: int, device: torch.device) -> None:
        self.config, self.device = config, device
        self.layout = env_layout(config)
        self.groups = env_groups(config)
        self.vecs = [make_vector_env(config, pool, epoch, group) for group in self.groups]
        self.obs = [vec.reset(config.seed * 7919 + epoch * 104_729 + g * 65_537)[0] for g, vec in enumerate(self.vecs)]

    def close(self) -> None:
        for vec in self.vecs:
            vec.close()

    def collect(self, model: PolicyValueNet) -> tuple[dict[str, list[torch.Tensor]], torch.Tensor, dict[str, float]]:
        """One rollout: per-step tensors (env order), the bootstrap values and the games' results."""
        steps, n_groups = self.config.rollout_steps, len(self.groups)
        buf: list[list[dict[str, torch.Tensor]]] = [[] for _ in range(n_groups)]
        stats = {'solo_games': 0.0, 'score': 0.0, 'table_games': 0.0, 'wins': 0.0, 'margin': 0.0}
        for t in range(steps):
            for g, vec in enumerate(self.vecs):
                if t > 0:
                    self._receive(g, buf[g][-1], stats)  # simulated while the learner acted for the others
                x, m = _batch(self.obs[g], self.device)
                with torch.no_grad():
                    logits, value = model(x, m)
                    dist = Categorical(logits=logits)
                    action = dist.sample()
                buf[g].append({'x': x, 'mask': m, 'action': action, 'logp': dist.log_prob(action), 'value': value})
                vec.step_async(action.tolist())
        for g in range(n_groups):
            self._receive(g, buf[g][-1], stats)
        batch = {
            key: [torch.cat([buf[g][t][key] for g in range(n_groups)]) for t in range(steps)]
            for key in ('x', 'mask', 'action', 'logp', 'value', 'reward', 'done')
        }
        with torch.no_grad():
            next_value = torch.cat([model(*_batch(self.obs[g], self.device))[1] for g in range(n_groups)])
        return batch, next_value, stats

    def _receive(self, g: int, step: dict[str, torch.Tensor], stats: dict[str, float]) -> None:
        obs, reward, terminated, truncated, infos = self.vecs[g].step_wait()
        self.obs[g] = obs
        done = [a or b for a, b in zip(terminated, truncated, strict=True)]
        step['reward'] = torch.tensor(reward, dtype=torch.float32, device=self.device) * VALUE_SCALE
        step['done'] = torch.tensor(done, dtype=torch.float32, device=self.device)
        for local, (finished, info) in enumerate(zip(done, infos, strict=True)):
            if finished:
                players, me = self.layout[self.groups[g][local]]
                scores = info['final_info']['scores']
                if players == 1:
                    stats['solo_games'] += 1
                    stats['score'] += scores[0]
                    continue
                best = max(s for j, s in enumerate(scores) if j != me)
                top = max(scores)
                stats['table_games'] += 1
                stats['wins'] += 1.0 / scores.count(top) if scores[me] == top else 0.0
                stats['margin'] += scores[me] - best


def _batch(observations: Sequence[EnvObs], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack the envs' observations and masks (arrays) into tensors on ``device``."""
    if np is not None:
        x = torch.from_numpy(np.stack([o['observation'] for o in observations]))
        m = torch.from_numpy(np.stack([o['action_mask'] for o in observations]))
    else:  # stdlib arrays
        x = torch.tensor([list(o['observation']) for o in observations], dtype=torch.float32)
        m = torch.tensor([list(o['action_mask']) for o in observations], dtype=torch.bool)
    return x.to(device, non_blocking=True), m.to(device, non_blocking=True)


def _snapshot(model: PolicyValueNet, config: PPOConfig, iteration: int, pool: list[str]) -> list[str]:
    """Save a league snapshot and put it in the pool, keeping the newest ``league_size``."""
    path = os.path.abspath(os.path.join(config.league_dir, f'snapshot-{iteration:06d}.pt'))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_checkpoint(path, model, config.sheet, config.encoder, iteration=iteration, source='league')
    scripted = [p for p in pool if not p.startswith('neural:')]
    neural = [p for p in pool if p.startswith('neural:')] + [f'neural:{path}']
    return scripted + neural[-config.league_size :]


def _gae(
    rewards: list[torch.Tensor],
    values: list[torch.Tensor],
    dones: list[torch.Tensor],
    next_value: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    """Generalized advantage estimates ``[T, n_envs]``; ``dones[t]`` ends the game after step ``t``."""
    advantages = torch.zeros(len(rewards), next_value.shape[0], device=next_value.device)
    running = torch.zeros_like(next_value)
    for t in reversed(range(len(rewards))):
        following = next_value if t == len(rewards) - 1 else values[t + 1]
        alive = 1.0 - dones[t]
        delta = rewards[t] + gamma * following * alive - values[t]
        running = delta + gamma * lam * alive * running
        advantages[t] = running
    return advantages


def _update(
    model: PolicyValueNet,
    opt: torch.optim.Optimizer,
    config: PPOConfig,
    x: torch.Tensor,
    mask: torch.Tensor,
    action: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
) -> dict[str, float]:
    model.train()
    n = x.shape[0]
    totals = {'policy_loss': 0.0, 'value_loss': 0.0, 'entropy': 0.0, 'approx_kl': 0.0, 'clip_frac': 0.0}
    batches = 0
    for _ in range(config.epochs):
        for idx in torch.randperm(n, device=x.device).split(config.minibatch):
            logits, value = model(x[idx], mask[idx])
            dist = Categorical(logits=logits)
            logp = dist.log_prob(action[idx])
            adv = advantages[idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            ratio = (logp - old_logp[idx]).exp()
            policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - config.clip, 1 + config.clip) * adv).mean()
            value_loss = nn.functional.mse_loss(value, returns[idx])
            entropy = dist.entropy().mean()
            loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            opt.step()
            with torch.no_grad():
                totals['approx_kl'] += float((old_logp[idx] - logp).mean())
                totals['clip_frac'] += float(((ratio - 1).abs() > config.clip).float().mean())
            totals['policy_loss'] += policy_loss.item()
            totals['value_loss'] += value_loss.item()
            totals['entropy'] += entropy.item()
            batches += 1
    return {k: v / max(1, batches) for k, v in totals.items()}
