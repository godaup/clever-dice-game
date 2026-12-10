"""Imitation learning: clone a teacher agent's decisions into a :class:`~clever.ml.model.PolicyValueNet`.

:func:`collect` plays seeded games (across processes if asked) and records, for every decision a
teacher seat makes, the encoded game from that seat's view, the legal-action mask, the teacher's
action and a value target. :func:`train_imitation` fits the policy head to the teacher's actions
(cross-entropy) and the value head to the targets.

The value target is the rest of the env's ``dense`` return: the seat's final margin minus its margin
at the decision, where the margin is the own score minus the opponents' mean (solo: the own score).
That is what PPO's critic learns, so a cloned network starts PPO with a useful one.
"""

from __future__ import annotations

from array import array
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from clever._mp import get_context, init_worker
from clever.agents import Agent, resolve_agent
from clever.engine import Action, Game
from clever.env import DEFAULT_ENCODER, ActionSpace, build_encoder
from clever.env.environment import DEFAULT_SHEET
from clever.ml.model import VALUE_SCALE, PolicyValueNet
from clever.sheets import load_sheet

# The default teacher tables: solo, and full tables of the teacher.
DEFAULT_TABLES: tuple[tuple[str, ...], ...] = (('lookahead',), ('lookahead',) * 2, ('lookahead',) * 3)


@dataclass
class Dataset:
    """Recorded teacher decisions as tensors."""

    obs: torch.Tensor  # [N, obs_size] float32
    mask: torch.Tensor  # [N, n_actions] bool
    action: torch.Tensor  # [N] int64
    value: torch.Tensor  # [N] float32: the scaled rest of the dense return
    players: torch.Tensor  # [N] int8: the table size of each row

    def __len__(self) -> int:
        return int(self.action.shape[0])

    def save(self, path: str) -> None:
        torch.save(self.__dict__, path)

    @classmethod
    def load(cls, path: str) -> Dataset:
        return cls(**torch.load(path, weights_only=True))

    @classmethod
    def concat(cls, parts: Sequence[Dataset]) -> Dataset:
        return cls(*(torch.cat([getattr(p, k) for p in parts]) for k in ('obs', 'mask', 'action', 'value', 'players')))


def margin(game: Game, seat: int) -> float:
    """The own score minus the opponents' mean (solo: the own score), as the ``dense`` reward counts it."""
    scores = [s.total for s in game.scores()]
    n = len(scores)
    return scores[seat] - ((sum(scores) - scores[seat]) / (n - 1) if n > 1 else 0.0)


# One game: (game index, base seed, the seats' agent names, whose decisions to record, sheet, encoder)
Job = tuple[int, int, tuple[str, ...], tuple[int, ...], str, str]
Rows = tuple[bytes, bytes, list[int], list[float]]


def _collect_game(job: Job) -> Rows:
    index, seed, lineup, recorded, sheet_id, encoder_name = job
    sheet = load_sheet(sheet_id)
    encoder = build_encoder(encoder_name, sheet)
    space = ActionSpace(sheet)
    n = len(lineup)
    dice_seed = seed * 1_000_003 + index
    seats = [lineup[(k + index) % n] for k in range(n)]  # rotate the lineup over the games
    agents: list[Agent] = [resolve_agent(name).build() for name in seats]
    for seat, agent in enumerate(agents):  # seeded as play_match seeds them
        agent.reset(dice_seed * 1000 + seat + 1)
    record = {seat for seat in range(n) if (seat + index) % n in recorded}  # seat plays lineup[(seat + index) % n]
    game = Game(sheet, n, seed=dice_seed)
    rows: dict[int, list[tuple[list[float], list[bool], int, float]]] = {seat: [] for seat in record}
    decision = game.start()
    while decision is not None:
        moves: dict[int, Action] = {}
        for seat in decision.seats:
            agent = agents[seat]
            action = agent.decide(game.observe(seat, agent.needs_position))
            if seat in record:
                rows[seat].append(
                    (encoder.encode(game, seat), space.mask(game.legal[seat]), space.index(action), margin(game, seat))
                )
            moves[seat] = action
        decision = game.step(moves)
    obs, masks, actions, values = array('f'), bytearray(), [], []
    for seat, seat_rows in rows.items():
        final = margin(game, seat)
        for x, m, a, now in seat_rows:
            obs.extend(x)
            masks.extend(bytes(m))
            actions.append(a)
            values.append((final - now) * VALUE_SCALE)
    return obs.tobytes(), bytes(masks), actions, values


def collect(
    games: int,
    tables: Sequence[Sequence[str]] = DEFAULT_TABLES,
    teacher: str | None = None,
    seed: int = 0,
    processes: int = 1,
    sheet: str = DEFAULT_SHEET,
    encoder: str = DEFAULT_ENCODER,
    log: Callable[[str], None] | None = None,
) -> Dataset:
    """Play ``games`` games, cycling through ``tables`` (agent names per seat), and record the teacher.

    The teacher's seats (every seat by default, else those of the agent named ``teacher``) are
    recorded; the lineup rotates over the games so every seat is seen.
    """
    sheet_data = load_sheet(sheet)
    size = build_encoder(encoder, sheet_data).size
    n_actions = ActionSpace(sheet_data).n
    jobs: list[Job] = []
    for g in range(games):
        lineup = tuple(tables[g % len(tables)])
        recorded = tuple(k for k, name in enumerate(lineup) if teacher is None or name == teacher)
        jobs.append((g, seed, lineup, recorded, sheet, encoder))
    obs_blocks: list[bytes] = []
    masks: list[bytes] = []
    actions: list[int] = []
    values: list[float] = []
    players: list[int] = []

    def consume(results: Iterable[Rows]) -> None:
        for done, (job, (o, m, a, v)) in enumerate(zip(jobs, results, strict=True), start=1):
            obs_blocks.append(o)
            masks.append(m)
            actions.extend(a)
            values.extend(v)
            players.extend([len(job[2])] * len(a))
            if log is not None and done % max(1, games // 10) == 0:
                log(f'{done}/{games} games, {len(actions)} decisions')

    if processes > 1:
        with get_context().Pool(processes, initializer=init_worker) as pool:
            consume(pool.imap(_collect_game, jobs, chunksize=max(1, min(16, games // (processes * 8)))))
    else:
        consume(map(_collect_game, jobs))
    obs = torch.frombuffer(bytearray(b''.join(obs_blocks)), dtype=torch.float32).view(-1, size)
    mask = torch.frombuffer(bytearray(b''.join(masks)), dtype=torch.uint8).view(-1, n_actions).bool()
    return Dataset(
        obs,
        mask,
        torch.tensor(actions, dtype=torch.int64),
        torch.tensor(values, dtype=torch.float32),
        torch.tensor(players, dtype=torch.int8),
    )


def resolve_device(name: str) -> torch.device:
    """``'auto'``: CUDA when available, else the CPU."""
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def train_imitation(
    model: PolicyValueNet,
    data: Dataset,
    epochs: int = 10,
    batch_size: int = 1024,
    lr: float = 1e-3,
    value_coef: float = 1.0,
    val_fraction: float = 0.05,
    seed: int = 0,
    device: str = 'auto',
    log: Callable[[str], None] | None = print,
) -> dict[str, Any]:
    """Fit ``model`` to ``data`` (cosine-decayed learning rate); returns the held-out metrics.

    Metrics: ``val_accuracy`` (the network's most likely action is the teacher's), ``val_value_mse``
    (scaled) and ``val_value_mae`` (in points), and the final ``train_loss``.
    """
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(data), generator=gen)
    n_val = max(1, int(len(data) * val_fraction))
    val, train = order[:n_val], order[n_val:]
    target = resolve_device(device)
    model.to(target)
    store = data
    if target.type == 'cuda' and data.obs.numel() * 4 < 6 * 2**30:  # the whole set fits on the card
        store = Dataset(*(t.to(target) for t in (data.obs, data.mask, data.action, data.value, data.players)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(train) + batch_size - 1) // batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    ce = nn.CrossEntropyLoss()
    metrics: dict[str, Any] = {}
    for epoch in range(epochs):
        model.train()
        perm = train[torch.randperm(len(train), generator=gen)]
        total, batches = 0.0, 0
        for start in range(0, len(perm), batch_size):
            idx = perm[start : start + batch_size].to(store.obs.device)
            obs, mask = store.obs[idx].to(target), store.mask[idx].to(target)
            action, value_target = store.action[idx].to(target), store.value[idx].to(target)
            logits, value = model(obs, mask)
            loss = ce(logits, action) + value_coef * nn.functional.mse_loss(value, value_target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            total += loss.item()
            batches += 1
        metrics = {'train_loss': total / max(1, batches), **evaluate(model, store, val)}
        if log is not None:
            log(
                f'epoch {epoch + 1}/{epochs}: loss {metrics["train_loss"]:.4f}  val acc {metrics["val_accuracy"]:.4f}'
                f'  value mae {metrics["val_value_mae"]:.2f} points'
            )
    model.cpu().eval()
    return metrics


def evaluate(model: PolicyValueNet, data: Dataset, idx: torch.Tensor) -> dict[str, float]:
    """How often the network's most likely action is the teacher's, and its value error, on rows ``idx``."""
    model.eval()
    device = next(model.parameters()).device
    correct, squared, absolute, count = 0.0, 0.0, 0.0, 0
    with torch.inference_mode():
        for chunk in idx.split(8192):
            chunk = chunk.to(data.obs.device)
            logits, value = model(data.obs[chunk].to(device), data.mask[chunk].to(device))
            error = value - data.value[chunk].to(device)
            correct += float((logits.argmax(dim=1) == data.action[chunk].to(device)).sum())
            squared += float((error**2).sum())
            absolute += float(error.abs().sum())
            count += len(chunk)
    count = max(1, count)
    return {
        'val_accuracy': correct / count,
        'val_value_mse': squared / count,
        'val_value_mae': absolute / count / VALUE_SCALE,
    }
