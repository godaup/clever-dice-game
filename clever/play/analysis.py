"""Move analysis and the coach: every decision rated by its expected loss, from rollouts to the end.

For a decision of one seat, :func:`rate` takes the move played and the best few moves of a rollout
policy (the bundled network when PyTorch is installed, else ``heuristic``), plays each on forks of
the game (:meth:`~clever.engine.Position.fork`) over the same sampled future rolls, and plays on to
the end of the game with the policy for every seat. The rolls are common random numbers keyed by
their place in the game (:class:`KeyedDice`): every candidate meets the same dice in the same roll of
the same turn, however its own play goes, so the difference between two candidates is not swamped
by dice noise. A move's value is the seat's expected final score (solo) or margin (the own score
minus the opponents' mean, at a table). Nothing in the game is hidden, so this is exact up to the
sampled dice and the policy's own play.

:func:`analyse` does this for every decision of one seat in a :class:`~clever.engine.GameRecord`:

* a move's **loss**: the best candidate's value minus the played move's, with the standard error of
  their paired differences;
* a **label**: ``best``, ``good`` (within the noise or under :data:`GOOD` points), ``inaccuracy``,
  ``mistake`` or ``blunder`` (:data:`LABELS`), only when the loss clearly exceeds the noise;
* a **reason**: what the better move does that the played one does not, from its immediate effect
  (a fox, an action, the dice it leaves for the next roll, the dice it puts on the platter for the
  others) and from the rollouts (the areas where the points go missing, the opponents' gain);
* the **key moments** (the costliest moves) and **patterns** over the game (where the points went
  missing, actions left unused, what set the foxes' value).

The coach (:func:`advise`) rates the open decision of a live game the same way. Reports hold
:data:`~clever.i18n.Message` objects; :func:`localize` renders them in a language.
"""

from __future__ import annotations

import importlib.util
import math
import random
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from clever._mp import get_context, init_worker
from clever.agents import Agent, build_agent, resolve_agent
from clever.engine import (
    ACTIVE,
    PLATTER,
    POOL,
    Action,
    DecisionKind,
    DecisionPoint,
    Game,
    GameRecord,
    Position,
    Roll,
    ScriptedDice,
)
from clever.engine.game import ROLLS_PER_TURN
from clever.i18n import ENGLISH, Message, Translator, join, msg
from clever.play.words import action_count, action_name, die_message, move_message
from clever.sheets import load_sheet

LABELS: tuple[tuple[float, str], ...] = ((10.0, 'blunder'), (5.0, 'mistake'), (2.0, 'inaccuracy'))
GOOD = 2.0  # a loss under this many points is good play
CONFIDENCE = 2.0  # standard errors a loss must exceed to count as one
KINDS = {
    DecisionKind.ACTIVE_PICK.value: 'your active picks',
    DecisionKind.PASSIVE_PICK.value: 'your passive picks',
    DecisionKind.EXTRA_DIE.value: 'your extra dice',
    DecisionKind.BONUS.value: 'placing bonuses',
    DecisionKind.RETURN.value: 'your returns',
}
FOXES = 'foxes'


def default_policy(sheet_id: str = 'ganz_schoen_clever') -> str:
    """The rollout policy: the bundled network with PyTorch installed (on its sheet), else ``heuristic``."""
    if importlib.util.find_spec('torch') is not None and resolve_agent('neural').plays(sheet_id):
        return 'neural'
    return 'heuristic'


def policy_for(policy: str | None, sheet_id: str) -> str:
    """The policy to rate with on a sheet: the one asked for if it plays the sheet, else the default."""
    if policy is not None and resolve_agent(policy).plays(sheet_id):
        return policy
    return default_policy(sheet_id)


def label(loss: float, se: float, best: bool) -> str:
    """The verdict for a move that lost ``loss`` points (standard error ``se``) against the best candidate."""
    if best or loss < max(GOOD, CONFIDENCE * se):
        return 'best' if best else 'good'
    return next(name for threshold, name in LABELS + ((0.0, 'inaccuracy'),) if loss >= threshold)


def margin(game: Game, seat: int) -> float:
    """The seat's score minus the opponents' mean (solo: the score)."""
    totals = [s.total for s in game.scores()]
    if game.n == 1:
        return float(totals[0])
    return totals[seat] - (sum(totals) - totals[seat]) / (game.n - 1)


# -- rollout policies --------------------------------------------------------------------------------
class RolloutPolicy:
    """An agent that ranks a decision's moves and plays the rollouts (batched for a network)."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.agent: Agent = build_agent(name)

    def reset(self, seed: int) -> None:
        self.agent.reset(seed)

    def rank(self, game: Game, seat: int) -> list[Action]:
        """The seat's legal moves, the policy's favourite first."""
        agent: Any = self.agent
        obs = game.observe(seat, agent.needs_position)
        if hasattr(agent, 'policy'):  # a network: by probability
            return [action for action, _ in agent.policy(obs)]
        if hasattr(agent, 'rate'):  # a valued agent: by its value
            rated = agent.rate(obs)
            return [a for _, a in sorted(rated, key=lambda va: -va[0] if not math.isnan(va[0]) else math.inf)]
        first = agent.decide(obs)
        return [first] + [a for a in obs.legal if a != first]

    def act(self, requests: Sequence[tuple[Game, int]]) -> list[Action]:
        """The policy's move for each ``(game, seat)``."""
        agent: Any = self.agent
        if hasattr(agent, 'act_batch'):
            return list(agent.act_batch(requests))
        return [agent.decide(game.observe(seat, agent.needs_position)) for game, seat in requests]


_IDLE: dict[str, list[RolloutPolicy]] = {}
_IDLE_LOCK = threading.Lock()


@contextmanager
def rollout_policy(name: str) -> Iterator[RolloutPolicy]:
    """Borrow a policy for one rating: agents keep state while they decide, so a thread has one to itself.

    Returned policies are kept for the next caller (building one may load a network), so there are
    never more of a name than ratings ever ran at the same time.
    """
    with _IDLE_LOCK:
        idle = _IDLE.setdefault(name, [])
        policy = idle.pop() if idle else None
    if policy is None:
        policy = RolloutPolicy(name)
    try:
        yield policy
    finally:
        with _IDLE_LOCK:
            _IDLE[name].append(policy)


# -- rating one decision -----------------------------------------------------------------------------
PARTS = {'gifts': 0, 'active': 1, 'passive': 2, 'solo_passive': 3}


class KeyedDice:
    """Dice whose values depend only on the seed and the roll's place in the game.

    A roll's key is the round, the turn part, the active seat, the roll number and how often that
    roll was made already (rerolls). From it come a value for every die of the sheet and a landing
    order, of which the dice rolled take theirs: two forks of a game that meet the same roll of the
    same turn see the same dice, whatever happened in between. Set :attr:`game` to the game it rolls
    for before it rolls.
    """

    def __init__(self, seed: int, dice: Sequence[str]) -> None:
        self.seed = seed
        self.order = tuple(dice)
        self.game: Game | None = None
        self.attempts: dict[tuple[int, int, int, int], int] = {}

    def roll(self, dice: Sequence[str]) -> Roll:
        game = self.game
        assert game is not None, 'set KeyedDice.game first'
        key = (game.round, PARTS.get(game.part, 7), 7 if game.active is None else game.active, game.roll_number)
        attempt = self.attempts.get(key, 0)
        self.attempts[key] = attempt + 1
        number = self.seed
        for part in (*key, attempt):
            number = number * 64 + part
        rng = random.Random(number)
        values = [int(rng.random() * 6) + 1 for _ in self.order]
        landing = list(range(len(self.order)))
        rng.shuffle(landing)
        rolled = set(dice)
        return [(self.order[i], values[i]) for i in landing if self.order[i] in rolled]


def keyed_fork(position: Position, seed: int) -> Game:
    """A fork of ``position`` whose later rolls are :class:`KeyedDice` from ``seed``."""
    dice = KeyedDice(seed, position.sheet.dice)
    game = dice.game = position.fork(dice=dice)
    return game


@dataclass
class Outcomes:
    """One candidate's rollouts: per sample the value, and the means of the own areas and the others."""

    values: list[float]
    areas: dict[str, float]  # the own expected final points per area, and 'foxes'
    others: float  # the opponents' expected mean total (0 solo)

    @property
    def mean(self) -> float:
        return sum(self.values) / len(self.values)


@dataclass
class _Rollout:
    candidate: int
    game: Game
    decision: DecisionPoint | None


def rate(
    position: Position,
    seat: int,
    candidates: Sequence[Action],
    policy: RolloutPolicy,
    samples: int = 32,
    seed: int = 0,
    others: dict[int, Action] | None = None,
) -> list[Outcomes]:
    """Each candidate of ``seat`` played on forks over the same ``samples`` sampled rolls, to the end.

    ``others`` are the moves of the other seats deciding at the same time (a passive turn, a gift);
    without them the policy decides for them.
    """
    rng = random.Random(seed)
    policy.reset(seed)
    draws = [rng.getrandbits(32) for _ in range(samples)]
    rollouts: list[_Rollout] = []
    for k, action in enumerate(candidates):
        for draw in draws:
            game = keyed_fork(position, draw)
            assert game.decision is not None
            moves = dict(others or {})
            missing = [s for s in game.decision.seats if s != seat and s not in moves]
            moves.update(zip(missing, policy.act([(game, s) for s in missing]), strict=True))
            moves[seat] = action
            rollouts.append(_Rollout(k, game, game.step({s: moves[s] for s in game.decision.seats})))
    open_ = [r for r in rollouts if r.decision is not None]
    while open_:
        requests = [(r, s) for r in open_ for s in r.decision.seats]  # type: ignore[union-attr]
        chosen = policy.act([(r.game, s) for r, s in requests])
        answers: dict[int, dict[int, Action]] = {}
        for (r, s), move in zip(requests, chosen, strict=True):
            answers.setdefault(id(r), {})[s] = move
        for r in open_:
            r.decision = r.game.step(answers[id(r)])
        open_ = [r for r in open_ if r.decision is not None]
    out = []
    for k in range(len(candidates)):
        games = [r.game for r in rollouts if r.candidate == k]
        areas: dict[str, float] = {}
        others_total = 0.0
        for game in games:
            scores = game.scores()
            own = scores[seat]
            for area, points in own.areas.items():
                areas[area] = areas.get(area, 0.0) + points / len(games)
            areas[FOXES] = areas.get(FOXES, 0.0) + own.fox_points / len(games)
            if game.n > 1:
                others_total += (sum(s.total for s in scores) - own.total) / (game.n - 1) / len(games)
        out.append(Outcomes([margin(game, seat) for game in games], areas, others_total))
    return out


def paired(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """The mean of ``a - b`` and its standard error."""
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    n = len(diffs)
    mean = sum(diffs) / n
    if n < 2:
        return mean, math.inf
    return mean, math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1) / n)


def shortlist(game: Game, seat: int, policy: RolloutPolicy, candidates: int, played: Action | None) -> list[Action]:
    """The ``candidates`` moves to compare: the played one first (if any), then the policy's favourites."""
    out = [played] if played is not None else []
    limit = max(candidates, 2) if played is not None else candidates
    for action in policy.rank(game, seat):
        if len(out) >= limit:
            break
        if action not in out:
            out.append(action)
    return out


# -- immediate effects, for the reasons --------------------------------------------------------------
@dataclass(frozen=True)
class Effect:
    """What a move does at once: foxes and actions earned, dice kept for the roll, platter dice."""

    foxes: int
    actions: tuple[tuple[str, int], ...]
    kept: int | None  # active picks before the last roll: the dice left for the next roll
    platter: int | None  # active picks at a table: the highest die on the platter for the others


def effect(game: Game, seat: int, action: Action) -> Effect:
    """The immediate effect of one of the open decision's moves (on a fork; ``game`` is unchanged)."""
    kept = platter = None
    if game.decision is not None and game.decision.kind is DecisionKind.ACTIVE_PICK and action.die is not None:
        face = game.values[action.die]
        pool = [d for d in game.sheet.dice if game.location[d] == POOL and d != action.die]
        last = game.roll_number >= ROLLS_PER_TURN
        kept = 0 if last else sum(1 for d in pool if game.values[d] >= face)
        if game.n > 1:
            fed = [d for d in pool if last or game.values[d] < face]
            fed += [d for d in game.sheet.dice if game.location[d] == PLATTER]
            platter = max((game.values[d] for d in fed), default=0)
    before = game.players[seat]
    fork = keyed_fork(game.position(), 0)
    assert fork.decision is not None
    moves = {s: fork.legal[s][0] for s in fork.decision.seats}
    moves[seat] = action
    fork.step(moves)
    after = fork.players[seat]
    actions = tuple((a, after.earned[a] - before.earned[a]) for a in after.earned)
    return Effect(after.foxes - before.foxes, actions, kept, platter)


def reason(
    played: Effect, best: Effect, played_out: Outcomes, best_out: Outcomes, table: bool, limit: int = 2
) -> Message | None:
    """Why the best move is better, in at most ``limit`` parts; ``None`` if nothing stands out."""
    parts: list[Message] = []
    if best.foxes > played.foxes:
        parts.append(msg('forfeits a fox'))
    for (action, gained), (_, other) in zip(best.actions, played.actions, strict=True):
        if gained > other:
            parts.append(msg('misses {action}', action=msg(action_name(action), 'object')))
    if best.kept is not None and played.kept is not None and best.kept > played.kept:
        n = best.kept - played.kept
        parts.append(msg('burns a die for the next roll') if n == 1 else msg('burns {n} dice for the next roll', n=n))
    if table and best.platter is not None and played.platter is not None and played.platter > best.platter:
        parts.append(msg('feeds the others a {n}', n=played.platter))
    if len(parts) < limit:
        gaps = sorted(((best_out.areas[a] - played_out.areas[a], a) for a in best_out.areas), reverse=True)
        for gap, area in gaps[: limit - len(parts)]:
            if gap < 1.0:
                break
            if area == FOXES:
                parts.append(msg('{vp:.1f} fewer fox points', vp=gap))
            else:
                parts.append(msg('{vp:.1f} fewer points in {area}', vp=gap, area=msg(area, 'area')))
        gain = played_out.others - best_out.others
        if table and len(parts) < limit and gain >= 1.0:
            parts.append(msg('the others score {vp:.1f} more', vp=gain))
    return join(parts[:limit], '; ') if parts else None


# -- analysing a game ---------------------------------------------------------------------------------
Job = tuple[int, Position, int, tuple[Action, ...], dict[int, Action], str, int, int]


def _rate_job(job: Job) -> tuple[int, list[Outcomes]]:
    index, position, seat, candidates, others, policy, samples, seed = job
    with rollout_policy(policy) as rollouts:
        return index, rate(position, seat, candidates, rollouts, samples, seed, others)


@dataclass
class _Decision:
    index: int  # in the record's decisions
    context: dict[str, Any]
    candidates: tuple[Action, ...]  # the played move first
    texts: list[Message]
    effects: list[Effect]


def _context(game: Game, seat: int, names: Sequence[str]) -> dict[str, Any]:
    assert game.decision is not None
    shown = [d for d in game.sheet.dice if game.location[d] in (POOL, PLATTER) or d in game.dice_fields]
    return {
        'round': game.round,
        'part': game.part,
        'roll': game.roll_number if game.part == ACTIVE else 0,
        'kind': game.decision.kind.value,
        'active': game.active,
        'active_name': names[game.active] if game.active is not None and game.active < len(names) else None,
        'dice': [[d, game.values[d], game.location[d]] for d in shown],
        'dice_text': join([die_message(d, game.values[d]) for d in shown]) if game.round else None,
    }


def analyse(
    record: GameRecord,
    seat: int,
    policy: str | None = None,
    samples: int = 32,
    candidates: int = 4,
    seed: int = 0,
    processes: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Rate every decision of ``seat`` in a game (see the module docstring); a JSON-ready report."""
    policy = policy_for(policy, record.sheet)
    game = Game(load_sheet(record.sheet), record.players, dice=ScriptedDice(record.rolls))
    names = record.names or [f'P{s}' for s in range(record.players)]
    decision = game.start()
    found: list[_Decision] = []
    jobs: list[Job] = []
    with rollout_policy(policy) as rollouts:
        for index, step in enumerate(record.decisions):
            if decision is None:
                raise ValueError('the record has decisions left after the game ended')
            if seat in step:
                played = step[seat]
                options = shortlist(game, seat, rollouts, candidates, played)
                others = {s: a for s, a in step.items() if s != seat}
                texts = [move_message(game, seat, a) for a in options]
                effects = [effect(game, seat, a) for a in options]
                found.append(_Decision(index, _context(game, seat, names), tuple(options), texts, effects))
                job_seed = seed * 1_000_003 + index
                jobs.append((index, game.position(), seat, tuple(options), others, policy, samples, job_seed))
            decision = game.step(step)
    final = margin(game, seat) if game.finished else None
    results: dict[int, list[Outcomes]] = {}
    total = len(jobs)
    if progress is not None:
        progress(0, total)
    if processes > 1 and total > 1:
        with get_context().Pool(processes, initializer=init_worker) as pool:
            for index, outcomes in pool.imap_unordered(_rate_job, jobs):
                results[index] = outcomes
                if progress is not None:
                    progress(len(results), total)
    else:
        for job in jobs:
            index, outcomes = _rate_job(job)
            results[index] = outcomes
            if progress is not None:
                progress(len(results), total)
    return _report(found, results, game, seat, policy, samples, final)


def _review(d: _Decision, outcomes: list[Outcomes], table: bool) -> dict[str, Any]:
    means = [o.mean for o in outcomes]
    best = max(range(len(means)), key=lambda k: means[k])
    loss, se = paired(outcomes[best].values, outcomes[0].values) if best else (0.0, 0.0)
    verdict = label(loss, se, best == 0)
    return {
        **d.context,
        'decision': d.index,
        'played': {'move': d.candidates[0].encode(), 'text': d.texts[0]},
        'best': {'move': d.candidates[best].encode(), 'text': d.texts[best]},
        'candidates': [
            {'move': a.encode(), 'text': text, 'value': round(mean, 2)}
            for a, text, mean in sorted(zip(d.candidates, d.texts, means, strict=True), key=lambda x: -x[2])
        ],
        'value': round(means[0], 2),
        'loss': round(max(loss, 0.0), 2),
        'se': round(se, 2),
        'label': verdict,
        'reason': (
            reason(d.effects[0], d.effects[best], outcomes[0], outcomes[best], table)
            if verdict not in ('best', 'good')
            else None
        ),
    }


def _report(
    found: list[_Decision],
    results: dict[int, list[Outcomes]],
    game: Game,
    seat: int,
    policy: str,
    samples: int,
    final: float | None,
) -> dict[str, Any]:
    table = game.n > 1
    reviews = [_review(d, results[d.index], table) for d in found]
    counted = {name: sum(r['label'] == name for r in reviews) for name in ('best', 'good', *dict(LABELS).values())}
    errors = [r for r in reviews if r['label'] not in ('best', 'good')]
    moments = sorted(range(len(reviews)), key=lambda i: -reviews[i]['loss'])
    return {
        'seat': seat,
        'players': game.n,
        'measure': 'margin' if table else 'score',
        'policy': policy,
        'samples': samples,
        'final': None if final is None else round(final, 2),
        'decisions': reviews,
        'summary': {
            'decisions': len(reviews),
            **counted,
            'loss': round(sum(r['loss'] for r in errors), 1),
            'accuracy': round((counted['best'] + counted['good']) / len(reviews), 3) if reviews else 1.0,
        },
        'moments': [i for i in moments if reviews[i]['label'] not in ('best', 'good')][:5],
        'patterns': patterns(reviews, game, seat),
    }


def patterns(reviews: Sequence[dict[str, Any]], game: Game, seat: int) -> list[dict[str, Any]]:
    """Observations over the whole game, most telling first; each ``{kind, text, vp}``."""
    out: list[dict[str, Any]] = []
    errors = [r for r in reviews if r['label'] not in ('best', 'good')]
    lost = sum(r['loss'] for r in errors)
    if not errors:
        out.append({'kind': 'clean', 'text': msg('A clean game: no move cost clearly more than the noise.'), 'vp': 0.0})
    else:
        by_kind: dict[str, float] = {}
        for r in errors:
            by_kind[r['kind']] = by_kind.get(r['kind'], 0.0) + r['loss']
        kind, vp = max(by_kind.items(), key=lambda kv: kv[1])
        out.append(
            {
                'kind': 'decisions',
                'text': msg(
                    'Most points went missing in {where}: {vp:.1f} of {total:.1f}.',
                    where=msg(KINDS[kind]),
                    vp=vp,
                    total=lost,
                ),
                'vp': round(vp, 1),
            }
        )
        by_round: dict[int, float] = {}
        for r in errors:
            by_round[r['round']] = by_round.get(r['round'], 0.0) + r['loss']
        if len(by_round) > 1:
            worst, vp = max(by_round.items(), key=lambda kv: kv[1])
            out.append(
                {
                    'kind': 'round',
                    'text': msg('Your costliest round was round {n} ({vp:.1f} points).', n=worst, vp=vp),
                    'vp': round(vp, 1),
                }
            )
        areas: dict[str, float] = {}
        for r in errors:
            move = r['best']['move']
            area = move[2] if move[0] == 'pick' else (move[1] if move[0] == 'place' else None)
            if area is not None and area != _area(r['played']['move']):
                areas[area] = areas.get(area, 0.0) + r['loss']
        if areas:
            area, vp = max(areas.items(), key=lambda kv: kv[1])
            if vp >= 3.0:
                out.append(
                    {
                        'kind': 'area',
                        'text': msg(
                            'The better moves often went to {area} ({vp:.1f} points).', area=msg(area, 'area'), vp=vp
                        ),
                        'vp': round(vp, 1),
                    }
                )
    player = game.players[seat]
    if game.finished:
        for action in player.earned:
            left = player.available(action)
            if left:
                out.append(
                    {
                        'kind': 'unused',
                        'text': msg('You ended with {actions} unused.', actions=action_count(action, left)),
                        'vp': 0.0,
                    }
                )
        score = game.scores()[seat]
        if score.foxes >= 2:
            low = min(score.areas, key=lambda a: score.areas[a])
            mean = sum(score.areas.values()) / len(score.areas)
            if score.areas[low] < 0.6 * mean:
                out.append(
                    {
                        'kind': 'foxes',
                        'text': msg(
                            'Your weakest area, {area}, set the value of your {n} foxes: {value} points each.',
                            area=msg(low, 'area'),
                            n=score.foxes,
                            value=score.fox_value,
                        ),
                        'vp': 0.0,
                    }
                )
    return out


def _area(move: list[Any]) -> str | None:
    if move[0] == 'pick':
        return str(move[2])
    if move[0] == 'place':
        return str(move[1])
    return None


# -- the coach ----------------------------------------------------------------------------------------
def advise(
    game: Game, seat: int, policy: str | None = None, samples: int = 32, candidates: int = 4, seed: int = 0
) -> list[dict[str, Any]]:
    """The open decision's best moves for ``seat``, best first: ``{move, action, text, value, loss}``.

    ``value`` is the expected final score (solo) or margin; ``loss`` the expected cost against the best.
    """
    if game.decision is None or seat not in game.decision.seats:
        raise ValueError('the seat has no decision to make')
    with rollout_policy(policy_for(policy, game.sheet.id)) as rollouts:
        options = shortlist(game, seat, rollouts, candidates, None)
        if len(options) == 1:
            return [
                {
                    'action': options[0],
                    'move': options[0].encode(),
                    'text': move_message(game, seat, options[0]),
                    'value': None,
                    'loss': 0.0,
                }
            ]
        outcomes = rate(game.position(), seat, options, rollouts, samples, seed)
    ranked = sorted(zip(options, outcomes, strict=True), key=lambda pair: -pair[1].mean)
    top = ranked[0][1].mean
    return [
        {
            'action': action,
            'move': action.encode(),
            'text': move_message(game, seat, action),
            'value': round(out.mean, 1),
            'loss': round(top - out.mean, 1),
        }
        for action, out in ranked
    ]


# -- languages ----------------------------------------------------------------------------------------
def localize(report: dict[str, Any], t: Translator = ENGLISH) -> dict[str, Any]:
    """A copy of a report with every message rendered in the language of ``t``."""
    out = dict(report)
    out['decisions'] = [
        {
            **r,
            'played': {**r['played'], 'text': t.render(r['played']['text'])},
            'best': {**r['best'], 'text': t.render(r['best']['text'])},
            'candidates': [{**c, 'text': t.render(c['text'])} for c in r['candidates']],
            'reason': t.render(r['reason']) if r['reason'] is not None else None,
            'dice_text': t.render(r['dice_text']) if r.get('dice_text') is not None else None,
            'label_text': t(r['label'], 'label'),
        }
        for r in report['decisions']
    ]
    out['patterns'] = [{**p, 'text': t.render(p['text'])} for p in report['patterns']]
    return out


def summary_text(report: dict[str, Any], t: Translator = ENGLISH, moments: int = 5) -> str:
    """A plain-text summary of a report (the CLI's output)."""
    shown = localize(report, t)
    s = shown['summary']
    measure = t('final score') if report['measure'] == 'score' else t('final margin')
    lines = [
        t(
            '{n} decisions rated by {policy} over {samples} sampled rolls each ({measure}).',
            n=s['decisions'],
            policy=report['policy'],
            samples=report['samples'],
            measure=measure,
        ),
        t(
            'Best {best}, good {good}, inaccuracies {inaccuracy}, mistakes {mistake}, blunders {blunder}; '
            'expected points lost: {loss:.1f}.',
            **{k: s[k] for k in ('best', 'good', 'inaccuracy', 'mistake', 'blunder')},
            loss=s['loss'],
        ),
    ]
    if shown['moments']:
        lines.append('')
        lines.append(t('Key moments:'))
    for i in shown['moments'][:moments]:
        r = shown['decisions'][i]
        where = t('round {n}', n=r['round'])
        lines.append(
            f"  {where}: {r['played']['text']}  ({r['label_text']}, -{r['loss']:.1f})"
            + '\n    '
            + t('better: {move}', move=r['best']['text'])
            + (f" ({t('yours: {reason}', reason=r['reason'])})" if r['reason'] else '')
        )
    if shown['patterns']:
        lines.append('')
    lines.extend(f"* {p['text']}" for p in shown['patterns'])
    return '\n'.join(lines)


__all__ = [
    'GOOD',
    'LABELS',
    'Outcomes',
    'RolloutPolicy',
    'advise',
    'analyse',
    'default_policy',
    'effect',
    'label',
    'localize',
    'margin',
    'patterns',
    'rate',
    'reason',
    'rollout_policy',
    'shortlist',
    'summary_text',
]
