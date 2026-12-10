"""Step-based training environments over the engine (no dependency on Gymnasium or PettingZoo).

* :class:`CleverEnv`: a *parallel* multi-agent environment in the style of PettingZoo's
  ``ParallelEnv``. Every step, each seat in ``env.acting`` submits an action index (or a legal
  :class:`~clever.engine.Action`) and the game advances to the next decision. Most decisions have
  one seat; the passive picks (and the round-4 gift) are simultaneous.
* :class:`SingleAgentEnv`: a Gym-style view with one learning seat; the other seats are played by
  agents, which read raw observations.
* :class:`SoloEnv`: the solo game, the first RL target (reward: the final score).

Each acting (and encoded) seat receives ``{'observation': [float, ...], 'action_mask': [bool, ...]}``
(:mod:`clever.env.encoder`, :mod:`clever.env.action_space`), and its info names the decision kind.
Every game is kept as a replayable :class:`~clever.engine.GameRecord`.

Rewards (``reward=``): ``score`` (the final own score), ``margin`` (the final own score minus the
best opponent's), ``win`` (+1 for first place, shared wins included, ``-1/(n-1)`` otherwise) and
``dense`` (every step, the change of the own score minus the opponents' mean; solo: of the own
score; it sums to the final value). Solo games take ``score`` or ``dense``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from clever.agents import Agent, build_agent
from clever.engine import Action, DecisionKind, Game, GameRecord, Observation
from clever.env.action_space import ActionSpace
from clever.env.encoder import DEFAULT_ENCODER, build_encoder
from clever.sheets import load_sheet

REWARDS = ('score', 'margin', 'win', 'dense')
DEFAULT_SHEET = 'ganz_schoen_clever'

EnvObs = dict[str, Any]
StepResult = tuple[dict[int, EnvObs], dict[int, float], dict[int, bool], dict[int, bool], dict[int, dict[str, Any]]]


class CleverEnv:
    """Parallel multi-agent environment for 1-4 players (see the module docstring).

    Args:
        players: seats at the table (1 = the solo game).
        sheet: the variant.
        reward: one of :data:`REWARDS`; ``score`` for solo games and ``margin`` otherwise by default.
        encoder: the encoder's name.
    """

    def __init__(
        self,
        players: int = 2,
        sheet: str = DEFAULT_SHEET,
        reward: str | None = None,
        encoder: str = DEFAULT_ENCODER,
    ) -> None:
        if not 1 <= players <= 4:
            raise ValueError(f'1 to 4 players, not {players}')
        reward = reward or ('score' if players == 1 else 'margin')
        if reward not in REWARDS:
            raise ValueError(f'reward must be one of {REWARDS}, not {reward!r}')
        if players == 1 and reward in ('margin', 'win'):
            raise ValueError(f'a solo game has no {reward!r} reward; use score or dense')
        self.players = players
        self.sheet_id = sheet
        self.sheet = load_sheet(sheet)
        self.reward_mode = reward
        self.action_space = ActionSpace(self.sheet)
        self.encoder = build_encoder(encoder, self.sheet)
        self.possible_agents: list[int] = list(range(players))
        self.agents: list[int] = []
        self.game: Game | None = None
        self.seed: int | None = None
        self.decisions: list[dict[int, Action]] = []
        self._last = [0.0] * players
        # Seats whose observations are encoded (None: every acting seat); SingleAgentEnv encodes only
        # the learner, its opponents read raw observations.
        self.encode_seats: set[int] | None = None

    # -- public API ----------------------------------------------------------
    @property
    def acting(self) -> list[int]:
        """The seats that submit an action in the next :meth:`step`."""
        decision = self.game.decision if self.game is not None else None
        return list(decision.seats) if decision is not None else []

    @property
    def decision(self) -> DecisionKind | None:
        decision = self.game.decision if self.game is not None else None
        return decision.kind if decision is not None else None

    @property
    def done(self) -> bool:
        return self.game is not None and self.game.finished

    def reset(self, seed: int | None = None) -> tuple[dict[int, EnvObs], dict[int, dict[str, Any]]]:
        """Start a game (the dice from ``seed``); returns the first acting seats' observations and infos."""
        self.seed = seed
        self.game = Game(self.sheet, self.players, seed=seed)
        self.decisions = []
        self._last = [0.0] * self.players
        self.agents = list(self.possible_agents)
        self.game.start()
        return self._observe()

    def step(self, actions: Mapping[int, int | Action]) -> StepResult:
        """Play one action per acting seat; returns PettingZoo-style dicts.

        ``(observations, rewards, terminations, truncations, infos)``: rewards, terminations and
        truncations cover every seat, observations and infos the seats acting next (none at the end;
        then every seat's info holds the ``scores`` and the ``record``).
        """
        game = self._require_game()
        decision = game.decision
        if decision is None:
            raise RuntimeError('the game is over; call reset()')
        if set(actions) != set(decision.seats):
            raise ValueError(f'expected actions for seats {list(decision.seats)}, got {sorted(actions)}')
        chosen = {seat: self._chosen(game, seat, choice) for seat, choice in actions.items()}
        self.decisions.append(chosen)
        game.step(chosen)
        terminal = game.finished
        rewards = self._rewards(terminal)
        if terminal:
            self.agents = []
            final = {'scores': self.scores(), 'record': self.record()}
            infos: dict[int, dict[str, Any]] = {seat: dict(final) for seat in self.possible_agents}
            observations: dict[int, EnvObs] = {}
        else:
            observations, infos = self._observe()
        terminations = {seat: terminal for seat in self.possible_agents}
        truncations = {seat: False for seat in self.possible_agents}
        return observations, rewards, terminations, truncations, infos

    def observation(self, seat: int, position: bool = False) -> Observation:
        """The raw :class:`~clever.engine.Observation` of a seat (for scripted agents)."""
        return self._require_game().observe(seat, position)

    def scores(self) -> list[int]:
        return [s.total for s in self._require_game().scores()]

    def record(self) -> GameRecord:
        """The game so far as a GameRecord, with the totals once it is over."""
        game = self._require_game()
        return GameRecord(
            sheet=self.sheet_id,
            players=self.players,
            names=[f'P{seat}' for seat in range(self.players)],
            seed=self.seed,
            rolls=list(game.rolls),
            decisions=[dict(d) for d in self.decisions],
            totals=self.scores() if game.finished else [],
        )

    # -- internals -----------------------------------------------------------
    def _require_game(self) -> Game:
        if self.game is None:
            raise RuntimeError('call reset() first')
        return self.game

    def _chosen(self, game: Game, seat: int, choice: int | Action) -> Action:
        legal = game.legal[seat]
        if isinstance(choice, Action):
            if choice not in legal:
                raise ValueError(f'P{seat}: {choice} is not legal')
            return choice
        return self.action_space.to_action(int(choice), legal)

    def _observe(self) -> tuple[dict[int, EnvObs], dict[int, dict[str, Any]]]:
        game = self._require_game()
        decision = game.decision
        assert decision is not None
        observations: dict[int, EnvObs] = {}
        infos: dict[int, dict[str, Any]] = {}
        for seat in decision.seats:
            if self.encode_seats is None or seat in self.encode_seats:
                observations[seat] = {
                    'observation': self.encoder.encode(game, seat),
                    'action_mask': self.action_space.mask(game.legal[seat]),
                }
            infos[seat] = {'decision': decision.kind.value}
        return observations, infos

    def _rewards(self, terminal: bool) -> dict[int, float]:
        n = self.players
        if self.reward_mode == 'dense':
            scores = self.scores()
            total = sum(scores)
            rewards = {}
            for seat in range(n):
                value = scores[seat] - ((total - scores[seat]) / (n - 1) if n > 1 else 0.0)
                rewards[seat] = value - self._last[seat]
                self._last[seat] = value
            return rewards
        if not terminal:
            return {seat: 0.0 for seat in range(n)}
        scores = self.scores()
        if self.reward_mode == 'score':
            return {seat: float(scores[seat]) for seat in range(n)}
        if self.reward_mode == 'margin':
            return {seat: float(scores[seat] - max(s for j, s in enumerate(scores) if j != seat)) for seat in range(n)}
        ranks = self._require_game().ranks()
        return {seat: 1.0 if ranks[seat] == 1 else -1.0 / (n - 1) for seat in range(n)}


class SingleAgentEnv:
    """Gym-style view: seat ``learner`` learns, ``opponents`` (agents or registry names) fill the rest.

    ``reset(seed) -> (obs, info)`` and ``step(index) -> (obs, reward, terminated, truncated, info)``,
    where ``obs`` is the learner's ``{'observation', 'action_mask'}``. Decisions without the learner
    are played out by the opponents (simultaneous ones together with the learner's move), and the
    rewards earned meanwhile are added up. Opponents are re-seeded from the game seed as in
    :func:`~clever.agents.play_match`.
    """

    def __init__(self, opponents: Sequence[Agent | str] = (), learner: int = 0, **env_kwargs: Any) -> None:
        players = len(opponents) + 1
        if not 0 <= learner < players:
            raise ValueError('learner seat out of range')
        self.env = CleverEnv(players=players, **env_kwargs)
        self.env.encode_seats = {learner}
        self.learner = learner
        others = iter(opponents)
        self.opponents: dict[int, Agent] = {}
        for seat in range(players):
            if seat != learner:
                agent = next(others)
                self.opponents[seat] = build_agent(agent) if isinstance(agent, str) else agent
        self.action_space = self.env.action_space
        self.encoder = self.env.encoder

    @property
    def observation_size(self) -> int:
        return self.encoder.size

    def reset(self, seed: int | None = None) -> tuple[EnvObs, dict[str, Any]]:
        observations, infos = self.env.reset(seed)
        for seat, agent in self.opponents.items():
            agent.reset(None if seed is None else seed * 1000 + seat + 1)
        observations, infos, _ = self._advance(observations, infos, None)
        return observations[self.learner], infos[self.learner]

    def step(self, action: int | Action) -> tuple[EnvObs, float, bool, bool, dict[str, Any]]:
        if self.learner not in self.env.acting:
            raise RuntimeError('the game is over; call reset()')
        observations, infos, reward = self._advance({}, {}, action)
        if self.env.done:
            return {}, reward, True, False, infos[self.learner]
        return observations[self.learner], reward, False, False, infos[self.learner]

    def _advance(
        self, observations: dict[int, EnvObs], infos: dict[int, dict[str, Any]], action: int | Action | None
    ) -> tuple[dict[int, EnvObs], dict[int, dict[str, Any]], float]:
        """Step until the learner must act (or the game ends), playing ``action`` once."""
        env, reward = self.env, 0.0
        while not env.done and (action is not None or self.learner not in env.acting):
            moves: dict[int, int | Action] = {}
            for seat in env.acting:
                if seat == self.learner:
                    assert action is not None
                    moves[seat] = action
                    action = None
                else:
                    agent = self.opponents[seat]
                    moves[seat] = agent.decide(env.observation(seat, agent.needs_position))
            observations, rewards, _, _, infos = env.step(moves)
            reward += rewards[self.learner]
        return observations, infos, reward


class SoloEnv(SingleAgentEnv):
    """The solo game as a Gym-style environment (reward ``score`` by default, or ``dense``)."""

    def __init__(self, reward: str = 'score', **env_kwargs: Any) -> None:
        super().__init__((), learner=0, reward=reward, **env_kwargs)
