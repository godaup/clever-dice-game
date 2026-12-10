"""Training environments: the action space, the encoder, the environments and the vector envs."""

from __future__ import annotations

import math
import pickle
import random
from typing import Any

import pytest

from clever.agents import build_agent, play_match
from clever.engine import REROLL, SKIP, STOP, Action, Game, GameRecord
from clever.env import (
    ActionSpace,
    CleverEnv,
    FlatEncoder,
    SingleAgentEnv,
    SingleAgentEnvFactory,
    SoloEnv,
    SubprocVectorEnv,
    SyncVectorEnv,
    build_encoder,
)
from clever.env.encoder import MAX_PLAYERS
from clever.sheets import load_sheet

SHEET = load_sheet()


def _first_legal(obs: dict[str, Any]) -> int:
    return obs['action_mask'].index(True)


def _random_legal(obs: dict[str, Any], rng: random.Random) -> int:
    return rng.choice([i for i, ok in enumerate(obs['action_mask']) if ok])


# ---------------------------------------------------------------- the action space


def test_action_space_layout() -> None:
    space = ActionSpace(SHEET)
    assert space.n == 395 and len(space.fields) == 56
    assert space.to_action(space.n - 3) is REROLL and space.to_action(space.n - 2) is SKIP
    assert space.to_action(space.n - 1) is STOP
    for index in range(space.n):
        assert space.index(space.to_action(index)) == index
    assert space.describe(0) == 'white -> yellow #0'
    meta = space.meta()
    assert meta['n'] == 395 and meta['sheet'] == SHEET.id and meta['fields'][0] == ['yellow', 0]
    with pytest.raises(ValueError):
        space.to_action(space.n)
    with pytest.raises(ValueError):
        space.to_action(-1)


@pytest.mark.parametrize('players', [1, 3])
def test_action_space_covers_every_legal_action(players: int) -> None:
    space = ActionSpace(SHEET)
    rng = random.Random(players)
    for seed in range(15):
        game = Game(SHEET, players, seed=seed)
        decision = game.start()
        while decision is not None:
            moves = {}
            for seat in decision.seats:
                legal = game.legal[seat]
                mask = space.mask(legal)
                assert sum(mask) == len(legal)
                for action in legal:
                    assert space.to_action(space.index(action), legal) is action  # the engine's own objects
                moves[seat] = rng.choice(legal)
            illegal = next(i for i, ok in enumerate(space.mask(game.legal[decision.seats[0]])) if not ok)
            with pytest.raises(ValueError):
                space.to_action(illegal, game.legal[decision.seats[0]])
            decision = game.step(moves)


# ---------------------------------------------------------------- the encoder


def _fresh(encoder: FlatEncoder, game: Game, seat: int) -> list[float]:
    for player in game.players:
        player.encoded = None
    encoder._features.clear()
    return encoder.encode(game, seat)


@pytest.mark.parametrize('players', [1, 2, 4])
def test_encoder_is_fixed_size_seat_relative_and_cached_correctly(players: int) -> None:
    encoder = build_encoder('flat-v1', SHEET)
    rng = random.Random(players)
    game = Game(SHEET, players, seed=players)
    decision = game.start()
    g, s = encoder.global_size, encoder.seat_size
    while decision is not None:
        views = [encoder.encode(game, seat) for seat in range(players)]
        for seat, view in enumerate(views):
            assert len(view) == encoder.size
            assert all(math.isfinite(x) and -1.0 <= x <= 2.0 for x in view)
            for offset in range(MAX_PLAYERS):
                block = view[g + offset * s : g + (offset + 1) * s]
                if offset < players:
                    other = views[(seat + offset) % players]
                    assert block == other[g : g + s]  # the same sheet, seen from anywhere
                    assert block[0] == 1.0
                else:
                    assert not any(block)
        assert views[0] == _fresh(encoder, game, 0)
        decision = game.step({seat: rng.choice(game.legal[seat]) for seat in decision.seats})
    assert encoder.encode(game, 0) == _fresh(encoder, game, 0)  # the end of the game


@pytest.mark.parametrize('players', [1, 2, 3, 4])
def test_encoding_an_observation_gives_the_same_vector(players: int) -> None:
    encoder = build_encoder('flat-v1', SHEET)
    for seed in range(3):
        rng = random.Random(seed)
        game = Game(SHEET, players, seed=100 * players + seed)
        decision = game.start()
        while decision is not None:
            for seat in range(players):  # deciding or not
                assert encoder.encode_observation(game.observe(seat)) == encoder.encode(game, seat)
            decision = game.step({seat: rng.choice(game.legal[seat]) for seat in decision.seats})
        assert encoder.encode_observation(game.observe(0)) == encoder.encode(game, 0)


def test_area_features_match_their_sizes() -> None:
    game, _ = play_match([build_agent('heuristic')], seed=4)
    for area_id, area in game.areas.items():
        state = game.players[0].areas[area_id]
        assert len(area.features(state)) == area.feature_size
        assert len(area.features(area.new_state())) == area.feature_size


def test_track_features_tell_the_next_minimum() -> None:
    purple = Game(SHEET, 1).areas['purple']
    state = purple.new_state()
    purple.apply(state, 0, 4)
    assert purple.features(state)[-2:] == [5 / 6, 0.0]  # higher than 4
    purple.apply(state, 1, 6)
    assert purple.features(state)[-2:] == [1 / 6, 0.0]  # anything after a 6
    purple.apply(state, 2, None)
    assert purple.features(state)[-2:] == [1 / 6, 0.0]  # an X sets no minimum
    for f in range(3, purple.size):
        purple.apply(state, f, None)
    assert purple.features(state)[-2:] == [0.0, 1.0]


def test_unknown_encoder() -> None:
    with pytest.raises(ValueError):
        build_encoder('nope', SHEET)


# ---------------------------------------------------------------- the environments


@pytest.mark.parametrize('players', [1, 2, 3, 4])
def test_clever_env_plays_whole_games(players: int) -> None:
    env = CleverEnv(players=players)
    rng = random.Random(players)
    observations, infos = env.reset(seed=11)
    assert set(observations) == set(env.acting) == set(infos)
    steps = 0
    while not env.done:
        for seat, obs in observations.items():
            assert len(obs['observation']) == env.encoder.size and len(obs['action_mask']) == env.action_space.n
            assert infos[seat]['decision'] == env.decision.value  # type: ignore[union-attr]
        actions = {seat: _random_legal(obs, rng) for seat, obs in observations.items()}
        observations, rewards, terminations, truncations, infos = env.step(actions)
        assert set(rewards) == set(terminations) == set(truncations) == set(range(players))
        steps += 1
    assert observations == {} and env.acting == [] and env.decision is None and all(terminations.values())
    record = infos[0]['record']
    assert isinstance(record, GameRecord) and infos[0]['scores'] == env.scores()
    assert [s.total for s in GameRecord.from_json(record.to_json()).replay().scores()] == env.scores()
    assert len(record.decisions) == steps
    with pytest.raises(RuntimeError):
        env.step({0: 0})


@pytest.mark.parametrize('reward, players', [('score', 1), ('dense', 1), ('margin', 3), ('win', 3), ('dense', 2)])
def test_rewards(reward: str, players: int) -> None:
    env = CleverEnv(players=players, reward=reward)
    rng = random.Random(7)
    observations, _ = env.reset(seed=3)
    totals = [0.0] * players
    while not env.done:
        observations, rewards, *_ = env.step({seat: _random_legal(obs, rng) for seat, obs in observations.items()})
        for seat, value in rewards.items():
            totals[seat] += value
    scores = env.scores()
    if reward == 'score':
        expected = [float(s) for s in scores]
    elif reward == 'margin':
        expected = [s - max(o for j, o in enumerate(scores) if j != i) for i, s in enumerate(scores)]
    elif reward == 'win':
        ranks = env.game.ranks()  # type: ignore[union-attr]
        expected = [1.0 if r == 1 else -1 / (players - 1) for r in ranks]
    elif players == 1:
        expected = [float(scores[0])]
    else:
        expected = [s - (sum(scores) - s) / (players - 1) for s in scores]
    assert totals == pytest.approx(expected)


def test_env_rejects_bad_arguments_and_moves() -> None:
    with pytest.raises(ValueError):
        CleverEnv(players=5)
    with pytest.raises(ValueError):
        CleverEnv(players=2, reward='points')
    with pytest.raises(ValueError):
        CleverEnv(players=1, reward='margin')
    env = CleverEnv(players=2)
    with pytest.raises(RuntimeError):
        env.record()
    observations, _ = env.reset(seed=1)
    seat = env.acting[0]
    with pytest.raises(ValueError):
        env.step({seat: 0, 99: 0})
    illegal = observations[seat]['action_mask'].index(False)
    with pytest.raises(ValueError):
        env.step({seat: illegal})
    with pytest.raises(ValueError):
        env.step({seat: Action.pick('white', 'yellow', 3) if illegal else STOP})
    legal = env.game.legal[seat]  # type: ignore[union-attr]
    env.step({seat: legal[0]})  # an Action works as well as an index
    assert len(env.decisions) == 1


def test_single_agent_env_matches_play_match() -> None:
    """The learner seat played by an agent gives the same game as play_match with the same seed."""
    for seed, lineup, learner in [(5, ['heuristic', 'greedy'], 0), (6, ['random', 'greedy', 'heuristic'], 2)]:
        agent = build_agent(lineup[learner])
        agent.reset(seed * 1000 + learner + 1)
        env = SingleAgentEnv([name for i, name in enumerate(lineup) if i != learner], learner=learner)
        obs, info = env.reset(seed)
        done = False
        while not done:
            action = agent.decide(env.env.observation(learner))
            assert obs['action_mask'][env.action_space.index(action)]
            obs, reward, done, truncated, info = env.step(env.action_space.index(action))
            assert not truncated
        _, expected = play_match([build_agent(name) for name in lineup], seed=seed)
        assert info['scores'] == expected.totals
        assert info['record'].decisions == expected.decisions and info['record'].rolls == expected.rolls
        with pytest.raises(RuntimeError):
            env.step(0)


def test_solo_env_dense_rewards_sum_to_the_score() -> None:
    env = SoloEnv(reward='dense')
    rng = random.Random(2)
    obs, _ = env.reset(9)
    total, done = 0.0, False
    while not done:
        obs, reward, done, _, info = env.step(_random_legal(obs, rng))
        total += reward
    assert total == pytest.approx(info['scores'][0]) and env.observation_size == env.encoder.size
    with pytest.raises(ValueError):
        SingleAgentEnv(['random'], learner=2)


# ---------------------------------------------------------------- vector envs


def _run(vec: Any, steps: int) -> tuple[list[Any], list[float], list[list[int]]]:
    observations, _ = vec.reset(seed=100)
    rewards: list[float] = []
    finals: list[list[int]] = []
    for _ in range(steps):
        observations, step_rewards, terminated, _, infos = vec.step([_first_legal(o) for o in observations])
        rewards.extend(step_rewards)
        finals.extend(info['final_info']['scores'] for info, done in zip(infos, terminated) if done)
    return observations, rewards, finals


def test_vector_envs_agree_and_reset_automatically() -> None:
    factory = SingleAgentEnvFactory(opponents=('greedy',), env_kwargs={'reward': 'dense'})
    assert pickle.loads(pickle.dumps(factory)).opponents == ('greedy',)
    sync = SyncVectorEnv([factory] * 3)
    expected = _run(sync, 70)
    assert expected[2], 'some games must have ended within 70 steps'
    with SubprocVectorEnv([factory] * 3, envs_per_worker=2) as sub:
        assert sub.action_space.n == 395 and sub.observation_size == sync.observation_size
        assert _run(sub, 70) == expected
        with pytest.raises(ValueError):
            sub.step([0])
    with pytest.raises(ValueError):
        sync.step([0])
    with pytest.raises(ValueError):
        SubprocVectorEnv([factory], envs_per_worker=0)


def test_compact_observations(monkeypatch: pytest.MonkeyPatch) -> None:
    from array import array

    from clever.env import vector

    monkeypatch.setattr(vector, 'np', None)  # the stdlib arrays without NumPy
    with SyncVectorEnv([SingleAgentEnvFactory()], compact=True) as vec:
        observations, _ = vec.reset(seed=1)
        plain = SyncVectorEnv([SingleAgentEnvFactory()]).reset(seed=1)[0][0]
        assert isinstance(observations[0]['observation'], array) and observations[0]['observation'].typecode == 'f'
        assert list(observations[0]['action_mask']) == [int(ok) for ok in plain['action_mask']]
        assert list(observations[0]['observation']) == pytest.approx(plain['observation'])


def test_compact_observations_with_numpy() -> None:
    np = pytest.importorskip('numpy')
    with SyncVectorEnv([SingleAgentEnvFactory()], compact=True) as vec:
        observations, _ = vec.reset(seed=1)
        assert observations[0]['observation'].dtype == np.float32
        assert observations[0]['action_mask'].dtype == np.bool_
