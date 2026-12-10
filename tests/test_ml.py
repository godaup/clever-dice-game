"""The learned agent (``clever.ml``): network, checkpoints, the agent, imitation, PPO and the CLI.

Skipped without PyTorch; CI runs it in a job of its own on CPU-only torch.
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

from click.testing import CliRunner  # noqa: E402

from clever.agents import AGENTS, build_agent, play_match, resolve_agent  # noqa: E402
from clever.agents.bench import run_bench, run_solo  # noqa: E402
from clever.cli import main  # noqa: E402
from clever.engine import Game  # noqa: E402
from clever.env import ActionSpace, SoloEnv, build_encoder  # noqa: E402
from clever.ml import (  # noqa: E402
    VALUE_SCALE,
    NeuralAgent,
    PolicyValueNet,
    check_fit,
    load_checkpoint,
    new_model,
    pretrained_path,
    save_checkpoint,
)
from clever.ml.imitation import Dataset, collect, margin, train_imitation  # noqa: E402
from clever.ml.model import variant_meta  # noqa: E402
from clever.ml.ppo import PPOConfig, _gae, env_groups, env_layout, learning_rate, train_ppo  # noqa: E402
from clever.sheets import load_sheet  # noqa: E402

SHEET = load_sheet()


def _small() -> PolicyValueNet:
    torch.manual_seed(0)
    return new_model(hidden=32, layers=1)


@pytest.fixture
def checkpoint(tmp_path: Path) -> str:
    path = str(tmp_path / 'small.pt')
    save_checkpoint(path, _small(), source='test')
    return path


# ---------------------------------------------------------------- network and checkpoints


def test_network_masks_illegal_actions() -> None:
    model = _small()
    space = ActionSpace(SHEET)
    x = torch.rand(3, build_encoder('flat-v1', SHEET).size)
    mask = torch.zeros(3, space.n, dtype=torch.bool)
    mask[:, [5, 100, space.n - 1]] = True
    with torch.no_grad():
        logits, value = model(x, mask)
    assert logits.shape == (3, space.n) and value.shape == (3,)
    assert set(logits.argmax(dim=1).tolist()) <= {5, 100, space.n - 1}
    probs = torch.softmax(logits, dim=1)
    assert float(probs[:, [5, 100, space.n - 1]].sum()) == pytest.approx(3.0)


def test_checkpoint_round_trip(checkpoint: str) -> None:
    model, meta = load_checkpoint(checkpoint)
    assert meta['source'] == 'test' and meta['sheet'] == 'ganz_schoen_clever' and meta['encoder'] == 'flat-v1'
    assert meta['value_scale'] == VALUE_SCALE and meta['space'] == ActionSpace(SHEET).meta()
    original = _small()
    x = torch.rand(2, model.config['obs_size'])
    mask = torch.ones(2, model.config['n_actions'], dtype=torch.bool)
    assert torch.equal(model(x, mask)[0], original(x, mask)[0])
    check_fit(model, meta)


def test_check_fit_rejects_another_layout() -> None:
    model = _small()
    meta = variant_meta()
    meta['space'] = {**meta['space'], 'n': 1}
    with pytest.raises(ValueError, match='action space'):
        check_fit(model, meta)
    wrong = PolicyValueNet(10, ActionSpace(SHEET).n, hidden=4, layers=1)
    with pytest.raises(ValueError, match='does not fit'):
        check_fit(wrong, variant_meta())


def test_unsupported_checkpoint_version(tmp_path: Path) -> None:
    path = str(tmp_path / 'old.pt')
    torch.save({'version': 0}, path)
    with pytest.raises(ValueError, match='unsupported checkpoint version'):
        load_checkpoint(path)


# ---------------------------------------------------------------- the agent


@pytest.mark.parametrize('players', [1, 3])
def test_neural_agent_plays_whole_games_reproducibly(checkpoint: str, players: int) -> None:
    a = play_match([NeuralAgent(checkpoint) for _ in range(players)], seed=3)[1]
    b = play_match([NeuralAgent(checkpoint) for _ in range(players)], seed=3)[1]
    assert a.digest() == b.digest()
    a.replay()


def test_neural_agent_picks_the_networks_most_likely_action(checkpoint: str) -> None:
    agent = NeuralAgent(checkpoint)
    model, _ = load_checkpoint(checkpoint)
    env = SoloEnv()
    obs, _ = env.reset(seed=4)
    for _ in range(25):
        x = torch.tensor([obs['observation']])
        mask = torch.tensor([obs['action_mask']])
        expected = int(model(x, mask)[0].argmax())
        game = env.env.game
        assert game is not None
        observation = game.observe(0)
        assert env.action_space.index(agent.decide(observation)) == expected
        policy = agent.policy(observation)
        assert policy[0][0] is agent.decide(observation) and sum(p for _, p in policy) == pytest.approx(1.0)
        obs, _, done, _, _ = env.step(expected)
        if done:
            break


def test_sampling_agent_is_seeded(checkpoint: str) -> None:
    def game(seed: int) -> str:
        return play_match([NeuralAgent(checkpoint, sample=True, temperature=2.0)], seed=seed)[1].digest()

    assert game(5) == game(5)
    assert len({game(s) for s in range(4)}) > 1


def test_in_memory_model_and_variant_checks() -> None:
    agent = NeuralAgent(model=_small())
    game, _ = play_match([agent], seed=1)
    assert game.finished
    logits, value = agent.evaluate(Game(SHEET, 1, seed=1).observe(0))
    assert logits.shape == (ActionSpace(SHEET).n,) and isinstance(value, float)
    with pytest.raises(ValueError, match='does not fit'):
        NeuralAgent(model=PolicyValueNet(10, 20, hidden=4, layers=1))


def test_neural_specs_resolve_pickle_and_benchmark(checkpoint: str) -> None:
    spec = resolve_agent(f'neural:{checkpoint}')
    assert spec.name == 'neural:small' and spec.available and AGENTS['neural'].available
    agent = pickle.loads(pickle.dumps(spec)).build()
    assert isinstance(agent, NeuralAgent) and agent.name == 'neural:small'
    solo = run_solo([spec, 'greedy'], games=2, seed=1)
    assert solo.stats['neural:small'].games == 2
    table = run_bench([spec, 'random'], games=2, seed=1, processes=2)
    assert sum(s.games for s in table.stats.values()) == 4


@pytest.mark.skipif(not os.path.exists(pretrained_path()), reason='no bundled network')
def test_the_bundled_network_plays() -> None:
    agent = build_agent('neural')
    game, _ = play_match([agent], seed=0)
    assert game.finished and agent.name == 'neural'


@pytest.mark.skipif(not os.path.exists(pretrained_path()), reason='no bundled network')
def test_the_bundled_networks_play_in_the_browser() -> None:
    from clever.play.session import GameConfig, HumanSession, menu_options

    assert {'neural', 'neural-search'} <= {agent['id'] for agent in menu_options()['agents']}
    session = HumanSession(GameConfig(seats=['neural', 'human', 'neural-search'], seed=4))
    while not session.done:
        session.act(0)
    totals = session.state()['result']['totals']
    assert [s.total for s in session.record().replay().scores()] == totals


# ---------------------------------------------------------------- search


@pytest.mark.parametrize('players', [1, 2])
def test_search_agent_plays_whole_games_reproducibly(checkpoint: str, players: int) -> None:
    from clever.ml.search import SearchAgent

    def game() -> str:
        agents = [SearchAgent(checkpoint, candidates=2, samples=3) for _ in range(players)]
        return play_match(agents, seed=6)[1].digest()

    assert game() == game()


def test_search_values_every_candidate_on_the_same_dice(checkpoint: str) -> None:
    from clever.engine import ActionKind, DecisionKind
    from clever.ml.search import SearchAgent

    agent = SearchAgent(checkpoint, samples=4, seed=1)
    game = Game(SHEET, 1, seed=2)
    game.start()
    obs = game.observe(0, position=True)
    assert obs.decision is DecisionKind.ACTIVE_PICK and obs.position is not None
    agent.policy(obs)  # prepares the space and encoder
    picks = [a for a in obs.legal if a.kind is ActionKind.PICK][:3]
    first = agent.search(obs.position, 0, picks)
    agent.reset(1)
    assert agent.search(obs.position, 0, picks) == first  # seeded
    twice = SearchAgent(checkpoint, samples=4, seed=1)
    twice.policy(obs)
    same = twice.search(obs.position, 0, [picks[0], picks[0]])
    assert same[0] == same[1]  # common random numbers: one action, one value
    assert agent.decide(obs) in obs.legal
    assert resolve_agent(f'neural-search:{checkpoint}').build().name == 'neural-search:small'
    to_end = SearchAgent(checkpoint, samples=2, to_end=True, seed=1)
    to_end.policy(obs)
    finals = to_end.search(obs.position, 0, picks[:2])
    assert all(2 * value == int(2 * value) for value in finals)  # means of two final scores, no estimate


# ---------------------------------------------------------------- imitation


def test_collect_records_the_teachers_decisions_with_their_returns() -> None:
    data = collect(4, tables=(('greedy',), ('greedy', 'random')), teacher='greedy', seed=3)
    space = ActionSpace(SHEET)
    assert data.obs.shape == (len(data), build_encoder('flat-v1', SHEET).size)
    assert data.mask.shape == (len(data), space.n) and data.mask.dtype == torch.bool
    assert bool(data.mask[torch.arange(len(data)), data.action].all())  # the teacher's moves are legal
    assert set(data.players.tolist()) == {1, 2}
    # a solo game's first decision comes before any points: its value target is the final score
    game, _ = play_match([build_agent('greedy')], seed=3 * 1_000_003)
    assert float(data.value[0]) == pytest.approx(game.scores()[0].total * VALUE_SCALE)


def test_collect_records_every_rotated_seat_of_its_teacher() -> None:
    data = collect(2, tables=(('greedy', 'random'),), teacher='random', seed=5)
    every = collect(2, tables=(('greedy', 'random'),), seed=5)
    assert 0 < len(data) < len(every)
    assert set(data.players.tolist()) == {2}


def test_margin_is_the_dense_reward_total() -> None:
    game, _ = play_match([build_agent('greedy'), build_agent('random'), build_agent('random')], seed=2)
    scores = [s.total for s in game.scores()]
    assert margin(game, 0) == pytest.approx(scores[0] - (scores[1] + scores[2]) / 2)
    solo, _ = play_match([build_agent('greedy')], seed=2)
    assert margin(solo, 0) == solo.scores()[0].total


def test_dataset_save_load_and_concat(tmp_path: Path) -> None:
    data = collect(2, tables=(('greedy',),), seed=1)
    path = str(tmp_path / 'data.pt')
    data.save(path)
    both = Dataset.concat([Dataset.load(path), data])
    assert len(both) == 2 * len(data) and torch.equal(both.obs[: len(data)], data.obs)


def test_imitation_fits_the_teacher() -> None:
    data = collect(6, tables=(('greedy',),), seed=2)
    torch.manual_seed(0)
    model = new_model(hidden=128, layers=1)
    metrics = train_imitation(model, data, epochs=40, batch_size=32, lr=3e-3, val_fraction=0.01, device="cpu", log=None)
    assert set(metrics) == {'train_loss', 'val_accuracy', 'val_value_mse', 'val_value_mae'}
    with torch.no_grad():
        logits, _ = model(data.obs, data.mask)
    assert float((logits.argmax(dim=1) == data.action).float().mean()) > 0.9


# ---------------------------------------------------------------- PPO


def test_gae_cuts_at_the_end_of_a_game() -> None:
    rewards = [torch.tensor([1.0]), torch.tensor([2.0]), torch.tensor([3.0])]
    values = [torch.tensor([0.5]), torch.tensor([0.5]), torch.tensor([0.5])]
    dones = [torch.tensor([0.0]), torch.tensor([1.0]), torch.tensor([0.0])]
    adv = _gae(rewards, values, dones, torch.tensor([10.0]), gamma=1.0, lam=1.0)
    # the first game: returns 3 and 2; the second is bootstrapped from the next value
    assert adv[:, 0].tolist() == pytest.approx([3.0 - 0.5, 2.0 - 0.5, 3.0 + 10.0 - 0.5])


def test_env_layout_rotates_the_learner_over_the_seats() -> None:
    config = PPOConfig(tables=(1, 3), n_envs=8)
    assert env_layout(config) == [(1, 0), (3, 0), (1, 0), (3, 1), (1, 0), (3, 2), (1, 0), (3, 0)]
    assert env_groups(config) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert env_groups(PPOConfig(n_envs=8, envs_per_worker=0)) == [list(range(8))]


def test_learning_rate_schedules() -> None:
    config = PPOConfig(lr=1.0, iterations=11, lr_schedule='linear', lr_final=0.1)
    assert learning_rate(config, 1) == 1.0 and learning_rate(config, 11) == pytest.approx(0.1)
    assert learning_rate(PPOConfig(lr=0.5), 7) == 0.5
    with pytest.raises(ValueError):
        learning_rate(PPOConfig(lr_schedule='cosine'), 1)


def test_ppo_trains_solo_and_at_tables_with_a_league(tmp_path: Path) -> None:
    model = _small()
    config = PPOConfig(
        tables=(1, 2),
        opponents=('random',),
        n_envs=4,
        envs_per_worker=0,
        rollout_steps=40,
        iterations=2,
        minibatch=64,
        league=True,
        snapshot_every=1,
        league_dir=str(tmp_path / 'league'),
        device='cpu',
    )
    before = [p.detach().clone() for p in model.parameters()]
    history = train_ppo(model, config, log=None)
    assert [m['iteration'] for m in history] == [1.0, 2.0]
    assert all(m['games'] >= 1 and m['steps'] > 0 for m in history)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))
    assert sorted(os.listdir(tmp_path / 'league')) == ['snapshot-000001.pt', 'snapshot-000002.pt']
    assert next(model.parameters()).device.type == 'cpu'


def test_ppo_with_worker_processes() -> None:
    config = PPOConfig(tables=(2,), opponents=('greedy',), n_envs=4, envs_per_worker=2, rollout_steps=8, iterations=1)
    config.device = 'cpu'
    history = train_ppo(_small(), config, log=None)
    assert history[0]['steps'] == 32


# ---------------------------------------------------------------- the command line


def test_train_commands(tmp_path: Path) -> None:
    runner = CliRunner()
    data, net, tuned = (str(tmp_path / name) for name in ('data.pt', 'net.pt', 'tuned.pt'))
    result = runner.invoke(main, ['train', 'collect', '-n', '2', '-t', 'greedy', '-o', data])
    assert result.exit_code == 0, result.output
    result = runner.invoke(
        main, ['train', 'imitate', data, '--hidden', '16', '--layers', '1', '--epochs', '1', '-o', net]
    )
    assert result.exit_code == 0, result.output
    assert load_checkpoint(net)[1]['source'] == 'imitation'
    metrics = str(tmp_path / 'metrics.jsonl')
    args = ['train', 'ppo', '--init', net, '--tables', '1,2', '--opponents', f'random,neural:{net}', '--envs', '2']
    args += ['--envs-per-worker', '0', '--rollout', '8', '-n', '2', '--metrics', metrics, '-o', tuned]
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output
    assert load_checkpoint(tuned)[1]['opponents'] == ['random', f'neural:{os.path.abspath(net)}']
    rows = [json.loads(line) for line in Path(metrics).read_text().splitlines()]
    assert [row['iteration'] for row in rows] == [1.0, 2.0]
    assert 'NaN' not in Path(metrics).read_text()
    result = runner.invoke(main, ['bench', '-a', f'neural:{tuned},greedy', '-g', '2'])
    assert result.exit_code == 0 and 'neural:tuned' in result.output, result.output
    result = runner.invoke(main, ['play', '-a', f'neural:{tuned}', '-q', '-s', '1'])
    assert result.exit_code == 0 and 'neural:tuned' in result.output, result.output


def test_train_rejects_bad_arguments() -> None:
    runner = CliRunner()
    assert 'player counts' in runner.invoke(main, ['train', 'ppo', '--tables', '5']).output
    assert 'comma-separated' in runner.invoke(main, ['train', 'ppo', '--tables', 'x']).output
    assert 'unknown agent' in runner.invoke(main, ['train', 'ppo', '--opponents', 'genius']).output
    assert 'snapshot-every' in runner.invoke(main, ['train', 'ppo', '--league']).output


def test_agents_command_lists_the_network() -> None:
    result = CliRunner().invoke(main, ['agents'])
    assert 'neural' in result.output and 'neural:<path>' in result.output


def test_the_network_rates_moves_for_the_analysis() -> None:
    from clever.play.analysis import advise, rollout_policy

    game = Game(SHEET, 2, seed=3)
    game.start()
    with rollout_policy('neural') as policy:
        ranked = policy.rank(game, 0)
        assert sorted(map(str, ranked)) == sorted(map(str, game.legal[0]))
        assert policy.act([(game, 0)]) == [ranked[0]]  # the batched argmax is the policy's favourite
    advice = advise(game, 0, 'neural', samples=2, candidates=2)
    assert len(advice) == 2 and advice[0]['loss'] == 0
