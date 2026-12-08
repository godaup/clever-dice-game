# Roadmap

Planned work, roughly in order. Finished work moves to `CHANGELOG.md`.

## 1. The base game engine

* A test for each of the settled [rule decisions](docs/rules/ganz-schoen-clever.md#rule-decisions).
* `clever/sheets/data/ganz_schoen_clever.json`: the sheet as data (transcribed from the rules file)
  and its loader.
* Area kinds for the five areas, with tests from the rulebook's examples.
* Dice, the turn coroutine (active rolls and platter, simultaneous passive picks, extra dice,
  rerolls, bonus chains, round gifts), scoring with foxes, tie-break.
* Solo mode with the rating table.
* `GameRecord` with recorded rolls and deterministic replay; golden-digest determinism test.
* CLI: `clever play` (one game between agents, transcript and scores), `clever replay`.

## 2. Agents and benchmark

`Agent.decide(observation) -> action`; random and greedy baselines, a heuristic agent (marginal
points, bonus and action value, fox potential, keeping options open for passive turns); `clever
bench` with win rates and confidence intervals; the solo score distribution as a second yardstick
(the rulebook's rating table gives a human reference).

## 3. Training environments

Fixed discrete action space with masks, single- and multi-agent envs, vector envs, as in `wonders`.

## 4. Learned agent (optional `[ml]` extra)

Policy/value network, imitation from the heuristic agent, then PPO self-play; search over sampled
future rolls (no hidden information, so no world sampling is needed).

## 5. Play in the browser

A local GUI against the agents, as in `wonders` (`clever gui`).

## 6. The successor games

*Doppelt so clever*, *Clever hoch drei*, *Clever 4ever* as further sheets plus their new area kinds,
bonus kinds and actions ([notes](docs/variants.md)). Each starts with a full rules reference with the
sheet transcribed from the rulebook.

## Open decisions

* **Package and PyPI name:** the import package is `clever`, the distribution `clever-dice-game`;
  check PyPI before the first release and add the release workflow from `wonders` then.
* **Translations:** German names for the GUI (the game is German-first), as in `wonders`' i18n.
