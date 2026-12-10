# Changelog

## Unreleased

* **Training environments** (phase 4, `clever.env`, no new dependency): `ActionSpace` (395 actions
  for the base game: a pick per die and field, a placement per field, reroll, skip, stop; masks);
  the `flat-v1` encoder (529 floats: global state, then every seat from the observer on, padded to
  four), built from a new area hook, `features`, and cached per sheet version; `CleverEnv`
  (parallel, PettingZoo-style, simultaneous passive picks), `SingleAgentEnv` (agent opponents,
  seeded as in `play_match`), `SoloEnv`; rewards `score`, `margin`, `win`, `dense`; `SyncVectorEnv`
  and `SubprocVectorEnv` with automatic reset, per-env seeds and compact arrays. ~26,500 solo
  steps per second per core. The benchmark and the vector envs share the multiprocessing defaults
  (`forkserver` once torch is loaded, single-threaded workers).
* **Play in the browser** (phase 3): `clever gui`, a stdlib server on 127.0.0.1 and a vanilla-JS
  page. Play solo (rated on the rulebook's scale) or at a table of 2–4 with any of the agents;
  choose a die, then one of the highlighted fields; the other players' moves and every bonus chain
  are replayed step by step; download the record of the game. `HumanSession` steps the agents until
  the human decides (at once with them in the passive turn). The sheets are SVG drawn from the
  sheet data through a new area hook, `Area.layout()`, so a new sheet draws without new code.
* **Events:** a game created with `log=True` keeps structured events (rolls, entries, foxes,
  actions, lost bonuses, skips, rerolls, extra dice), in the order the rules resolve them; the text
  transcript `Game.log` is rendered from them (unchanged). No cost when off.
* **Agents and benchmark** (phase 2): `heuristic`, a value function projecting the final score (the
  picks to come spread over the areas, line and field potentials, fox value from the weakest area,
  the dice economy of the active turn, sampled rerolls), with weights from a coordinate search;
  `lookahead`, expectimax over the next roll on forks of the real game; `greedy` and the archetypes
  `grid`, `track`, `fox`; an agent registry with picklable specs; `clever agents` and `clever bench`
  (table: seat rotation, Wilson intervals; solo: the same dice, paired differences; `-p`
  processes). Solo means on 500 seeds: lookahead 207.5, heuristic 197.3, greedy 105.8, random 75.3.
* **Positions and forks:** a snapshot per turn, `Game.position()` (immutable, picklable),
  `Position.fork()` / `Game.fork()` at any decision in ~50 µs; `Game.start()` / `step()`;
  observations tell the bonus being placed, the turn part and the sheet, and the position on
  request; the legality rules `pick_actions` / `placements` are public. Random games run ~8–14%
  slower for this.
* **The base game engine** (phase 1): the *Ganz schön clever* sheet as JSON data with a validating
  loader; the `grid` and `track` area kinds; the turn coroutine with the silver platter, rerolls,
  simultaneous passive picks with the fallback, extra dice, bonus chains, the round gifts, the solo
  game, foxes and the tie-break; observations; `GameRecord` with recorded rolls and RNG-free replay;
  a random agent and `play_match`; CLI `clever play`, `clever replay` and `clever sheet`. 90 tests,
  including the rulebook's examples, every rule decision, random-game invariants and golden digests.
* **Speed** (games unchanged): scores and observation views cached per player until the sheet
  changes (read-only, shared), areas and interned actions built once per sheet, indexed area lookups,
  no transcript text unless logging. Random games per second on one core: solo 1,190 → 1,760,
  2 players 560 → 930, 4 players 230 → 500.
* CI actions on their Node.js 24 releases (`checkout` and `setup-python` v7, `upload-artifact` v7);
  the pre-commit workflow runs the hooks itself with `actions/cache` v6 instead of
  `pre-commit/action`, whose last release still uses the Node.js 20 `actions/cache` v4.
* Repository scaffold: tooling as in `wonders` (pip + PEP 621, black/isort/flake8/mypy, tox, CI,
  pre-commit), the `clever` package layout and CLI stub.
* Rules reference for *Ganz schön clever* with the complete score sheet layout
  (`docs/rules/ganz-schoen-clever.md`), notes on the successor games (`docs/variants.md`) and the
  architecture draft (`docs/architecture.md`).
* Rule decisions for the points the rulebook leaves open (solo tie-breaks and fallback, extra-die
  timing, skipping a roll), in the rules reference.
