# Changelog

## Unreleased

* **Game review** in the browser: a finished game step by step on the live board, with the move
  analysis on it, as in a chess program's game review. A move list with each of your moves' label
  and loss; the move made outlined in its label's colour, a better move dashed in green, the fields
  entered since the decision before shaded, the compared moves shown on hover; the chart of the
  expected score or margin with a cursor, clickable like the list and the key moments; ←/→, ↑/↓
  (from error to error), Home/End, and playing the game through. `clever.play.review.Review` and the
  routes `GET /api/review` and `GET /api/review/frame?step=`. The review replaces the analysis
  dialog; it opens with *Analyse my moves* or *Review*.

* **The later mechanics, with sheets of our own** (phase 7, `docs/rules/mechanics.md`). Area kinds
  `chain` (two sides from a printed middle number) and `regions` (a die marks a whole region of at
  most its number); grids with two marks per field (`marks: 2`, the `CIRCLE` state); track orders
  (`decreasing`, `not_decreasing`, `not_increasing`), skipping (`skip`, the `STRUCK` state), bonus
  thresholds (`bonus_min`), bonuses between fields (`pair_bonuses`), number effects
  (`value_bonuses`, `value_points`) and scoring by `count` and `pairs`. `?` bonuses
  (`"?:pink|brown"`, the player names the number: `Action.place(area, field, value)`), a bonus for
  an action track's last slot (`{"slots": 5, "bonus": "fox"}`), and the **return** action (a
  `RETURN` decision before the second and third roll). Two original sheets use them: **Mosaik** and
  **Zickzack** (`--sheet`, the menu's sheet chooser). The first game is unchanged (golden digests,
  395 actions, `flat-v1` vectors).
* Agents may name the sheets they are made for (`AgentSpec.sheets`, `plays`): `grid`, `track` and
  the bundled network only play the first sheet; the CLI refuses them elsewhere, the menu offers
  per sheet the agents that play it, and the coach and the analysis then rate with `heuristic`.
  `heuristic` values the new kinds and returns. Only games on the first sheet are rated and earn
  achievements.
* A sheet need not have every action track (`PlayerState.available` is 0 for a missing one). The
  text sheet and score table make room for longer area names.

* **The full play experience** (phase 6). *Analyse my moves* after a game, and `clever analyse
  <record>`: every decision of a seat is played out to the end next to the best few alternatives, on
  common random rolls keyed by their place in the game (`clever.play.analysis`), and rated by its
  expected loss in final points (solo) or margin, labelled from *best* to *blunder*, with reasons,
  key moments and patterns. A **coach** (*Hint*) rates the open decision the same way.
* **Saved games** (`clever.storage`, `$CLEVER_HOME`, default `~/.clever`): every browser game is saved
  after each move, can be continued, shown again with its analysis, downloaded or deleted;
  `clever gui --no-save` keeps nothing. `HumanSession.saved` / `restore`.
* **Elo ratings** (`clever.play.rating`): fixed ratings for the agents, fitted to 20,000 simulated
  games, and the player's rating from their table games (solo and coached games are not rated).
  **Achievements** (`clever.play.achievements`): 30 in four tiers, derived from the saved games.
* **German** (`clever.i18n`, `de.json`) for the page, the sheets, the game log, the agents'
  descriptions, the analysis and the achievements. Texts built from parts are messages, rendered in
  the reader's language at the end. Areas name their fields with `field_message` (`field_label` is
  its English text); sheet notes are messages (`Slot.message`).
* `NeuralAgent.act_batch`: the most likely action of many games in one forward pass (rollouts,
  `neural-search`).
* **The learned agent** (phase 5, `clever.ml`, the optional `[ml]` extra with PyTorch): a policy/value
  network (MLP 3 × 512 over `flat-v1`, masked policy, value of the rest of the `dense` return) with
  checkpoints that carry their variant and are checked against it; `neural` (the bundled
  `clever-v1.pt`) and `neural-search` (expectimax over the next roll on forks, rollouts to the end
  of the game, and a paired test before it overrides the policy); imitation (`collect`,
  `train_imitation`) and PPO (`train_ppo`: solo and tables of 1–4, opponents from a pool of agents
  and checkpoints, a self-play league, pipelined env groups); `clever train collect | imitate |
  ppo`. The bundled network, cloned from `lookahead` and trained for 30M learner steps, averages
  257.7 solo (search: 260.5; `lookahead`: 207.5) and wins 89% of two-player games against
  `lookahead`, 85% at three and 80% at four (`docs/training.md`).
* Agents can be named `neural:<checkpoint.pt>` (and `neural-search:<checkpoint.pt>`) wherever agents
  are named: `clever play`, `clever bench`, the opponent pool. Registry specs may name their class
  by import path and list what they `require`; `clever agents` marks what is not installed and the
  browser offers only what is.
* `FlatEncoder.encode_observation`: the same vector from an `Observation`, so a network plays
  through the agent interface; `SyncVectorEnv` has `step_async` / `step_wait` like the subprocess
  version. CI runs the network's tests in a job of its own on CPU-only PyTorch.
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
