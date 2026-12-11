# Roadmap

The implementation plan, phase by phase. Finished work moves to `CHANGELOG.md`. The rules are
specified in [`docs/rules/ganz-schoen-clever.md`](docs/rules/ganz-schoen-clever.md), the design in
[`docs/architecture.md`](docs/architecture.md), and the successor games in
[`docs/variants.md`](docs/variants.md).

## Ambition

The same as `wonders`, for a roll-and-write dice game:

* **Players:** play in the browser against agents up to a trained network, alone (solo with the
  rulebook's rating table) or at a table of up to four, with every game saved, an Elo rating,
  achievements and an analysis of your moves afterwards.
* **Developers:** a rules-exact, deterministic engine with a one-method agent interface,
  Gym/PettingZoo environments with action masks, a benchmark with confidence intervals, and a bundled
  network to beat, with submissions checked by CI and ranked on a leaderboard.
* **Designers:** sheets are data, so new sheets (and, with plugins, new area kinds) can be built,
  played and measured for balance.
* **Light:** pure Python with `click` as its only runtime dependency; PyTorch optional.

### What this game changes compared with `wonders`

These differences shape the plan and are worth exploiting:

1. **No hidden information.** Every sheet and die is public, and the only uncertainty is future
   rolls. Search needs no world sampling (plain expectimax/MCTS over chance nodes), and move
   analysis is exact up to sampling noise.
2. **The solo game is a single-player MDP** with a published human scale (the rulebook rates
   > 280 as "You're so clever!"). **Mean solo score** is a clean, opponent-free strength metric: the
   first benchmark, the first RL target and the simplest leaderboard.
3. **Dice are the only randomness.** With per-roll seeds, two agents can face the same dice
   (common random numbers), which cuts benchmark variance sharply.
4. **Interaction is indirect but real.** The active player's pick decides what lands on the platter
   for everyone else, so good multiplayer play includes denial and feeding. That is the difference
   between a solo optimiser and a table player.
5. **Variants replace expansions.** The successor games are separate sheets, not combinable
   add-ons: `Ruleset.of(...)` becomes a variant choice, and a network is trained per variant (or
   conditioned on it).
6. **Games are short and simple to simulate:** much higher throughput than `wonders` should be
   possible (measured from phase 1 on).

## Milestones

| Version | Milestone | Phases |
|---------|-----------|--------|
| 0.1 | The base game is playable by agents, with records, replay and a benchmark | 1, 2 |
| 0.2 | People can play it in the browser | 3 |
| 0.3 | A bundled network that clearly beats the scripted agents | 4, 5 |
| 0.4 | Analysis, Elo, achievements, German | 6 |
| 0.5 | The later mechanics as building blocks, with two sheets of our own | 7 |
| later | Community: sheet builder, balance lab, contributions, leaderboard | 8, 9 |

Effort estimates are in focused working days, judged by how `wonders` went.

## 1. The engine (base game)

**Goal:** the complete *Ganz schön clever* for 1–4 players and solo, deterministic and replayable.

**Status: done.** Everything below is in place except where noted; design in
[`docs/architecture.md`](docs/architecture.md).

1. **Sheet as data.** `clever/sheets/data/ganz_schoen_clever.json` transcribed from the rules file;
   a typed loader (`Sheet`, `AreaSpec`, `FieldSpec`, `BonusSpec`, `ActionTrackSpec`) with validation.
   Invariant tests catch transcription errors: 5 foxes, 7 sources each of reroll and extra die
   (matching the 7 track slots), point tables, round gifts.
2. **Area kinds** behind the uniform hooks `entries` / `apply` / `score`, registered by name. Two
   parameterised kinds cover all five areas: `grid` (yellow; blue with a sum value rule and a
   count-scored table) and `track` (green's minimums, orange's multipliers, purple's "higher, reset
   after 6"). Field-level and line-completion bonuses come back from `apply`. (`features` came with
   the encoders in phase 4.)
3. **Die use.** *Deferred:* the hooks take the number a die stands for, which is all the base game
   needs. A richer die-use object (roll index, role, shown vs used value, dice sent to the platter)
   replaces it when the first successor game needs it (phase 7).
4. **Bonuses and actions.** A resolution queue with chaining; automatic where the bonus leaves no
   choice (green X, orange/purple numbers), a `BONUS` decision where it does (yellow/blue X, black X
   and 6); forfeit when impossible. Action tracks: unlock, spend, timing windows.
5. **The turn coroutine** (single source of truth, as `Game.age_steps` in `wonders`): rounds and
   gifts, active rolls with the platter, reroll, simultaneous passive picks with the fallback, extra
   dice, solo turns. Decision kinds: `ACTIVE_PICK`, `PASSIVE_PICK` (simultaneous), `EXTRA_DIE`,
   `BONUS` (which also covers the round-4 gift). Forced moves are taken automatically.
6. **Actions and legality.** One `Action` model (die + target field, or a control: reroll, skip,
   stop, gift choice) and `Game.legal_actions(seat)`. A die placement is one decision, (die, area,
   field), not two, so the policy sees one mask.
7. **Scoring:** areas, foxes, totals, tie-break, ranks; a `ScoreBreakdown` per seat.
8. **Observation:** the full public state from one seat's view (own sheet first, then the others in
   seat order), the open decision and its legal actions.
9. **Records:** `GameRecord` with variant, seats, seed, every roll and every decision; `replay()`
   without RNG; JSON round trip; a golden-digest determinism test.
10. **CLI:** `clever play` (transcript, scores, `--record`), `clever replay`, `clever sheet` (a text
    rendering of a sheet's state).

**Done when:** every rule and every rule decision has a test (the rulebook's examples first);
property tests over thousands of random games (no illegal entry, scores consistent, every record
replays identically); throughput measured and recorded.
**Result:** 96 tests; random games at ~1,760 (solo) / ~930 (2 players) / ~500 (4 players) per second
on one core, observations included (`docs/architecture.md`, *Speed and caches*).

## 2. Agents and benchmark

**Status: done.** Design in [`docs/architecture.md`](docs/architecture.md) (*Positions and forks*,
*Agents*).

1. `Agent.decide(observation) -> Action` and `match.play_match` (done in phase 1), plus
   **`Game.fork()`**: a copy of a position, even mid-turn, for search and analysis. *Done:* a
   snapshot per turn; `Game.position()` is an immutable, picklable value; a fork restores the
   snapshot and replays the turn so far, ~50 µs (a full replay: 0.35–0.9 ms). `Game.start()` /
   `step()` hold the coroutine; observations carry the bonus being placed and the turn part.
2. **Baselines:** `random`; `greedy` (most points now); area-focused archetypes (e.g. a yellow/blue
   "grid" player, a "track" player, a fox hunter) as cheap, diverse opponents. *Done:* `grid`,
   `track`, `fox` as weighted greedy players.
3. **`heuristic`:** a tuned value function: the marginal value of an entry to its area's final
   score, bonus and action values (by rounds left), fox value tied to the weakest area, dice left
   for the next rolls (taking a high die early burns the rest), and what the platter offers the
   opponents. *Done* (`agents/value.py`), except the platter term, which waits for a table-play
   benchmark worth tuning it on; the weights come from a coordinate search on paired solo games.
4. **`lookahead`:** expectimax over the next roll(s) with the heuristic at the leaves: the first
   search agent, possible only because nothing is hidden. *Done:* the next roll, sampled with common
   random numbers, on forks; every candidate is valued at the end of the active turn.
5. **Benchmark** (`clever bench`): multiplayer win rates with Wilson intervals, mean score and rank,
   seat rotation; **solo mean score with a confidence interval** against the rulebook's scale;
   common random numbers; multi-process (`-p`). *Done*, plus the paired solo difference.
6. `clever agents`; agent registry with picklable specs (as `AGENTS` in `wonders`). *Done.*

**Done when:** `heuristic` clearly beats `greedy` at the table and in solo; the solo score
distributions of all agents are in the README.
**Result:** solo means on the same 500 dice seeds: `lookahead` 207.5, `heuristic` 197.3, `greedy`
105.8, `random` 75.3; `heuristic` wins 100% of 2-player games against `greedy`, `lookahead` 62.5%
against `heuristic`. 142 tests.

## 3. Play in the browser (first version)

Earlier than in `wonders`: playing by hand is the best check of the rules, and the challenge ("how
clever are you?") is the headline.

**Status: done.** Design in [`docs/architecture.md`](docs/architecture.md) (*Browser play*).

* `HumanSession` over the engine (agents play until the human must decide); a stdlib JSON server on
  127.0.0.1 and a vanilla-JS page (`clever gui`), structured as in `wonders/play/`. *Done*; in the
  passive turn the agents decide at the same moment as the human.
* **The sheet rendered as SVG from the sheet data** (no publisher artwork): legal targets highlighted
  for the selected die, bonus chains animated step by step, the dice tray, the platter and the
  other players' sheets. *Done:* areas describe their print (`Area.layout()`), so the renderer
  knows no area kind; the engine keeps structured events, which the page replays (entries revealed
  one by one, a click skips).
* Solo mode with the rulebook's rating; a table of 2–4 with agents; game record download. *Done*;
  the rating bands are the rulebook's, their words our own.

**Result:** played by hand in Chrome (solo and 2–3 players, every decision kind); 177 tests.

## 4. Training environments

**Status: done.** Design in [`docs/architecture.md`](docs/architecture.md) (*Training environments*).

* `ActionSpace`: fixed discrete per variant, 395 actions for the base game: 6 dice × 56 fields,
  one bonus placement per field, plus reroll, skip and stop.
  `mask(legal)` / `to_action(index)`. *Done*; `to_action` returns the engine's own action objects.
* `SoloEnv` (Gym-style, the first RL target), `CleverEnv` (PettingZoo-parallel-style, with the
  simultaneous passive decision), `SingleAgentEnv` (one learner, agent opponents), vector envs (sync
  and subprocess) with the `wonders` pool rules. *Done*, plus `compact` observations as arrays
  (NumPy's or the standard library's) for the workers.
* Encoders: a flat sheet encoding (field states, values, action tracks, round, dice and their
  locations, phase), own sheet first; rewards `score` (solo), `margin`, `win`, `dense`. *Done:*
  `flat-v1` (529 floats) from the areas' new `features` hook, padded to four seats; it reads the
  game directly and caches per sheet version.

**Result:** ~26,500 solo / ~8,400 four-player learner steps per second on one core, ~50,000 /
~24,000 with worker processes; a learner seat played by an agent reproduces `play_match` exactly.
201 tests (one of them needs NumPy).

## 5. The learned agent (`[ml]` extra)

**Status: done.** Design in [`docs/architecture.md`](docs/architecture.md) (*The learned agent*),
the recipe and its results in [`docs/training.md`](docs/training.md).

1. `PolicyValueNet` (masked policy + value MLP), checkpoints carrying the variant and action space.
   *Done*, checked against the sheet as built when loaded.
2. Imitation of `heuristic`, then **PPO in solo** (reward: final score), then **multiplayer PPO**
   (margin, self-play league with scripted agents and snapshots, as in `wonders`). *Done*, imitating
   `lookahead` instead: recording it is affordable on all cores, and its clone starts higher.
3. **Search:** network-guided expectimax/MCTS over chance nodes for the rolls. No determinisation
   is needed, so search should help more here than in `wonders`; then distil it back into the network.
   *Done* as expectimax over the next roll (`neural-search`): +2.8 ± 2.1 points solo, but only with
   rollouts to the end of the game and a paired test before it overrides the policy (taking the best
   mean outright cost 10–13 points). *Open:* distilling it back, MCTS over more than one roll.
4. **A bundled network** (`neural`) with head-to-head numbers in the README; the `pretrained/`,
   `train` CLI and sweep tooling from `wonders`. *Done*, except the sweep tooling: `train collect |
   imitate | ppo` with a metrics log, and the recipe as a document.
5. A research question worth answering: **how high can a solo score go?** Where does the best agent
   land on the rulebook's scale, and how far is that from the theoretical maximum? *Partly
   answered:* the network's median is 262, 16% of its games (21% with search) reach the top band
   above 280, its best is 301; the distance to optimal play is still open.

**Done when:** the bundled network beats the strongest scripted agent in head-to-head play and has
the best solo mean score.
**Result:** solo means on the same 500 seeds: `neural-search` 260.5, `neural` 257.7, `lookahead`
207.5. The network wins 89.2% of 400 two-player games against `lookahead` (95% interval 86–92%),
85.0% of three-player and 80.1% of four-player games against two or three of them. About 70 minutes
of training on one desktop (30M learner steps). 235 tests (28 of them need PyTorch).

## 6. The full play experience

**Status: done.** Design in [`docs/architecture.md`](docs/architecture.md) (*Translations*, *Move
analysis and the coach*, *Saved games, ratings and achievements*).

* **Analysis of my moves:** every decision rated by its expected loss in final score (solo) or
  margin (table), from rollouts with shared future rolls; key moments with reasons ("forfeits the
  fox", "burns two dice for the next roll", "feeds the next player a 6"); patterns over the game.
  *Done* (`clever analyse` and the page): the rolls are keyed by their place in the game, so every
  candidate meets the same dice to the end, and a move is labelled only when its loss is more than
  twice its standard error. *Open:* the errors are still 4–7 points where play diverges early; more
  samples or a value-network baseline would tighten them.
* **Saved and resumable games**, **Elo** against agents with fixed ratings, **achievements**
  (e.g. all five foxes, a full yellow grid, 300 in solo, beating the network). *Done*: games are
  saved after every move under `$CLEVER_HOME`; the agents' ratings were fitted to 20,000 simulated
  games; 30 achievements in four tiers, derived from the saved games.
* **German** (the game's home language) for the GUI, sheet labels and the analysis, as in `wonders`'
  i18n. *Done*, with messages rendered at the last moment and a test that every text is translated.
* **Coach mode:** hints during a game, using the same move ratings. *Done*; coached games are not
  rated and earn no achievements.

**Effort:** ~5–6 days.
**Result:** a game's analysis takes 5–10 seconds on six cores (two to four players, the network as
the rollout policy), a hint about two. Agent ratings from `random` 1000 through `heuristic` 2209 and
`lookahead` 2286 to `neural` 2631. 273 tests (29 of them need PyTorch).

## 7. The later mechanics, with sheets of our own

**Status: done.** Rules in [`docs/rules/mechanics.md`](docs/rules/mechanics.md), the sheets in
[`docs/rules/mosaik.md`](docs/rules/mosaik.md) and [`docs/rules/zickzack.md`](docs/rules/zickzack.md),
design in [`docs/architecture.md`](docs/architecture.md) (*Area kinds*).

The project does not transcribe the published successor games' sheets (their layouts and names).
Instead, the mechanics such games are built from (`docs/variants.md`) are general building blocks,
shown on two original sheets:

* **Area kinds and parameters:** two marks per grid field (circle, then cross); track orders
  (falling, at least / at most as high) with resets, skipping with lost fields, bonus thresholds,
  bonuses between fields, number effects (bonuses and points by the number entered), scoring by
  count and by pairs; `chain` (two sides from a printed middle number, steps of any size or of one);
  `regions` (a die marks a whole region of at most its number, growing from start regions). All
  through the existing hooks; the first game's code paths and golden digests are unchanged.
* **Bonus kinds and actions:** `?` bonuses (a number of the player's choice, named in the action),
  bonuses for an action track's last slot, and the **return** action (before the second and third
  roll, bring a die back from the platter).
* **Sheets:** *Mosaik* (regions, two-mark grid, chain, falling track, skipping track) and *Zickzack*
  (step-of-one chain, pair track, two-dice grid, number effects, returns), tuned so each area is
  worth about the same to `heuristic`.
* **Everything around them:** the environments (the action space grows only for sheets that need
  it; `flat-v1` vectors of the first game unchanged), the agents (general value models, returns
  rated by sampling the next roll), the browser (a sheet chooser, the number chooser for `?`
  bonuses, return buttons, the new field states drawn), German texts, and tests for every rule.

**Not done (yet):** a number joker and the silver platter as a choice, ordered dice fields, and
conditional bonuses beyond thresholds; heuristic weights tuned per sheet; ratings and achievements
per sheet (only the first sheet's games count); a network per sheet (or one variant-conditioned
model).

**Result:** solo means over the same 300 seeds:

* *Mosaik*: `lookahead` 189, `heuristic` 177, `greedy` 116, `random` 74;
* *Zickzack*: `lookahead` 202, `heuristic` 179, `greedy` 109, `random` 83.

On the first sheet, `heuristic` scores 197. At a table of two, `lookahead` beats `heuristic` in 70%
(Mosaik) and 65% (Zickzack) of games. 315 tests (42 of them for this phase).

## 8. Community and designers

* **Extensions** as in `wonders`: sheets as data folders, area kinds / agents as pip plugins, models
  as files; versions and content hashes pinned in game records.
* **Sheet builder** in the GUI: compose a sheet from the area kinds (values, multipliers, point
  tables, bonus placements) with a live SVG preview, then play it immediately.
* **Balance lab:** the value of every bonus, action and fox position in points, the strength of each
  area for the strongest agents, and a "what if" comparison (change a point table, move a bonus) with
  confidence intervals. It feeds the builder like the strength tools do in `wonders`.
* **Contributions and leaderboard:** `clever ext check`, scorecards in CI, and a **solo leaderboard**
  (mean score over a fixed seed set: fair, cheap and opponent-free) next to the head-to-head one.

**Effort:** ~1–2 weeks.

## 9. Later

Ideas carried over from the `wonders` roadmap, which fit this game at least as well:

* **No-install browser version:** Pyodide plus an ONNX network; the engine is small and fast, so
  this should be easier than in `wonders`.
* **Language models as players:** a text interface over the observation; a solo-score leaderboard of
  LLMs is cheap to run and easy to compare.
* **Difficulty levels and adaptive opponents** from scripted agents, snapshots and network
  temperature.
* **Table companion:** enter (or photograph) a paper score sheet and the dice, and get the best move
  with an explanation. Paper sheets are a natural input for this game, unlike cards.
* **Puzzles:** "find the best die" positions where search shows a clear gap.
* **Accessibility:** the areas are colour-coded, so they also need a colour-blind palette with
  patterns; keyboard play; screen reader labels.

## Open decisions

* **Name and PyPI:** the import package `clever`, the distribution `clever-dice-game`; check PyPI
  before 0.1 and add the release workflow from `wonders` then.
* **Agent display names** for the GUI (in `wonders`: Fortuna, Odysseus, Pythia, …).
* **One model per variant or one conditioned model:** decide in phase 7 by experiment.
* ~~**Performance:**~~ *decided in phase 4:* no bitset field states. The environments run at
  ~26,500 solo steps per second per core, and with worker processes the parent, not the workers,
  is the limit; a network costs more than that.
