# Architecture

How the engine is built. It follows the sibling project `wonders` (same tooling, same layering,
same "content is data, behaviour is pluggable" rule), adapted to a roll-and-write dice game. Rules:
[`rules/ganz-schoen-clever.md`](rules/ganz-schoen-clever.md); what the successor games demand of
this design: [`variants.md`](variants.md). Parts marked *(planned)* do not exist yet.

## Goals

1. **A rules-exact engine** for *Ganz schön clever* (1–4 players and solo), extensible to the
   successor games without rewriting the core.
2. **Made for agents and learning:** explicit, serializable state; a uniform decision interface;
   legal-action masks; deterministic, replayable games from a seed.
3. **Fast enough for self-play:** millions of games for training and benchmarks; no I/O or
   rendering in the hot path.
4. **Dependency-light core:** `click` only; PyTorch strictly optional (`[ml]` extra).

## Packages

```
clever/
  sheets/    static content: sheet definitions as JSON (data/<id>.json), typed loader (spec.py)
  areas/     area kinds: the behaviour behind a colour area (base.py hooks, grid.py, track.py, chain.py,
             regions.py, registry)
  engine/    dice.py, actions.py, player.py (state, scoring), game.py (the coroutine),
             events.py, observation.py, record.py
  agents/    Agent interface and registry (picklable specs), baselines (random, greedy and archetypes),
             the value function (value.py), heuristic, lookahead (search on forks), play_match, bench
  env/       Gym-/PettingZoo-style environments: the action space and masks, encoders, vector envs
  play/      browser play: the human session, a stdlib JSON server, SVG sheets, the page (static/),
             words.py (moves and events in words), analysis.py (move ratings, the coach),
             review.py (the table at every decision), rating.py (Elo), achievements.py
  i18n/      translations: messages, the Translator, one catalog per language (de.json)
  ml/        (optional, PyTorch) the policy/value network and checkpoints, the neural agent,
             imitation, PPO, network-guided search; pretrained/ holds the bundled network
  render.py  plain-text sheets and score tables
  storage.py the saved games under $CLEVER_HOME (~/.clever)
  _mp.py     multiprocessing defaults shared by the benchmark, the vector envs and the analysis
  cli.py     `clever play | replay | analyse | sheet | agents | bench | gui | train`
```

Import direction is one-way: `sheets` → `areas` → `engine` → `agents` → `env` → `play`/`ml`.
`i18n` imports nothing from the package, so every layer may use it.

## Content is data

A variant's sheet is one JSON file under `clever/sheets/data/` (`ganz_schoen_clever.json`, and the
original sheets `mosaik.json` and `zickzack.json`): the dice, the wild die, rounds per player count,
round gifts, action tracks (with their lengths, and optionally a bonus for the last slot:
`{"slots": 5, "bonus": "fox"}`, `Sheet.track_bonuses`), rule flags, and each **area** as
`{"id", "kind", "dice", ...parameters}`. `sheets/spec.py` parses it into a frozen `Sheet` and checks
every cross-reference (bonuses name existing areas and actions).

Bonuses are short strings in the JSON: `"fox"`, an action name (`"reroll"`, `"extra_die"`,
`"return"`), `"X:blue"` (mark a field), `"4:orange"` (enter a number), `"?:pink"` (a number of the
player's choice, `ANY`), `"X:yellow|blue|green"` (the area is the player's choice), and a list of
these for a choice (the round-4 gift). Inside an area's parameters, every value under a key `bonus`
or a key ending in `bonuses` (a list, or an object such as `value_bonuses`) is parsed as a bonus, so
a new area kind needs no change to the parser.

## Area kinds (the pluggable behaviour)

An `Area` (`areas/base.py`) is built once per game from its spec and holds no player state. A
player's state of an area is a plain `list[int]`, one slot per field: `EMPTY` (0), `CROSS` (−1, a
mark without a number), `STRUCK` (−2, a field lost to skipping), `CIRCLE` (−3, the first of two
marks) or the number entered. Every kind answers the same hooks, so the engine never type-switches
on a concrete kind:

* `accepts(die)` and `die_value(die, values)`: which dice the area takes (its colours plus the wild
  die) and what number a die stands for (blue: the sum of blue and white).
* `entries(state, value) -> list[int]`: the fields a number may go to; `None` is an X. A field
  stands for the whole entry: a region by its first cell, a chain's side by its next field.
* `keeps_value` and `value_range`: whether the area keeps the number entered (tracks, chains), so a
  `?` bonus must name it, and the numbers a die can stand for there (1–6, or 2–12 for a sum).
* `apply(state, field, value) -> list[Bonus]`: fill the field and return the bonuses earned
  (the field's own bonus and every line it completes).
* `score(state)`, `render(state)`, `field_message(field)`: a field's name as a translatable message
  (*Translations*; `field_label` is its English text).
* `layout() -> tuple[Slot, ...]`: how the area is printed, as slots on a grid of field-sized cells
  (fields with what is printed in them, blanks, bonuses, points, small-print notes), so a sheet is
  drawn from its data alone (*Browser play*).
* `features(state) -> list[float]` and `feature_size`: the state for a network (*Training
  environments*). By default a filled flag per field; a track adds the numbers entered and the
  lowest die its next field takes.

Four parameterised kinds (`AREA_KINDS`; rules in [`rules/mechanics.md`](rules/mechanics.md)):

* `grid` (yellow, blue): fields in any order; `null` cells are no field (pre-crossed or a symbol);
  row/column/extra-line bonuses on completion; column points and/or a points-by-count table;
  `marks: 2` (circle, then cross; lines complete on circles, the table counts crosses).
* `track` (green, orange, purple): left to right; per-field minimum, multiplier, bonus (with a
  `bonus_min` threshold) and points; `order` (`increasing`, `decreasing`, `not_decreasing`,
  `not_increasing`) with `reset_after`; `skip` (passed fields are `STRUCK`); `pair_bonuses` between
  fields; `value_bonuses` / `value_points` by the number entered; score `sum`, `last`, `count` or
  `pairs`.
* `chain`: two sides growing out of a printed middle number, one falling and one rising (`step`
  `lower_higher` or `one`, `restart`); score `ends` or `sum`.
* `regions`: a grid cut into connected regions, one die marking a whole region of at most its
  number, growing from start regions; region bonuses, column points, points by regions marked.

The defaults of every new parameter are the first game's behaviour, and its code paths are
unchanged (the golden digests pin them). The hooks still take a number per die use. A mechanic that
needs more (which roll a die came from, who uses it, the dice a choice sends to the platter) would
make them take a richer *die use* object; none of the bundled sheets needs it yet.

## The turn as a coroutine

As in `wonders` (`Game.age_steps`), **one coroutine is the single source of truth for turn order**:
`Game.steps()` yields a `DecisionPoint(kind, seats)` and receives `{seat: Action}`. `drive(game,
policy)` runs it; matches, replays and (later) the environments all go through it. A game can also
hold its coroutine itself: `Game.start()` returns the first decision and `Game.step({seat: action})`
the next one (an illegal action raises `IllegalAction` and leaves the decision open).
`Game.legal_actions(seat)` lists the open decision's choices.

| Kind           | Who                                      | Choices |
|----------------|------------------------------------------|---------|
| `ACTIVE_PICK`  | the active player, after each roll       | `pick(die, area, field)`, `reroll`, `skip` (only if nothing is usable, unless the variant allows it) |
| `PASSIVE_PICK` | all passive players **at once**          | `pick` from the platter, else from the active player's dice fields, else `skip` |
| `EXTRA_DIE`    | at the end of one's own turn part        | `pick` (any die, each die once per turn part) or `stop` |
| `BONUS`        | whoever earned a mark/number bonus with a choice; the round-4 gift (all players at once) | `place(area, field)`; for a `?` bonus in an area that keeps numbers `place(area, field, value)` |
| `RETURN`       | the active player before their second and third roll, while they have a return and the platter has dice | `return_die(die)` (asked again after each), or `skip` |

* A decision with **exactly one legal action is taken automatically** and neither yielded nor
  recorded, so every yielded decision is a real choice.
* Bonuses resolve in a queue; a bonus earned while placing a bonus is resolved immediately
  (chaining). Foxes and actions need no decision; a mark or number with a single possible field is
  placed directly; one that fits nowhere is lost.
* Passive players' picks are revealed together; their bonus placements and extra dice then follow
  seat by seat (their sheets are independent, so the order does not matter).
* Solo: every round is an active turn, then a passive turn (roll all six; the three lowest go to the
  platter, ties broken by landing order; the other three serve as the dice fields for the fallback).
* When an action earned fills its track and the track has a bonus (`Sheet.track_bonuses`), the
  bonus is queued first. An action the sheet has no track for is never available
  (`PlayerState.available` is 0).

**Events.** A game created with `log=True` keeps `Game.events` (`engine/events.py`): every round and
turn start, roll, reroll, entry (area, field, number or X, the die or a bonus), fox, action slot,
a full track's bonus, lost bonus, skip, extra die and return, in the order the rules resolve them, so a bonus chain is a run of
`enter` events. The text transcript `Game.log` is rendered from them. Without `log`, no event is
built.

## Positions and forks

A round is played in **turns**: a seat's active turn with the passive turn after it (solo: the
active and the solo passive turn); the round's first turn includes its gifts (`Game.turns()`,
`Game.part`). At the start of every turn the game takes an immutable `Snapshot` (the sheets, the
dice, the active seat) and then keeps the turn's rolls and decisions.

* `Game.position()` packs the snapshot and the turn so far into a `Position`: an immutable,
  picklable value that stays valid however the game goes on.
* `Position.fork(seed | dice)` (and `Game.fork`) restores the snapshot in a new game and replays the
  turn so far: a live game at the same decision, whose later rolls come from the given dice. A fork
  of a fork works the same way. A fork's `rolls` start at its snapshot: forks are for search and
  analysis, records for games from the start.
* `tests/test_fork.py` forks every decision of random games (1–4 players) and continues each fork
  with the recorded rolls and decisions: it must show the same observation and end in the same game.

Snapshots are taken per turn rather than per part to keep their cost down (a player's part is
copied only if the sheet changed since, keyed by `PlayerState.version`); see *Speed and caches*.

## Observation, information and randomness

The game has **no hidden information**: every sheet and every die is public, and the only
uncertainty is future rolls. `Game.observe(seat)` gives the full public state from one seat's view:
the sheets **from the observer's seat on** (own sheet first), every die's value and location, the
dice fields in order, the extra dice already taken, round, part and roll, the open decision with its
legal actions, in a `BONUS` decision the bonus being placed (what a `place` action enters), and the
sheet (variant). Search agents can sample future rolls directly; no world sampling is needed: an
agent with `needs_position` gets the `Position` in its observations and forks the real game.

## Determinism and records

* Dice come from a `DiceSource`. `RandomDice(seed)` is a seeded RNG. A roll returns the dice in
  **landing order** with their values; the order breaks solo ties ("closest to the platter").
* `GameRecord` (the replayable notation): sheet, players, names, seed, **every roll** (with its
  landing order), every real decision, and the final totals. `replay()` re-simulates from the
  recorded rolls through `ScriptedDice`, without any RNG, so records survive RNG or agent changes;
  it checks the totals. Actions are stored compactly (`["pick", "white", "blue", 4]`).
* A golden-digest test pins that games stay bit-identical (`tests/test_record.py`; update it only for
  deliberate rule or agent changes).

## Agents

`Agent.decide(observation) -> Action`; `reset(seed)` before every game. `AGENTS` maps names to
picklable `AgentSpec` recipes (`clever agents` lists them), so benchmark games run in worker
processes.

* `random`: any legal move.
* `greedy`: the most points now (never rerolls); the archetypes `grid` (yellow and blue points count
  double), `track` (green and purple) and `fox` (fox points triple) are cheap, diverse opponents.
* `heuristic`: one move ahead with a **value function** (`agents/value.py`): the sheet's projected
  final score. The player's picks still to come (`Clock`, counted from the turn structure) and the
  bonus entries they bring are spread over the areas with room; a grid is worth its points plus each
  unfinished line's points and bonus times the chance its free fields fill, with count points read
  off at the expected final count (a mark is worth the slope there); a track is worth its points
  plus the expected entries of the fields it will reach (harder minimums cost more picks), their
  bonuses and the points of the expected last field; foxes are worth the weakest projected area.
  Active picks are also credited with the dice they leave for the turn's later rolls (the dice
  economy: a high die early sends the rest to the platter), rerolls are rated by sampled outcomes,
  and a return by the next roll sampled with and without the returned die. All constants are
  `Weights` fields, tuned by coordinate search on paired solo games of the first sheet. The later
  mechanics have general models (two-mark grids by expected crosses, the track parameters through
  costs and field values, chains by the entries each side can expect, regions by the table at the
  expected regions marked); their weights are not tuned yet.
* `lookahead`: expectimax over the next roll for active picks. The heuristic's best few actions
  (plus a reroll) are each played in forks of the real position, with sampled rolls that are the
  same for every candidate (common random numbers). Each fork plays the rest of the active turn with
  the heuristic (without rerolls) and is valued at its end, so all candidates are compared at the
  same moment. Everything else is the heuristic's.

Agents try moves on a copy of their own sheet with the engine's own rules (`pick_actions`,
`placements`, `PlayerState.enter / copy`), so nothing about legality is duplicated.

**Agents per sheet.** An `AgentSpec` may name the sheets it is made for (`sheets`, `plays(sheet_id)`):
the archetypes `grid` and `track` weight the first sheet's areas by name, and the bundled network
was trained on it (`check_fit` refuses others). The CLI refuses such an agent on another sheet, the
page's menu offers per sheet only the agents that play it, and the coach and the analysis fall back
to `heuristic` as the rollout policy (`analysis.policy_for`).

**Benchmark** (`clever bench`, `agents/bench.py`): at a table, every dice seed is played once per
seat rotation (common random numbers), with win rates and 95% Wilson intervals, mean score, rank and
points per area; solo, every agent plays the same seeds, with the mean score's 95% interval and the
paired difference to the first agent. Results depend only on `(seed, game index)`, so `-p`
processes change nothing but the time.

## Browser play

`clever gui` serves one game on 127.0.0.1 (`play/server.py`, the standard library's
`ThreadingHTTPServer`) to a single vanilla-JS page (`play/static/index.html`), structured as in
`wonders/play/`:

* `HumanSession` (`play/session.py`) holds a game with events. Agent seats play until the human
  must decide; in the passive turn the agents decide at the same moment as the human. `state()` is
  the JSON view for the page: the dice and their places, the legal actions in words, every sheet as
  SVG with its score, the events since the human's last move, and at the end the ranks (solo on the
  first sheet: the band on the rulebook's scale). Every decision is kept, so `record()` is a
  `GameRecord`. The menu chooses the sheet; per sheet it offers the agents made for it.
* `play/svg.py` draws a sheet from the areas' `layout()` slots and the sheet's action tracks; it
  knows slot kinds, never area kinds. Fields carry `data-area` / `data-field`, so the page highlights
  the legal targets of the chosen die (or of the bonus being placed) and reveals the entries of the
  last events one by one. A slot may carry a shade (a region's tint), a bonus printed inside a field,
  and a fractional column (a bonus between two fields); a field shows a ring when circled and a
  slash when lost. When several moves share a field (a `?` bonus), the page asks for the number.
* `play/words.py` puts moves, bonuses and events into words, as messages (*Translations*): the
  page's action list, the game log, the coach and the analysis all use it.
* The API: `GET /api/options`, `POST /api/new`, `GET /api/state`, `POST /api/act` (`{"index": i}`)
  and `GET /api/record`; the coach `POST /api/hint`; the analysis `POST /api/analyse` and `GET
  /api/analysis` (its progress, then the report); the review `GET /api/review` and `GET
  /api/review/frame?step=`; the saved games `GET /api/games`, `POST
  /api/games/open | delete`, `GET /api/games/record?id=`; `GET /api/achievements`; the language's
  catalog `GET /api/locale`. Every route takes `?lang=`. Moves are only accepted as JSON from a
  request naming a local host, so another web site cannot play through the server.

## Translations

`clever/i18n` keeps one flat catalog per language (`de.json`) from the **English text** to its
translation; whatever is missing stays English. Keys are `str.format` templates (`"{n} left"`), with
a context after `|` where one English word needs two translations (`"yellow|area"`, `"yellow|die"`).
Text that is assembled from parts is never formatted in English and translated afterwards: it is a
**message**, `{'text': template, 'args': {...}}`, whose args may be messages or lists of them
(`join`, `alternatives`), and a `Translator` renders it in a language at the last moment. So the
engine's and the areas' words (field names, the notes printed on a sheet), the events, the moves,
the analysis and the achievements are stored as messages (a saved analysis is shown in whatever
language the page has now), and the page itself translates its static text from the catalog
(`/api/locale`). Player names are plain strings and never translated; numbers take the language's
decimal separator.

`tests/test_i18n.py` plays German sessions of every size and collects every text the Python side
asks for, plus the analysis' and the page's texts: each needs a translation, and the catalog may not
hold keys nothing uses.

## Move analysis and the coach

`play/analysis.py` rates a decision by playing it out. For one seat's decision, `rate` takes the
move played and the rollout policy's best few (`neural` with PyTorch, else `heuristic`; four moves by
default) and plays each on forks of the position to the end of the game, with the policy in every
seat, over 32 sampled futures. The futures are **common random numbers** (`KeyedDice`): a roll's
values are a function of the seed and the roll's place in the game (round, turn part, active seat,
roll number, the how-many-th attempt of that roll), every die of the sheet gets a value and the
dice actually rolled take theirs, so all candidates meet the same dice wherever their play leads.
A move's value is the seat's expected final score (solo) or margin (own score minus the
opponents' mean). The **loss** of the played move is the best candidate's value minus its own, with
the standard error of the paired differences; it is labelled (*good* under 2 points, then
*inaccuracy*, *mistake*, *blunder* from 2, 5, 10 points) only when it is more than twice its
standard error. A **reason** compares the two moves' immediate effects on keyed forks (foxes and
actions earned, dice left for the next roll, dice on the platter for the others) and the rollouts'
area points and the opponents' gain.

`analyse(record, seat)` rebuilds the game from its record (`ScriptedDice`), collects the seat's
decisions and rates them in worker processes (a `Position` pickles); the report holds every
decision with its context, the five costliest moments and patterns (where the points went missing,
actions left unused, what set the foxes' value). `clever analyse` prints it; the page shows it in
the review (below). The coach (`advise`) rates the open
decision of a live game the same way on a fork. A rollout policy keeps state while it decides, so
each rating borrows one from a pool (`rollout_policy`).

### The review

The page goes through a game step by step, like a chess program's game review. `play/review.py`
replays the record (`ScriptedDice`, no agents): `Review.timeline` lists every recorded decision
(where in the game it fell, the moves in words), and `Review.frame(step)` shows the table as it
stood at that decision: the dice in their places, every sheet as SVG, the moves made there (their
dice, areas and fields), the fields the decision before entered (with the bonuses those entries set
off) and the events in between. The frame after the last decision is the end of the game. A frame
replays the game from the start, about a millisecond for a whole game, so the server keeps nothing
between requests; the page caches the frames it has seen and fetches the neighbours of the current
one ahead.

The analysis report's `decision` is the review's step, so the page joins them: the move list shows
each of the player's moves with its label and loss; on the board the move played is outlined in its
label's colour, a better move is dashed in green, and hovering over a compared move shows where it
goes. The chart of the expected final score or margin has a cursor at the current decision and
jumps to the one clicked. The review opens as soon as the game is over (the analysis runs alongside
and fills the labels in when it is done); ←/→ go a decision back or on, ↑/↓ to the previous or
next error, Home/End to the start or end, space plays the game through.

## Saved games, ratings and achievements

`clever/storage.py` keeps one JSON file per game under `$CLEVER_HOME/games/` (`~/.clever`), written
atomically and saved after every move: the menu's choices with the seed, the record, the result's
facts (totals, ranks, points per area, foxes, fields filled, actions earned and used), the hints
taken and, once run, the analysis. `HumanSession.restore` rebuilds a game from the same seed and the
recorded decisions; the agents are not asked again for their recorded moves, so it is quick.

Everything else is derived from the saved games, never stored on its own:

* **Elo** (`play/rating.py`): a table game is a result against every opponent (a higher rank wins,
  a shared rank draws). The agents have fixed ratings (`AGENT_ELO`), fitted by maximum likelihood
  (minorisation–maximisation on the Bradley–Terry model) to simulated games between random lineups
  of two to four agents, with `random` at 1000. The human starts at 1500 and moves by K = 48 for the
  first ten rated games, then 24, shared across the opponents of a game. Solo and coached games are
  not rated, nor games on another sheet than the first (`RATED_SHEET`: the agents' ratings were
  fitted there).
* **Achievements** (`play/achievements.py`): feats are predicates over one game's result (all five
  foxes, a full yellow grid, 300 solo, beating the network); career achievements follow all
  finished games in order (ten games, five solo games of 220 in a row, every agent beaten, a rating
  of 2200). Added achievements count the games played before them. Only games on the first sheet
  count (`achievements.SHEET`), since the thresholds and areas are its own.

## Training environments

`clever/env/` has no dependency beyond the core package; observations are plain lists (or arrays).

* **Action space** (`ActionSpace(sheet)`): fixed and discrete per variant, derived from the sheet.
  `pick` for every die and field, die-major (base game: 6 × 56 = 336, including pairs an area never
  takes), one `place` per field (56), and `reroll`, `skip`, `stop`: 395 actions. Sheets with more
  mechanics append, so this layout never moves: a `place` per field and number for the areas that
  keep numbers when the sheet has `?` bonuses, and a `return` per die when it has a return track.
  `index(action)`, `to_action(index, legal)` (the engine's own interned action objects),
  `mask(legal)`, and `meta()` for checkpoints.
* **Encoder** (`flat-v1`, `env/encoder.py`): one flat vector per seat's view, 529 floats for the
  base game. A global block (players, round, part, roll, the open decision, whose turn relative to
  the observer, every die's value and place, the bonus being placed), then a block per seat from
  the observer on, padded to four seats, so one network fits every player count. A seat's block is
  its areas' `features`, their points, foxes, actions and total. It reads the `Game` directly,
  not an `Observation`. `flat-v1` knows the first game's four decision kinds; a `RETURN` decision is
  encoded as the active pick it belongs to, and a `?` bonus sets both the X and the number flag
  without a number, so the first game's vectors are unchanged.
* **`CleverEnv`**, parallel in the style of PettingZoo: `reset(seed)` and `step({seat: index})`
  for the seats in `env.acting` (several in the passive picks and the round-4 gift); observations
  `{'observation', 'action_mask'}` for the acting seats; every game kept as a `GameRecord`, handed
  over with the scores at the end. Rewards: `score`, `margin` (to the best opponent), `win` (+1 for
  first place, shared wins included, `-1/(n-1)` otherwise) and `dense` (each step's change of the
  own score minus the opponents' mean; it sums to the final value).
* **`SingleAgentEnv(opponents, learner)`**, Gym-style: the opponents (agents or registry names,
  seeded as in `play_match`) play every decision the learner is not in. **`SoloEnv`**: the solo game
  (reward `score` or `dense`), the first RL target.
* **Vector envs** (`env/vector.py`), as in `wonders`: `SyncVectorEnv` and `SubprocVectorEnv` with the
  same API, automatic reset (the finished game in `final_info`), env `i` seeded `seed + i` and then
  from its own RNG, several envs per worker stepped in lockstep, a picklable `SingleAgentEnvFactory`,
  and `compact=True` for arrays (NumPy's, or the standard library's `array`), which cross process
  boundaries much faster than lists. Workers start with `forkserver` once torch is loaded and run
  single-threaded (`clever/_mp.py`, also used by the benchmark).

## The learned agent

`clever/ml/` is the only package that imports PyTorch (the `[ml]` extra); nothing else imports it.
The registry names its agents by import path (`AgentSpec('neural', 'clever.ml.agent:NeuralAgent',
requires=('torch',))`), so they are listed, pickled and resolved without torch and imported only
when built; the browser offers them only where torch is installed. Besides the registry names,
`resolve_agent` takes `neural:<checkpoint.pt>` and `neural-search:<checkpoint.pt>` everywhere an
agent is named (`clever play`, `bench`, the opponent pool of `train ppo`).

* **Network** (`ml/model.py`): an MLP over the `flat-v1` encoding (529 inputs, already scaled to
  about [0, 1], so no input statistics) with 3 hidden layers of 512 and two heads: one logit per
  action index, illegal ones masked to the lowest float, and a value. The value is the rest of the
  env's `dense` return from the decision on, times `VALUE_SCALE` (0.01): the points still to come
  solo, the gain on the opponents' mean at a table. **Checkpoints** store the weights and shape, the
  variant, the encoder's name and `ActionSpace.meta()`; `check_fit` compares these with the sheet as
  built now, so a network never plays a layout it was not trained for.
* **`neural`** (`ml/agent.py`): the most likely legal action (or a sample, seeded). It encodes the
  `Observation` with `FlatEncoder.encode_observation`, which gives exactly the vector the
  environments get from the game (`tests/test_env.py` checks every decision of random games), so
  one network serves training and play. Checkpoints load once per process and device.
* **Imitation** (`ml/imitation.py`): `collect` plays seeded games across processes and records each
  teacher decision: the encoding, the mask, the teacher's action and the value target (the final
  margin minus the margin at the decision). `train_imitation` fits cross-entropy plus value MSE.
* **PPO** (`ml/ppo.py`, as in `wonders`): the learner plays one seat of every env of a
  `SubprocVectorEnv`; env `i` has `tables[i % len(tables)]` players and the learner's seat rotates;
  the other seats are drawn from a pool of registry names and `neural:` checkpoints, and with a
  league the learner's snapshots join the pool. Rewards are `dense` times `VALUE_SCALE` with
  `gamma = 1`, so returns are the final score (solo) or margin. Two env groups are stepped in a
  pipeline (one simulates while the learner acts for the other), and `SyncVectorEnv` got the same
  `step_async` / `step_wait` pair.
* **`neural-search`** (`ml/search.py`): expectimax over the next roll for active picks, like
  `lookahead` with the network in place of the heuristic. The policy's best candidates (plus a
  reroll) are played on forks with the same sampled rolls; every seat then follows the network up
  to the searching seat's next decision outside its active turn, where the value head estimates the
  rest (`to_end` plays to the end of the game instead). The rollouts advance in lockstep, so each
  step is one batched forward pass.

## Speed and caches

Random agents, one core, Python 3.14 (December 2026):

| Players | Games/s with an observation per decision | Engine only |
|---------|------------------------------------------|-------------|
| 1       | ~1,510                                   | ~2,690      |
| 2       | ~780                                     | ~1,590      |
| 4       | ~410                                     | ~890        |

The turn snapshots for forks cost about 5% of this; the observation's new fields and the public
legality functions a few percent more (phase 1 measured ~1,650 / 900 / 470 with observations). A
fork costs about 50 µs (median; a full replay from the start: 0.35–0.9 ms), a `Position` about 1 µs.
Agents dominate any real use: per core, `greedy` plays ~450 solo games/s (~100 with 4 players),
`heuristic` ~65 (~22), `lookahead` ~1.4 (~0.6).

What keeps it fast (games stay bit-identical; the golden digests pin that):

* **Per sheet, once** (`CompiledSheet`, cached by sheet *object*, since `Sheet` equality ignores area
  parameters): the area objects, per die the areas that take it, and interned `Action` objects for
  every pick and placement, so listing legal moves allocates no actions.
* **Per player, until the sheet changes:** the score, the observation's `SheetView`, the snapshot
  and the encoder's block, keyed by `PlayerState.version`. Every change goes through `PlayerState.enter / add_fox / unlock /
  spend / restore`, which bump it; nothing else may change a sheet. Cached views are shared between
  observations, so they are read-only (tuples and mapping proxies).
* **Per turn:** one snapshot (not per part), built as a named tuple.
* Grid fields are indexed by number; track lookups and counts use list built-ins; no events are
  built unless the game logs.
* **In the value function, per decision:** bonus values are computed once per clock and every area's
  value is cached by its state and budget, so trying a move re-projects only the areas it changes.

Observations are still about half of the engine's time, so the encoder reads the game directly.
It keeps each seat's block on the player (`PlayerState.encoded`, keyed by the version like the
views) and each area's features by its state (most moves change one area).

Environments, random legal moves, December 2026 (12 logical cores):

| Players | One process, learner steps/s | `SubprocVectorEnv`, `compact`, best of 4–16 workers × 8 envs |
|---------|------------------------------|---------------------------------------------------------------|
| 1       | ~26,500                      | ~50,000 (8 workers)                                          |
| 4       | ~8,400                       | ~24,000 (16 workers)                                         |

Solo, the parent process (receiving the batches, choosing the moves) is the limit; a learner's
network will cost more than the environments, so bitset sheets are not needed.

## Testing

* `tests/test_sheet.py`: transcription invariants (7 sources per 7-slot action track, 5 foxes, field
  counts) and loader errors.
* `tests/test_areas.py`: every area's rules, including the rulebook's scoring examples.
* `tests/test_game.py`: the turn rules on scripted dice: the rulebook's turn and extra-die examples,
  the platter rule, rerolls, skipping, the passive fallback, simultaneous picks, bonus chains and
  forfeits, the gifts, solo, foxes and the tie-break; every [rule
  decision](rules/ganz-schoen-clever.md#rule-decisions) is pinned here.
* `tests/test_record.py`: hundreds of random games for 1–4 players keep the rules' invariants and
  replay exactly from their JSON records; golden digests.
* `tests/test_caches.py`: cached scores and views always equal a fresh computation during play, are
  read-only, and are never shared between different sheet objects.
* `tests/test_fork.py`: stepping, positions and forks (a fork at every decision continues exactly).
* `tests/test_agents.py`: every agent plays whole games reproducibly; the clock, the value function
  (it equals the score at the end), greedy's choice, heuristic over greedy on the same dice,
  lookahead's forks, the benchmark's rotation, pairing and process independence.
* `tests/test_env.py`: every legal action maps to an index and back to the same object; the
  encoding is fixed-size, seat-relative and equal to a fresh one throughout games; every reward
  mode adds up to its definition; a learner seat played by an agent reproduces `play_match`; the
  vector envs agree in and out of process and reset automatically; encoding an observation gives
  the game's vector at every decision.
* `tests/test_ml.py` (skipped without PyTorch; a CI job of its own runs it on CPU torch): masking,
  checkpoints and their fit checks, the agent plays the network's most likely action, seeded
  sampling, specs that pickle and benchmark, search on common dice, value targets that are the
  dense return, imitation that fits its teacher, GAE across game ends, the env layout, PPO in and
  out of process with a league, and the `train` commands end to end.
* `tests/test_play.py`: the events rebuild every sheet; layouts print every field once; the SVG
  marks exactly the filled fields; sessions for 1–4 players play to the end and their records
  replay; the server's routes and its refusal of foreign requests; German pages; the coach and its
  hint count; saved games that resume, rate and earn achievements; the analysis in the background.
* `tests/test_analysis.py`: keyed dice give every candidate the same rolls; equal moves get equal
  values; paired errors, labels, the shortlist, immediate effects and reasons; whole reports (the
  same with any number of processes), their translation, the coach and `clever analyse`.
* `tests/test_review.py`: every frame of games of 1–4 players on every bundled sheet matches the
  record (its moves, the fields the decision before entered, the end's totals and ranks); unfinished
  games, the language, and the review routes.
* `tests/test_progress.py`: the store; saved sessions resume to the same game; the result's facts;
  Elo updates, which games are rated, the fit recovering known strengths; feats and careers.
* `tests/test_i18n.py`: the catalogs, the translator's formatting, and a German text for everything
  the code and the page show (and nothing unused).
