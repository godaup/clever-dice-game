# Architecture (draft)

The plan for the engine before any of it is written. It follows the sibling project `wonders`
(same tooling, same layering, same "content is data, behaviour is pluggable" rule), adapted to a
roll-and-write dice game. Rules: [`rules/ganz-schoen-clever.md`](rules/ganz-schoen-clever.md);
what the successor games demand of this design: [`variants.md`](variants.md).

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
  sheets/    static content: sheet definitions as JSON (data/<variant>.json) + loader
  areas/     area kinds: the behaviour behind a colour area (uniform hooks, registry)
  engine/    dice, the turn coroutine, actions, bonuses, scoring, observation, record
  agents/    Agent interface, baselines (random, greedy, heuristic), match + bench
  env/       Gym-/PettingZoo-style environments with action masks, vector envs
  play/      (later) local browser play, like wonders' GUI
  ml/        (later, optional torch) policy/value network, training
  cli.py     `clever` command group
```

Import direction is one-way: `sheets` → `areas` → `engine` → `agents` → `env` → `play`/`ml`.

## Content is data

A variant's sheet is one JSON file under `clever/sheets/data/`, for example
`ganz_schoen_clever.json`: the dice colours, the white die's role, round counts and round gifts,
action tracks (length), and each **area** as `{"kind": "...", ...parameters}` with its fields, values,
multipliers, minimums, point tables and **bonus placements** (on a field, at the end of a row, column
or diagonal). Adding a variant means a new JSON file plus any area kinds or bonus kinds it needs.

## Area kinds (the pluggable behaviour)

Every area kind answers the same hooks, so the engine never type-switches on a concrete kind:

* `entries(state, use) -> list[Entry]`: the legal ways to use one **die use** in this area.
* `apply(state, entry) -> list[Bonus]`: record the entry and return the bonuses it earned
  (field bonuses and newly completed lines).
* `score(state) -> int`: the area's points.
* `features(state)`: a fixed-length view for encoders.

Ganz schön clever needs four kinds: `grid` (yellow, any order with completion bonuses and column
points), `sum-grid` (blue: like grid, but the value is blue + white and the score comes from a mark
count table), `threshold-track` (green), `value-track` (orange with multipliers, purple with a
strictly-increasing-reset-after-6 constraint as a parameter). The variants add more kinds (see
`variants.md`, section *Consequences*).

A **die use** carries everything an area may need, so later variants do not change the hook
signatures: the die's colour, shown value and used value (number joker / polish), its location
(roll, dice field *n*, platter), the user's role (active, passive, extra die), the partner die's value
(blue + white), and the dice this choice sends to the platter.

## The turn as a coroutine

As in `wonders` (`Game.age_steps`), **one coroutine is the single source of truth for turn order**.
It yields `DecisionPoint`s and receives the chosen actions; match play, replay and the environments
all drive the same coroutine.

Decision kinds (first game):

| Kind              | Who                         | Choices |
|-------------------|-----------------------------|---------|
| `ROUND_GIFT`      | every player, round 4       | black X or black 6 (and then where) |
| `ACTIVE_PICK`     | active player, per roll     | (die, entry), reroll, or skip if nothing is usable |
| `PASSIVE_PICK`    | all passive players at once | (die, entry), fallback to the active player's dice |
| `EXTRA_DIE`       | after one's own turn part   | (die, entry) or stop |
| `BONUS`           | whoever earned it           | where to put an X / a black bonus |

`PASSIVE_PICK` is **simultaneous**: the coroutine yields one decision point for all passive seats and
resolves them together, so no passive player sees another's choice.

## Observation, information and randomness

Unlike `wonders`, the game has **no hidden information**: every sheet and every die is public.
The only uncertainty is future rolls. The observation is therefore the full public state, seen from
one seat (own sheet first, then the others in seat order), plus the current decision and its legal
actions. Search agents can sample future rolls directly; no world sampling is needed.

## Determinism and records

* One seeded RNG per game; every roll is drawn from it in a fixed order.
* `GameRecord` (the replayable notation): variant, seats, seed, **every roll's outcome**, and every
  decision. Replay re-simulates without any RNG, using the recorded rolls, so records survive RNG or
  agent changes. Solo tie-breaks (die closest to the platter) are drawn from the same RNG and
  recorded.
* A golden-digest test (as in `wonders`' `test_determinism.py`) pins that games stay bit-identical.

## Action space for learning

A fixed discrete space per variant: `(die, area, field)` triples (the field index within its area),
plus the non-die actions (reroll, skip, stop, round-gift choices, bonus placement targets). Each
decision comes with a mask. Base game: 6 dice × 60 field slots (16 yellow, of which the 4
pre-crossed ones stay in the layout but are always masked, + 11 blue + 11 green + 11 orange + 11
purple) = 360 die placements, plus 60 field slots for bonus placements without a die (X bonuses,
the round-4 gift), plus a handful of controls: about 425 actions, small for a policy head.

## Testing

* Every rule in `rules/ganz-schoen-clever.md` gets a test, starting with the rulebook's own
  examples (Paula's turn; the orange and purple scoring examples; the fox example; the extra-die
  example with blue 3 + white 4).
* Every [rule decision](rules/ganz-schoen-clever.md#rule-decisions) gets a test that pins it.
* Property tests over random games: scores never decrease, an area never takes an illegal entry,
  every record replays to the same final state.
