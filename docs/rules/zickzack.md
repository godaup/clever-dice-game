# Zickzack

An original sheet of this project (`clever/sheets/data/zickzack.json`, `--sheet zickzack`). It shows
the return action, "?" bonuses, a chain with steps of one, a pair track, number effects and an
action track with a bonus for its last slot. The turn, platter, passive turns, extra dice, foxes
and rounds are those of [the first game](ganz-schoen-clever.md); the mechanics are described in
[*Later mechanics*](mechanics.md).

**Dice:** white (wild), yellow, green, blue, orange, black. **Rounds:** 6 for one or two players, 5
for three, 4 for four, as in the first game.

**Round gifts:**

| Round | Gift |
|-------|------|
| 1 | a reroll |
| 2 | a return |
| 3 | an extra die |
| 4 | any number in yellow or green, or an X in blue or black |

**Action tracks:**

* rerolls (6 slots);
* extra dice (6 slots);
* **returns** (5 slots; filling the track earns a fox). Before the second and third roll of your
  active turn, a return brings a die back from your platter to be rolled again.

## Yellow: the ladder (a chain with steps of one)

A printed **3** in the middle and six fields on each side.

* Left of it, each number exactly one lower than its neighbour towards the middle; right of it,
  exactly one higher.
* A 3 may always be entered, on either side.
* Bonuses, from the middle outwards:
  * left: a return on field 2, an X in blue on field 4, a fox on field 6;
  * right: any number in green on field 3, an extra die on field 5.
* **Points:** each side scores its outermost filled field: 3, 6, 10, 15, 21, 28 for fields 1 to 6.

## Green: the zigzag (pairs)

Twelve fields in six pairs. Each complete pair scores its first number minus its second (never
below 0), multiplied by the pair's factor: ×2 for pairs 1–2, ×3 for pairs 3–4, ×4 for pairs 5–6.

* Field bonuses:
  * field 4: a reroll;
  * field 8: a fox;
  * field 12: an X in black.
* Between fields 4 and 5: an X in orange. Between fields 8 and 9: a return.

## Blue: the sums (blue + white)

A blue die counts together with the white one, as the first game's blue area does.

```
 2  3  4  5  6
 7  8  9 10 11
12 11 10  9  8
```

* Row bonuses:
  * row 1: an X in orange;
  * row 2: a fox;
  * row 3: a return.
* Diagonal bonuses:
  * top left to the middle of row 3: a reroll;
  * top right to the middle of row 3: any number in yellow.
* **Points:** by the number of marked fields:

  | Marked | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | Points | 0 | 2 | 4 | 7 | 10 | 14 | 18 | 23 | 28 | 34 | 40 | 47 | 54 | 62 | 70 | 79 |

  Each complete column adds 3, 3, 2, 3 and 3 points.

## Orange: the furnace (sum with number effects)

Nine fields, any numbers.

* Field bonuses: field 3 an extra die, field 6 a fox, field 9 a reroll.
* **Every 1** scores 3 extra points and earns an X in black. **Every 2** scores 1 extra point.
  **Every 6** earns any number in green.
* **Points:** the sum of the numbers plus the extra points.

## Black: the climb (increasing, last field)

Ten fields, each number strictly higher than the one before, anything after a 6.

* Bonuses:
  * field 3: an X in yellow;
  * field 5: an extra die;
  * field 7: a fox;
  * field 9: any number in orange.
* **Points:** the outermost filled field scores 1, 2, 4, 7, 10, 14, 18, 23, 28, 34 for fields 1 to
  10.

## Foxes

A fox is worth the points of the weakest area at the end, as in the first game. The foxes:

* yellow left field 6;
* green field 8;
* blue row 2;
* orange field 6;
* black field 7;
* the full return track.

## Balance

Tuned so that each area is worth about the same to the `heuristic` agent, which values the kinds
through general models (not tuned for this sheet). Solo means over the same 300 seeds:

| Agent | Mean (95%) |
|-------|------------|
| `random` | 82.8 ± 2.0 |
| `greedy` | 108.7 ± 2.0 |
| `heuristic` | 179.2 ± 3.2 |
| `lookahead` | 202.0 ± 3.2 |

`heuristic` scores 21–37 per area and about 40 in foxes, and uses 1–2 returns a game. At a table of
two, `lookahead` wins 65% (95% interval 58–71%) of 200 games against `heuristic`. Sheet changes
are deliberate: re-run `clever bench --sheet zickzack --solo` afterwards.
