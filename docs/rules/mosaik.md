# Mosaik

An original sheet of this project (`clever/sheets/data/mosaik.json`, `--sheet mosaik`). It shows
regions, two marks per field, a chain, a falling track with bonus thresholds and number points,
and a skipping track. The turn, platter, passive turns, extra dice, foxes and rounds are those of
[the first game](ganz-schoen-clever.md); the mechanics are described in
[*Later mechanics*](mechanics.md).

**Dice:** white (wild), red, turquoise, pink, brown, grey. **Rounds:** 6 for one or two players, 5
for three, 4 for four, as in the first game.

**Round gifts:**

| Round | Gift |
|-------|------|
| 1 | a reroll |
| 2 | an extra die |
| 3 | any number in pink or brown |
| 4 | an X in red or turquoise, or any number in grey |

**Action tracks:** rerolls (7 slots); extra dice (6 slots; filling the track earns any number in
pink, brown or grey).

## Red: the mosaic (regions)

Thirty tiles in ten regions of one to four tiles, on a grid of 5 rows × 6 columns:

```
A A B B B C
A D D B C C
E D F F G C
E E F H G G
I E H H J G
```

* Start regions: **A** and **I**.
* A red die marks a whole region of at most its number of tiles. The region must touch a marked one
  (or be a start region).
* Region bonuses:
  * B: an X in turquoise;
  * C: a reroll;
  * E: a fox;
  * G: any number in brown;
  * H: an extra die.
* **Points:** by the number of regions marked:

  | Regions | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | Points | 0 | 1 | 2 | 3 | 5 | 7 | 9 | 12 | 15 | 18 | 22 |

  Each complete column adds 2, 2, 3, 3, 4 and 4 points (left to right).

## Turquoise: the glaze (two marks per field)

Twelve fields, each number from 1 to 6 twice:

```
1 2 3 4
5 6 1 2
3 4 5 6
```

* A turquoise die circles a field of its number. A later one crosses a circled field.
* Row bonuses (when the row is circled):
  * row 1: an X in red;
  * row 2: an extra die;
  * row 3: a fox.
* Column bonuses (when the column is circled): column 1 a reroll, column 3 any number in pink.
* **Points:** by the number of crossed fields:

  | Crossed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | Points | 0 | 6 | 13 | 21 | 30 | 40 | 50 | 61 | 72 | 84 | 96 | 109 | 122 |

## Pink: the chain

A printed **4** in the middle and six fields on each side.

* Left of it, each number lower than its neighbour towards the middle; right of it, each higher.
* A 4 may always be entered, on either side.
* Bonuses, from the middle outwards:
  * left: an X in turquoise on field 3, a fox on field 5;
  * right: a reroll on field 2, an X in red on field 4, a fox on field 6.
* **Points:** each side scores its outermost filled field: 3, 7, 12, 18, 25, 33 for fields 1 to 6.

## Brown: the slope (not increasing, sum)

Eleven fields. Each number is at most as high as the one before. There is no reset: after a 1, only
1s or an X. **Each 1 scores 4 extra points.**

* Bonuses:
  * field 3: a reroll;
  * field 5: a fox, for a 4 or higher;
  * field 7: an X in grey;
  * field 9: an extra die, for a 4 or higher;
  * field 11: an X in red, for a 5 or higher.
* **Points:** the sum of the numbers, plus 4 per 1.

## Grey: the stepping stones (increasing, skipping, count)

Twelve fields, numbers strictly increasing, anything after a 6. A number may skip ahead to any free
field it is allowed in; the fields passed over are lost.

| Field | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Minimum | – | 3 | – | 4 | – | 5 | – | 3 | – | 4 | – | 6 |
| Bonus | | | X pink | | fox | | ? turquoise | | reroll | | ? pink | |

**Points:** by the number of fields entered (numbers and X's, not lost fields):

| Entered | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Points | 0 | 2 | 5 | 9 | 14 | 20 | 27 | 35 | 44 | 54 | 65 | 77 | 90 |

## Foxes

A fox is worth the points of the weakest area at the end, as in the first game. The foxes:
red region E, turquoise row 3, pink left field 5 and right field 6, brown field 5 (for a 4+), and
grey field 5.

## Balance

Tuned so that each area is worth about the same to the `heuristic` agent, which values the kinds
through general models (not tuned for this sheet). Solo means over the same 300 seeds:

| Agent | Mean (95%) |
|-------|------------|
| `random` | 74.4 ± 1.6 |
| `greedy` | 116.1 ± 1.4 |
| `heuristic` | 176.6 ± 2.3 |
| `lookahead` | 189.0 ± 2.0 |

`heuristic` scores 21–40 per area and about 40 in foxes. At a table of two, `lookahead` wins 70%
(95% interval 64–76%) of 200 games against `heuristic`. Sheet changes are deliberate: re-run
`clever bench --sheet mosaik --solo` afterwards.
