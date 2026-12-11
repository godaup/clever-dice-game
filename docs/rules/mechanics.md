# Later mechanics

The rules the engine supports beyond the first game, as general building blocks: area kinds, area
parameters, bonus kinds and actions that a sheet combines as data (`clever/sheets/data/*.json`).
Everything not mentioned here works as in [the first game](ganz-schoen-clever.md): the turn, the
platter, passive turns, extra dice, foxes, rounds and gifts.

The bundled sheets that use them, [Mosaik](mosaik.md) and [Zickzack](zickzack.md), are original
designs of this project. They are not transcriptions of any published sheet.

## Field states

A field is empty, holds a number, or is marked with an X, as before. Two more states exist:

* **lost** (`STRUCK`, drawn as a slash): a field skipped on a track that allows skipping. It can
  never be filled and counts as neither filled nor entered.
* **circled** (`CIRCLE`, drawn as a ring): the first of two marks on a grid field that takes two.

## Grids with two marks per field (`marks: 2`)

A die showing a field's number first **circles** it; a later die of that number **crosses** it. An X
bonus advances any field that still takes a mark by one mark.

* A line (row, column, diagonal) is complete once all its fields are **circled** (or crossed). Its
  bonus comes then, and its points count from then on. Crossing a field of a complete line earns
  nothing more.
* `count_points` count the **crossed** fields only.

## Tracks

A track is filled from left to right, as before. New parameters:

* **Orders** (`order`): every number is compared with the last number entered before it.
  * `increasing`: strictly higher;
  * `decreasing`: strictly lower;
  * `not_decreasing`: at least as high;
  * `not_increasing`: at most as high.

  After the `reset_after` number (for example a 6 on a rising track), anything may follow. **An X sets
  no bound**: the number after it may be anything. Ordered tracks have no multipliers.
* **Skipping** (`skip`): a number may go to any free field further right that it is allowed in (its
  minimum met, the order kept). The free fields it passes over are **lost**. The order compares with
  the last number entered, wherever it stands. An X always fills the next free field.
* **Bonus thresholds** (`bonus_min` on a field): the field's bonus comes only for a number of at
  least this. An X earns no threshold bonus.
* **Bonuses between fields** (`pair_bonuses`): a bonus between a field and the next. It is earned
  when both are filled (a number or an X). A lost field never earns it.
* **Number effects:** `value_bonuses` grant a bonus whenever a given number is entered (for example
  every 6 earns an X elsewhere); `value_points` add points for every entry of a given number (for
  example 3 extra points per 1). Both need a track without multipliers.
* **Scoring** (`score`):
  * `sum`: the numbers entered (after multipliers), as on the first game's orange and purple;
  * `last`: the points of the outermost filled field, as on green;
  * `count`: `count_points` by the number of fields **entered** (numbers and X's, not lost fields);
  * `pairs`: the fields form pairs (1–2, 3–4, …). Each complete pair scores its first number minus
    its second (after multipliers; an X counts as 0), and **never less than 0**. An open pair
    scores nothing.

## Chains (`chain`)

A row grows outwards from a number printed in its middle (`start`), on two sides.

* The fields of each side are filled from the middle outwards, without gaps.
* The default step is `lower_higher`: a number on the left must be lower than its neighbour towards
  the middle (the start number for the first field), and a number on the right higher. With `one`,
  the number must be exactly one lower or one higher.
* With `restart`, the start number may always be entered, on either side, whatever its neighbour.
* A number may go to whichever side's next field it fits. An X fills the next field of either side,
  and the number after it may be anything.
* **Scoring:** `ends` (the default) scores the points of the outermost filled field of each side;
  `sum` scores the numbers entered.

## Regions (`regions`)

A grid cut into regions of one to six fields. **One die marks a whole region**:

* A die marks a region of **at most its number** of fields; the rest of the number is lost. An X
  marks any region that may be marked, whatever its size.
* Marking begins at a **start region** (marked ▶). Any other region must touch, along a side, a
  region marked already.
* A region's bonus comes when it is marked.
* **Scoring:** `count_points` by the number of regions marked, plus `column_points` for each column
  whose fields are all marked.

A region is chosen by its first field (top row first, then left to right). That field shows the
region's size.

## "?" bonuses

A **?** bonus (`?:pink|brown`) enters a number of the player's choice in one of the named areas, as
if a die showed it. That is 1–6 in a single-die area, or 2–12 where two dice are summed. All the
area's rules apply as for a die: orders, minimums, multipliers, sizes of regions, and the bonuses
it earns.

* Where the area keeps the number (tracks, chains), the player names it. In the browser, a click on
  the field offers the numbers that fit.
* Where it does not (grids, regions), the player only chooses the field.

## Action tracks

* An action track may have a **bonus for its last slot** (`"return": {"slots": 5, "bonus": "fox"}`).
  It is earned once, when the last slot is unlocked; it comes before any bonus still queued. An
  action earned with the track already full is lost as before, and earns nothing.
* A sheet need not have every action. An action it lacks is never available.

## The return action (`return`)

**Before the second and the third roll** of their own active turn, a player may spend a return to
bring a die back from the **platter** (their own) into the dice to roll. They may do this several
times, one die at a time, while they have returns and the platter has dice. Then the roll
proceeds with the dice in play, the returned ones included.

* A return can be used even when no die is left to roll: the turn then goes on with the returned
  dice alone, instead of ending.
* Returns cannot be used before the first roll (nothing is on the platter yet), after the third
  roll, or in a passive turn.
* A returned die is rolled again. If it is then used, it is gone. If it is not, it lands on the
  platter again like any die lower than the one used.

## Rule decisions

What the building blocks leave open, settled like the first game's *Rule decisions*:

1. **An X on an ordered track or chain sets no bound.** The next number is compared with nothing.
   This makes an X a reset, as it is a free entry everywhere else.
2. **A pair never scores below 0.** A negative area would make the foxes, worth the weakest area,
   cost points.
3. **Bonuses between fields need both fields filled, not lost.** Skipping past a field gives up
   the bonuses on both of its sides.
4. **Returns are asked before each later roll, not at the end of a pick.** This keeps one decision
   per moment, and the player sees the platter they would draw from. A return is offered only while
   the platter has dice.
5. **A "?" bonus offers each field of a grid or regions area once**, with the lowest number that
   reaches it. The number makes no difference there.
6. **A track-end bonus resolves before the bonuses queued after it**, as if it were printed on the
   slot that completes the track.
