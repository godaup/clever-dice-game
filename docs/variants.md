# The successor games: notes

Working notes on the games that followed *Ganz schön clever* (all by Wolfgang Warsch, Schmidt
Spiele). They are here to shape the engine's abstractions early: anything all of them share belongs
in the core, and anything one of them changes must be expressible as data or as a pluggable area
rule. These are **notes, not specifications**.

**What became of them (phase 7).** The project does not transcribe these games' sheets (their
layouts and names). Their mechanics were built as general building blocks instead, described in
[`rules/mechanics.md`](rules/mechanics.md) and shown on two original sheets,
[*Mosaik*](rules/mosaik.md) and [*Zickzack*](rules/zickzack.md):

* two-state fields;
* track orders, skips, thresholds, bonuses between fields, number effects, and pair and count
  scoring;
* two-way rows (`chain`) and region grids (`regions`);
* "?" bonuses, track-end bonuses and the return action.

Still open from the list below: the number joker, the silver platter as a choice, ordered dice
fields and conditional bonuses beyond thresholds.

Sources: the official rulebooks on schmidtspiele.de. *Doppelt so clever* was read in the English
edition (`88234_Twice_as_clever_GB.pdf`); *Clever hoch drei* (`49384_Clever_Hoch_Drei_DE.pdf`) and
*Clever 4ever* (`49424_Clever_4ever_DE.pdf`) in German. Sheet layouts (field values, bonus
positions, point scales) have **not** been transcribed yet. Every rulebook marks the rules that
differ from *Ganz schön clever* in grey.

## What every game in the series shares

These are the engine core. Each of them already holds for the first game:

* 1–4 players; 4 / 5 / 6 rounds for 4 / 3 / 1–2 players; a round track with gifts in rounds 1–4
  (the last of them a black "any colour" bonus).
* Six dice: one white wild die plus five coloured dice; the **blue die always combines with the
  white die** (how it combines varies).
* Active player: up to three rolls, take one die per roll onto a dice field, dice **strictly lower**
  than the taken one go to the silver platter, the rest of the dice go there after the last roll.
* Passive players: one platter die each, simultaneous, shared; fallback to the active player's dice
  when nothing on the platter is usable.
* Bonuses earned on fields and on completed lines, resolved immediately and chaining; action
  tracks whose slots are unlocked and later spent; **foxes** worth the lowest area score each.
* Reroll (active only, all just-rolled dice) and extra die (end of one's turn part, any die, each die
  once) exist in every game.
* Highest total wins; tie broken by the best single area; solo mode over 6 rounds with alternating
  roles (passive turn: roll all six, three lowest to the platter) and a rating table.

## Doppelt so clever (2019; English: *Twice as Clever*)

Five new areas: **silver, yellow, blue, green, pink**. The white die is wild for silver, yellow,
green and pink.

* **Silver** (any order): the silver die's value is marked in the silver area, in a colour row of
  the player's choice (yellow / blue / green / pink rows). **Additionally**, every die that the
  choice moves to the platter is marked in the silver area too. Dice already on the platter
  before do not count. A silver value with no free field cannot be chosen. If the white die is
  chosen *as silver* and the silver die thereby goes to the platter, it is marked in any colour
  (and vice versa). Scoring: points per row by the number of marks (table on the sheet), summed
  over the four rows.
  *Engine impact:* an area whose entry depends on the **side effects of the choice** (which dice
  get moved to the platter). The area rule needs the whole roll, not just the chosen die.
* **Yellow** (any order): a yellow die **circles** its number; a number that is already circled can
  then be **marked**. Bonuses come from rows/columns completed **with circles**; points from the
  number of **marks**. *Engine impact:* fields with two states.
* **Blue** (left to right): blue + white sum, each entry **less than or equal to** the previous;
  score from the star above the last entry.
* **Green** (left to right): enter die × the field's multiplier; fields form pairs, and each pair
  scores **first − second** (can be negative; an unfinished pair scores 0, but field bonuses are
  still earned on entry).
* **Pink** (left to right): enter any value; the field's bonus is earned only if the value is at
  least the printed threshold. Score: sum.
* **New action: Return** ("Rückhol-Aktion", active player only): before a roll, bring one die back
  from the platter into the dice to be rolled.
* **?-bonus** replaces the X/number bonuses: enter or mark **any number** of your choice in that
  colour area as if rolled; the black ?-bonus (round 4) also picks the area.
* Completing an action track grants the bonus printed at its end.
* Passive players may **decline** the platter voluntarily (but then may not fall back to the active
  player's dice); the active player may skip a roll voluntarily.
* Solo rating table goes up to 300–319 ("Points = IQ!").

## Clever hoch drei (2020; English: *Clever Cubed*)

Five areas: **yellow, turquoise, blue, brown, pink**. The white die is wild for yellow, turquoise,
brown and pink, or combines with blue.

* **Dice-field position matters:** the active player's dice fields are ordered (I, II, III =
  first, second, third roll), and areas can depend on it.
* **Yellow** (three rows): the active player may only mark in the row matching the roll (roll I →
  top row, …); passive players only in the six grey-shaded fields. Bonuses sit between two
  vertically adjacent fields (both marked → bonus). Score per row by number of marks.
  *Engine impact:* entry legality depends on **who** uses the die and **from where** (roll index,
  platter).
* **Turquoise** (grid, 5 rows): mark a field with the value; the active player may mark one more
  field in the same column for **each die with the same value already on their dice fields**, a
  passive player one more for each **other platter die with the same value**. Bonuses for complete
  turquoise-shaded rows/columns; score per row by number of marks.
* **Blue** (bidirectional track): starts from a printed 7 in the middle; to the left only exactly
  one less than the previous entry, to the right exactly one more; a **7 may be entered at any time**
  (resets the chain). Score: the points above the two outermost entries, plus 4 per entry ≤ 4 or
  ≥ 10.
* **Brown** (left to right, **skipping allowed**): mark a field with the value further right than
  the last mark; skipped fields are lost. Bonuses sit between adjacent fields (both marked). Score by
  number of marks.
* **Pink** (left to right): per entry choose: **half the die (rounded up) and the field's bonus**, or
  **die × the star multiplier, without the bonus** (which is then crossed out). The first field
  always takes the half value.
* **New action: Number joker** ("Zahlen-Joker", active and passive): use a die as if it showed
  another number (a fixed number or "?" = free choice, per slot). The die is not turned: for the
  platter and for other players it keeps its rolled value. Slots on this track may be spent in any
  order. *Engine impact:* the value **used** is separate from the value **shown**.
* ?-bonuses as in *Doppelt so clever*; completing an action track grants its end bonus.
* Solo: the three non-platter dice go onto the dice fields in order (closest to the platter on
  field I), which matters because of the ordered dice fields. Rating table up to > 450.
* An expansion, *Clever hoch drei: Challenge I*, adds alternative sheets for this game (not yet read).

## Clever 4ever (≈2021, year not yet checked)

Five areas: **yellow, blue, grey, green, pink**. The white die is wild for yellow, grey, green and
pink, or combines with blue. Ships with one pencil instead of felt-tip pens.

* **Yellow** (three rows, choose a row per die, each filled left to right): top row strictly
  increasing with nothing after a 6, scores nothing but carries bonuses; middle row's sum scores
  **negative**; bottom row's sum scores positive, no bonuses. Complete columns score the points
  printed under them.
* **Blue** (grid): **blue die = row, white die = column**, no sum; mark the intersection. Exactly two
  marks in a row (or on the main diagonal) earn that line's bonus; score each **column** with at
  least two marks, plus the anti-diagonal with at least two. A blue ?-bonus marks any free field.
* **Grey** (polyomino regions in three shades): the grey die's value must be **at least** the size
  of a region, and the whole region is marked at once (excess value is lost). Start from one of two
  framed regions at the left, after that only orthogonally adjacent to existing marks. Field
  bonuses; completing all regions of one shade earns that shade's fox. Score per complete column.
  *Engine impact:* a spatial area with adjacency; one die fills several fields.
* **Green** (fields split into an upper and a lower triangle = two left-to-right rows): choose the
  row; bonuses only for lower triangles; a field with both triangles filled scores their **sum**,
  **doubled from the 4th field on**.
* **Pink** (left to right): the entered value triggers an effect: 1 nothing; 2 circled (+2 at the
  end); 3 immediately enter **another 3** in the next field; 4 circled (+4); 5 the field's bonus; 6
  the bonus and circled (+3). Score: the points above the last entry plus the circled extras.
* **New action: Polish silver** ("Silber polieren"): when using a platter die (passively or as an
  extra die), shift its value by ±1 per spent slot (no wrap between 1 and 6). As with the number
  joker, the die is not turned.
* ?-bonuses, action-track end bonuses and solo as in *Clever hoch drei* (rating table up to > 450).

## Further titles (not yet researched)

To be checked before deciding whether they belong in scope:

* *Ganz schön clever Challenge* sheets (alternative sheets for the first game?).
* *Clever hoch drei: Challenge I* (see above) and possible further challenge blocks.
* The children's spin-off ("Auch schon clever") and the *Deluxe* edition (`49443`, appears to have a
  board instead of sheets; its rulebook link on schmidtspiele.de returned 404).
* Licensed digital apps exist for several titles. They are irrelevant to the engine but a sign of
  where the trademark line is (see the README's disclaimer).

## Consequences for the engine design

What the variants require from the core, so the first game's implementation does not paint us into
a corner (see `docs/architecture.md`):

1. **Areas are pluggable rules over data.** A sheet is data (fields, values, multipliers, bonus
   placements, point tables); an *area kind* (grid-any-order, track-left-to-right, bidirectional,
   region-grid, two-row-track, …) answers uniform hooks: legal entries for a die use, apply an
   entry (returning triggered bonuses), score. The same approach as `wonders`' effects.
2. **A "die use" is richer than (colour, value):** the shown value and the used value (joker,
   polish), the die's location and roll index, who uses it (active/passive/extra), the partner
   die's value (blue + white) and the dice that the choice sends to the platter (silver).
3. **Fields can have more than one state** (DSC yellow: circled, then marked).
4. **Entries may cover several fields at once** (CHD turquoise, C4E grey) and **may trigger
   follow-up entries** (C4E pink 3s, all bonus chains).
5. **Bonus kinds are open:** fixed numbers, X, "?" (any number), black (any area), actions, foxes,
   conditional bonuses (DSC pink threshold, CHD pink choice), action-track end bonuses.
6. **Actions are open:** reroll and extra die everywhere, plus return (DSC), number joker (CHD) and
   polish (C4E), each with its own timing window.
7. **Rule flags per game:** voluntary skip/decline, dice-field ordering, round gifts, solo
   specifics.
