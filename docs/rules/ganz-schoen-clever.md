# Ganz schön clever: rules reference

The rules of the first game (Wolfgang Warsch, Schmidt Spiele 2018; English edition *That's Pretty
Clever*), restated in our own words as the specification for the engine. The score sheet layout
was read off the rulebook's sheet illustration. Points the rulebook leaves open are settled at the
end under [Rule decisions](#rule-decisions); the engine follows them and pins each with a test.

Sources (official rulebooks, Schmidt Spiele):

* German: `49340_Ganz_schoen_Clever_DE.pdf` (schmidtspiele.de, product 49340)
* English: `88198_That's_pretty_clever_GB.pdf` (schmidtspiele.de, product 88198)

Terms used below: **active player** (the one rolling), **passive players** (everyone else),
**silver platter** (where dice too low to use go; passive players pick from it), **dice fields**
(the three slots on the active player's sheet for the dice they took), **mark** (cross out a
printed field) and **enter** (write a number into an empty field).

## Components

* 6 dice: **white** (wild), **yellow**, **blue**, **green**, **orange** and **purple**.
* One score sheet per player with five colour areas, a round track, three dice fields and two action
  tracks.

## Game length

| Players | Rounds |
|---------|--------|
| 1       | 6      |
| 2       | 6      |
| 3       | 5      |
| 4       | 4      |

Every player is the active player once per round, in seat order.

### Round track

At the start of rounds 1 to 4 every player gets the round's gift:

| Round | Gift |
|-------|------|
| 1     | Reroll action (unlocked) |
| 2     | Extra-die action (unlocked) |
| 3     | Reroll action (unlocked) |
| 4     | Choose one: a **black X** (mark a yellow, blue *or* green field as an X bonus) or a **black 6** (enter a 6 in orange *or* purple) |
| 5, 6  | Nothing (these rounds exist only at lower player counts) |

## A turn

### Active player

1. Roll all dice that are still available (6 at the start of the turn).
2. Choose one die, put it on a free dice field, and use its **value** in the area of its
   **colour**. The white die is wild (see [White die](#white-die)). If no die can be used, the roll
   is lost but still counts as one of the three.
3. Move every remaining rolled die showing a **strictly lower** value than the chosen die to the
   silver platter. Dice with the same value stay available.
4. Repeat steps 1–3 with the remaining dice, up to **three rolls** in total. If no dice remain,
   the turn ends early with fewer rolls.
5. After the third roll, every die that is not on a dice field goes to the silver platter.

Actions (reroll, extra die) may be used during the turn as described under [Actions](#actions).

### Passive players

After the active player is done, every passive player **simultaneously** picks **one** die from
the silver platter and uses it on their own sheet. Several players may pick the same die.

* If a passive player **cannot use any** die on the platter, they may instead use one of the
  active player's three dice (from the dice fields).
* A passive player may **not** decline a usable platter die in order to take one of the active
  player's dice.

Then the next player in seat order becomes the active player and takes all six dice.

## White die

The white die is wild: it may be used as a yellow, green, orange or purple die, or for the blue
area (where it is always added to the blue die; see below).

## The score sheet

Three areas (**green, orange, purple**) are filled **left to right without skipping**. The other
two (**yellow, blue**) may be filled in any order.

### Yellow (4×4 grid, any order)

Mark a field showing the die's value. Each value appears in several fields, but one die marks only
one field. The four diagonal fields are pre-crossed.

```
          col1  col2  col3  col4    row bonus
row 1      3     6     5    [X]  →  blue X
row 2      2     1    [X]    5   →  orange 4
row 3      1    [X]    2     4   →  green X
row 4     [X]    3     4     6   →  fox
column     10    14    16    20     (points for a complete column)
diagonal 3–1–2–6 (top-left to bottom-right, the unmarked diagonal)  →  extra-die action
```

**Scoring:** the sum of the points of the complete columns (max 60).

### Blue (2–12, any order)

The value used is always **blue die + white die**, wherever the other die currently is (rolled,
on a dice field or on the platter), for active and passive players alike. Using either die for
blue means using the sum; one die alone never counts. An active player who takes the blue die in
one roll and the white die (for blue) in another marks two blue fields in one turn.

```
          col1  col2  col3  col4    row bonus
row 1      —     2     3     4   →  orange 5
row 2      5     6     7     8   →  yellow X
row 3      9    10    11    12   →  fox
column  reroll green X purple 6 extra die   (bonus for a complete column)
```

(Row 1's first cell holds the "blue + white" symbol, not a field, so column 1 has two fields.)

**Scoring:** by the number of marks:

| Marks  | 1 | 2 | 3 | 4 | 5  | 6  | 7  | 8  | 9  | 10 | 11 |
|--------|---|---|---|---|----|----|----|----|----|----|----|
| Points | 1 | 2 | 4 | 7 | 11 | 16 | 22 | 29 | 37 | 46 | 56 |

### Green (11 fields, left to right)

Mark the next field if the die value **is at least** the field's minimum.

| Field   | 1  | 2  | 3  | 4         | 5  | 6      | 7   | 8  | 9        | 10     | 11 |
|---------|----|----|----|-----------|----|--------|-----|----|----------|--------|----|
| Minimum | ≥1 | ≥2 | ≥3 | ≥4        | ≥5 | ≥1     | ≥2  | ≥3 | ≥4       | ≥5     | ≥6 |
| Bonus   |    |    |    | extra die |    | blue X | fox |    | purple 6 | reroll |    |
| Points  | 1  | 3  | 6  | 10        | 15 | 21     | 28  | 36 | 45       | 55     | 66 |

**Scoring:** the points above the last marked field.

### Orange (11 fields, left to right)

Enter the die value in the next field; fields with a multiplier take value × multiplier.

| Field      | 1 | 2 | 3      | 4  | 5        | 6         | 7  | 8   | 9  | 10       | 11 |
|------------|---|---|--------|----|----------|-----------|----|-----|----|----------|----|
| Multiplier |   |   |        | ×2 |          |           | ×2 |     | ×2 |          | ×3 |
| Bonus      |   |   | reroll |    | yellow X | extra die |    | fox |    | purple 6 |    |

**Scoring:** the sum of the entered numbers.

### Purple (11 fields, left to right)

Enter the die value in the next field. It must be **strictly higher** than the previous entry,
except that **anything may follow a 6**. The first field takes any value.

| Field | 1 | 2 | 3      | 4      | 5         | 6        | 7   | 8      | 9       | 10       | 11        |
|-------|---|---|--------|--------|-----------|----------|-----|--------|---------|----------|-----------|
| Bonus |   |   | reroll | blue X | extra die | yellow X | fox | reroll | green X | orange 6 | extra die |

**Scoring:** the sum of the entered numbers.

## Bonuses

* **Field bonus** (printed under a field): earned when that field is marked or filled.
* **Row, column or diagonal bonus** (printed at the end of a line): earned when every field of the
  line is marked.
* **Bonuses chain:** a bonus that fills a field can earn further bonuses, resolved immediately.

Bonus kinds:

* **Coloured X** (yellow, blue, green): mark one field in that area immediately. Yellow and blue
  take any free field; green takes the next field (its minimum is ignored).
* **Number on orange/purple** (e.g. "orange 4", "purple 6"): enter that number in the next field
  of that area immediately (orange multipliers apply; purple's ordering rule applies).
  If it cannot be entered, it is lost. It cannot be saved.
* **Black X / black 6** (round 4 only): as above, with the colour chosen by the player.
* **Action** (reroll / extra die): circle the next slot of that action track (see below).
* **Fox**: scores at the end of the game (see [Scoring](#end-of-game-and-scoring)).

The rulebook's exact wording is "must be done immediately, *if possible*": an X or number bonus
that cannot be used is forfeited.

## Actions

The sheet has two action tracks with **7 slots** each (one for each of the 7 sources of that
action on the sheet). Earning an action circles the next slot; spending it crosses out a circled
slot. Unlike bonuses, actions can be saved for later turns and rounds, and any number may be used
in one turn.

* **Reroll** (active player only): reroll **all** of the dice just rolled (never dice on the dice
  fields or the platter). Selective rerolls are not allowed.
* **Extra die** (active and passive players): at the **end of the player's own turn part** (after
  the active player has used their rolls, or after a passive player has used their platter die),
  take any of the six dice and use it, **including** dice on the active player's fields, dice on
  the platter, and the die the player just used. Several extra dice may be taken in one turn, but
  each die at most once **as an extra die** per turn.

## End of game and scoring

The game ends after the final round's last active player and the passive players have finished.
Players may still spend extra-die actions then; unused rerolls expire.

Each player scores the five areas, then **foxes**: every fox is worth the player's **lowest** area
score (so a 0 in any area makes all foxes worthless). There are at most 5 foxes: yellow row 4, blue
row 3, green field 7, orange field 8 and purple field 7.

The highest total wins. **Tie-break:** the higher single best area score. If still tied, the
victory is shared.

## Solo game

* 6 rounds. The player alternates roles: active turn, then a passive turn, six times each.
* **Passive turn:** roll all six dice and put the **three lowest** on the platter. On a tie,
  three dice are still placed, the die that landed closest to the platter going first. Then use one
  platter die as a normal passive player (plus any extra-die actions). Rerolls cannot be used on a
  passive turn.
* Result table from the rulebook:

| Score   | Rating (English edition)     |
|---------|------------------------------|
| > 280   | You're so clever!            |
| 260–280 | Are you Einstein?            |
| 240–259 | What a genius!               |
| 220–239 | Impressive!                  |
| 200–219 | Hats off to you!             |
| 180–199 | Great result!                |
| 160–179 | That was pretty good.        |
| 140–159 | Not bad… you could do better. |
| < 140   | Try harder!                  |

## Rule decisions

Points the rulebook does not settle explicitly, with the decision taken (December 2026). Each gets a
test that pins it.

1. **Solo ties for the platter.** "The die closest to the platter" has no digital equivalent.
   *Decision:* ties are broken uniformly at random from the game's seeded RNG, and the outcome is
   recorded, so a record replays exactly and no colour is favoured.
2. **Solo fallback on a passive turn.** *Decision:* if no platter die is usable, the solo player
   may use one of the three non-platter dice, which play the role of the active player's dice fields
   (mirroring the multiplayer special case).
3. **When the active player may take extra dice.** *Decision:* only after their rolls are over
   (normally after the third), never between rolls: the rulebook's "at the end of a turn" read
   strictly.
4. **Extra die and the blue/white pair.** Settled by the rulebook's example: an extra die uses the
   dice's current values, and for blue the partner die's value is added wherever that die lies
   (white as yellow 4, then blue as an extra die: blue 3 + white 4 = blue 7).
5. **Passive players and actions.** Settled by the rulebook: the reroll action is for the active
   player only; passive players may take extra dice after using their platter die.
6. **Simultaneous passive choices.** Not a rules question but an engine requirement: all passive
   players choose in one simultaneous decision, so no agent sees another passive player's pick.
7. **Skipping a roll.** *Decision:* strict, as this rulebook says. The active player loses a roll
   only when no die is usable (a die is choosable only if it has a legal entry), and a passive player
   may not decline a usable platter die. Voluntary skipping and declining become a per-variant rule
   flag, switched on for the successor games that allow them.
