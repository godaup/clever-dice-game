# Changelog

## Unreleased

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
