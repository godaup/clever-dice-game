# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`clever` is a Python implementation of a *Ganz schön clever*-style roll-and-write dice game,
**optimized for agents and Deep Learning** (clean, machine-consumable state and action interfaces).
It is the sibling of the `wonders` project (`../wonders`, a 7 Wonders-style engine) and follows its
tooling, layering and conventions; when in doubt, look at how `wonders` does it.

**Status: planning.** Only the scaffold exists. The specification lives in `docs/`:

* `docs/rules/ganz-schoen-clever.md`: the rules and the complete score sheet layout (the source
  of truth for the engine; its *Rule decisions* settle what the rulebook leaves open).
* `docs/variants.md`: notes on the successor games and what they require of the core.
* `docs/architecture.md`: the planned design.
* `ROADMAP.md`: the order of work.

## Tooling & Commands

Plain **virtual environment + pip** (PEP 621 metadata in `pyproject.toml`, setuptools):

```
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test,dev]"
```

The `makefile` is the task runner (activate the venv first):

- `make test`: `format`, `lint`, then `unittest` (the full local gate)
- `make format`: `isort` + `black` (line length **120**)
- `make lint`: `flake8` + `mypy` (both must pass)
- `make unittest`: `pytest`
- `make coverage`: pytest with branch coverage

`tox` mirrors CI (py311–py314 plus format-check, lint, build). CI installs the package (not
editable), so an untracked file fails there: check `git status` for new files. JSON sheet data must
be listed under `[tool.setuptools.package-data]`.

The console entry point `clever` maps to `clever.cli:main` (a Click group; only `--version` and
`--help` so far).

## Architecture (planned, see docs/architecture.md)

- `clever/sheets/`: sheet definitions as JSON (`data/<variant>.json`) + loader. **Content is data.**
- `clever/areas/`: area kinds behind the colour areas, with uniform hooks (`entries`, `apply`,
  `score`, `features`) in a registry. The engine never type-switches on a concrete kind; a new
  mechanic is a new area kind (the analogue of `wonders`' effects).
- `clever/engine/`: dice, **one turn coroutine as the single source of truth for turn order**
  (yields `DecisionPoint`s; passive picks are one simultaneous decision), bonuses with chaining,
  actions, scoring with foxes, observations, `GameRecord` (records every roll; replay uses no RNG).
- `clever/agents/`, `clever/env/`: agent interface and baselines; Gym/PettingZoo-style envs.
- Later: `clever/play/` (browser GUI), `clever/ml/` (optional torch).

Import direction is one-way: sheets → areas → engine → agents → env.

## Conventions

- `black` and `isort` are authoritative (line length 120, `skip-string-normalization`).
  Google-style docstrings; flake8 requires module docstrings (D100) and ignores `E203, E266, W503`.
- Type annotations everywhere; mypy runs over `clever` and `tests`.
- Python **3.11+**.
- Every rule gets a test, starting with the rulebook's own examples. Games must be deterministic
  from a seed.
- Rules are restated in our own words; no publisher artwork or rulebook text in the repository
  (see the README disclaimer).
