"""Area kinds: the behaviour behind a colour area.

Planned: every kind (grid, sum-grid, threshold-track, value-track, ...) answers the same hooks
(``entries``, ``apply``, ``score``, ``features``) and is registered by name, so a sheet's JSON picks
its areas' kinds and the engine never type-switches on a concrete kind.
"""
