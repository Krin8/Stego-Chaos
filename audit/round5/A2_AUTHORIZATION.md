# Current-source replay authorization

The user answered “Run current-source replays” after the missing historical source manifest was reported. Both replays copy the current saved `audit/colocated/verify2/run_untrained.py`, not an inferred historical revision. Source hashes and the exact I/O-only adaptations are in `control/authorization.json`. Historical identity remains UNVERIFIED. Each run's predictions are sealed independently before its own scoring. The recorded 78.21/78.36 aggregation distinction is not used to choose or tune anything.
