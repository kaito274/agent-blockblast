# Block Blast game API spike

**Verdict: validated.** Use the Python engine directly for RL; use the Flask app for demonstrations, not training.

- Upstream: [TonyYHL/Block-Blast-App](https://github.com/TonyYHL/Block-Blast-App), MIT, commit `05f5c37e43cfb2abd20cd3a820d6df4f617e82ac`. Cloned into `Block-Blast-App/`; no upstream changes.
- `smoke_test.py`: five headless tests for reset, a legal move, rejected moves, line clearing, tray refill, and reproducible play to game over. With seed 42 and the first legal move policy, the episode ended after 14 placements at score 88. A domino completing a single row with no empty-board bonus gained 12 points.
- `http_smoke_test.py`: two tests using Flask’s in-process test client. `/reset-game`, `/get-game-state`, and `/square-click` work for normal interaction. On the final move the route resets before returning and does not expose the terminal flag or score. It is not an RL step API.

## Adapter implications

Use `game.board`, `game.actions`, `game.combo`, `game.comboExpires`, and `game.score`. Place with `placePiece(slot, col, row)` and compute reward as the score delta. Enumerate legal moves using `isPlaceable` only for valid slots/coordinates; no legal placements means game over. Add explicit nonnegative bounds checks in the adapter. The RNG is global, and `allNextStates()` uses it while simulating; use independent seeded randomness before parallel training. This is the clone’s rule set, not a claim of fidelity to the official game.

## Reproduce

From the project root, run `python3 -I -B spikes/001-game-api/smoke_test.py`. The Flask smoke test additionally needs Flask 3.1.3: the local install used `uv pip install --target spikes/001-game-api/.deps 'Flask==3.1.3'`; then run `python3 -I -B spikes/001-game-api/http_smoke_test.py`. Both were exercised headlessly on macOS with Python 3.13 and a sandbox denying network, writes and reads of home files outside the project. No game server was started.
