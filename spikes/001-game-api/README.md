# Block Blast game API spike

**Verdict: validated.** The project now uses the vendored Python engine for RL and a native Pygame window for demonstrations. The Flask app and its HTTP smoke test were retired.

- Upstream: [TonyYHL/Block-Blast-App](https://github.com/TonyYHL/Block-Blast-App), MIT, commit `05f5c37e43cfb2abd20cd3a820d6df4f617e82ac`. The unchanged rules now live in `blockblast_rl/engine.py`.
- `smoke_test.py`: five headless tests for reset, a legal move, rejected moves, line clearing, tray refill, and reproducible play to game over. With seed 42 and the first legal move policy, the episode ended after 14 placements at score 88. A domino completing a single row with no empty-board bonus gained 12 points.
- The old Flask app worked for normal browser interaction but reset before returning the terminal flag or score. That was one reason to call the engine directly.

## Adapter implications

Use `game.board`, `game.actions`, `game.combo`, `game.comboExpires`, and `game.score`. Place with `placePiece(slot, col, row)` and compute reward as the score delta. Enumerate legal moves using `isPlaceable` only for valid slots/coordinates; no legal placements means game over. Add explicit nonnegative bounds checks in the adapter. The RNG is global, and `allNextStates()` uses it while simulating; use independent seeded randomness before parallel training. This is the clone’s rule set, not a claim of fidelity to the official game.

## Reproduce

From the project root, run `python3.13 -I -B spikes/001-game-api/smoke_test.py`. No game server or external packages are required.
