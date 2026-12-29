# Block Blast RL

Train an agent and let it play the local [Block-Blast-App](https://github.com/TonyYHL/Block-Blast-App) clone. The agent calls the same Python game engine as the browser UI. It does not use the official mobile game, a browser server, mouse automation, or screenshots.

## Quick start

Open a terminal in this folder. Keep `Block-Blast-App/` beside `blockblast_rl/`. Training and headless evaluation need only Python 3.10 or newer; the native viewer needs Python 3.11 or newer plus Pygame CE. No GPU is required.

### Watch the pretrained model in a Mac window

```bash
.venv/bin/python -m blockblast_rl play --seed 101
```

This opens a native Pygame window and starts the agent. The outline shows its next move. Click **Pause**, **Step**, **Restart**, or **Next seed** (keyboard: **Space**, **Right Arrow**, **R**, **N**). Close the window or press **Esc** to exit. Use `--delay 0.8` to slow it down. The browser game stays untouched; the viewer plays a separate run using the same engine and does not update the model.

Pygame is already installed in this project's `.venv`. On a fresh checkout, create it once:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-gui.txt
```

For a score-only batch, use `python3.13 -m blockblast_rl play --headless --games 5`. Add `--watch` only if you specifically want the text board in Terminal.

### Train a new model, then play it

```bash
python3.13 -m blockblast_rl train --episodes 400 --seed 42 --output models/trained.json
.venv/bin/python -m blockblast_rl play --model models/trained.json --seed 101
```

Training starts from zero weights with exploratory moves, then saves a JSON checkpoint containing the learned weights and training settings. Use `--episodes 20` for a smaller trial. `--max-steps` caps moves per game (default 300); hitting the cap is not the same as game over. The included checkpoint is `models/pretrained.json`; the training command above leaves it alone.

### Evaluate on the same seeds as the baselines

```bash
python3.13 -m blockblast_rl evaluate --model models/pretrained.json --seed 1000 --games 20
```

Each policy gets the same 20 starting seeds. The score-greedy baseline chooses the highest immediate point gain. The random baseline samples uniformly from legal moves. The bundled model was trained for 400 games (11,659 moves); this small, separate evaluation produced:

| Policy | Mean score | Median score | Mean moves |
|---|---:|---:|---:|
| Learned | 1290.8 | 926.0 | 55.4 |
| Score-greedy | 625.1 | 557.5 | 37.0 |
| Random legal | 62.2 | 48.0 | 12.2 |

No evaluated game hit the 300-move cap. These results describe this clone and this seed set, not performance on the official game.

## What the agent learns

| Part | Definition |
|---|---|
| **State** | 8×8 occupancy grid, three tray slots, combo and its remaining lifetime. The cumulative score is logged. |
| **Action** | `(slot, row, col)`, zero-based; only legal placements are considered. |
| **Reward** | New score minus old score, read from the engine. There is no separate penalty for game over. |
| **Episode** | Starts with a seeded tray and ends when no remaining piece can be placed. |

The engine provides the rules and the reward; the agent learns **which moves lead to future points**. It uses temporal-difference learning to fit a small linear value model to the position *after* a move. To choose a move, it adds its immediate points to the discounted value of that position. The lookahead does not see the next random tray. Training and playback both apply real moves with `BlockBlast.placePiece`.

### Tests and code

```bash
.venv/bin/python -m unittest discover -s tests -v
```

- `blockblast_rl/environment.py`: reset, observe, enumerate legal moves, step through the upstream engine.
- `blockblast_rl/policy.py`: value features, learning updates, checkpoints, and episode playback.
- `blockblast_rl/__main__.py`: `train`, `play`, and `evaluate` commands.
- `blockblast_rl/gui.py`: native playback window; its event loop follows the [Pygame CE quick start](https://pyga.me/docs/#quick-start).
