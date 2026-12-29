# Block Blast RL

Train an agent and watch it play Block Blast in a native Pygame window. The project includes the Python engine from [TonyYHL/Block-Blast-App](https://github.com/TonyYHL/Block-Blast-App) under the [MIT license](blockblast_rl/ENGINE_LICENSE). The browser clone and Flask are not needed.

## Quick start

Open a terminal in this folder. Training and headless evaluation need only Python 3.10 or newer; the native GUI needs Python 3.11 or newer plus Pygame CE. No GPU is required.

### Launch the unified GUI dashboard 

```bash
.venv/bin/python -m blockblast_rl
```

This opens **Block Blast — RL Studio** with a main menu for everything in one window:
- **1 · Human Play:** Play Block Blast yourself with mouse placement, live ghost previews, and combo scoring (`1`–`3` to pick a tray piece, `R` restart, `N` new seed, `Esc` menu).
- **2 · Train Model:** Configure **Normal Options** (agent name, checkpoint mode including Auto/Scratch/Resume/Fork, algorithm `TD`/`SARSA`, episodes/steps budget, live delay) and collapsible **Advanced Options** (alpha, visit decay `C`, gamma, reward scale, epsilon start/end/decay, max steps, training seed — all pre-filled with defaults), watch live weights/errors/scores, fast-forward with `F`, and jump straight into watching the saved model play.
- **3 · Use Existing Model:** Pick a checkpoint, set the seed, delay, and optional tray lookahead, then watch it play. Toggle **Limit: Off** next to **Max moves per game** to play until game over, or keep the default 300-move cap. CLI playback also accepts `--no-move-limit`. Training and evaluation limits are unchanged.
- **4 · Board Solver:** Paint any custom 8×8 board and draw up to 3 custom figures (5×5 grids), choose a trained model or built-in heuristic, and click **Solve** to get step-by-step placement instructions (with cleared lines highlighted, next-round piece survival count out of 40 shapes, **"You are cooked!"** detection when unsolvable, and one-click **Next Turn** board carry-over).

### Watch the pretrained model directly from the CLI

```bash
.venv/bin/python -m blockblast_rl play --agent pretrained --seed 101
```

This opens a native Pygame window and starts the agent. The outline shows its next move. Click **Pause**, **Step**, **Restart**, or **Next seed** (keyboard: **Space**, **Right Arrow**, **R**, **N**). Close the window or press **Esc** to exit. Use `--delay 0.8` to slow it down. Playback does not update the model.

Pygame is already installed in this project's `.venv`. On a fresh checkout, create it once:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-gui.txt
```

For a score-only batch, use `python3.13 -m blockblast_rl play --headless --games 5`. Add `--watch` only if you specifically want the text board in Terminal.

### Create, resume, and play a named agent

```bash
# Create a new agent from zero weights, with your own hyperparameters.
python3.13 -m blockblast_rl train --agent experiment --from-scratch --episodes 200 --seed 42 --alpha 0.02 --gamma 0.97

# Continue the same agent for at least 5,000 more training moves.
python3.13 -m blockblast_rl train --agent experiment --resume --steps 5000

# Watch the selected agent in the native Mac window.
.venv/bin/python -m blockblast_rl play --agent experiment
```

`--agent NAME` maps to `models/NAME.json`. Without `--resume` or `--from-scratch`, training creates the name if it is missing or resumes it if it exists. `--resume` requires an existing checkpoint, and `--from-scratch` refuses to overwrite one. A run saves weights, the random-number state, training settings, and cumulative episode and move counts. Resuming inherits the settings unless you override them, and exploration decay continues from the saved episode count. For a small trial, use `--episodes 20`; repeat `--episodes N` to train N additional games. `--steps N` is a minimum number of additional placements: the last episode finishes rather than stopping mid-game. `--max-steps` is the per-game cap (default: 300).

To continue an existing agent **without replacing it** (and optionally switch algorithms or hyperparameters), train under a new name:

```bash
python3.13 -m blockblast_rl train --agent pretrained-plus --init-from pretrained --episodes 100
python3.13 -m blockblast_rl train --agent experiment-sarsa --init-from experiment --algorithm sarsa --episodes 200
```

The bundled `pretrained` checkpoint is never overwritten. Older checkpoints, including that one, restore weights and totals but start a new deterministic RNG stream because they did not save the old RNG state. `--model PATH` and `--output PATH` still accept explicit checkpoint paths. Save runs for a given agent sequentially, not in parallel.

### Watch training live on the Mac

```bash
.venv/bin/python -m blockblast_rl train --agent visual-demo --episodes 5 --visualize
.venv/bin/python -m blockblast_rl train --agent visual-demo --resume --steps 150 --visualize --viz-delay 0.10
```

- **Board:** Shows the real training game. Mint outlines mark the last placement, gold outlines mark cleared cells, and the tray shows the pieces now available.
- **Last decision:** See whether exploration chose a random legal move or the policy picked its best estimated move. Immediate points come from the engine; estimated future points are the policy's discounted estimate before the update. The TD / SARSA error is the learning target minus the predicted value, expressed in game-point units (labeled `TD error` in TD mode and `SARSA error` in SARSA mode). The default afterstate TD mode has no prior afterstate to update on the opening move; SARSA updates from the first move.
- **Update rule:** New agents default to afterstate TD (`--algorithm td`). Add `--algorithm sarsa` for an on-policy action-value update. See [update modes and hyperparameters](docs/policy-and-training.md#update-modes-and-hyperparameters) for learning-rate and exploration settings.
- **Weights and scores:** See all ten learned weights and their signed change on the latest move, plus the scores of the latest 24 completed episodes from this run. The graph tracks training scores, not a held-out evaluation.

Use **Space** to pause, **Right Arrow** to advance one move, and **Up/Down** to change speed. Closing the window or pressing **Esc** continues training without the GUI. At the end, the checkpoint is saved before the window waits for you to close it. The monitor slows down playback so you can see each move but does not change the learning results for the same seed and settings. Omit `--visualize` for fast batch training.

### Evaluate and compare agents on the same seeds

```bash
# Evaluate a single agent alongside the score-greedy and random baselines.
python3.13 -m blockblast_rl evaluate --agent pretrained --seed 1000 --games 20

# Compare multiple agents side-by-side on the exact same seeds.
python3.13 -m blockblast_rl evaluate --agent pretrained experiment experiment-sarsa --seed 1000 --games 20
```

`evaluate` accepts one or more checkpoint names via `--agent` / `--agents` (and/or paths via `--model` / `--models`) and runs every agent plus `score-greedy` and `random` on the same `--seed`..`--seed + games - 1` sequence. The score-greedy baseline chooses the highest immediate point gain; the random baseline samples uniformly from legal moves.

#### Playback and evaluation flags

| Command | Flag | Default | Meaning |
|---|---|---:|---|
| `play` | `--agent NAME` / `--model PATH` | `pretrained` | Checkpoint to play. |
| `play` | `--seed` / `--games` / `--max-steps` | `101` / `1` / `300` | Starting seed, game count (with `--headless` or `--watch`), and per-game move cap. |
| `play` | `--headless` / `--watch` / `--delay` | off / off / `0.45` | Score-only batch, terminal board view, or seconds between visible moves. |
| `evaluate` | `--agent` (`--agents`) / `--model` (`--models`) | `pretrained` | One or more checkpoints to compare side-by-side against baselines. |
| `evaluate` | `--seed` / `--games` / `--max-steps` | `101` / `20` / `300` | Starting seed, number of games per policy, and per-game move cap. |

The bundled model was trained for 400 games (11,659 moves); this small, separate evaluation produced:

| Policy | Mean score | Median score | Mean moves |
|---|---:|---:|---:|
| Learned | 1290.8 | 926.0 | 55.4 |
| Score-greedy | 625.1 | 557.5 | 37.0 |
| Random legal | 62.2 | 48.0 | 12.2 |

More training is **not** guaranteed to improve a policy. Scores can fluctuate or decline. Fork a checkpoint before further training, then compare both agents on the same evaluation seeds and keep the one that performs better. The table above is for the bundled model, on this clone and this seed set; no evaluated game hit the 300-move cap.

## What the agent learns

For the full reference, see [actions, state, and reward](docs/rl-environment.md) and [how the policy learns and what the training dashboard shows](docs/policy-and-training.md).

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
- `blockblast_rl/engine.py`: original Python game rules (upstream commit `05f5c37`).
- `blockblast_rl/policy.py`: value features, learning updates, checkpoints, and episode playback.
- `blockblast_rl/training.py`: resumable training, exploration scheduling, and move budgets.
- `blockblast_rl/__main__.py`: `train`, `play`, and `evaluate` commands.
- `blockblast_rl/gui.py`: native playback window; its event loop follows the [Pygame CE quick start](https://pyga.me/docs/#quick-start).
- `blockblast_rl/training_gui.py`: live training board, decision details, weights, and episode-score chart.
- `blockblast_rl/dashboard.py`: unified GUI dashboard combining Human Play, Train Model (Normal + Advanced options & live monitor), Use Existing Model, and Board Solver.
- `blockblast_rl/solver.py`: custom board + 1–3 figure solver optimizing line clears, trained policy value, and next-round piece survival.
