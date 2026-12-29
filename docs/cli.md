# Command-line reference

Most users can [open RL Studio](../README.md#get-started) and play or train from the menu. The CLI remains available for scripted runs and comparing checkpoints. Run these from the project folder with the virtual environment from the quick start. Headless commands also work with Python 3.10 or later without Pygame CE.

## Train or resume

```bash
.venv/bin/python -m blockblast_rl train --agent experiment --from-scratch --episodes 200 --alpha 0.02 --gamma 0.97
.venv/bin/python -m blockblast_rl train --agent experiment --resume --steps 5000
.venv/bin/python -m blockblast_rl train --agent pretrained-plus --init-from pretrained --episodes 100
```

Agents are stored as `models/NAME.json`. Without an explicit mode, training creates or resumes the named checkpoint. `--from-scratch` refuses to overwrite; `--init-from` copies the starting weights and training progress to a new name. The bundled `pretrained` checkpoint is protected. `--steps` is a minimum additional placement count and finishes the last episode. See [policy and training](policy-and-training.md#update-modes-and-hyperparameters) for hyperparameters.

### Watch training live

Open **Train Model** in RL Studio for the full dashboard, or add `--visualize --viz-delay 0.10` to a `train` command for the standalone monitor. In the standalone monitor, closing the window continues training headlessly.

## Run a playback batch

```bash
.venv/bin/python -m blockblast_rl play --agent pretrained --headless --seed 101 --games 5
```

Use `--watch` for a text board, `--tray-search` for current-tray lookahead, or `--no-move-limit` to play until game over. The default playback cap is 300 moves. Use `--model PATH` instead of a checkpoint name if needed.

## Compare agents

```bash
.venv/bin/python -m blockblast_rl evaluate --agent pretrained experiment --seed 1000 --games 20
```

Train `experiment` first, or omit it to evaluate only the included model. Evaluation plays every checkpoint and both baselines on the same seeds. The greedy baseline takes the highest immediate reward; the random baseline picks uniformly among legal moves. More training does not necessarily improve held-out scores.

For one reference run, the included checkpoint averaged 1,290.8 points across seeds 1000–1019 with tray search off, versus 625.1 for score-greedy and 62.2 for random.

## Auto-play on iPhone Mirroring (macOS)

```bash
.venv/bin/python -m blockblast_rl mirror status
.venv/bin/python -m blockblast_rl mirror inspect
.venv/bin/python -m blockblast_rl mirror play --agent pretrained --until-game-over
```

Requires **Accessibility** and **Screen Recording** permissions in *System Settings → Privacy & Security*. Press `Esc` or pull your mouse away to stop immediately.

## Run the tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

For the full flag list, append `--help` to any subcommand.
