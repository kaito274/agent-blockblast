# Block Blast RL Studio

Play the classic 8×8 block puzzle, watch an RL agent clear lines in real time, train your own model, or solve tricky custom boards — all in one desktop app.

[**Get started**](#get-started) · [**Game modes**](#game-modes) · [**Watch the demo**](docs/media/gameplay.mp4)

[![The pretrained agent places pieces and clears lines in RL Studio](docs/media/gameplay.gif)](docs/media/gameplay.mp4)

*Pretrained agent playing with tray lookahead. Click the preview to watch the full clip.*

## Get started

Requires [Python 3.11+](https://www.python.org/downloads/). Clone the repo, install the GUI dependency, and launch:

```bash
git clone https://github.com/kaito274/agent-blockblast.git
cd agent-blockblast
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-gui.txt
.venv/bin/python -m blockblast_rl
```

Pick **Human Play** to jump straight into a game, or **Use Existing Model → `pretrained` → Watch Play** to see the AI in action.

## Game modes

| Mode | What you can do |
| --- | --- |
| **Human Play** | Click or press `1`–`3` to select a piece, hover for a live placement preview, and click to place. Press `R` to restart or `N` for a new seed. |
| **Use Existing Model** | Watch any saved agent in `models/` play. Pause (`Space`), step one move (`→`), adjust speed (`↑`/`↓`), or toggle **Tray Search** to plan across all pieces in the current tray. |
| **Train Model** | Create, resume, or fork an agent with **TD** or **SARSA**, tune normal & advanced hyperparameters, and watch the board, weights, and episode scores update live. |
| **Board Solver** | Paint any 8×8 board and draw up to 3 custom pieces. Press `Enter` for step-by-step placements optimized for line clears and next-round survival. |

### Live training dashboard

![Live training: board, latest decision, individual weight changes, and episode scores](docs/media/training.png)

Watch every decision in real time — explore vs. exploit, TD/SARSA error, all learned feature weights, and run min/max/mean episode scores. Press `Space` to pause, `→` to step, `F` to fast-forward, or **Stop & Save** to keep a checkpoint you can play immediately.

### Custom board solver

![Board Solver shows three placements, with the two completed rows outlined in gold](docs/media/solver.png)

Stuck on a tight board? Paint the grid and your 3 pieces to get an optimal placement order with cleared lines outlined in gold and a next-round piece survival check. Press **Next Turn** to carry the cleared board forward into the next round.

## Learn more

- [Actions, state, and scoring](docs/rl-environment.md)
- [Policy updates, features, and hyperparameters](docs/policy-and-training.md)
- [CLI commands for batch training and evaluation](docs/cli.md)

**Credits:** The bundled Python game engine is adapted from [TonyYHL/Block-Blast-App](https://github.com/TonyYHL/Block-Blast-App) under the [MIT license](blockblast_rl/ENGINE_LICENSE). The RL Studio UI, training tools, and board solver were built for this project.
