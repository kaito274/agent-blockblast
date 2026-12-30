# Block Blast RL Studio

Play the classic 8×8 block puzzle, watch an RL agent clear lines in real time, train your own model, solve custom boards, or let the agent **play live on your iPhone via macOS iPhone Mirroring** — all in one desktop app.

[**Get started**](#get-started) · [**Game modes**](#game-modes) · [**iPhone Mirroring**](#live-iphone-mirroring) · [**Watch the demo**](docs/media/gameplay.mp4)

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

Pick **Human Play** to jump straight into a game, **Use Existing Model → `pretrained` → Watch Play** to see the AI play, or **Board Solver → Capture iPhone** to connect to macOS iPhone Mirroring.

## Game modes

| Mode | What you can do |
| --- | --- |
| **Human Play** | Click or press `1`–`3` to select a piece, hover for a live placement preview, and click to place. Press `R` to restart or `N` for a new seed. |
| **Use Existing Model** | Watch any saved agent in `models/` play. Pause (`Space`), step one move (`→`), adjust speed (`↑`/`↓`), or toggle **Tray Search** to plan across all pieces in the current tray. |
| **Train Model** | Create, resume, or fork an agent with **TD** or **SARSA**, tune normal & advanced hyperparameters, and watch the board, weights, and episode scores update live. |
| **Board Solver & iPhone Mirror** | Paint any 8×8 board and 3 pieces—or click **Capture iPhone** to read them live from macOS iPhone Mirroring. Follow step-by-step placements yourself (**Live Watch**), step one move at a time (**Run Step**), or turn on **Auto Mirror**. |

If Auto Mirror pauses or reads the board incorrectly, see [iPhone Mirroring troubleshooting](docs/mirror-troubleshooting.md).

### Live iPhone Mirroring

[![RL Studio reading the iPhone Mirroring board and auto-playing step by step](docs/media/mirror-demo.gif)](docs/media/mirror-demo.mp4)

*Side-by-side Auto Mirror: RL Studio captures the live iPhone screen, plans all 3 placements, verifies each move against the expected board, and advances automatically. Click to watch the full clip.*

- **Works anywhere on your Mac:** Automatically detects the `iPhone Mirroring` window bounds—no need to keep the phone in a fixed screen position.
- **Strict step-by-step verification:** Executes Step 1 first, waits for animations to settle, compares the reality board against the expected board, auto-tunes drag calibration on drift, and only unlocks Step 2 once Step 1 lands.
- **Co-pilot Live Watch:** Stop **Auto Mirror** (tap `Esc`, pull your mouse away, or click `STOP [Esc]`) and drag pieces yourself—RL Studio automatically verifies your moves and solves the next round.
- **macOS permissions:** Enable **Accessibility** and **Screen Recording** for your terminal/app in *System Settings → Privacy & Security*.

### Live training dashboard

![Live training: board, latest decision, individual weight changes, and episode scores](docs/media/training.png)

Watch every decision in real time — explore vs. exploit, TD/SARSA error, all learned feature weights, and run min/max/mean episode scores. Press `Space` to pause, `→` to step, `F` to fast-forward, or **Stop & Save** to keep a checkpoint you can play immediately.

### Custom board solver

![Board Solver shows three placements, with the two completed rows outlined in gold](docs/media/solver.png)

Stuck on a tight board? Paint the grid and your 3 pieces to get an optimal placement order with cleared lines outlined in gold and a next-round piece survival check. Press **Next Turn** to carry the cleared board forward into the next round.

## Learn more

- [Actions, state, and scoring](docs/rl-environment.md)
- [Policy updates, features, and hyperparameters](docs/policy-and-training.md)
- [CLI commands for batch training, evaluation, and iPhone Mirroring](docs/cli.md)

**Credits:** The bundled Python game engine is adapted from [TonyYHL/Block-Blast-App](https://github.com/TonyYHL/Block-Blast-App) under the [MIT license](blockblast_rl/ENGINE_LICENSE). The RL Studio UI, training tools, board solver, and iPhone Mirroring integration were built for this project.
