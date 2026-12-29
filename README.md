# Block Blast RL Studio

Play a block puzzle, watch a trained agent, or train one yourself. Everything runs locally in one desktop window. Start with the included agent; you don't have to train anything to try it.

[**Get started**](#get-started) · [**Watch the demo**](docs/media/gameplay.mp4) · [**Explore the modes**](#explore-the-modes)

[![The pretrained agent places pieces and clears lines in RL Studio](docs/media/gameplay.gif)](docs/media/gameplay.mp4)

*Recorded in the app: the included `pretrained` agent, seed 101, with tray lookahead enabled. Click the preview to open the clip.*

## Get started

On macOS, install **Python 3.11 or newer** and make sure `python3 --version` uses that version. Then run this once:

```bash
git clone https://github.com/kaito274/agent-blockblast.git
cd agent-blockblast
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-gui.txt
.venv/bin/python -m blockblast_rl
```

Already cloned? Skip the first two lines and run the rest from the project folder. Next time, only the last line is needed. No GPU or browser server required.

**Try this first:** choose **Use Existing Model → pretrained → Watch Play**. Press **Space** to pause, then **→** to see what one placement changes. To play yourself, choose **Human Play** from the main menu.

## Explore the modes

| Pick this | To do this |
| --- | --- |
| **Human Play** | Pick a piece and place it on the board. The outline shows where it will land. |
| **Use Existing Model** | Watch a saved agent play. Step through a tricky board, turn on tray lookahead, or switch the move limit off to play until game over. |
| **Train Model** | Name an agent, choose TD or SARSA, and start with the defaults. Watch the board, rewards, and weights change as it learns. Use **Resume** later to continue the same agent. |
| **Board Solver** | Paint a board and draw up to three pieces. Press **Enter** to see the placements. Press **Enter** again after a solution to keep the resulting board and clear the figure slots. |

<details>
<summary><strong>See the live training dashboard</strong></summary>

![Live training: board, latest decision, individual weight changes, and episode scores](docs/media/training.png)

The latest decision shows whether the agent explored or chose its highest-ranked move. **Space** pauses, **→** steps once, and **F** fast-forwards. Use **Stop & Save** to keep a checkpoint you can open in **Use Existing Model**.

</details>

<details>
<summary><strong>See a three-piece board solution</strong></summary>

![Board Solver shows three placements, with the two completed rows outlined in gold](docs/media/solver.png)

In this example, the square and T clear a row so the five-cell bar can fit. Gold outlines show the cleared lines before they disappear.

</details>

## Under the hood

The agent learns which legal placements lead to future points. Read about [actions, state, and scoring](docs/rl-environment.md), [policy updates and training settings](docs/policy-and-training.md), or [terminal commands for batch training and evaluation](docs/cli.md).

**Engine credit:** The bundled Python game engine is adapted from [TonyYHL/Block-Blast-App](https://github.com/TonyYHL/Block-Blast-App) and retains its [MIT license](blockblast_rl/ENGINE_LICENSE). RL Studio’s desktop interface, training tools, and solver were built for this project.
