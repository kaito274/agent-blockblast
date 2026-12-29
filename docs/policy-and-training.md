# Policy and training

Start with [Block Blast RL environment](rl-environment.md) for the action count, observation, and scoring rules. This page connects those mechanics to what you see in the live training window.

## From observation to decision

1. Enumerate only the legal `(slot, row, col)` actions.
2. For each action, preview its immediate game points and **afterstate**: the board and combo after applying the move and clears, but **before seeing any new random tray**. The preview does not mutate the real game.
3. Convert each afterstate into the ten features below. A linear model estimates future discounted reward as `V(afterstate) = sum(weight × feature)`. The model's value is in units of 30 game points.
4. Rank moves by `immediate points + 30 × gamma × V(afterstate)`. With probability `epsilon` during training, pick a uniformly random **legal** action instead. In normal playback, exploration is off.
5. Apply the chosen action to the real engine; the observed score delta, not the preview, is the reward used for learning.

The agent learns the **weights**, not how the rules, actions, or scoring work. An individual positive weight is not a guarantee that maximizing just that feature helps: features are combined, and some are correlated.

## Update modes and hyperparameters

**TD is a family of methods, not the opposite of SARSA.** `--algorithm td` is the existing default for new agents: it learns the value of the previous afterstate using the move actually taken afterward. It is on-policy and SARSA-like, but it updates `V(afterstate)` directly rather than `Q(state, action)`. The slide's `max Q(next state, action)` target is **off-policy Q-learning**, which is not one of the two modes.

`--algorithm sarsa` uses the same linear features and play policy but updates the action value directly. Write `q(s,a) = predicted_immediate_points(s,a) / 30 + gamma × V(afterstate(s,a))`. For the chosen `a`, sample the next action `a'` using the same epsilon-greedy behavior policy, then use `target = observed_reward / 30 + gamma × q(s',a')`. Carry `a'` forward as the actual next move, rather than selecting again after the update. At game over the continuation value is zero. At a move cap, sample `a'` only for the target; it is not played. The weight update uses the action-value gradient `gamma × features(afterstate(s,a))`, with the same TD-error clipping as the default. Both modes use the same checkpoint weights for playback.

| Flag | New-agent default | Meaning |
|---|---:|---|
| `--algorithm` | `td` | Update rule: `td` or `sarsa`. |
| `--features` | `v1` | Feature set: `v1` (10 features) or `v2` (12 features adding `isolated_holes` and `near_full_lines`). |
| `--tray-search` | off | Prefer plans that use every remaining piece in the current tray. Fall back to backtracking when the beam finds none. Also available on `play` and `evaluate`. |
| `--alpha` | `0.035` | Base learning rate. |
| `--alpha-count-c` | `0` | `0` keeps alpha fixed; positive `C` enables visit-based decay. |
| `--gamma` | `0.95` | Discount for future rewards. |
| `--reward-scale` | `30` | Game points per model value unit. |
| `--epsilon-start` / `--epsilon-end` | `0.35` / `0.05` | Initial and final probability of choosing a random legal move. |
| `--epsilon-decay` | `400` | Total episodes over which epsilon decays. |
| `--episodes` / `--steps` | `200` episodes | Budget for this run; `--steps` counts real placements and finishes the last episode. |
| `--max-steps` | `300` | Move cap per episode. |
| `--seed` | `42` | Initial training RNG seed. |

The optional visit schedule is `alpha_effective = alpha × C / (C + N(s,a))`, where `N` counts **prior** visits, so the first visit uses the base alpha. Set `--alpha 1` to match the slide's formula exactly under this counting convention. The key uses board, tray, combo, timer, and action, but not cumulative score. Counts are collected only when decay is enabled and are saved with the checkpoint. Exact repeats can be infrequent; the model generalizes through shared weights, not through a Q-table. Resume inherits the chosen rule and settings unless overridden; because `td` and `sarsa` share the same 10-feature weights, you can also switch `--algorithm` when resuming or forking with `--init-from`, then compare checkpoints side-by-side with `evaluate --agent A B`.

## Diagnosing a tray-search miss

In an earlier `gameplay1` replay (seed 101, after move 30, score 901), the square at row 7, column 3 was the model's top single-move choice but left no way to finish the tray. Of 18 legal first moves, only two could finish the tray: the square at (6, 1), ranked ninth, and the T at (6, 6), ranked sixteenth. Coordinates here are one-based and mark the top-left of each piece. The old width-8 beam pruned both. Increasing just the old beam width to 9 reproduced the successful choice.

The current search chose the square at (6, 1), then the T at (6, 6), then the vertical bar at (4, 5). The last two placements clear rows 6 and 4 respectively. This completes the tray without retraining. Backtracking can find a current-tray completion when the beam misses it, but that does not guarantee the best score among all completions or account for the next random tray. Training exploration can also bypass the planner.

## Model features

| Feature | What it measures in the afterstate |
|---|---|
| Bias | Constant 1, so the model can learn an overall offset. |
| Board density | Occupied cells divided by 64. |
| Density squared | Board density squared, allowing a nonlinear effect of crowding. |
| Edges between filled and free | Horizontal and vertical adjacent cell pairs with different occupancy, divided by 112. |
| Open 2×2 areas | All-empty 2×2 windows divided by 49. |
| Open 3×3 areas | All-empty 3×3 windows divided by 36. |
| Open runs of four | Horizontal plus vertical all-empty length-four windows, divided by 80. Overlapping windows count separately. |
| Combo | Combo count, capped at 24 for this feature, divided by 8. This does not cap game scoring. |
| Combo time left | Combo countdown divided by 3 if there is an active combo, otherwise 0. |
| Pieces left in tray | Number of unplayed pieces **immediately after the move, before any refill**, divided by 2. |
| Isolated 1×1 holes (`v2`) | Empty cells completely enclosed on all 4 sides by occupied cells or board walls, divided by 16. |
| Near-full lines (`v2`) | Rows plus columns with 6 or 7 occupied cells, divided by 16. |

## How one move updates the weights in default TD mode

The afterstate value estimates points **after** that move; the points earned by the move itself are separate. So the next move's reward is evidence about the **previous** afterstate's value. The opening move has no prior afterstate to update.

For consecutive moves, let `x_prev` be the previous afterstate's feature vector and `x_now` the new one. The model applies a temporal-difference (TD) update:

```text
target = new_move_reward / 30 + gamma × V(x_now)
TD error = target - V(x_prev)
weights += alpha × clip(TD error, -12, 12) × x_prev
```

`gamma` discounts future points; `alpha` is the learning rate. The clipping limit is in **model units**, before multiplying by `alpha`; it limits the effect of rare high rewards. For a game-ending move, the continuation term is zero and the final afterstate receives a separate update toward zero. A trainer-imposed move cap does not supply that terminal-zero update.

## Reading the live training window

Choose **Train Model** in [RL Studio](../README.md#explore-the-modes), or use the standalone [`--visualize` flag](cli.md#watch-training-live).

- **Board and tray:** The position **after** the latest move. Mint outlines mark placed cells that remain; gold outlines mark cells removed by a clear. The tray shows the next decision's available pieces.
- **Explore / Exploit:** Whether this step was random or selected by the current value model. The legal-move count and estimated future points are from **before** the weight update.
- **TD / SARSA error:** The unclipped error expressed in game-point units (`30 × model error`). In default TD mode, the dashboard labels it `TD error`, a terminal step can display two errors, and the ordinary opening move has none. In SARSA mode, the dashboard labels it `SARSA error` and displays one action-value error per move, including the opening move.
- **Weight / Change this move:** The post-update weight and signed difference from before this step. The horizontal bars show how the changes compare to each other on that move; read the numbers to compare changes across moves.
- **Episode score:** The most recent 24 completed training episodes **in this run**, including capped episodes. This is not a held-out benchmark. More training does not guarantee a better policy: compare saved agents using the same unused evaluation seeds.

Named checkpoints store weights, training settings, cumulative episode and placement counts, and RNG state. Resuming continues the exploration schedule and saves after a complete episode boundary. Visualization reads immutable training snapshots and does not alter the actions, RNG, or resulting weights.

**Where to trace in code:** [`features`, move ranking, and weight update](../blockblast_rl/policy.py) → [`Trainer` and `LearningFrame`](../blockblast_rl/training.py) → [native training dashboard](../blockblast_rl/training_gui.py) → [telemetry tests](../tests/test_training_visualize.py).
