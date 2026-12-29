# Block Blast RL environment

This documents the **local game engine**, not the official mobile game. It follows one interaction from the board and tray to a legal move, the next observation, and the reward. See [Policy and training](policy-and-training.md) for what the agent does with that transition.

## How many actions are there?

**192 possible action tuples; at most 168 are legal at once in this clone.** The count changes with the board and tray. The agent does not use a fixed 192-output model: it enumerates legal actions at each turn.

An action is `Action(slot, row, col)`:

| Field | Values | Meaning |
|---|---|---|
| `slot` | `0–2` | Which of the three tray pieces to use. This is **not** a shape ID. |
| `row` | `0–7` | Row of the piece's top-left bounding-box corner, counted from the top. |
| `col` | `0–7` | Column of that corner, counted from the left. |

The nominal space is `3 × 8 × 8 = 192`. A move is legal only if the slot contains a piece, its whole bounding box fits, and none of its filled cells overlaps a filled board cell. Empty cells in the piece's shape matrix may overlap occupied cells. There is no separate rotation, skip, or swap action. Orientations are already defined by the offered shape IDs.

For a shape of height `h` and width `w`, an empty board permits `(9 − h) × (9 − w)` anchors. Of the 40 built-in shapes, the largest anchor count is 56 (a 1×2 or 2×1 domino). The tray draws can repeat a shape, so three dominoes on an empty board can reach `3 × 56 = 168`. The same shape in two slots still gives distinct actions. No available placement means game over.

## Environment and state

The environment wraps the existing 8×8 game engine in Python. A game starts with an empty board, zero score, no combo, and a random tray of three pieces. The tray refills only after all three slots are consumed. Each new shape is drawn independently and uniformly from the 40 IDs. An environment seed makes the draws repeatable; the policy does not know the RNG state or future draws.

`Environment.observation()` returns:

| Field | Shape / type | Meaning |
|---|---|---|
| `board` | 8×8 tuple of rows | `0` empty, `1` occupied. Access as `board[row][col]`. Color is presentation only. |
| `pieces` | 3-tuple of integers | Shape ID `0–39` for each slot; `-1` means used. |
| `combo` | integer | Number of lines cleared in the current combo streak. |
| `combo_expires` | integer, `1–3` | Countdown for a non-clearing move to expire a combo. Clearing a line resets it to 3; three consecutive placements without a clear reset the combo to 0. |
| `score` | integer | Cumulative game score. It is displayed and used to measure the reward, but is not a feature in move selection. |

One step is **one successful placement**. `step(action)` calls `placePiece(slot, col, row)` in the engine, so the engine's `x, y` order is **column, row**. The engine places the piece, clears full rows and columns simultaneously, updates points and combo, consumes the slot, and refills if necessary. The wrapper then returns `Transition(observation, reward, terminated)`.

- **Game over:** none of the pieces in the resulting tray fits, checked after any refill. The last move still earns its reward.
- **Move cap:** `--max-steps` stops a training or playback episode early; it is not a game-over signal from the environment.
- **Invalid action:** `Environment.step()` raises `ValueError` instead of producing a penalty or consuming a move. The policy's legal-action list keeps these out of training.

## Reward: exact point calculation

The raw reward is **`new_score − old_score`**. A full run starts at zero, so its raw rewards add up to the final score. There is no extra penalty for game over.

Let `p` be the number of filled cells in the placed piece, `k` the number of full rows **plus** full columns completed by this move, and `c` the combo just before the move. The point calculation is:

```text
reward = p + 10 × (k × c + k × (k + 1) / 2) + clear_board_bonus
clear_board_bonus = 300 if the move clears at least one line and leaves the board empty; otherwise 0
```

Each cleared line scores `10 × (current combo + 1)` and increments the combo by one. If a row and column cross, they count as **two** lines for scoring; their shared cell is removed only once. Lines are identified before any cells are removed.

| Example (`c` is combo before the move) | Reward |
|---|---:|
| Two-cell domino, no clear | `2` |
| Domino clears one line at `c = 0`, other cells remain | `2 + 10 = 12` |
| Domino clears one line at `c = 2`, other cells remain | `2 + 30 = 32` |
| Domino clears a row and column at `c = 0`, leaving the board empty | `2 + 10 + 20 + 300 = 332` |

The trainer divides the raw reward by 30 for its value updates. This is a numerical scale, not a change to game scoring. The GUI and evaluation show raw points.

## Trace a real move

From the project root, run this Python snippet. Seed 101 starts with the tray `(37, 12, 34)`, with 140 legal placements (56 in slot 0, 42 each in slots 1 and 2). The first slot contains a vertical domino. The example selects a legal move explicitly, rather than asking the policy to pick one.

```python
from collections import Counter
from blockblast_rl.environment import Action, Environment, candidate_moves

env = Environment(seed=101)
before = env.observation()
legal = env.legal_actions()
print("tray:", before.pieces)
print("legal:", len(legal), dict(Counter(a.slot for a in legal)))

move = Action(slot=0, row=0, col=0)
prediction = next(c for c in candidate_moves(before) if c.action == move)
result = env.step(move)
print("move:", move)
print("predicted / actual reward:", prediction.reward, result.reward)
print("new tray:", result.observation.pieces)
print("score / game over:", result.observation.score, result.terminated)
```

```text
tray: (37, 12, 34)
legal: 140 {0: 56, 1: 42, 2: 42}
move: Action(slot=0, row=0, col=0)
predicted / actual reward: 2 2
new tray: (-1, 12, 34)
score / game over: 2 False
```

The placement fills `(row 0, col 0)` and `(row 1, col 0)`. It consumes slot 0 but does not refill the tray, clear a line, or end the game.

**Where to trace in code:** [`Environment`, `Action`, and `candidate_moves`](../blockblast_rl/environment.py) → [`BlockBlast.placePiece` and scoring](../blockblast_rl/engine.py) → [tests comparing predictions to actual moves](../tests/test_rl.py).
