"""Custom board + 1..3 figure solver optimizing clears and next-round survival."""
from dataclasses import dataclass

from .environment import COLS, COMBO_EXPIRE, FULL, PLACEMENTS, ROWS, SIZE, Action, Candidate, pack
from .policy import LinearPolicy, REWARD_SCALE, features

# Large/awkward standard pieces whose fit strongly determines next-round survival.
CRITICAL_PIECES = (5, 10, 11, 25, 27)  # 3x3, 3x2, 2x3, 1x5, 5x1


@dataclass(frozen=True)
class SolverStep:
    figure_index: int
    row: int
    col: int
    shape: tuple[tuple[int, ...], ...]
    board_before: int
    board_placed: int        # Board after placing piece, BEFORE clearing lines.
    board_after: int         # Board after clearing full rows/columns.
    cleared_mask: int        # Bitmask of cells cleared on this step.
    lines_cleared: int
    reward: int


@dataclass(frozen=True)
class SolverResult:
    solvable: bool
    steps: tuple[SolverStep, ...]
    total_reward: int
    total_lines: int
    final_board: int
    fit_count: int           # How many of the 40 standard pieces fit on final_board.
    total_standard: int      # 40
    critical_fit: int        # How many of CRITICAL_PIECES fit on final_board.
    isolated_holes: int
    score: float


def crop_shape(grid):
    """Crop a 2D 0/1 grid (e.g. 5x5 editor) to its tight bounding box, or None if empty."""
    coords = [(r, c) for r, row in enumerate(grid) for c, v in enumerate(row) if v]
    if not coords:
        return None
    r0 = min(r for r, _ in coords)
    r1 = max(r for r, _ in coords)
    c0 = min(c for _, c in coords)
    c1 = max(c for _, c in coords)
    return tuple(
        tuple(1 if grid[r][c] else 0 for c in range(c0, c1 + 1))
        for r in range(r0, r1 + 1)
    )


def shape_placements(shape):
    """Generate all (row, col, mask, touched_lines) placements for an arbitrary shape."""
    h, w = len(shape), len(shape[0])
    if h > SIZE or w > SIZE:
        return ()
    base = pack(shape)
    return tuple(
        (row, col, base << (SIZE * row + col), ROWS[row:row + h] + COLS[col:col + w])
        for row in range(SIZE - h + 1)
        for col in range(SIZE - w + 1)
    )


def apply_placement(board, figure_index, shape, row, col, mask, touched, combo, combo_expires):
    """Apply one custom piece placement on a packed bitboard."""
    filled = board | mask
    removed, lines = 0, 0
    for line in touched:
        if filled & line == line:
            removed |= line
            lines += 1
    after = filled ^ removed
    piece_size = mask.bit_count()
    next_combo = combo
    reward = piece_size
    if lines:
        reward += 10 * (lines * next_combo + lines * (lines + 1) // 2)
        if not after:
            reward += 300
        next_combo += lines
        expires = COMBO_EXPIRE
    else:
        expires = combo_expires - 1
        if expires == 0:
            next_combo, expires = 0, COMBO_EXPIRE
    step = SolverStep(
        figure_index=figure_index, row=row, col=col, shape=shape,
        board_before=board, board_placed=filled, board_after=after,
        cleared_mask=removed, lines_cleared=lines, reward=reward,
    )
    return step, next_combo, expires


def count_fitting_pieces(board):
    """Count how many of the 40 standard pieces (and critical big pieces) fit on board."""
    fit = 0
    critical = 0
    for piece_id, placements in PLACEMENTS.items():
        if any(not (board & mask) for _, _, mask, _ in placements):
            fit += 1
            if piece_id in CRITICAL_PIECES:
                critical += 1
    return fit, critical


def count_isolated_holes(board):
    free = FULL ^ board
    not_first_col = FULL ^ COLS[0]
    not_last_col = FULL ^ COLS[-1]
    up_blocked = ((board << 8) & FULL) | ROWS[0]
    down_blocked = (board >> 8) | ROWS[-1]
    left_blocked = ((board & not_last_col) << 1) | COLS[0]
    right_blocked = ((board & not_first_col) >> 1) | COLS[-1]
    return (free & up_blocked & down_blocked & left_blocked & right_blocked).bit_count()


def _evaluate_board(board, combo, combo_expires, pieces_left, policy):
    """Heuristic + optional trained policy value for intermediate or final boards."""
    cand = Candidate(Action(0, 0, 0), board, 0, combo, combo_expires, pieces_left)
    if policy is not None:
        base_val = policy.value(policy.features(cand))
    else:
        vec = features(cand, 'v2')
        # Hand-crafted fallback when no checkpoint is loaded: favor open space, avoid holes/edges.
        _, density, density_sq, edges, open2, open3, runs4, combo_f, _, _, holes, near_full = vec
        base_val = (
            -2.0 * density - 3.0 * density_sq - 1.5 * edges
            + 3.5 * open2 + 2.5 * open3 + 1.5 * runs4
            + 1.5 * combo_f - 4.0 * holes + 0.8 * near_full
        )
    return base_val


def _final_score(board, combo, combo_expires, total_reward, policy):
    """Score a completed sequence: earned points + learned value + next-round safety."""
    scale = policy.reward_scale if policy is not None else REWARD_SCALE
    gamma = policy.gamma if policy is not None else 0.95
    fit, critical = count_fitting_pieces(board)
    holes = count_isolated_holes(board)
    board_val = _evaluate_board(board, combo, combo_expires, 0, policy)
    # Strongly prioritize keeping the board safe for next round's random pieces.
    safety = 6.0 * (fit / len(PLACEMENTS)) + 3.0 * (critical / len(CRITICAL_PIECES)) - 0.6 * holes
    total = total_reward / scale + gamma * board_val + safety
    return total, fit, critical, holes


def solve_board(board, shapes, *, policy=None, combo=0, combo_expires=COMBO_EXPIRE, beam_width=32):
    """Find an optimal safe placement sequence for 1..3 custom shapes on a board.

    Uses beam search over all piece orders to optimize reward + policy value + next-round
    piece survivability, with an exact memoized DFS fallback so a solvable board is never
    misreported as unsolvable.
    """
    packed_board = pack(board) if not isinstance(board, int) else board
    active = [(idx, sh) for idx, sh in enumerate(shapes) if sh is not None]
    if not active:
        fit, critical = count_fitting_pieces(packed_board)
        holes = count_isolated_holes(packed_board)
        return SolverResult(True, (), 0, 0, packed_board, fit, len(PLACEMENTS), critical, holes, 0.0)

    tables = {idx: shape_placements(sh) for idx, sh in active}
    scale = policy.reward_scale if policy is not None else REWARD_SCALE
    gamma = policy.gamma if policy is not None else 0.95
    full_mask = (1 << len(active)) - 1

    # Beam search across remaining-figure subsets (layer by layer, 1..len(active) steps).
    # State tuple: (est_score, board, mask, combo, expires, total_reward, steps_tuple)
    beam = [(0.0, packed_board, 0, combo, combo_expires, 0, ())]
    for depth in range(len(active)):
        next_states = {}
        pieces_left = len(active) - depth - 1
        for _, cur_board, mask, cur_combo, cur_exp, cur_rew, path in beam:
            for bit, (fig_idx, shape) in enumerate(active):
                if mask & (1 << bit):
                    continue
                new_mask = mask | (1 << bit)
                for row, col, pmask, touched in tables[fig_idx]:
                    if cur_board & pmask:
                        continue
                    step, next_combo, next_exp = apply_placement(
                        cur_board, fig_idx, shape, row, col, pmask, touched, cur_combo, cur_exp
                    )
                    new_rew = cur_rew + step.reward
                    if pieces_left == 0:
                        est, _, _, _ = _final_score(step.board_after, next_combo, next_exp, new_rew, policy)
                    else:
                        val = _evaluate_board(step.board_after, next_combo, next_exp, pieces_left, policy)
                        est = new_rew / scale + gamma * val - 0.35 * count_isolated_holes(step.board_after)
                    dedup_key = (step.board_after, new_mask, next_combo)
                    prev = next_states.get(dedup_key)
                    if prev is None or est > prev[0]:
                        next_states[dedup_key] = (
                            est, step.board_after, new_mask, next_combo, next_exp, new_rew, path + (step,)
                        )
        if not next_states:
            beam = []
            break
        ranked = sorted(next_states.values(), key=lambda s: s[0], reverse=True)
        beam = ranked[:beam_width]

    if beam:
        best_score, final_board, _, final_combo, final_exp, total_rew, steps = max(beam, key=lambda s: s[0])
        score, fit, critical, holes = _final_score(final_board, final_combo, final_exp, total_rew, policy)
        return SolverResult(
            solvable=True,
            steps=steps,
            total_reward=total_rew,
            total_lines=sum(s.lines_cleared for s in steps),
            final_board=final_board,
            fit_count=fit,
            total_standard=len(PLACEMENTS),
            critical_fit=critical,
            isolated_holes=holes,
            score=score,
        )

    # Exact memoized DFS fallback: guarantees we find a valid sequence if any exists.
    visited = set()

    def dfs(cur_board, mask, cur_combo, cur_exp):
        if mask == full_mask:
            return (), cur_board, cur_combo, cur_exp, 0
        key = (cur_board, mask)
        if key in visited:
            return None
        visited.add(key)
        for bit, (fig_idx, shape) in enumerate(active):
            if mask & (1 << bit):
                continue
            new_mask = mask | (1 << bit)
            for row, col, pmask, touched in tables[fig_idx]:
                if cur_board & pmask:
                    continue
                step, next_combo, next_exp = apply_placement(
                    cur_board, fig_idx, shape, row, col, pmask, touched, cur_combo, cur_exp
                )
                sub = dfs(step.board_after, new_mask, next_combo, next_exp)
                if sub is not None:
                    sub_steps, end_board, end_combo, end_exp, sub_rew = sub
                    return (step,) + sub_steps, end_board, end_combo, end_exp, step.reward + sub_rew
        return None

    found = dfs(packed_board, 0, combo, combo_expires)
    if found is None:
        fit, critical = count_fitting_pieces(packed_board)
        holes = count_isolated_holes(packed_board)
        return SolverResult(False, (), 0, 0, packed_board, fit, len(PLACEMENTS), critical, holes, float('-inf'))

    steps, final_board, final_combo, final_exp, total_rew = found
    score, fit, critical, holes = _final_score(final_board, final_combo, final_exp, total_rew, policy)
    return SolverResult(
        solvable=True,
        steps=steps,
        total_reward=total_rew,
        total_lines=sum(s.lines_cleared for s in steps),
        final_board=final_board,
        fit_count=fit,
        total_standard=len(PLACEMENTS),
        critical_fit=critical,
        isolated_holes=holes,
        score=score,
    )
