"""A small linear afterstate value model trained with temporal-difference learning."""
import json
import math
from dataclasses import dataclass
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

from .environment import COLS, FULL, ROWS, Environment, candidate_moves, candidate_moves_from_state

FORMAT = 'blockblast-afterstate-td-v1'
FORMAT_V2 = 'blockblast-afterstate-td-v2'
FEATURES = ('bias', 'density', 'density_squared', 'edges', 'open_2x2', 'open_3x3',
            'open_runs', 'combo', 'combo_time', 'pieces_left')
FEATURES_V2 = FEATURES + ('isolated_holes', 'near_full_lines')
FEATURE_SETS = {'v1': (FORMAT, FEATURES), 'v2': (FORMAT_V2, FEATURES_V2)}
REWARD_SCALE = 30
NOT_FIRST_COL = FULL ^ COLS[0]
NOT_LAST_COL = FULL ^ COLS[-1]
NOT_LAST_TWO_COLS = NOT_LAST_COL ^ COLS[-2]
NOT_LAST_THREE_COLS = NOT_LAST_TWO_COLS ^ COLS[-3]
ALL_LINES = ROWS + COLS


def features(move, feature_set='v1'):
    board = move.board
    free = FULL ^ board
    density = board.bit_count() / 64
    edge_count = (((board ^ (board >> 1)) & NOT_LAST_COL).bit_count()
                  + ((board ^ (board >> 8)) & (FULL >> 8)).bit_count())
    two_wide = free & (free >> 1) & NOT_LAST_COL
    three_wide = two_wide & (free >> 2) & NOT_LAST_TWO_COLS
    four_wide = three_wide & (free >> 3) & NOT_LAST_THREE_COLS
    four_high = free & (free >> 8) & (free >> 16) & (free >> 24)
    open_two = (two_wide & (two_wide >> 8)).bit_count() / 49
    open_three = (three_wide & (three_wide >> 8) & (three_wide >> 16)).bit_count() / 36
    base = (1.0, density, density * density, edge_count / 112, open_two, open_three,
            (four_wide.bit_count() + four_high.bit_count()) / 80,
            min(move.combo, 24) / 8, move.combo_expires / 3 if move.combo else 0,
            move.pieces_left / 2)
    if feature_set == 'v1':
        return base
    if feature_set != 'v2':
        raise ValueError(f'Unsupported feature_set: {feature_set}')
    # Empty cells completely enclosed on all 4 sides by occupied cells or board walls.
    up_blocked = ((board << 8) & FULL) | ROWS[0]
    down_blocked = (board >> 8) | ROWS[-1]
    left_blocked = ((board & NOT_LAST_COL) << 1) | COLS[0]
    right_blocked = ((board & NOT_FIRST_COL) >> 1) | COLS[-1]
    isolated_holes = (free & up_blocked & down_blocked & left_blocked & right_blocked).bit_count() / 16
    near_full_lines = sum(1 for line in ALL_LINES if (board & line).bit_count() >= 6) / 16
    return base + (isolated_holes, near_full_lines)


class LinearPolicy:
    def __init__(self, weights=None, gamma=0.95, reward_scale=REWARD_SCALE, feature_set='v1'):
        if feature_set not in FEATURE_SETS:
            raise ValueError('feature_set must be v1 or v2')
        self.feature_set = feature_set
        self.format_name, self.feature_names = FEATURE_SETS[feature_set]
        self.weights = [0.0] * len(self.feature_names) if weights is None else list(weights)
        self.gamma = gamma
        self.reward_scale = reward_scale
        if len(self.weights) != len(self.feature_names) or not all(math.isfinite(w) for w in self.weights):
            raise ValueError('Checkpoint has invalid weights')
        if not 0 <= gamma < 1:
            raise ValueError('gamma must be in [0, 1)')
        if not math.isfinite(reward_scale) or reward_scale <= 0:
            raise ValueError('reward_scale must be positive and finite')

    def features(self, move):
        return features(move, self.feature_set)

    def value(self, vector):
        return sum(weight * item for weight, item in zip(self.weights, vector))

    def _move_score(self, move, vector):
        return move.reward / self.reward_scale + self.gamma * self.value(vector)

    def choose(self, moves, rng, epsilon=0.0):
        move, vector, _ = self.choose_with_mode(moves, rng, epsilon)
        return move, vector

    def choose_with_mode(self, moves, rng, epsilon=0.0):
        if epsilon and rng.random() < epsilon:
            move = rng.choice(moves)
            return move, self.features(move), True
        pairs = ((move, self.features(move)) for move in moves)
        move, vector = max(pairs, key=lambda pair: self._move_score(pair[0], pair[1]))
        return move, vector, False

    def _tray_value(self, board, pieces, combo, combo_expires, beam_width):
        next_moves = list(candidate_moves_from_state(board, pieces, combo, combo_expires))
        if not next_moves:
            return False, 0.0
        scored = [(self._move_score(m, self.features(m)), m) for m in next_moves]
        if next_moves[0].pieces_left == 0:
            return True, max(score for score, _ in scored)
        scored.sort(key=lambda item: item[0], reverse=True)
        best_key = (False, float('-inf'))
        for _, move in scored[:beam_width]:
            remaining = tuple(-1 if i == move.action.slot else p for i, p in enumerate(pieces))
            survived, cont = self._tray_value(move.board, remaining, move.combo, move.combo_expires, beam_width)
            total = move.reward / self.reward_scale + self.gamma * cont
            key = (survived, total)
            if key > best_key:
                best_key = key
        return best_key

    def _tray_backtrack(self, board, pieces, combo, combo_expires, dead_states):
        """Exact memoized DFS fallback when beam search finds no surviving tray sequence."""
        state_key = (board, pieces)
        if state_key in dead_states:
            return None
        next_moves = list(candidate_moves_from_state(board, pieces, combo, combo_expires))
        if not next_moves:
            dead_states.add(state_key)
            return None
        if next_moves[0].pieces_left == 0:
            return max(self._move_score(m, self.features(m)) for m in next_moves)
        for move in next_moves:
            remaining = tuple(-1 if i == move.action.slot else p for i, p in enumerate(pieces))
            cont = self._tray_backtrack(move.board, remaining, move.combo, move.combo_expires, dead_states)
            if cont is not None:
                return move.reward / self.reward_scale + self.gamma * cont
        dead_states.add(state_key)
        return None

    def choose_tray_lookahead(self, observation, moves, rng, epsilon=0.0, beam_width=12):
        """Plan across the deterministic remaining pieces in the current tray.

        Prioritizes surviving the full tray; falls back to exact memoized backtracking
        whenever beam search fails to find a surviving sequence.
        """
        if epsilon and rng.random() < epsilon:
            move = rng.choice(moves)
            return move, self.features(move), True
        if moves[0].pieces_left == 0:
            return self.choose_with_mode(moves, rng, 0.0)
        scored = [(self._move_score(m, v), m, v) for m in moves for v in (self.features(m),)]
        scored.sort(key=lambda item: item[0], reverse=True)
        limit = len(scored) if len(scored) <= 24 else beam_width
        best_key, best_move, best_vec = (False, float('-inf')), None, None
        for _, move, vec in scored[:limit]:
            remaining = tuple(-1 if i == move.action.slot else p for i, p in enumerate(observation.pieces))
            survived, cont = self._tray_value(move.board, remaining, move.combo, move.combo_expires, beam_width)
            total = move.reward / self.reward_scale + self.gamma * cont
            key = (survived, total)
            if key > best_key:
                best_key, best_move, best_vec = key, move, vec
        if best_key[0]:
            return best_move, best_vec, False
        # Beam search found no surviving full-tray sequence: run exact backtracking over all moves.
        dead_states = set()
        surviving = []
        for _, move, vec in scored:
            remaining = tuple(-1 if i == move.action.slot else p for i, p in enumerate(observation.pieces))
            cont = self._tray_backtrack(move.board, remaining, move.combo, move.combo_expires, dead_states)
            if cont is not None:
                surviving.append((move.reward / self.reward_scale + self.gamma * cont, move, vec))
        if surviving:
            _, best_move, best_vec = max(surviving, key=lambda item: item[0])
        return best_move, best_vec, False

    def update(self, vector, target, alpha):
        error = target - self.value(vector)
        # Bound individual updates when a rare board clear awards +300 points.
        clipped = max(-12.0, min(12.0, error))
        for i, item in enumerate(vector):
            self.weights[i] += alpha * clipped * item
        return error

    def save(self, path, metadata=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(metadata or {})
        if self.reward_scale != REWARD_SCALE and 'reward_scale' not in meta:
            meta['reward_scale'] = self.reward_scale
        data = {'format': self.format_name, 'features': list(self.feature_names), 'gamma': self.gamma,
                'weights': self.weights, 'metadata': meta}
        encoded = json.dumps(data, indent=2, allow_nan=False) + '\n'
        temp = None
        try:
            with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as out:
                temp = Path(out.name)
                out.write(encoded)
            temp.replace(path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        return cls.read_checkpoint(path)[0]

    @classmethod
    def read_checkpoint(cls, path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        matched = next(
            (name for name, (fmt, feats) in FEATURE_SETS.items()
             if data.get('format') == fmt and data.get('features') == list(feats)),
            None,
        )
        if matched is None:
            raise ValueError('Unsupported Block Blast checkpoint format')
        meta = data.get('metadata', {})
        return cls(data['weights'], data['gamma'], meta.get('reward_scale', REWARD_SCALE), feature_set=matched), meta


@dataclass(frozen=True)
class Episode:
    score: int
    steps: int
    terminated: bool


class EpisodePlayer:
    """Incremental, read-only policy evaluation shared by both viewers."""
    def __init__(self, policy, seed, max_steps=500, tray_search=False):
        if max_steps is not None and max_steps < 1:
            raise ValueError('max_steps must be positive or None')
        self.policy, self.max_steps, self.tray_search = policy, max_steps, tray_search
        self.env, self.rng = Environment(seed), Random(seed)
        self.observation = self.env.observation()
        self.steps, self.terminated = 0, False

    @property
    def done(self):
        return self.terminated or (self.max_steps is not None and self.steps >= self.max_steps)

    def choose(self):
        if self.done:
            raise ValueError('This game has ended')
        moves = list(candidate_moves(self.observation))
        if self.policy == 'random':
            return self.rng.choice(moves).action
        if self.policy == 'greedy':
            return max(moves, key=lambda item: item.reward).action
        if self.tray_search:
            return self.policy.choose_tray_lookahead(self.observation, moves, self.rng)[0].action
        return self.policy.choose(moves, self.rng)[0].action

    def step(self, action):
        if self.done:
            raise ValueError('This game has ended')
        result = self.env.step(action)
        self.observation = result.observation
        self.steps += 1
        self.terminated = result.terminated
        return result

    def result(self):
        return Episode(self.observation.score, self.steps, self.terminated)


def play_episode(policy, seed, max_steps=500, on_step=None, tray_search=False):
    player = EpisodePlayer(policy, seed, max_steps, tray_search=tray_search)
    while not player.done:
        action = player.choose()
        result = player.step(action)
        if on_step is not None:
            on_step(action, result)
    return player.result()


def train(episodes, seed, max_steps=400, alpha=0.035, gamma=0.95, on_episode=None):
    from .training import Trainer

    trainer = Trainer(seed=seed, max_steps=max_steps, alpha=alpha, gamma=gamma)
    return trainer.model, trainer.run(episodes=episodes, on_episode=on_episode)
