"""A small linear afterstate value model trained with temporal-difference learning."""
import json
import math
from dataclasses import dataclass
from pathlib import Path
from random import Random

from .environment import COLS, FULL, Environment, candidate_moves

FORMAT = 'blockblast-afterstate-td-v1'
FEATURES = ('bias', 'density', 'density_squared', 'edges', 'open_2x2', 'open_3x3',
            'open_runs', 'combo', 'combo_time', 'pieces_left')
REWARD_SCALE = 30
NOT_LAST_COL = FULL ^ COLS[-1]
NOT_LAST_TWO_COLS = NOT_LAST_COL ^ COLS[-2]
NOT_LAST_THREE_COLS = NOT_LAST_TWO_COLS ^ COLS[-3]


def features(move):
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
    return (1.0, density, density * density, edge_count / 112, open_two, open_three,
            (four_wide.bit_count() + four_high.bit_count()) / 80,
            min(move.combo, 24) / 8, move.combo_expires / 3 if move.combo else 0,
            move.pieces_left / 2)


class LinearPolicy:
    def __init__(self, weights=None, gamma=0.95):
        self.weights = [0.0] * len(FEATURES) if weights is None else list(weights)
        self.gamma = gamma
        if len(self.weights) != len(FEATURES) or not all(math.isfinite(w) for w in self.weights):
            raise ValueError('Checkpoint has invalid weights')
        if not 0 <= gamma < 1:
            raise ValueError('gamma must be in [0, 1)')

    def value(self, vector):
        return sum(weight * item for weight, item in zip(self.weights, vector))

    def choose(self, moves, rng, epsilon=0.0):
        if epsilon and rng.random() < epsilon:
            move = rng.choice(moves)
            return move, features(move)
        pairs = ((move, features(move)) for move in moves)
        return max(pairs, key=lambda pair: pair[0].reward / REWARD_SCALE + self.gamma * self.value(pair[1]))

    def update(self, vector, target, alpha):
        error = target - self.value(vector)
        # Bound individual updates when a rare board clear awards +300 points.
        error = max(-12.0, min(12.0, error))
        for i, item in enumerate(vector):
            self.weights[i] += alpha * error * item

    def save(self, path, metadata=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {'format': FORMAT, 'features': list(FEATURES), 'gamma': self.gamma,
                'weights': self.weights, 'metadata': metadata or {}}
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if data.get('format') != FORMAT or data.get('features') != list(FEATURES):
            raise ValueError('Unsupported Block Blast checkpoint format')
        return cls(data['weights'], data['gamma'])


@dataclass(frozen=True)
class Episode:
    score: int
    steps: int
    terminated: bool


def _positive(max_steps):
    if max_steps < 1:
        raise ValueError('max_steps must be positive')


class EpisodePlayer:
    """Incremental, read-only policy evaluation shared by both viewers."""
    def __init__(self, policy, seed, max_steps=500):
        _positive(max_steps)
        self.policy, self.max_steps = policy, max_steps
        self.env, self.rng = Environment(seed), Random(seed)
        self.observation = self.env.observation()
        self.steps, self.terminated = 0, False

    @property
    def done(self):
        return self.terminated or self.steps >= self.max_steps

    def choose(self):
        if self.done:
            raise ValueError('This game has ended')
        moves = list(candidate_moves(self.observation))
        if self.policy == 'random':
            return self.rng.choice(moves).action
        if self.policy == 'greedy':
            return max(moves, key=lambda item: item.reward).action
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


def play_episode(policy, seed, max_steps=500, on_step=None):
    player = EpisodePlayer(policy, seed, max_steps)
    while not player.done:
        action = player.choose()
        result = player.step(action)
        if on_step is not None:
            on_step(action, result)
    return player.result()


def train(episodes, seed, max_steps=400, alpha=0.035, gamma=0.95, on_episode=None):
    _positive(max_steps)
    if episodes < 1 or not 0 < alpha <= 1:
        raise ValueError('episodes must be positive and alpha must be in (0, 1]')
    model = LinearPolicy(gamma=gamma)
    rng = Random(seed)
    results = []
    for i in range(episodes):
        env = Environment(rng.getrandbits(64))
        obs = env.observation()
        previous = None
        epsilon = 0.35 - 0.30 * i / max(1, episodes - 1)
        for steps in range(1, max_steps + 1):
            move, vector = model.choose(list(candidate_moves(obs)), rng, epsilon)
            result = env.step(move.action)
            obs = result.observation
            # Learn the return after the prior placement: next reward plus the
            # learned continuation value of the current (actually visited) afterstate.
            if previous is not None:
                continuation = 0 if result.terminated else model.value(vector)
                model.update(previous, result.reward / REWARD_SCALE + gamma * continuation, alpha)
            if result.terminated:
                model.update(vector, 0.0, alpha)
                break
            previous = vector
        episode = Episode(obs.score, steps, result.terminated)
        results.append(episode)
        if on_episode is not None:
            on_episode(i + 1, episode)
    return model, results
