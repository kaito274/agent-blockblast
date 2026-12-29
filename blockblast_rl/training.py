"""Resumable, episode-boundary training for the afterstate agent."""
from dataclasses import dataclass
from random import Random

from .environment import Action, Environment, Observation, Transition, candidate_moves
from .policy import REWARD_SCALE, Episode, LinearPolicy


@dataclass(frozen=True)
class LearningFrame:
    episode: int
    move: int
    total_moves: int
    episode_ended: bool
    before: Observation
    action: Action
    result: Transition
    explored: bool
    epsilon: float
    legal_count: int
    future_points: float
    td_errors: tuple[float, ...]
    weights: tuple[float, ...]
    weight_changes: tuple[float, ...]


class Trainer:
    def __init__(self, *, seed=42, alpha=0.035, gamma=0.95, max_steps=300,
                 epsilon_start=0.35, epsilon_end=0.05, epsilon_decay=400, weights=None):
        if not 0 < alpha <= 1:
            raise ValueError('alpha must be in (0, 1]')
        if not 0 <= epsilon_end <= epsilon_start <= 1:
            raise ValueError('epsilon must satisfy 0 <= end <= start <= 1')
        if max_steps < 1 or epsilon_decay < 1:
            raise ValueError('max-steps and epsilon-decay must be positive')
        self.seed, self.alpha, self.max_steps = seed, alpha, max_steps
        self.epsilon_start, self.epsilon_end, self.epsilon_decay = epsilon_start, epsilon_end, epsilon_decay
        self.model, self.rng = LinearPolicy(weights, gamma), Random(seed)
        self.episodes, self.steps = 0, 0
        self.legacy_rng = False

    @classmethod
    def resume(cls, path, **overrides):
        model, meta = LinearPolicy.read_checkpoint(path)
        seed = meta.get('training_seed', 42)
        if 'seed' in overrides and overrides['seed'] != seed:
            raise ValueError('Cannot change the seed when resuming; start a new agent instead')
        settings = {key: meta[key] for key in ('alpha', 'max_steps', 'epsilon_start', 'epsilon_end', 'epsilon_decay')
                    if key in meta}
        settings.update(seed=seed, gamma=model.gamma)
        settings.update(overrides)
        trainer = cls(weights=model.weights, **settings)
        trainer.episodes = meta.get('episodes', 0)
        trainer.steps = meta.get('training_moves', 0)
        if any(not isinstance(count, int) or count < 0 for count in (trainer.episodes, trainer.steps)):
            raise ValueError('Checkpoint has invalid training counters')
        if state := meta.get('rng_state'):
            version, sequence, gaussian = state
            trainer.rng.setstate((version, tuple(sequence), gaussian))
        else:
            # Old checkpoints store weights but not the position of their random stream.
            trainer.legacy_rng = True
            trainer.rng.seed(f'{seed}:{trainer.episodes}:{trainer.steps}')
        return trainer

    def save(self, path):
        self.model.save(path, {
            'episodes': self.episodes, 'training_moves': self.steps, 'training_seed': self.seed,
            'max_steps': self.max_steps, 'alpha': self.alpha, 'epsilon_start': self.epsilon_start,
            'epsilon_end': self.epsilon_end, 'epsilon_decay': self.epsilon_decay,
            'rng_state': self.rng.getstate(),
        })

    def _episode(self, on_move=None):
        env = Environment(self.rng.getrandbits(64))
        obs = env.observation()
        previous = None
        progress = min(1.0, self.episodes / max(1, self.epsilon_decay - 1))
        epsilon = self.epsilon_start + (self.epsilon_end - self.epsilon_start) * progress
        for steps in range(1, self.max_steps + 1):
            moves = list(candidate_moves(obs))
            move, vector, explored = self.model.choose_with_mode(moves, self.rng, epsilon)
            if on_move is not None:
                before, weights_before = obs, tuple(self.model.weights)
                future = self.model.gamma * self.model.value(vector) * REWARD_SCALE
                errors = []
            result = env.step(move.action)
            obs = result.observation
            # Update the value of the prior afterstate with the next reward
            # and the continuation value of the current, actually visited afterstate.
            if previous is not None:
                continuation = 0 if result.terminated else self.model.value(vector)
                error = self.model.update(previous, result.reward / REWARD_SCALE + self.model.gamma * continuation, self.alpha)
                if on_move is not None:
                    errors.append(error * REWARD_SCALE)
            if result.terminated:
                error = self.model.update(vector, 0.0, self.alpha)
                if on_move is not None:
                    errors.append(error * REWARD_SCALE)
            if on_move is not None:
                weights = tuple(self.model.weights)
                on_move(LearningFrame(
                    self.episodes + 1, steps, self.steps + steps, result.terminated or steps == self.max_steps,
                    before, move.action, result, explored, epsilon, len(moves), future, tuple(errors),
                    weights, tuple(new - old for new, old in zip(weights, weights_before)),
                ))
            if result.terminated:
                break
            previous = vector
        return Episode(obs.score, steps, result.terminated)

    def run(self, *, episodes=None, steps=None, on_episode=None, on_move=None):
        """Run additional training, always stopping at a complete episode boundary."""
        if (episodes is None) == (steps is None) or (episodes if steps is None else steps) < 1:
            raise ValueError('Choose a positive number of episodes or steps')
        results = []
        start_steps = self.steps
        while (len(results) < episodes if steps is None else self.steps - start_steps < steps):
            result = self._episode(on_move)
            self.episodes += 1
            self.steps += result.steps
            results.append(result)
            if on_episode is not None:
                on_episode(len(results), result)
        return results
