"""Resumable, episode-boundary training for the afterstate agent."""
from dataclasses import dataclass
from math import isfinite
from random import Random

from .environment import Action, Environment, Observation, Transition, candidate_moves, pack
from .policy import FEATURES, REWARD_SCALE, Episode, LinearPolicy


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
    algorithm: str = 'td'
    feature_names: tuple[str, ...] = FEATURES


class Trainer:
    def __init__(self, *, seed=42, alpha=0.035, gamma=0.95, max_steps=300,
                 epsilon_start=0.35, epsilon_end=0.05, epsilon_decay=400, weights=None,
                 algorithm='td', alpha_count_c=0, reward_scale=REWARD_SCALE,
                 feature_set='v1', tray_search=False):
        if not 0 < alpha <= 1:
            raise ValueError('alpha must be in (0, 1]')
        if not 0 <= epsilon_end <= epsilon_start <= 1:
            raise ValueError('epsilon must satisfy 0 <= end <= start <= 1')
        if max_steps < 1 or epsilon_decay < 1:
            raise ValueError('max-steps and epsilon-decay must be positive')
        if algorithm not in ('td', 'sarsa'):
            raise ValueError('algorithm must be td or sarsa')
        if not isfinite(alpha_count_c) or alpha_count_c < 0:
            raise ValueError('alpha-count-c must be nonnegative and finite')
        self.seed, self.alpha, self.max_steps = seed, alpha, max_steps
        self.algorithm, self.alpha_count_c = algorithm, alpha_count_c
        self.tray_search = bool(tray_search)
        self.visits = {}
        self.epsilon_start, self.epsilon_end, self.epsilon_decay = epsilon_start, epsilon_end, epsilon_decay
        self.model = LinearPolicy(weights, gamma, reward_scale, feature_set=feature_set)
        self.rng = Random(seed)
        self.episodes, self.steps = 0, 0
        self.legacy_rng = False

    @classmethod
    def resume(cls, path, **overrides):
        model, meta = LinearPolicy.read_checkpoint(path)
        seed = meta.get('training_seed', 42)
        if 'seed' in overrides and overrides['seed'] != seed:
            raise ValueError('Cannot change the seed when resuming; start a new agent instead')
        settings = {key: meta[key] for key in ('alpha', 'max_steps', 'epsilon_start', 'epsilon_end', 'epsilon_decay',
                                               'algorithm', 'alpha_count_c', 'reward_scale', 'tray_search')
                    if key in meta}
        settings.update(seed=seed, gamma=model.gamma, feature_set=model.feature_set)
        settings.update(overrides)
        weights = list(model.weights)
        target_set = settings['feature_set']
        if target_set != model.feature_set:
            if model.feature_set == 'v1' and target_set == 'v2':
                weights.extend([0.0, 0.0])
            else:
                raise ValueError(f'Cannot change feature set from {model.feature_set} to {target_set} when resuming')
        trainer = cls(weights=weights, **settings)
        trainer.episodes = meta.get('episodes', 0)
        trainer.steps = meta.get('training_moves', 0)
        trainer.visits = dict(meta.get('visits', {}))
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
        meta = {
            'episodes': self.episodes, 'training_moves': self.steps, 'training_seed': self.seed,
            'max_steps': self.max_steps, 'alpha': self.alpha, 'epsilon_start': self.epsilon_start,
            'epsilon_end': self.epsilon_end, 'epsilon_decay': self.epsilon_decay,
            'rng_state': self.rng.getstate(), 'algorithm': self.algorithm,
            'alpha_count_c': self.alpha_count_c, 'visits': self.visits,
        }
        if self.model.reward_scale != REWARD_SCALE:
            meta['reward_scale'] = self.model.reward_scale
        if self.tray_search:
            meta['tray_search'] = True
        self.model.save(path, meta)

    def _select(self, obs, moves, epsilon):
        if self.tray_search:
            return self.model.choose_tray_lookahead(obs, moves, self.rng, epsilon)
        return self.model.choose_with_mode(moves, self.rng, epsilon)

    def _learning_rate(self, obs, action):
        if not self.alpha_count_c:
            return self.alpha
        # Score does not affect rewards or legal actions, so omit it from the key.
        key = ':'.join(map(str, (pack(obs.board), *obs.pieces, obs.combo, obs.combo_expires, *action)))
        prior_visits = self.visits.get(key, 0)
        self.visits[key] = prior_visits + 1
        return self.alpha * (self.alpha_count_c / (self.alpha_count_c + prior_visits))

    def _sarsa_update(self, move, vector, reward, next_choice, alpha):
        gamma = self.model.gamma
        scale = self.model.reward_scale
        current_q = move.reward / scale + gamma * self.model.value(vector)
        next_q = 0.0
        if next_choice is not None:
            next_move, next_vector, _ = next_choice
            next_q = next_move.reward / scale + gamma * self.model.value(next_vector)
        error = reward / scale + gamma * next_q - current_q
        # The known immediate reward has no gradient. Q's gradient is gamma*x.
        clipped = max(-12.0, min(12.0, error))
        for i, value in enumerate(vector):
            self.model.weights[i] += alpha * clipped * gamma * value
        return error

    def _episode_iter(self, emit_frames=False):
        env = Environment(self.rng.getrandbits(64))
        obs = env.observation()
        previous = None
        scale = self.model.reward_scale
        progress = min(1.0, self.episodes / max(1, self.epsilon_decay - 1))
        epsilon = self.epsilon_start + (self.epsilon_end - self.epsilon_start) * progress
        moves = list(candidate_moves(obs))
        choice = self._select(obs, moves, epsilon)
        for steps in range(1, self.max_steps + 1):
            move, vector, explored = choice
            rate = self._learning_rate(obs, move.action)
            if emit_frames:
                before, weights_before = obs, tuple(self.model.weights)
                future = self.model.gamma * self.model.value(vector) * scale
                errors = []
            result = env.step(move.action)
            obs = result.observation
            if self.algorithm == 'sarsa':
                next_moves = [] if result.terminated else list(candidate_moves(obs))
                # Choose with the behavior policy before learning, then execute
                # that same action. At a move cap, use it only to bootstrap.
                next_choice = self._select(obs, next_moves, epsilon) if next_moves else None
                error = self._sarsa_update(move, vector, result.reward, next_choice, rate)
                if emit_frames:
                    errors.append(error * scale)
            else:
                # The legacy TD mode updates the prior afterstate, not Q(s,a).
                if previous is not None:
                    prev_vector, prev_rate = previous
                    continuation = 0 if result.terminated else self.model.value(vector)
                    error = self.model.update(prev_vector, result.reward / scale + self.model.gamma * continuation, prev_rate)
                    if emit_frames:
                        errors.append(error * scale)
                if result.terminated:
                    error = self.model.update(vector, 0.0, rate)
                    if emit_frames:
                        errors.append(error * scale)
            if emit_frames:
                weights = tuple(self.model.weights)
                yield LearningFrame(
                    self.episodes + 1, steps, self.steps + steps, result.terminated or steps == self.max_steps,
                    before, move.action, result, explored, epsilon, len(moves), future, tuple(errors),
                    weights, tuple(new - old for new, old in zip(weights, weights_before)), self.algorithm,
                    self.model.feature_names,
                )
            if result.terminated or steps == self.max_steps:
                break
            if self.algorithm == 'sarsa':
                moves, choice = next_moves, next_choice
            else:
                previous = vector, rate
                moves = list(candidate_moves(obs))
                choice = self._select(obs, moves, epsilon)
        return Episode(obs.score, steps, result.terminated)

    def _episode(self, on_move=None):
        gen = self._episode_iter(emit_frames=on_move is not None)
        try:
            while True:
                frame = next(gen)
                if on_move is not None:
                    on_move(frame)
        except StopIteration as done:
            return done.value

    def iter_frames(self, *, episodes=None, steps=None):
        """Yield one LearningFrame per move, updating counters at each episode boundary."""
        if (episodes is None) == (steps is None) or (episodes if steps is None else steps) < 1:
            raise ValueError('Choose a positive number of episodes or steps')
        completed = 0
        start_steps = self.steps
        while (completed < episodes if steps is None else self.steps - start_steps < steps):
            gen = self._episode_iter(emit_frames=True)
            try:
                while True:
                    yield next(gen)
            except StopIteration as done:
                result = done.value
            self.episodes += 1
            self.steps += result.steps
            completed += 1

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
