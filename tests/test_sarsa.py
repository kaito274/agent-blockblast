import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from blockblast_rl.environment import Action, Environment
from blockblast_rl.policy import FEATURES
from blockblast_rl.training import Trainer


class SarsaTests(unittest.TestCase):
    def test_sarsa_updates_first_action_from_the_next_sampled_action(self):
        trainer = Trainer(seed=1, algorithm='sarsa', gamma=0.5, alpha=0.2, max_steps=2)
        feature = (1.0,) + (0.0,) * (len(FEATURES) - 1)
        frames = []
        # Select a legal non-greedy move at each state, with a known feature vector.
        def pick(moves, rng, epsilon):
            return min(moves, key=lambda move: move.reward), feature, True

        with patch.object(trainer.model, 'choose_with_mode', side_effect=pick) as choose:
            trainer.run(episodes=1, on_move=frames.append)
        first, second = frames
        next_moves = choose.call_args_list[1].args[0]
        self.assertEqual(second.action, pick(next_moves, None, None)[0].action)
        self.assertLess(second.result.reward, max(move.reward for move in next_moves))
        self.assertAlmostEqual(first.td_errors[0], 0.5 * second.result.reward)
        self.assertAlmostEqual(first.weight_changes[0], 0.2 * 0.5 * first.td_errors[0] / 30)
        self.assertFalse(second.result.terminated)
        self.assertEqual(choose.call_count, 3)  # The truncated step still bootstraps.

    def test_terminal_sarsa_target_does_not_sample_a_next_action(self):
        trainer = Trainer(seed=42, algorithm='sarsa', max_steps=300,
                          epsilon_start=1, epsilon_end=1)
        frames = []
        with patch.object(trainer.model, 'choose_with_mode', wraps=trainer.model.choose_with_mode) as choose:
            trainer.run(episodes=1, on_move=frames.append)
        last = frames[-1]
        self.assertTrue(last.result.terminated)
        self.assertEqual(choose.call_count, len(frames))
        self.assertAlmostEqual(last.td_errors[0], -last.future_points)

    def test_visit_decay_counts_and_checkpoint_resume_match(self):
        settings = dict(algorithm='sarsa', alpha=0.2, alpha_count_c=2, seed=28, max_steps=12)
        split, full = Trainer(**settings), Trainer(**settings)
        first_state = Environment(0).observation()
        action = Action(0, 0, 0)
        self.assertAlmostEqual(split._learning_rate(first_state, action), 0.2)
        self.assertAlmostEqual(split._learning_rate(first_state, action), 0.2 * 2 / 3)
        full._learning_rate(first_state, action)
        full._learning_rate(first_state, action)
        split.run(episodes=2)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            path = Path(temp) / 'sarsa.json'
            split.save(path)
            resumed = Trainer.resume(path)
        resumed.run(episodes=2)
        full.run(episodes=4)
        self.assertEqual(resumed.algorithm, 'sarsa')
        self.assertEqual(resumed.visits, full.visits)
        self.assertEqual(resumed.model.weights, full.model.weights)
        self.assertEqual(resumed.rng.getstate(), full.rng.getstate())
