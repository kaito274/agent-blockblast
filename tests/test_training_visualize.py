import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from blockblast_rl import __main__ as cli
from blockblast_rl.training import Trainer


class TrainingTelemetryTests(unittest.TestCase):
    def test_observer_reports_real_updates_without_changing_learning(self):
        trace = []
        observed = Trainer(seed=123, max_steps=4, epsilon_start=1, epsilon_end=1)
        baseline = Trainer(seed=123, max_steps=4, epsilon_start=1, epsilon_end=1)
        initial = tuple(observed.model.weights)
        self.assertEqual(observed.run(episodes=2, on_move=trace.append), baseline.run(episodes=2))
        self.assertEqual(observed.model.weights, baseline.model.weights)
        self.assertEqual(observed.rng.getstate(), baseline.rng.getstate())
        self.assertEqual([event.total_moves for event in trace], list(range(1, 9)))
        self.assertTrue(all(event.explored for event in trace))
        self.assertFalse(trace[0].td_errors)
        self.assertTrue(trace[1].td_errors)
        self.assertFalse(any(trace[0].weight_changes))
        self.assertTrue(any(change for event in trace for change in event.weight_changes))
        for event in trace:
            self.assertEqual(event.result.observation.score - event.before.score, event.result.reward)
        for idx, weight in enumerate(observed.model.weights):
            self.assertAlmostEqual(initial[idx] + sum(event.weight_changes[idx] for event in trace), weight)

    def test_visualize_flag_saves_after_the_live_moves(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
            checkpoint = Path(root) / 'live.json'
            steps = []

            class FakeWindow:
                def __init__(self, *_):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    pass

                def show_move(self, event):
                    steps.append(event)

                def finish(self):
                    self_test.assertEqual(json.loads(checkpoint.read_text())['metadata']['training_moves'], len(steps))

            self_test = self
            with patch.object(cli, 'load_training_window', return_value=FakeWindow), contextlib.redirect_stdout(io.StringIO()):
                cli.main(['train', '--output', str(checkpoint), '--visualize', '--episodes', '2', '--max-steps', '5'])
            self.assertEqual(len(steps), 10)


@unittest.skipUnless(importlib.util.find_spec('pygame'), 'optional Pygame GUI dependency is not installed')
class TrainingWindowTests(unittest.TestCase):
    def test_dashboard_draws_real_data_and_handles_controls(self):
        from blockblast_rl.training_gui import BG, SIZE, TrainingWindow, pygame

        trace = []
        Trainer(seed=123, max_steps=3).run(episodes=1, on_move=trace.append)
        with patch.dict(os.environ, {'SDL_VIDEODRIVER': 'dummy'}):
            with TrainingWindow('test-agent', 0.0) as view:
                for event in trace:
                    view.update(event)
                view.draw()
                self.assertEqual(view.screen.get_size(), SIZE)
                self.assertEqual(tuple(view.screen.get_at((0, 0)))[:3], tuple(pygame.Color(BG))[:3])
                self.assertEqual(list(view.scores), [(1, trace[-1].result.observation.score)])
                self.assertEqual((view.run_min_score, view.run_max_score),
                                 (trace[-1].result.observation.score, trace[-1].result.observation.score))
                self.assertEqual(view.frame.weights, trace[-1].weights)
                view.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
                self.assertTrue(view.paused)
                view.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT))
                self.assertTrue(view.paused)
                self.assertTrue(view.step_requested)
                self.assertTrue(view.error_text(trace[0]).startswith('TD update:'))
                self.assertTrue(view.error_text(trace[-1]).startswith('TD error (target − prediction):'))
                pygame.event.post(pygame.event.Event(pygame.QUIT))
                view.show_move(trace[-1])
                self.assertFalse(view.active)

    def test_dashboard_labels_sarsa_error_for_sarsa_runs(self):
        from blockblast_rl.training_gui import TrainingWindow

        trace = []
        Trainer(seed=123, max_steps=3, algorithm='sarsa').run(episodes=1, on_move=trace.append)
        view = TrainingWindow('sarsa-agent', 0.0, 'sarsa')
        self.assertEqual(trace[0].algorithm, 'sarsa')
        self.assertTrue(view.error_text(trace[0]).startswith('SARSA error (target − prediction):'))
