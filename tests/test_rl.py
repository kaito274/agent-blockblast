import tempfile
import unittest
from pathlib import Path
from random import Random

from blockblast_rl.environment import Action, Environment, candidate_moves, pack
from blockblast_rl.policy import EpisodePlayer, LinearPolicy, play_episode, train


class EnvironmentTests(unittest.TestCase):
    def test_independent_seed_and_invalid_move(self):
        left, right = Environment(17), Environment(17)
        before = left.observation()
        with self.assertRaises(ValueError):
            left.step(Action(0, -1, 0))
        self.assertEqual(left.observation(), before)
        for _ in range(10):
            self.assertEqual(left.observation(), right.observation())
            moves = left.legal_actions()
            if not moves:
                break
            self.assertEqual(left.step(moves[0]), right.step(moves[0]))

    def test_afterstates_match_engine_on_seeded_positions(self):
        env = Environment(42)
        rng = Random(42)
        for _ in range(35):
            original = env.observation()
            moves = list(candidate_moves(original))
            self.assertEqual([move.action for move in moves], env.legal_actions())
            if not moves:
                break
            for move in moves:
                copy = env.copy()
                outcome = copy.step(move.action)
                self.assertEqual(outcome.reward, move.reward)
                self.assertEqual(pack(outcome.observation.board), move.board)
                self.assertEqual(outcome.observation.combo, move.combo)
                self.assertEqual(outcome.observation.combo_expires, move.combo_expires)
            self.assertEqual(env.observation(), original)
            env.step(rng.choice(moves).action)

    def test_cross_clear_bonus_and_terminal(self):
        env = Environment(6)
        env.game.board[3] = [1, 1, 1, 0, 0, 1, 1, 1]
        for r in range(8):
            if r != 3:
                env.game.board[r][3] = 1
        env.game.actions = [36, 5, 5]
        move = next(m for m in candidate_moves(env.observation()) if m.action == Action(0, 3, 3))
        result = env.step(move.action)
        self.assertEqual(move.reward, 332)
        self.assertEqual(result.reward, 332)
        self.assertFalse(any(map(any, result.observation.board)))
        self.assertFalse(result.terminated)
        env.game.board = [[(r + c) % 2 for c in range(8)] for r in range(8)]
        env.game.board[0][:2] = [0, 0]
        env.game.actions = [36, 5, 5]
        final = env.step(Action(0, 0, 0))
        self.assertTrue(final.terminated)
        self.assertEqual(final.reward, 2)
        self.assertEqual(final.observation.score, 334)
        self.assertEqual(env.legal_actions(), [])


class PolicyTests(unittest.TestCase):
    def test_incremental_playback_matches_headless_episode(self):
        policy = LinearPolicy()
        player = EpisodePlayer(policy, seed=101, max_steps=12)
        for _ in range(12):
            if player.done:
                break
            before = player.observation
            action = player.choose()
            self.assertEqual(player.observation, before)
            self.assertIn(action, player.env.legal_actions())
            player.step(action)
        self.assertTrue(player.done)
        self.assertEqual(player.result(), play_episode(policy, seed=101, max_steps=12))

    def test_training_changes_weights_and_replays_loaded_model(self):
        model, report = train(episodes=3, seed=77, max_steps=40)
        duplicate, duplicate_report = train(episodes=3, seed=77, max_steps=40)
        self.assertEqual(model.weights, duplicate.weights)
        self.assertEqual(report, duplicate_report)
        self.assertTrue(any(weight != 0 for weight in model.weights))
        self.assertEqual(len(report), 3)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            path = Path(temp) / 'policy.json'
            model.save(path, {'training_seed': 77})
            loaded = LinearPolicy.load(path)
            self.assertEqual(loaded.weights, model.weights)
            traces = []
            for policy in (model, loaded):
                trace = []
                result = play_episode(policy, seed=91, max_steps=40, on_step=lambda a, o: trace.append((a, o)))
                self.assertEqual(result.score, sum(outcome.reward for _, outcome in trace))
                self.assertGreater(result.steps, 0)
                traces.append(trace)
            self.assertEqual(*traces)


if __name__ == '__main__':
    unittest.main()
