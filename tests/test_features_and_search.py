import tempfile
import unittest
from pathlib import Path
from random import Random

from blockblast_rl.environment import Action, Candidate, Environment, candidate_moves, pack
from blockblast_rl.policy import FEATURES_V2, LinearPolicy, features, play_episode
from blockblast_rl.training import Trainer


class FeatureV2AndTraySearchTests(unittest.TestCase):
    def test_isolated_holes_detects_corner_and_interior_traps(self):
        board = [[0] * 8 for _ in range(8)]
        # Corner trap at (0, 0): surrounded by top/left walls and filled (0, 1), (1, 0).
        board[0][1] = 1
        board[1][0] = 1
        move = Candidate(Action(0, 0, 0), pack(board), 0, 0, 3, 1)
        vec = features(move, 'v2')
        self.assertEqual(len(vec), len(FEATURES_V2))
        self.assertAlmostEqual(vec[FEATURES_V2.index('isolated_holes')], 1 / 16)
        # Add an interior trap at (4, 4)
        for r, c in ((3, 4), (5, 4), (4, 3), (4, 5)):
            board[r][c] = 1
        move2 = Candidate(Action(0, 0, 0), pack(board), 0, 0, 3, 1)
        vec2 = features(move2, 'v2')
        self.assertAlmostEqual(vec2[FEATURES_V2.index('isolated_holes')], 2 / 16)

    def test_near_full_lines_counts_rows_and_cols_with_six_or_seven_cells(self):
        board = [[0] * 8 for _ in range(8)]
        board[0][:6] = [1] * 6       # row 0 has 6 cells
        for r in range(7):
            board[r][7] = 1          # col 7 has 7 cells
        move = Candidate(Action(0, 0, 0), pack(board), 0, 0, 3, 0)
        vec = features(move, 'v2')
        self.assertAlmostEqual(vec[FEATURES_V2.index('near_full_lines')], 2 / 16)

    def test_v2_checkpoint_round_trip_and_v1_upgrade(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            v1_path = Path(temp) / 'v1.json'
            v2_path = Path(temp) / 'v2.json'
            t1 = Trainer(seed=7, feature_set='v1', max_steps=6)
            t1.run(episodes=1)
            t1.save(v1_path)
            # Upgrade v1 -> v2 appends zero weights for the two new features.
            t2 = Trainer.resume(v1_path, feature_set='v2', tray_search=True)
            self.assertEqual(t2.model.feature_set, 'v2')
            self.assertEqual(len(t2.model.weights), 12)
            self.assertEqual(t2.model.weights[:10], t1.model.weights)
            self.assertEqual(t2.model.weights[10:], [0.0, 0.0])
            self.assertTrue(t2.tray_search)
            t2.run(episodes=1)
            t2.save(v2_path)
            loaded, meta = LinearPolicy.read_checkpoint(v2_path)
            self.assertEqual(loaded.feature_set, 'v2')
            self.assertEqual(loaded.weights, t2.model.weights)
            self.assertTrue(meta.get('tray_search'))
            # Downgrading v2 -> v1 is rejected.
            with self.assertRaises(ValueError):
                Trainer.resume(v2_path, feature_set='v1')

    def test_tray_lookahead_avoids_blocking_second_tray_piece(self):
        # Construct a board with ONLY two open regions:
        # 1) A 3x3 empty square at rows 0..2, cols 0..2
        # 2) A 1x2 empty pocket at row 7, cols 6..7
        # Tray has: slot 0 = 1x2 horizontal domino (piece 36), slot 1 = 3x3 square (piece 5), slot 2 = used (-1).
        # Placing the 1x2 domino inside the 3x3 square blocks the 3x3 piece (game over!).
        # Placing the 1x2 domino at (7, 6) leaves the 3x3 open so BOTH pieces can be placed (+9 extra reward).
        env = Environment(0)
        board = [[1] * 8 for _ in range(8)]
        for r in range(3):
            for c in range(3):
                board[r][c] = 0
        board[7][6] = 0
        board[7][7] = 0
        # Break any full rows/cols by leaving (5, 5) empty? No, 1x2/3x3 won't clear anything except maybe row 7!
        # Even better: keep (7, 0) empty so row 7 has 2+1=3 empties before placing domino, no clear.
        board[7][0] = 0
        env.game.board = board
        env.game.actions = [36, 5, -1]
        obs = env.observation()
        moves = list(candidate_moves(obs))
        policy = LinearPolicy(weights=[0.0] * 10, gamma=0.95)
        chosen, _, explored = policy.choose_tray_lookahead(obs, moves, Random(0), epsilon=0.0)
        self.assertFalse(explored)
        # Either place 3x3 immediately (slot 1 at 0,0) OR place domino at (7,6) so 3x3 still fits!
        result = env.step(chosen.action)
        self.assertFalse(result.terminated)
        # Verify play_episode runs cleanly with tray_search=True
        ep = play_episode(policy, seed=42, max_steps=10, tray_search=True)
        self.assertGreater(ep.steps, 0)

    def test_tray_lookahead_finishes_screenshot_position(self):
        # Keep the screenshot position as a full-tray regression case.
        env = Environment(0)
        board = [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 0, 0, 0],
            [1, 0, 0, 0, 1, 1, 1, 0],
            [1, 1, 1, 1, 0, 1, 1, 1],
            [1, 1, 1, 1, 0, 1, 1, 0],
            [0, 0, 1, 1, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
        ]
        env.game.board = board
        env.game.actions = [4, 27, 29]  # 2x2, 5x1 vertical, T-piece
        policy = LinearPolicy(weights=[0.0] * 10, gamma=0.95)
        for _ in range(3):
            obs = env.observation()
            moves = list(candidate_moves(obs))
            chosen, _, _ = policy.choose_tray_lookahead(obs, moves, Random(0), epsilon=0.0, beam_width=1)
            res = env.step(chosen.action)
            self.assertFalse(res.terminated)

    def test_tray_lookahead_backtracks_when_beam_misses_surviving_move(self):
        env = Environment(0)
        env.game.board = [list(map(int, row)) for row in (
            '10111000', '00100110', '01101100', '11111100',
            '11110110', '10101111', '00000111', '10101100',
        )]
        env.game.actions = [30, 24, 18]
        policy = LinearPolicy()
        for _ in range(3):
            obs = env.observation()
            choice, _, _ = policy.choose_tray_lookahead(obs, list(candidate_moves(obs)), Random(0), beam_width=1)
            self.assertFalse(env.step(choice.action).terminated)
        self.assertNotIn(-1, env.observation().pieces)


if __name__ == '__main__':
    unittest.main()
