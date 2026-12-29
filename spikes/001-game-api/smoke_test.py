"""Exercise the vendored engine headless, with no third-party dependencies."""
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from blockblast_rl.engine import BlockBlast


def legal_moves(game):
    # Place by tray slot, not by shape ID. Do not call allNextStates(),
    # which advances the module's RNG even when just inspecting moves.
    return [
        (slot, col, row)
        for slot, shape in enumerate(game.actions) if shape != -1
        for row in range(game.BOARD_SIZE)
        for col in range(game.BOARD_SIZE)
        if game.isPlaceable(game.board, shape, col, row)
    ]


class GameApiSmoke(unittest.TestCase):
    def test_reset_and_placement(self):
        game = BlockBlast()
        game.reset()
        self.assertEqual(game.board, [[0] * 8 for _ in range(8)])
        self.assertEqual(len(game.actions), 3)
        self.assertEqual(game.score, 0)
        slot, col, row = legal_moves(game)[0]
        piece = game.actions[slot]
        self.assertTrue(game.placePiece(slot, col, row))
        self.assertEqual(game.score, game.BLOCKS_SIZE[piece])
        self.assertEqual(sum(map(sum, game.board)), game.score)
        self.assertEqual(game.actions[slot], -1)

    def test_rejected_overlap_and_positive_out_of_bounds(self):
        game = BlockBlast()
        game.actions = [36, 36, 36]  # Horizontal dominoes.
        self.assertTrue(game.placePiece(0, 0, 0))
        before = (tuple(map(tuple, game.board)), tuple(game.actions), game.score)
        self.assertFalse(game.placePiece(1, 0, 0))
        self.assertFalse(game.placePiece(1, 7, 0))
        self.assertFalse(game.placePiece(0, 2, 0))
        self.assertEqual((tuple(map(tuple, game.board)), tuple(game.actions), game.score), before)

    def test_line_clear_reward(self):
        game = BlockBlast()
        game.actions = [36, 36, 36]
        game.board[0][:6] = [1] * 6
        game.board[1][0] = 1  # Avoid the full-board-clear bonus.
        before = game.score
        self.assertTrue(game.placePiece(0, 6, 0))
        self.assertEqual(game.board[0], [0] * 8)
        self.assertEqual(game.board[1][0], 1)
        self.assertEqual(game.score - before, 12)
        self.assertEqual(game.combo, 1)
        print(f'line clear: score delta={game.score - before}', flush=True)

    def test_refill_after_three_placements(self):
        game = BlockBlast()
        game.actions = [36, 36, 36]
        self.assertTrue(game.placePiece(0, 0, 0))
        self.assertTrue(game.placePiece(1, 2, 0))
        self.assertEqual(game.actions, [-1, -1, 36])
        with patch('blockblast_rl.engine.randint', side_effect=[4, 8, 12]):
            self.assertTrue(game.placePiece(2, 4, 0))
        self.assertEqual(game.actions, [4, 8, 12])

    def test_complete_episode_is_reproducible(self):
        def play(seed):
            random.seed(seed)  # Upstream currently uses a process-global RNG.
            game = BlockBlast()
            trace = []
            for _ in range(200):
                moves = legal_moves(game)
                if not moves:
                    return trace, game.score
                move = moves[0]
                before = game.score
                self.assertTrue(game.placePiece(*move))
                trace.append((move, game.score - before, tuple(game.actions), tuple(map(tuple, game.board))))
            self.fail('Episode did not reach game over in 200 moves')

        first = play(42)
        self.assertEqual(first, play(42))
        trace, score = first
        self.assertGreater(len(trace), 3)
        self.assertEqual(sum(step[1] for step in trace), score)
        print(f'seed 42: game over after {len(trace)} placements, score={score}; identical replay', flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
