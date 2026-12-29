"""Test Flask's actual routes in-process; no listening socket is needed."""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / '.deps'), str(HERE.parents[1] / 'Block-Blast-App')]
import blockBlastApp as upstream


class HttpApiSmoke(unittest.TestCase):
    def setUp(self):
        self.client = upstream.app.test_client()
        upstream.game.reset()
        upstream.stateBefore = upstream.game.clone()
        upstream.checked = False
        upstream.pendingSaves = 0
        for values in upstream.episodeRecord.values():
            values.clear()

    def get_json(self, route, **kwargs):
        response = self.client.get(route, **kwargs)
        self.assertEqual(response.status_code, 200)
        return response.get_json()

    def test_reset_read_place_and_reject_overlap(self):
        baseline = self.get_json('/reset-game')
        self.assertEqual(baseline['gameBoardState'], [[0] * 8 for _ in range(8)])
        self.assertEqual(len(baseline['actions']), 3)
        self.assertEqual(self.get_json('/get-game-state'), baseline)
        upstream.game.actions = [36, 36, 36]
        upstream.stateBefore = upstream.game.clone()
        placed = self.get_json('/square-click', query_string={'row': 0, 'col': 0, 'selectedAction': 0})
        self.assertEqual(placed['gameBoardState'][0], [1, 1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(placed['actions'], [-1, 36, 36])
        self.assertEqual(placed['score'], 2)
        overlap = self.get_json('/square-click', query_string={'row': 0, 'col': 0, 'selectedAction': 1})
        self.assertEqual(overlap, placed)
        print('Flask: reset/read/place/reject work; placement score=2', flush=True)

    def test_game_over_is_reset_before_http_response(self):
        upstream.game.board = [[(r + c) % 2 for c in range(8)] for r in range(8)]
        upstream.game.board[0][:2] = [0, 0]
        upstream.game.actions = [36, 5, 5]
        upstream.stateBefore = upstream.game.clone()
        result = self.get_json('/square-click', query_string={'row': 0, 'col': 0, 'selectedAction': 0})
        self.assertEqual(result['score'], 0)
        self.assertEqual(result['gameBoardState'], [[0] * 8 for _ in range(8)])
        self.assertNotIn('terminated', result)
        self.assertTrue(all(upstream.episodeRecord['terminations']))
        self.assertEqual(len(upstream.episodeRecord['terminations']), 4)
        print('Flask limitation: game over resets state/score before replying', flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
