import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from blockblast_rl.policy import LinearPolicy
from blockblast_rl.solver import crop_shape, solve_board


class SolverAlgorithmTests(unittest.TestCase):
    def test_solves_six_by_six_center_puzzle_with_line_clears(self):
        # Exact board from the reference example: rows 1..6, cols 1..6 filled.
        board = [[1 if (1 <= r <= 6 and 1 <= c <= 6) else 0 for c in range(8)] for r in range(8)]
        fig1 = [[1, 1, 1]]                       # 1x3 horizontal
        fig2 = [[1], [1], [1], [1], [1]]         # 5x1 vertical
        fig3 = [[1, 1], [1, 0]]                  # L-triomino
        shapes = [crop_shape(fig1), crop_shape(fig2), crop_shape(fig3)]
        res = solve_board(board, shapes)
        self.assertTrue(res.solvable)
        self.assertEqual(len(res.steps), 3)
        self.assertGreaterEqual(res.total_lines, 2)
        self.assertGreater(res.fit_count, 30)
        # Step boards chain cleanly
        self.assertEqual(res.steps[0].board_after, res.steps[1].board_before)
        self.assertEqual(res.steps[1].board_after, res.steps[2].board_before)
        self.assertEqual(res.steps[2].board_after, res.final_board)

    def test_unsolvable_board_reports_not_solvable(self):
        # Full checkerboard: no 2x2 or 3x3 piece can fit.
        board = [[(r + c) % 2 for c in range(8)] for r in range(8)]
        shapes = [((1, 1), (1, 1))]
        res = solve_board(board, shapes)
        self.assertFalse(res.solvable)
        self.assertEqual(res.steps, ())

    def test_crop_shape_handles_offset_and_empty(self):
        self.assertIsNone(crop_shape([[0] * 5 for _ in range(5)]))
        grid = [[0] * 5 for _ in range(5)]
        grid[3][2] = 1
        grid[3][3] = 1
        grid[4][2] = 1
        self.assertEqual(crop_shape(grid), ((1, 1), (1, 0)))


@unittest.skipUnless(importlib.util.find_spec('pygame'), 'optional Pygame GUI dependency is not installed')
class SolverGuiTests(unittest.TestCase):
    def test_solver_view_edit_solve_next_turn_and_cooked(self):
        import pygame
        from blockblast_rl.dashboard import DashboardApp, SIZE, SolverView, draw_text

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            models = Path(temp)
            LinearPolicy().save(models / 'pretrained.json', {'episodes': 5, 'training_moves': 50})
            with patch.dict(os.environ, {'SDL_VIDEODRIVER': 'dummy'}):
                pygame.display.init()
                pygame.font.init()
                try:
                    screen = pygame.display.set_mode(SIZE)
                    app = DashboardApp(screen, models_dir=models)
                    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_4))
                    self.assertIsInstance(app.view, SolverView)
                    view = app.view
                    # Paint a row with 6 cells and a 1x2 figure -> clears 1 line
                    for c in range(6):
                        view.board[0][c] = 1
                    view.board[7][7] = 1  # An unrelated cell survives the clear.
                    view.figures[0][0][0] = 1
                    view.figures[0][0][1] = 1
                    app.draw()
                    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
                    self.assertEqual(view.mode, 'result')
                    self.assertTrue(view.result.solvable)
                    self.assertEqual(view.result.total_lines, 1)
                    with patch('blockblast_rl.dashboard.draw_text', wraps=draw_text) as draw:
                        app.draw()
                    self.assertIn('Agent: pretrained  (TD · v1)', [call.args[2] for call in draw.call_args_list])
                    # Next turn carries final cleared board into editor and clears figures
                    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
                    self.assertEqual(view.mode, 'edit')
                    self.assertEqual(sum(sum(r) for r in view.board), 1)
                    self.assertEqual(view.board[7][7], 1)
                    self.assertEqual(sum(sum(r) for r in view.figures[0]), 0)
                    view.model_index = len(view.models)
                    view.figures[0][0][0] = 1
                    view.run_solve()
                    self.assertEqual(view.result_model_label, 'Built-in safety heuristic')
                    with patch('blockblast_rl.dashboard.draw_text', wraps=draw_text) as draw:
                        app.draw()
                    self.assertIn('Built-in safety heuristic', [call.args[2] for call in draw.call_args_list])
                    # Unsolvable ("You are cooked!") draws cleanly
                    view.board = [[1] * 8 for _ in range(8)]
                    view.figures[0][0][0] = 1
                    view.run_solve()
                    self.assertFalse(view.result.solvable)
                    app.draw()
                    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_KP_ENTER))
                    self.assertEqual(view.mode, 'result')
                    self.assertFalse(view.result.solvable)
                finally:
                    pygame.quit()


if __name__ == '__main__':
    unittest.main()
