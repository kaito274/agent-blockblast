import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from blockblast_rl.mirror import (
    DragCalibration, MirrorWindow, MoveVerification, ParsedMirrorState,
    parse_mirror_surface, verify_move_outcome,
)
from blockblast_rl.policy import LinearPolicy
from blockblast_rl.solver import SolverStep


@unittest.skipUnless(importlib.util.find_spec('pygame'), 'optional Pygame GUI dependency is not installed')
class MirrorVisionTests(unittest.TestCase):
    def test_parse_mirror_surface_reads_board_and_three_tray_shapes(self):
        import pygame

        w, h = 708, 1562
        surf = pygame.Surface((w, h))
        bg = (164, 120, 133)
        empty = (132, 88, 101)
        tile = (235, 220, 240)
        surf.fill(bg)

        # Draw 8x8 board at x=[52..655], y=[421..1023]
        x0, y0, size = 52, 421, 604
        cw = size / 8.0
        pygame.draw.rect(surf, empty, (x0, y0, size, size))
        expected_filled = {(3, 0), (3, 1), (3, 2), (5, 4), (7, 3), (7, 4)}
        for r, c in expected_filled:
            rect = (int(x0 + c * cw) + 4, int(y0 + r * cw) + 4, int(cw) - 8, int(cw) - 8)
            pygame.draw.rect(surf, tile, rect)
            # Simulate a dark center dot (like waffle/cracker themes) — must still parse as filled!
            pygame.draw.circle(surf, empty, (int(x0 + (c + 0.5) * cw), int(y0 + (r + 0.5) * cw)), 6)

        # Draw 3 tray pieces at mini_cell = 33 px
        mini = 33
        shapes_expected = (
            ((1, 1), (1, 1)),                  # 2x2 square in slot 1
            ((1, 0, 0), (1, 1, 1)),            # L-piece in slot 2
            ((1, 1, 1, 1, 1),),                # 1x5 bar in slot 3
        )
        origins = ((110, 1160), (305, 1165), (470, 1182))
        for shape, (ox, oy) in zip(shapes_expected, origins):
            for r, row in enumerate(shape):
                for c, bit in enumerate(row):
                    if bit:
                        pygame.draw.rect(surf, tile, (ox + c * mini + 2, oy + r * mini + 2, mini - 4, mini - 4))
                        pygame.draw.circle(surf, bg, (ox + c * mini + mini // 2, oy + r * mini + mini // 2), 4)

        win = MirrorWindow(window_id=1, x=0.0, y=214.0, width=354.0, height=781.0)
        parsed = parse_mirror_surface(surf, win)
        for r in range(8):
            for c in range(8):
                self.assertEqual(parsed.board[r][c], 1 if (r, c) in expected_filled else 0)
        self.assertEqual(parsed.shapes, shapes_expected)
        self.assertTrue(all(center is not None for center in parsed.slot_centers))

    def test_solver_gui_enforces_strict_step_order_for_mirror(self):
        import pygame
        from blockblast_rl.dashboard import DashboardApp, SIZE

        fake_win = MirrorWindow(1, 0.0, 214.0, 354.0, 781.0)
        fake_board = tuple(tuple(0 for _ in range(8)) for _ in range(8))
        fake_state = ParsedMirrorState(
            board=fake_board,
            shapes=(((1, 1),), ((1, 1),), None),
            slot_centers=((78.0, 810.0), (177.0, 810.0), None),
            board_rect_px=(52, 421, 655, 1023),
            scale_x=2.0,
            scale_y=2.0,
        )
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            models = Path(temp)
            LinearPolicy().save(models / 'pretrained.json', {'episodes': 1, 'training_moves': 10})
            with patch.dict(os.environ, {'SDL_VIDEODRIVER': 'dummy'}):
                pygame.display.init()
                pygame.font.init()
                try:
                    screen = pygame.display.set_mode(SIZE)
                    app = DashboardApp(screen, models_dir=models)
                    app.open_solver()
                    view = app.view
                    dummy_surf = pygame.Surface((708, 1562))
                    with (
                        patch('blockblast_rl.dashboard.find_mirror_window', return_value=fake_win),
                        patch('blockblast_rl.dashboard.capture_stable_state', return_value=(dummy_surf, fake_state)),
                        patch('blockblast_rl.dashboard.capture_window', return_value=dummy_surf),
                        patch('blockblast_rl.dashboard.parse_mirror_surface', return_value=fake_state),
                        patch('blockblast_rl.dashboard.focus_mirror_window'),
                    ):
                        self.assertTrue(view.capture_from_iphone(auto_solve=True))
                        self.assertEqual(view.mode, 'result')
                        self.assertEqual(view.mirror_step_index, 0)
                        self.assertEqual(view.mirror_step_states, ['pending', 'pending'])
                        # Failed Step 1 must NOT advance to Step 2
                        with patch('blockblast_rl.dashboard.execute_mirror_step',
                                   return_value=(False, dummy_surf, fake_state, 'missed', None)):
                            self.assertFalse(view.execute_next_mirror_step())
                            self.assertEqual(view.mirror_step_index, 0)
                            self.assertEqual(view.mirror_step_states, ['failed', 'pending'])
                        # Successful Step 1 with exact verification unlocks Step 2
                        exact = MoveVerification(True, 'exact', None, (), (), 'Exact match')
                        with patch('blockblast_rl.dashboard.execute_mirror_step',
                                   return_value=(True, dummy_surf, fake_state, 'Exact match', exact)):
                            self.assertTrue(view.execute_next_mirror_step())
                            self.assertEqual(view.mirror_step_index, 1)
                            self.assertEqual(view.mirror_step_states, ['done', 'pending'])
                            app.draw()
                        # Manual co-pilot Live Watch: user drags Step 2 themselves -> 2 stable captures verify it!
                        step2 = view.result.steps[1]
                        after_step2_board = tuple(
                            tuple(1 if (step2.board_after & (1 << (r * 8 + c))) else 0 for c in range(8))
                            for r in range(8)
                        )
                        after_step2_state = ParsedMirrorState(
                            board=after_step2_board,
                            shapes=(None, None, None),
                            slot_centers=(None, None, None),
                            board_rect_px=(52, 421, 655, 1023),
                            scale_x=2.0,
                            scale_y=2.0,
                        )
                        with patch('blockblast_rl.dashboard.parse_mirror_surface', return_value=after_step2_state):
                            # First capture sees change (debounces mid-drag), second confirms it!
                            view.poll_live_mirror()
                            self.assertEqual(view.mirror_step_index, 1)
                            view.poll_live_mirror()
                            self.assertEqual(view.mirror_step_index, 2)
                            self.assertEqual(view.mirror_step_states, ['done', 'done'])
                finally:
                    pygame.quit()

    def test_verify_move_outcome_distinguishes_exact_shift_and_vision_mismatch(self):
        before = [[0] * 8 for _ in range(8)]
        # Expected: 1x2 horizontal placed at (row=2, col=3..4)
        exp_mask = (1 << (2 * 8 + 3)) | (1 << (2 * 8 + 4))
        step = SolverStep(0, 2, 3, ((1, 1),), 0, exp_mask, exp_mask, 0, 0, 2)

        # 1. Exact match
        exact_board = [[1 if (r == 2 and c in (3, 4)) else 0 for c in range(8)] for r in range(8)]
        v1 = verify_move_outcome(before, exp_mask, exact_board, step)
        self.assertTrue(v1.matched)
        self.assertEqual(v1.kind, 'exact')

        # 2. Pure drag shift (+1 row, 0 col)
        shifted_board = [[1 if (r == 3 and c in (3, 4)) else 0 for c in range(8)] for r in range(8)]
        v2 = verify_move_outcome(before, exp_mask, shifted_board, step)
        self.assertFalse(v2.matched)
        self.assertEqual(v2.kind, 'shifted')
        self.assertEqual(v2.shift, (1, 0))

        # 3. Vision / tile capture mismatch (3 cells appeared instead of 2)
        wrong_board = [[1 if (r == 2 and c in (3, 4, 5)) else 0 for c in range(8)] for r in range(8)]
        v3 = verify_move_outcome(before, exp_mask, wrong_board, step)
        self.assertFalse(v3.matched)
        self.assertEqual(v3.kind, 'vision_mismatch')
        self.assertEqual(v3.extra_cells, ((2, 5),))

    def test_drag_calibration_persists_and_loads_bias_x(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            path = Path(temp) / 'cal.json'
            cal = DragCalibration(gain_x=1.28, gain_y=1.44, lift_y=-92.5, bias_x=6.5)
            cal.save(path)
            loaded = DragCalibration.load(path)
            self.assertAlmostEqual(loaded.gain_x, 1.28)
            self.assertAlmostEqual(loaded.gain_y, 1.44)
            self.assertAlmostEqual(loaded.lift_y, -92.5)
            self.assertAlmostEqual(loaded.bias_x, 6.5)

    def test_parse_mirror_surface_handles_85_percent_full_board(self):
        import pygame

        w, h = 708, 1562
        surf = pygame.Surface((w, h))
        bg = (48, 48, 54)
        empty = (24, 24, 30)
        tile = (210, 80, 75)
        surf.fill(bg)
        x0, y0, size = 52, 421, 604
        cw = size / 8.0
        pygame.draw.rect(surf, empty, (x0, y0, size, size))
        empty_cells = {(0, 0), (0, 1), (1, 0), (4, 4), (4, 5), (5, 4), (7, 6), (7, 7), (2, 7)}
        for r in range(8):
            for c in range(8):
                if (r, c) not in empty_cells:
                    pygame.draw.rect(surf, tile, (int(x0 + c * cw) + 3, int(y0 + r * cw) + 3, int(cw) - 6, int(cw) - 6))
        win = MirrorWindow(1, 0.0, 214.0, 354.0, 781.0)
        parsed = parse_mirror_surface(surf, win)
        for r in range(8):
            for c in range(8):
                self.assertEqual(parsed.board[r][c], 0 if (r, c) in empty_cells else 1)

    def test_parse_mirror_surface_detects_same_color_red_3x3_via_bevel_contrast(self):
        import pygame

        w, h = 708, 1562
        surf = pygame.Surface((w, h))
        bg = (168, 52, 34)           # Deep red theme background
        empty = (92, 42, 30)         # Dark reddish-brown board well
        red_body = (182, 54, 36)     # Almost identical hue/brightness to bg!
        red_hi = (232, 118, 92)      # Top/left 3D bevel highlight
        red_lo = (112, 24, 16)       # Bottom/right 3D bevel shadow
        surf.fill(bg)
        pygame.draw.rect(surf, empty, (52, 421, 604, 604))

        # Draw a red-on-red 3x3 square in Slot 2 (middle) with realistic 3D bevels
        mini = 33
        ox, oy = 305, 1148
        for r in range(3):
            for c in range(3):
                tx, ty = ox + c * mini, oy + r * mini
                pygame.draw.rect(surf, red_body, (tx, ty, mini - 1, mini - 1))
                pygame.draw.rect(surf, red_hi, (tx, ty, mini - 1, 5))
                pygame.draw.rect(surf, red_lo, (tx, ty + mini - 6, mini - 1, 5))

        win = MirrorWindow(1, 0.0, 214.0, 354.0, 781.0)
        parsed = parse_mirror_surface(surf, win)
        self.assertEqual(parsed.shapes[1], ((1, 1, 1), (1, 1, 1), (1, 1, 1)))


class DragCalibrationTests(unittest.TestCase):
    def test_load_defaults_for_non_object_json(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'cal.json'
            for payload in ('null', '[]', '42', '"invalid"', 'true'):
                with self.subTest(payload=payload):
                    path.write_text(payload, encoding='utf-8')
                    self.assertEqual(DragCalibration.load(path), DragCalibration())


if __name__ == '__main__':
    unittest.main()
