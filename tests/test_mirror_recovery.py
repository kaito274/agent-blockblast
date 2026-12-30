import unittest
from types import SimpleNamespace
from unittest.mock import patch

from blockblast_rl import dashboard as ui


class AutoMirrorRecoveryTests(unittest.TestCase):
    def test_accessibility_denial_stops_auto_without_recapturing(self):
        view = object.__new__(ui.SolverView)
        view.mode = 'result'
        view.result = SimpleNamespace(solvable=True, steps=[object()])
        view.mirror_step_index = 0
        view.mirror_step_states = ['pending']
        view.mirror_auto = True
        view.mirror_cooldown = 0
        view.mirror_recovering = False
        view.mirror_watch = False
        view.mirror_window = view.mirror_state = view.mirror_surf = object()
        view._mirror_tmp = SimpleNamespace(name='.')
        view.mirror_cal = object()

        with (patch.object(ui, 'is_escape_pressed', return_value=False),
              patch.object(ui, 'focus_mirror_window'),
              patch.object(ui, 'capture_stable_state', return_value=(view.mirror_surf, view.mirror_state)),
              patch.object(ui, 'execute_mirror_step', side_effect=PermissionError(
                  'macOS Accessibility permission is not granted.')) as execute,
              patch.object(view, 'capture_from_iphone', return_value=True) as recapture):
            view.tick(0)
            view.tick(5000)
            view.tick(5000)

        self.assertFalse(view.mirror_auto)
        self.assertFalse(view.mirror_recovering)
        self.assertEqual(view.mirror_step_states, ['failed'])
        self.assertIn('Accessibility', view.mirror_status)
        self.assertIn('System Settings', view.mirror_status[:112])
        recapture.assert_not_called()
        execute.assert_called_once()

    def test_unsolvable_result_buttons_stop_auto_before_returning_to_editor(self):
        for button in ('edit', 'clear'):
            with self.subTest(button=button):
                with (patch.object(ui, 'list_models', return_value=[]),
                      patch.object(ui.DragCalibration, 'load', return_value=ui.DragCalibration())):
                    view = ui.SolverView(SimpleNamespace(models_dir=None))
                self.addCleanup(view._mirror_tmp.cleanup)
                view.mode = 'result'
                view.result = SimpleNamespace(solvable=False, steps=[])
                view.mirror_auto = True
                view.mirror_recovering = True
                view.board[0][0] = view.figures[0][0][0] = 1
                event = ui.pygame.event.Event(
                    ui.pygame.MOUSEBUTTONUP, button=1, pos=view.cooked_buttons[button].center,
                )

                with (patch.object(ui, 'is_escape_pressed', return_value=False),
                      patch.object(view, 'capture_from_iphone', return_value=True) as recapture):
                    view.handle(event)
                    view.tick(5000)

                self.assertFalse(view.mirror_auto)
                recapture.assert_not_called()
                self.assertEqual(view.mode, 'edit')
                expected = int(button == 'edit')
                self.assertEqual(view.board[0][0], expected)
                self.assertEqual(view.figures[0][0][0], expected)

    def test_uncertain_drop_recaptures_without_executing_stale_plan(self):
        view = object.__new__(ui.SolverView)
        view.mode = 'result'
        old = SimpleNamespace(solvable=True, steps=[object()])
        view.result = old
        view.mirror_step_index = 0
        view.mirror_step_states = ['pending']
        view.mirror_auto = True
        view.mirror_cooldown = 0
        view.mirror_mismatch_streak = 0
        view.mirror_recovering = False
        view.mirror_window = view.mirror_state = view.mirror_surf = object()
        view._mirror_tmp = SimpleNamespace(name='.')
        view.mirror_cal = object()
        replacement = SimpleNamespace(solvable=True, steps=[object()])
        captures = []

        def recapture(**kwargs):
            captures.append(kwargs)
            if len(captures) == 1:
                return False
            view.result = replacement
            return True

        with (patch.object(ui, 'focus_mirror_window'),
              patch.object(ui, 'capture_stable_state', return_value=(view.mirror_surf, view.mirror_state)),
              patch.object(ui, 'is_escape_pressed', return_value=False),
              patch.object(ui, 'execute_mirror_step', return_value=(False, view.mirror_surf, view.mirror_state,
                           'UNCERTAIN: vision_mismatch', None)) as execute,
              patch.object(view, 'capture_from_iphone', side_effect=recapture)):
            view.tick(0)
            self.assertTrue(view.mirror_auto)
            view.tick(5000)
            self.assertTrue(view.mirror_auto)
            view.tick(5000)
            self.assertIs(view.result, replacement)
            self.assertEqual(len(captures), 2)
            self.assertEqual(execute.call_count, 1)
            view.tick(5000)
            self.assertIs(execute.call_args.args[3], replacement.steps[0])
            with patch.object(ui, 'is_escape_pressed', return_value=True):
                view.tick(1)
            self.assertFalse(view.mirror_auto)
