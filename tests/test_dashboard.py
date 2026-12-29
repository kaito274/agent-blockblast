import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from blockblast_rl import __main__ as cli
from blockblast_rl.policy import LinearPolicy


class DashboardCliTests(unittest.TestCase):
    def test_play_can_explicitly_disable_the_limit(self):
        args = cli.command_parser().parse_args(['play', '--no-move-limit'])
        self.assertIsNone(args.max_steps)
        self.assertEqual(cli.command_parser().parse_args(['evaluate']).max_steps, 300)

    def test_default_and_gui_subcommand_launch_dashboard(self):
        called = []
        with patch.object(cli, 'load_dashboard', return_value=called.append):
            cli.main([])
            cli.main(['gui'])
        self.assertEqual(called, [cli.MODELS_DIR, cli.MODELS_DIR])


@unittest.skipUnless(importlib.util.find_spec('pygame'), 'optional Pygame GUI dependency is not installed')
class DashboardGuiTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.tempdir.cleanup)
        self.models = Path(self.tempdir.name)
        LinearPolicy().save(self.models / 'pretrained.json', {'episodes': 10, 'training_moves': 100})

    def _run_with_dummy_display(self, fn):
        import pygame
        from blockblast_rl.dashboard import DashboardApp, SIZE

        with patch.dict(os.environ, {'SDL_VIDEODRIVER': 'dummy'}):
            pygame.display.init()
            pygame.font.init()
            try:
                screen = pygame.display.set_mode(SIZE)
                app = DashboardApp(screen, models_dir=self.models)
                fn(app, pygame)
            finally:
                pygame.quit()

    def test_menu_navigation_and_human_play(self):
        from blockblast_rl.dashboard import HumanPlayView, MenuView, ModelSelectView, TrainSetupView

        def check(app, pygame):
            self.assertIsInstance(app.view, MenuView)
            app.tick(16)
            app.draw()
            # 1 -> Human Play
            app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_1))
            self.assertIsInstance(app.view, HumanPlayView)
            app.tick(16)
            app.draw()
            legal_action = next(iter(app.view.legal))
            self.assertTrue(app.view.try_place(legal_action.slot, legal_action.row, legal_action.col))
            self.assertEqual(app.view.moves, 1)
            self.assertGreater(app.view.obs.score, 0)
            self.assertEqual(app.view.best_score, app.view.obs.score)
            # Test drag-and-drop from tray onto board center
            slot = app.view.selected_slot
            start = app.view.tray_rects[slot].center
            drop = (app.view.ORIGIN[0] + 4 * app.view.PITCH, app.view.ORIGIN[1] + 4 * app.view.PITCH)
            app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=start))
            app.handle(pygame.event.Event(pygame.MOUSEMOTION, pos=drop))
            self.assertEqual(app.view.dragging_slot, slot)
            self.assertTrue(app.view.drag_moved)
            app.draw()
            app.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=drop))
            self.assertIsNone(app.view.dragging_slot)
            self.assertEqual(app.view.moves, 2)
            app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r))
            self.assertEqual(app.view.moves, 0)
            self.assertGreater(app.view.best_score, 0)
            app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n))
            self.assertEqual(app.view.seed, 102)
            # Esc -> Menu
            app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
            self.assertIsInstance(app.view, MenuView)
            # 2 -> Train Setup
            app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_2))
            self.assertIsInstance(app.view, TrainSetupView)
            app.draw()
            app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
            # 3 -> Model Select
            app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_3))
            self.assertIsInstance(app.view, ModelSelectView)
            app.draw()
            app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
            # Esc from Menu quits
            self.assertFalse(app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)))

        self._run_with_dummy_display(check)

    def test_playback_move_limit_toggle(self):
        def check(app, pygame):
            app.open_model_select()
            setup = app.view
            setup.fields['max_steps'].value = '1'

            def click(rect):
                app.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=rect.center))

            click(setup.limit_button)
            setup.draw(app.screen, app.fonts)
            click(setup.buttons['watch'])
            unlimited = app.view
            self.assertIsNone(unlimited.max_steps)
            while not unlimited.player.done:
                unlimited.step()
            self.assertTrue(unlimited.player.terminated)
            self.assertGreater(unlimited.player.steps, 1)

            app.view = setup
            click(setup.limit_button)
            click(setup.buttons['watch'])
            limited = app.view
            limited.step()
            self.assertEqual(limited.player.steps, 1)
            self.assertTrue(limited.player.done)
            self.assertFalse(limited.player.terminated)

        self._run_with_dummy_display(check)

    def test_train_setup_advanced_options_live_training_and_watch(self):
        from blockblast_rl.dashboard import AIPlayView, LiveTrainingView, TrainSetupView

        def check(app, pygame):
            app.open_train_setup()
            setup = app.view
            self.assertIsInstance(setup, TrainSetupView)
            # Defaults are pre-filled
            self.assertEqual(setup.advanced_fields['alpha'].value, '0.035')
            self.assertEqual(setup.advanced_fields['alpha_count_c'].value, '0')
            self.assertEqual(setup.advanced_fields['gamma'].value, '0.95')
            self.assertEqual(setup.advanced_fields['reward_scale'].value, '30')
            # Protect pretrained
            setup.normal_fields['agent'].value = 'pretrained'
            with self.assertRaises(ValueError):
                setup.build_trainer_config()
            # Configure SARSA + custom advanced hyperparameters
            setup.show_advanced = True
            setup.normal_fields['agent'].value = 'gui-sarsa'
            setup.normal_fields['budget'].value = '1'
            setup.normal_fields['viz_delay'].value = '0'
            setup.algorithm = 'sarsa'
            setup.advanced_fields['alpha_count_c'].value = '5'
            setup.advanced_fields['reward_scale'].value = '25'
            setup.advanced_fields['max_steps'].value = '4'
            setup.draw(app.screen, app.fonts)
            app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
            live = app.view
            self.assertIsInstance(live, LiveTrainingView)
            # Run to completion via ticks
            for _ in range(10):
                live.tick(100)
                live.draw(app.screen, app.fonts)
                if live.saved:
                    break
            self.assertTrue(live.saved)
            self.assertTrue(live.error_text(live.frame).startswith('SARSA error'))
            final_score = live.frame.result.observation.score
            self.assertEqual((live.run_min_score, live.run_max_score), (final_score, final_score))
            saved = json.loads((self.models / 'gui-sarsa.json').read_text())
            self.assertEqual(saved['metadata']['algorithm'], 'sarsa')
            self.assertEqual(saved['metadata']['alpha_count_c'], 5.0)
            self.assertEqual(saved['metadata']['reward_scale'], 25.0)
            # Click Watch Agent Play -> AIPlayView
            app.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=live.done_buttons['watch'].center))
            self.assertIsInstance(app.view, AIPlayView)
            app.draw()
            app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT))
            self.assertEqual(app.view.player.steps, 1)

        self._run_with_dummy_display(check)


if __name__ == '__main__':
    unittest.main()
