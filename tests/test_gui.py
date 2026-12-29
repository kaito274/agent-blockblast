import importlib.util
import os
import unittest
from unittest.mock import patch

from blockblast_rl.policy import LinearPolicy, play_episode


@unittest.skipUnless(importlib.util.find_spec('pygame'), 'optional Pygame GUI dependency is not installed')
class GuiTests(unittest.TestCase):
    def test_viewer_draws_and_controls_the_same_policy(self):
        import pygame
        from blockblast_rl.gui import SIZE, Viewer

        with patch.dict(os.environ, {'SDL_VIDEODRIVER': 'dummy'}):
            pygame.display.init()
            pygame.font.init()
            try:
                screen = pygame.display.set_mode(SIZE)
                viewer = Viewer(screen, LinearPolicy(), 101, 3, 0.2)
                viewer.draw()
                self.assertEqual(tuple(screen.get_at((0, 0)))[:3], (9, 20, 38))
                viewer.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
                self.assertTrue(viewer.paused)
                viewer.tick(1000)
                self.assertEqual(viewer.player.steps, 0)
                for _ in range(3):
                    viewer.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT))
                viewer.draw()
                self.assertEqual(viewer.player.result(), play_episode(LinearPolicy(), 101, 3))
                self.assertTrue(viewer.player.done)
                viewer.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n))
                self.assertEqual((viewer.seed, viewer.player.steps), (102, 0))
                viewer.tick(300)
                self.assertEqual(viewer.player.steps, 1)
                viewer.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=viewer.buttons['restart'].center))
                self.assertEqual((viewer.seed, viewer.player.steps), (102, 0))
                self.assertFalse(viewer.handle(pygame.event.Event(pygame.QUIT)))
            finally:
                pygame.quit()
