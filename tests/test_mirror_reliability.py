import unittest

from blockblast_rl import mirror


class MirrorReliabilityTests(unittest.TestCase):
    def test_wood_frame_and_shadow_are_not_board_cells(self):
        import pygame

        rows = ('11100100', '11110100', '11110100', '00000100',
                '00000100', '00010100', '00011100', '00000000')
        # The shifted playfields reach the scan's inclusive x=27 or x=647.
        for dx in (0, -9, 8):
            with self.subTest(dx=dx):
                surf = pygame.Surface((676, 1470))
                surf.fill((177, 131, 69))
                pygame.draw.rect(surf, (110, 72, 35), (27 + dx, 334, 622, 634))
                pygame.draw.rect(surf, (217, 167, 100), (28 + dx, 335, 620, 622))
                pygame.draw.rect(surf, (49, 22, 12), (36 + dx, 345, 604, 604))
                for r, row in enumerate(rows):
                    for c, value in enumerate(row):
                        color = (208, 117, 29) if value == '1' else (67, 37, 24)
                        pygame.draw.rect(surf, color, (39 + dx + 75 * c, 348 + 75 * r, 73, 73))
                pygame.draw.rect(surf, (157, 65, 192), (56, 1105, 165, 33))
                result = mirror.parse_mirror_surface(surf, mirror.MirrorWindow(1, 0, 0, 338, 735))
                self.assertEqual(result.board_rect_px, (36 + dx, 345, 639 + dx, 948))
                self.assertEqual(result.board, tuple(tuple(map(int, row)) for row in rows))
                self.assertEqual(result.shapes, (((1, 1, 1, 1, 1),), None, None))
