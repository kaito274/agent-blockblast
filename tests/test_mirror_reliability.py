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

    def test_tray_theme_change_does_not_create_phantom_pieces(self):
        import pygame

        surf = pygame.Surface((708, 1562))
        surf.fill((48, 48, 54))
        pygame.draw.rect(surf, (24, 24, 30), (52, 421, 604, 604))
        pygame.draw.rect(surf, (110, 105, 125), (0, 1110, 708, 250))
        pygame.draw.rect(surf, (240, 170, 80), (320, 1150, 66, 33))
        result = mirror.parse_mirror_surface(surf, mirror.MirrorWindow(1, 0, 0, 354, 781))
        self.assertEqual(result.shapes, (None, ((1, 1),), None))
        self.assertEqual(result.board, ((0,) * 8,) * 8)

    def test_textured_empty_cells_do_not_invert_checkerboard(self):
        import pygame

        surf = pygame.Surface((708, 1562))
        surf.fill((48, 48, 54))
        pygame.draw.rect(surf, (24, 24, 30), (52, 421, 604, 604))
        expected = tuple(tuple((r + c) % 2 for c in range(8)) for r in range(8))
        for r, row in enumerate(expected):
            for c, occupied in enumerate(row):
                x, y = int(52 + c * 75.5), int(421 + r * 75.5)
                if occupied:
                    pygame.draw.rect(surf, (95, 95, 105), (x + 3, y + 3, 69, 69))
                else:
                    pygame.draw.rect(surf, (72, 72, 82), (x + 3, y + 3, 69, 13))
        result = mirror.parse_mirror_surface(surf, mirror.MirrorWindow(1, 0, 0, 354, 781))
        self.assertEqual(result.board, expected)

    def test_low_tray_piece_is_not_truncated(self):
        import pygame

        surf = pygame.Surface((708, 1562))
        surf.fill((48, 48, 54))
        pygame.draw.rect(surf, (24, 24, 30), (52, 421, 604, 604))
        pygame.draw.rect(surf, (240, 170, 80), (337, 1206, 33, 99))
        pygame.draw.rect(surf, (230, 230, 230), (100, 1340, 508, 70))  # Ad below tray.
        result = mirror.parse_mirror_surface(surf, mirror.MirrorWindow(1, 0, 0, 354, 781))
        self.assertEqual(result.shapes, (None, ((1,), (1,), (1,)), None))
