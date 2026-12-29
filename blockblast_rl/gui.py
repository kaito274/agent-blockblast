"""Native Pygame window for watching a trained agent play the actual engine."""
from os import environ

environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import pygame

from .environment import SHAPES
from .policy import EpisodePlayer

SIZE = (730, 590)
BG, PANEL, BOARD, CELL = '#091426', '#162b48', '#101e35', '#253657'
INK, MUTED, GOLD, MINT = '#f5f8ff', '#a9bdd9', '#ffd775', '#9defd4'
PALETTE = ('#9c77ec', '#ff9553', '#52cfa2', '#64a0ff', '#f4c957', '#ed779b', '#49c8df')
ORIGIN, PITCH = (28, 100), 46


def blocks(shape, row=0, col=0):
    return [(row + y, col + x) for y, line in enumerate(shape) for x, bit in enumerate(line) if bit]


def draw_tile(screen, rect, color):
    tone = pygame.Color(color)
    pygame.draw.rect(screen, tone.lerp('black', 0.30), rect, border_radius=5)
    pygame.draw.rect(screen, tone.lerp('white', 0.38), rect.inflate(-2, -2), border_radius=4)
    pygame.draw.rect(screen, tone, rect.inflate(-8, -8).move(0, -1), border_radius=3)


class Viewer:
    def __init__(self, screen, policy, seed, max_steps, delay, label='Pretrained agent', tray_search=False):
        self.screen, self.policy, self.max_steps, self.tray_search = screen, policy, max_steps, tray_search
        self.interval = max(60, round(delay * 1000))
        self.label = label
        self.fonts = {name: pygame.font.Font(None, px) for name, px in
                      (('title', 46), ('score', 68), ('body', 23), ('small', 19))}
        self.buttons = {key: pygame.Rect(433, y, 262, 43) for key, y in
                        (('pause', 365), ('step', 416), ('restart', 467), ('next', 518))}
        self.reset(seed)

    def reset(self, seed):
        self.seed = seed
        self.player = EpisodePlayer(self.policy, seed, self.max_steps, tray_search=self.tray_search)
        self.colors = {}
        self.tray_number = 0
        self.last_action = None
        self.reward = 0
        self.paused = False
        self.elapsed = 0
        self.pending = self.player.choose()

    def color(self, slot):
        return PALETTE[(self.tray_number + slot * 2) % len(PALETTE)]

    def step(self):
        if self.pending is None:
            return
        action = self.pending
        obs = self.player.observation
        covered = blocks(SHAPES[obs.pieces[action.slot]], action.row, action.col)
        for point in covered:
            self.colors[point] = self.color(action.slot)
        outcome = self.player.step(action)
        self.colors = {point: color for point, color in self.colors.items()
                       if outcome.observation.board[point[0]][point[1]]}
        if -1 not in outcome.observation.pieces:
            self.tray_number += 1
        self.last_action, self.reward = action, outcome.reward
        self.elapsed = 0
        self.pending = None if self.player.done else self.player.choose()

    def tick(self, elapsed):
        if not self.paused and self.pending is not None:
            self.elapsed += elapsed
            if self.elapsed >= self.interval:
                self.step()

    def handle(self, event):
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            return False
        command = None
        if event.type == pygame.KEYDOWN:
            command = {pygame.K_SPACE: 'pause', pygame.K_RIGHT: 'step', pygame.K_r: 'restart', pygame.K_n: 'next'}.get(event.key)
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            command = next((key for key, rect in self.buttons.items() if rect.collidepoint(event.pos)), None)
        if command == 'pause' and not self.player.done:
            self.paused = not self.paused
        elif command == 'step':
            if not self.player.done:
                self.paused = True
                self.step()
        elif command == 'restart':
            self.reset(self.seed)
        elif command == 'next':
            self.reset(self.seed + 1)
        return True

    def text(self, text, where, style='body', color=INK):
        self.screen.blit(self.fonts[style].render(text, True, color), where)

    def tile(self, rect, color):
        draw_tile(self.screen, rect, color)

    def draw(self):
        obs = self.player.observation
        self.screen.fill(BG)
        self.text('Block Blast', (29, 23), 'title')
        self.text('AGENT PLAYBACK  /  LOCAL EDITION', (31, 68), 'small', MUTED)
        pygame.draw.rect(self.screen, BOARD, (22, 94, 379, 379), border_radius=12)
        preview = set()
        if self.pending is not None:
            a = self.pending
            preview = set(blocks(SHAPES[obs.pieces[a.slot]], a.row, a.col))
        for row, line in enumerate(obs.board):
            for col, filled in enumerate(line):
                rect = pygame.Rect(ORIGIN[0] + PITCH * col, ORIGIN[1] + PITCH * row, PITCH - 2, PITCH - 2)
                if filled:
                    self.tile(rect, self.colors[(row, col)])
                else:
                    pygame.draw.rect(self.screen, CELL, rect, border_radius=5)
                if (row, col) in preview:
                    pygame.draw.rect(self.screen, self.color(self.pending.slot), rect.inflate(-3, -3), 2, border_radius=5)
        for slot, piece in enumerate(obs.pieces):
            card = pygame.Rect(26 + slot * 126, 488, 120, 72)
            pygame.draw.rect(self.screen, PANEL, card, border_radius=10)
            if piece == -1:
                continue
            if self.pending and self.pending.slot == slot:
                pygame.draw.rect(self.screen, MINT, card, 2, border_radius=10)
            shape = SHAPES[piece]
            size = 11
            left = card.centerx - (len(shape[0]) * size) // 2
            top = card.centery - (len(shape) * size) // 2
            for row, col in blocks(shape):
                self.tile(pygame.Rect(left + col * size, top + row * size, size - 1, size - 1), self.color(slot))
        self.draw_sidebar(obs)

    def draw_sidebar(self, obs):
        pygame.draw.rect(self.screen, PANEL, (415, 95, 298, 474), border_radius=16)
        if self.player.done:
            status = 'GAME OVER' if self.player.terminated else 'MOVE CAP REACHED'
        else:
            status = 'PAUSED' if self.paused else 'AUTOPLAY'
        self.text(status, (435, 115), 'small', MINT)
        self.text('SCORE', (435, 148), 'small', MUTED)
        self.text(f'{obs.score:,}', (431, 166), 'score', GOLD)
        self.text(f'Move {self.player.steps}  |  Combo {obs.combo}', (435, 228))
        move_text = f'Last move: +{self.reward}' if self.last_action else 'Outline marks the next move.'
        self.text(move_text, (435, 260), 'body', MUTED)
        self.text(f'Seed {self.seed}', (435, 292), 'small', MUTED)
        self.text(self.label[:32], (435, 316), 'small', MUTED)
        captions = {'pause': 'Resume  [Space]' if self.paused else 'Pause  [Space]',
                    'step': 'Step  [Right]', 'restart': 'Restart  [R]', 'next': 'Next seed  [N]'}
        for key, rect in self.buttons.items():
            enabled = not self.player.done or key in ('restart', 'next')
            pygame.draw.rect(self.screen, '#253c5e' if enabled else '#1c304d', rect, border_radius=8)
            self.text(captions[key], (rect.x + 13, rect.y + 12), 'body', INK if enabled else MUTED)


def run(policy, seed, max_steps, delay, label, tray_search=False):
    # Window setup and event pumping follow https://pyga.me/docs/#quick-start.
    try:
        pygame.display.init()
        pygame.font.init()
        screen = pygame.display.set_mode(SIZE)
        pygame.display.set_caption('Block Blast — Agent Playback')
        viewer = Viewer(screen, policy, seed, max_steps, delay, label, tray_search=tray_search)
        clock = pygame.time.Clock()
        print(f'Block Blast window opened ({pygame.display.get_driver()}).', flush=True)
        while True:
            elapsed = clock.tick(60)
            if not all(viewer.handle(event) for event in pygame.event.get()):
                break
            viewer.tick(elapsed)
            viewer.draw()
            pygame.display.flip()
    except pygame.error as exc:
        raise RuntimeError(f'Could not open or run the Pygame window: {exc}') from exc
    finally:
        pygame.quit()
