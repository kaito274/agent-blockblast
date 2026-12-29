"""Native training monitor for live board, decisions, and value weights."""
from collections import deque

from .environment import SHAPES
from .gui import BG, BOARD, CELL, GOLD, INK, MINT, MUTED, PALETTE, PANEL, blocks, draw_tile, pygame
from .policy import FEATURES_V2

SIZE = (1056, 676)
ROSE = '#ffa49b'
PITCH = 43
GRAPH_COUNT = 24
LABELS = dict(zip(FEATURES_V2, ('Bias', 'Board density', 'Density squared', 'Edges between filled and free',
                                'Open 2 × 2 areas', 'Open 3 × 3 areas', 'Open runs of four',
                                'Combo', 'Combo time left', 'Pieces left in tray',
                                'Isolated 1 × 1 holes', 'Near-full lines (6–7)')))


class TrainingWindow:
    def __init__(self, agent, delay, algorithm='td'):
        self.agent, self.delay, self.algorithm = agent, round(delay * 1000), algorithm
        self.frame = None
        self.active = self.paused = self.step_requested = self.saved = False
        self.scores = deque(maxlen=GRAPH_COUNT)
        self.run_min_score = None
        self.run_max_score = None
        self.board_colors = {}
        self.placed, self.cleared = set(), set()

    def __enter__(self):
        # Pygame CE display and event-loop setup: https://pyga.me/docs/#quick-start
        try:
            pygame.display.init()
            pygame.font.init()
            self.screen = pygame.display.set_mode(SIZE)
            pygame.display.set_caption('Block Blast — Live Training')
            self.fonts = {name: pygame.font.Font(None, size) for name, size in
                          (('title', 40), ('section', 29), ('body', 23), ('small', 19))}
            self.clock = pygame.time.Clock()
            self.buttons = {name: pygame.Rect(x, 572, w, 36) for name, x, w in
                            (('pause', 28, 134), ('step', 169, 91), ('slower', 267, 50), ('faster', 324, 50))}
            self.active = True
        except pygame.error as exc:
            pygame.quit()
            raise RuntimeError(f'Could not open the training window: {exc}') from exc
        return self

    def __exit__(self, *_):
        self.active = False
        pygame.quit()

    def update(self, frame):
        if self.frame is None or frame.episode != self.frame.episode:
            self.board_colors.clear()
        self.frame = frame
        action = frame.action
        self.piece_color = PALETTE[(frame.episode + action.slot * 2 + (frame.move - 1) // 3) % len(PALETTE)]
        self.placed = set(blocks(SHAPES[frame.before.pieces[action.slot]], action.row, action.col))
        for point in self.placed:
            self.board_colors[point] = self.piece_color
        current = frame.result.observation.board
        before = frame.before.board
        self.cleared = {(r, c) for r in range(8) for c in range(8)
                        if not current[r][c] and (before[r][c] or (r, c) in self.placed)}
        for point in self.cleared:
            self.board_colors.pop(point, None)
        if frame.episode_ended:
            score = frame.result.observation.score
            self.scores.append((frame.episode, score))
            self.run_min_score = score if self.run_min_score is None else min(self.run_min_score, score)
            self.run_max_score = score if self.run_max_score is None else max(self.run_max_score, score)

    def handle(self, event):
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            self.active = False
            pygame.display.quit()
            return
        if self.saved:
            return
        command = None
        if event.type == pygame.KEYDOWN:
            command = {pygame.K_SPACE: 'pause', pygame.K_RIGHT: 'step', pygame.K_DOWN: 'slower',
                       pygame.K_UP: 'faster'}.get(event.key)
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            command = next((key for key, rect in self.buttons.items() if rect.collidepoint(event.pos)), None)
        if command == 'pause':
            self.paused = not self.paused
        elif command == 'step':
            self.paused = self.step_requested = True
        elif command == 'slower':
            self.delay = min(5000, max(40, round(self.delay * 1.5)))
        elif command == 'faster':
            self.delay = max(0, round(self.delay / 1.5) if self.delay > 25 else 0)

    def _pump(self):
        for event in pygame.event.get():
            self.handle(event)
            if not self.active:
                return
        self.draw()
        pygame.display.flip()

    def show_move(self, frame):
        if not self.active:
            return  # Closing the viewer leaves the training run intact.
        self.update(frame)
        started = pygame.time.get_ticks()
        while self.active:
            self._pump()
            if self.step_requested:
                self.step_requested = False
                return
            if not self.paused and pygame.time.get_ticks() - started >= self.delay:
                return
            if self.active:
                self.clock.tick(60)

    def finish(self):
        self.saved = True
        while self.active:
            self._pump()
            if self.active:
                self.clock.tick(20)

    def text(self, value, x, y, style='body', color=INK, right=False):
        surface = self.fonts[style].render(value, True, color)
        self.screen.blit(surface, (x - surface.get_width() if right else x, y))

    def draw(self):
        self.screen.fill(BG)
        self.text('Block Blast / Live training', 28, 22, 'title')
        algo = (self.frame.algorithm if self.frame else self.algorithm).upper()
        self.text(f'AGENT  {self.agent[:32]}  ·  {algo}', 30, 65, 'small', MUTED)
        state = 'CHECKPOINT SAVED' if self.saved else 'PAUSED' if self.paused else 'TRAINING LIVE'
        self.text(state, 1027, 33, 'body', GOLD if self.paused and not self.saved else MINT, right=True)
        if self.frame:
            self.text(f'{self.frame.total_moves:,} total training moves', 1027, 66, 'small', MUTED, right=True)
        self.draw_game()
        self.draw_decision()
        self.draw_weights()
        self.draw_scores()

    def draw_game(self):
        frame = self.frame
        obs = frame.result.observation if frame else None
        self.text(f'Episode {frame.episode}  ·  Move {frame.move}' if frame else 'Waiting for the first move', 28, 99, 'section')
        self.text(f'Score {obs.score:,}' if obs else 'Score 0', 374, 102, 'body', GOLD, right=True)
        pygame.draw.rect(self.screen, BOARD, (23, 130, 356, 355), border_radius=12)
        for r in range(8):
            for c in range(8):
                cell = pygame.Rect(29 + c * PITCH, 136 + r * PITCH, PITCH - 2, PITCH - 2)
                point = r, c
                if obs and obs.board[r][c]:
                    draw_tile(self.screen, cell, self.board_colors.get(point, PALETTE[0]))
                else:
                    pygame.draw.rect(self.screen, CELL, cell, border_radius=5)
                if point in self.cleared or point in self.placed:
                    pygame.draw.rect(self.screen, GOLD if point in self.cleared else MINT, cell.inflate(-3, -3), 2, border_radius=4)
        for slot in range(3):
            card = pygame.Rect(28 + slot * 117, 499, 112, 58)
            pygame.draw.rect(self.screen, PANEL, card, border_radius=9)
            if not obs or obs.pieces[slot] == -1:
                continue
            shape = SHAPES[obs.pieces[slot]]
            next_move = frame.move + 1
            color = PALETTE[(frame.episode + slot * 2 + (next_move - 1) // 3) % len(PALETTE)]
            left = card.centerx - len(shape[0]) * 5
            top = card.centery - len(shape) * 5
            for r, c in blocks(shape):
                draw_tile(self.screen, pygame.Rect(left + c * 10, top + r * 10, 9, 9), color)
        for name, label in (('pause', 'Resume [Space]' if self.paused else 'Pause [Space]'), ('step', 'Step [Right]'),
                            ('slower', '-'), ('faster', '+')):
            button = self.buttons[name]
            pygame.draw.rect(self.screen, PANEL if self.saved else '#253c5e', button, border_radius=7)
            width = self.fonts['small'].size(label)[0]
            self.text(label, button.centerx - width // 2, button.y + 10, 'small', MUTED if self.saved else INK)
        footer = 'Training saved. Close to exit.' if self.saved else f'{self.delay / 1000:.2f} s/move  ·  Close to train headless'
        self.text(footer, 28, 622, 'small', MUTED)

    def panel(self, y, height):
        pygame.draw.rect(self.screen, PANEL, (400, y, 630, height), border_radius=12)

    def error_text(self, frame):
        label = 'SARSA' if frame.algorithm == 'sarsa' else 'TD'
        errors = ' / '.join(f'{error:+.1f}' for error in frame.td_errors)
        return f'{label} error (target − prediction): {errors} pts' if errors else f'{label} update: waiting for a previous move'

    def draw_decision(self):
        self.panel(95, 129)
        self.text('Last decision', 420, 109, 'section')
        f = self.frame
        if f is None:
            return
        mode = 'EXPLORE  ·  random legal move' if f.explored else 'EXPLOIT  ·  best estimated move'
        self.text(mode, 1010, 113, 'small', GOLD if f.explored else MINT, right=True)
        a = f.action
        self.text(f'Slot {a.slot + 1} to row {a.row + 1}, column {a.col + 1}  ·  {f.legal_count} legal moves  ·  exploration {f.epsilon:.0%}', 420, 143, 'body')
        self.text(f'Reward {f.result.reward:+,} points  ·  Estimated future {f.future_points:+.1f} points before update', 420, 170, 'body', GOLD)
        self.text(self.error_text(f), 420, 198, 'small', MUTED)

    def draw_weights(self):
        self.panel(234, 286)
        self.text('Value model weights', 420, 247, 'section')
        self.text('FEATURE', 420, 281, 'small', MUTED)
        self.text('WEIGHT', 808, 281, 'small', MUTED, right=True)
        self.text('CHANGE THIS MOVE', 1010, 281, 'small', MUTED, right=True)
        if self.frame is None:
            return
        peak = max(abs(change) for change in self.frame.weight_changes)
        names = self.frame.feature_names
        step = 17 if len(names) > 10 else 20
        top = 302 if len(names) > 10 else 305
        for i, (feature, weight, change) in enumerate(zip(names, self.frame.weights, self.frame.weight_changes)):
            y = top + step * i
            if i % 2 == 0:
                pygame.draw.rect(self.screen, '#12243e', (414, y - 2, 601, step - 1), border_radius=3)
            self.text(LABELS.get(feature, feature), 420, y, 'small')
            self.text(f'{weight:+.5f}', 808, y, 'small', right=True)
            sign_color = MINT if change > 0 else ROSE if change < 0 else MUTED
            if peak and change:
                length = max(1, round(abs(change) / peak * 33))
                x = 872 if change > 0 else 872 - length
                pygame.draw.rect(self.screen, sign_color, (x, y + 4, length, 7), border_radius=2)
            self.text(f'{change:+.4g}' if change else '-', 1010, y, 'small', sign_color, right=True)

    def draw_scores(self):
        self.panel(530, 125)
        self.text('Episode score', 420, 542, 'section')
        if not self.scores:
            self.text('A point is added at the end of each episode.', 420, 582, 'body', MUTED)
            return
        self.text(f'Min {self.run_min_score:,}  ·  Max {self.run_max_score:,}',
                  1008, 547, 'small', GOLD, right=True)
        values = list(self.scores)
        top = max(1, max(score for _, score in values))
        left, right, y0, y1 = 480, 1008, 576, 625
        self.text(f'{top:,}', left - 8, y0 - 5, 'small', MUTED, right=True)
        self.text('0', left - 8, y1 - 9, 'small', MUTED, right=True)
        pygame.draw.line(self.screen, '#4c6280', (left, y1), (right, y1))
        points = [(round(left + (right - left) * i / max(1, len(values) - 1)),
                   round(y1 - (y1 - y0) * score / top)) for i, (_, score) in enumerate(values)]
        if len(points) > 1:
            pygame.draw.lines(self.screen, MINT, False, points, 2)
        pygame.draw.circle(self.screen, GOLD, points[-1], 4)
        self.text(f'Episode {values[0][0]}', left, 634, 'small', MUTED)
        self.text(f'Last {values[-1][1]:,}  ·  Mean {sum(score for _, score in values) / len(values):,.0f}',
                  right, 634, 'small', MUTED, right=True)
