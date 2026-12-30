"""Unified native Pygame dashboard for Human Play, RL Training, and Model Playback."""
from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import re
import tempfile

from .environment import Action, Environment, SHAPES
from .gui import BG, BOARD, CELL, GOLD, INK, MINT, MUTED, PALETTE, PANEL, blocks, draw_tile, pygame
from .mirror import (
    DragCalibration, capture_stable_state, capture_window, execute_mirror_step, find_mirror_window,
    focus_mirror_window, is_escape_pressed, parse_mirror_surface,
)
from .policy import EpisodePlayer, FEATURES, LinearPolicy, REWARD_SCALE
from .solver import crop_shape, solve_board
from .training import Trainer
from .training_gui import GRAPH_COUNT, LABELS, ROSE

SIZE = (1056, 676)
BTN = '#253c5e'
BTN_HOVER = '#314e7a'
BTN_ACTIVE = '#1f5a63'
BTN_DISABLED = '#1a2c47'
INPUT_BG = '#0d1b31'
INPUT_FOCUS = '#173052'
BORDER = '#385178'
DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[1] / 'models'


@dataclass(frozen=True)
class ModelInfo:
    name: str
    path: Path
    algorithm: str
    feature_set: str
    episodes: int
    moves: int
    gamma: float


def list_models(models_dir=DEFAULT_MODELS_DIR):
    """Return sorted metadata summaries for valid checkpoints in models_dir."""
    directory = Path(models_dir)
    if not directory.exists():
        return []
    found = []
    for path in sorted(directory.glob('*.json')):
        try:
            policy, meta = LinearPolicy.read_checkpoint(path)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        found.append(ModelInfo(
            name=path.stem,
            path=path,
            algorithm=str(meta.get('algorithm', 'td')),
            feature_set=policy.feature_set,
            episodes=int(meta.get('episodes', 0)),
            moves=int(meta.get('training_moves', 0)),
            gamma=policy.gamma,
        ))
    return found


def valid_agent_name(text):
    return bool(re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', text))


def draw_text(screen, font, value, x, y, color=INK, right=False, center=False):
    surface = font.render(str(value), True, color)
    if right:
        x -= surface.get_width()
    elif center:
        x -= surface.get_width() // 2
    screen.blit(surface, (x, y))


def draw_button(screen, font, rect, label, *, active=False, accent=False, disabled=False, hover=False):
    if disabled:
        fill, border_color, fg = BTN_DISABLED, None, MUTED
    elif accent:
        fill, border_color, fg = ('#2c7a6b' if hover else '#226558'), MINT, INK
    elif active:
        fill, border_color, fg = BTN_ACTIVE, MINT, INK
    else:
        fill, border_color, fg = (BTN_HOVER if hover else BTN), (BORDER if hover else None), INK
    pygame.draw.rect(screen, fill, rect, border_radius=8)
    if border_color:
        pygame.draw.rect(screen, border_color, rect, 2, border_radius=8)
    surface = font.render(label, True, fg)
    screen.blit(surface, (rect.centerx - surface.get_width() // 2, rect.centery - surface.get_height() // 2))


class TextField:
    """Minimal clickable text input field for Pygame forms."""
    def __init__(self, label, value, rect, *, allowed=None, max_len=32):
        self.label = label
        self.value = str(value)
        self.default = str(value)
        self.rect = pygame.Rect(rect)
        self.allowed = allowed
        self.max_len = max_len
        self.focused = False

    def reset(self):
        self.value = self.default

    def handle_key(self, event):
        if event.key == pygame.K_BACKSPACE:
            self.value = self.value[:-1]
            return True
        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.focused = False
            return True
        ch = event.unicode
        if ch and ch.isprintable() and len(self.value) < self.max_len:
            if self.allowed is None or ch in self.allowed:
                self.value += ch
                return True
        return False

    def draw(self, screen, fonts):
        draw_text(screen, fonts['small'], self.label, self.rect.x, self.rect.y - 20, MUTED)
        pygame.draw.rect(screen, INPUT_FOCUS if self.focused else INPUT_BG, self.rect, border_radius=6)
        pygame.draw.rect(screen, MINT if self.focused else BORDER, self.rect, 2 if self.focused else 1, border_radius=6)
        shown = self.value + ('|' if self.focused else '')
        draw_text(screen, fonts['body'], shown, self.rect.x + 10, self.rect.y + 8, INK)


class MenuView:
    def __init__(self, app):
        self.app = app
        self.cards = (
            ('human', '1', 'Human Play',
             'Play Block Blast yourself with mouse placement, live ghost previews, and combo scoring.',
             pygame.Rect(56, 152, 460, 198), MINT),
            ('train_setup', '2', 'Train Model',
             'Configure TD or SARSA, normal & advanced hyperparameters, and watch weights learn live.',
             pygame.Rect(540, 152, 460, 198), GOLD),
            ('model_select', '3', 'Use Existing Model',
             'Pick any saved checkpoint from models/ and watch it play with step and speed controls.',
             pygame.Rect(56, 372, 460, 198), '#64a0ff'),
            ('solver', '4', 'Board Solver',
             'Draw a custom board and 3 figures to get step-by-step optimal & safe placement advice.',
             pygame.Rect(540, 372, 460, 198), '#ff9553'),
        )

    def _wrap(self, font, text, max_width):
        words, lines, current = text.split(), [], ''
        for word in words:
            candidate = f'{current} {word}'.strip()
            if font.size(candidate)[0] <= max_width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines

    def handle(self, event):
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return False
            if event.key == pygame.K_1:
                self.app.open_human()
            elif event.key == pygame.K_2:
                self.app.open_train_setup()
            elif event.key == pygame.K_3:
                self.app.open_model_select()
            elif event.key == pygame.K_4:
                self.app.open_solver()
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            for key, _, _, _, rect, _ in self.cards:
                if rect.collidepoint(event.pos):
                    if key == 'human':
                        self.app.open_human()
                    elif key == 'train_setup':
                        self.app.open_train_setup()
                    elif key == 'model_select':
                        self.app.open_model_select()
                    elif key == 'solver':
                        self.app.open_solver()
                    break
        return True

    def tick(self, elapsed):
        pass

    def draw(self, screen, fonts):
        screen.fill(BG)
        draw_text(screen, fonts['hero'], 'Block Blast', SIZE[0] // 2, 34, INK, center=True)
        draw_text(screen, fonts['small'], 'RL STUDIO  ·  PLAY, TRAIN, WATCH & SOLVE IN ONE DASHBOARD',
                  SIZE[0] // 2, 92, MUTED, center=True)
        mouse = pygame.mouse.get_pos()
        for _, hotkey, title, desc, rect, accent in self.cards:
            hovered = rect.collidepoint(mouse)
            pygame.draw.rect(screen, '#1d375c' if hovered else PANEL, rect, border_radius=16)
            pygame.draw.rect(screen, accent if hovered else BORDER, rect, 2 if hovered else 1, border_radius=16)
            badge = pygame.Rect(rect.x + 22, rect.y + 20, 36, 36)
            pygame.draw.rect(screen, BOARD, badge, border_radius=10)
            pygame.draw.rect(screen, accent, badge, 2, border_radius=10)
            draw_text(screen, fonts['section'], hotkey, badge.centerx, badge.y + 6, accent, center=True)
            draw_text(screen, fonts['section'], title, rect.x + 70, rect.y + 26, INK)
            for idx, line in enumerate(self._wrap(fonts['body'], desc, rect.width - 44)):
                draw_text(screen, fonts['body'], line, rect.x + 22, rect.y + 74 + idx * 26, MUTED)
            cta = pygame.Rect(rect.x + 22, rect.bottom - 52, 132, 36)
            draw_button(screen, fonts['small'], cta, 'Open', accent=hovered, hover=hovered)
        models = list_models(self.app.models_dir)
        draw_text(screen, fonts['small'],
                  f'{len(models)} saved checkpoint(s) in {self.app.models_dir.name}/  ·  Press 1–4 or click a card  ·  Esc to quit',
                  SIZE[0] // 2, 608, MUTED, center=True)


class HumanPlayView:
    CARD_RECT = pygame.Rect(188, 84, 680, 574)
    ORIGIN = (344, 144)
    PITCH = 46

    def __init__(self, app, seed=101):
        self.app = app
        self.best_score = 0
        self.buttons = {
            'restart': pygame.Rect(542, 26, 110, 36),
            'next': pygame.Rect(660, 26, 102, 36),
            'menu': pygame.Rect(770, 26, 98, 36),
        }
        self.tray_rects = [pygame.Rect(333 + slot * 134, 530, 122, 84) for slot in range(3)]
        self.reset(seed)

    def reset(self, seed):
        self.seed = seed
        self.env = Environment(seed)
        self.obs = self.env.observation()
        self.legal = set(self.env.legal_actions())
        self.colors = {}
        self.tray_number = 0
        self.moves = 0
        self.last_reward = 0
        self.terminated = not self.legal
        self.selected_slot = self._first_available_slot()
        self.dragging_slot = None
        self.drag_origin = None
        self.drag_pos = (0, 0)
        self.drag_moved = False
        self.clear_flash_cells = set()
        self.clear_flash_ms = 0
        self.popup_text = ''
        self.popup_pos = (528, 320)
        self.popup_ms = 0

    def _first_available_slot(self):
        for slot, piece in enumerate(self.obs.pieces):
            if piece != -1:
                return slot
        return None

    def slot_color(self, slot):
        return PALETTE[(self.tray_number + slot * 2) % len(PALETTE)]

    def hover_anchor(self, pos, slot=None):
        active = self.selected_slot if slot is None else slot
        if active is None or self.terminated:
            return None
        piece = self.obs.pieces[active]
        if piece == -1:
            return None
        shape = SHAPES[piece]
        h, w = len(shape), len(shape[0])
        bx, by = pos[0] - self.ORIGIN[0], pos[1] - self.ORIGIN[1]
        # Allow a generous half-cell snap margin around the board edges for smooth drag-and-drop.
        margin = self.PITCH * 0.65
        if not (-margin <= bx < 8 * self.PITCH + margin and -margin <= by < 8 * self.PITCH + margin):
            return None
        col = round(bx / self.PITCH - w / 2)
        row = round(by / self.PITCH - h / 2)
        row = max(0, min(8 - h, row))
        col = max(0, min(8 - w, col))
        return row, col

    def _preview_clears(self, slot, anchor):
        """Return set of (r, c) cells that will clear if slot is placed at anchor."""
        piece = self.obs.pieces[slot]
        placed = set(blocks(SHAPES[piece], anchor[0], anchor[1]))
        full_rows = {r for r in range(8) if all(self.obs.board[r][c] or (r, c) in placed for c in range(8))}
        full_cols = {c for c in range(8) if all(self.obs.board[r][c] or (r, c) in placed for r in range(8))}
        return {(r, c) for r in range(8) for c in range(8) if r in full_rows or c in full_cols}

    def try_place(self, slot, row, col):
        action = Action(slot, row, col)
        if action not in self.legal:
            return False
        piece = self.obs.pieces[slot]
        shape = SHAPES[piece]
        color = self.slot_color(slot)
        before_board = self.obs.board
        placed_pts = set(blocks(shape, row, col))
        for pt in placed_pts:
            self.colors[pt] = color
        result = self.env.step(action)
        self.obs = result.observation
        cleared = {
            (r, c) for r in range(8) for c in range(8)
            if not self.obs.board[r][c] and (before_board[r][c] or (r, c) in placed_pts)
        }
        if cleared:
            self.clear_flash_cells = cleared
            self.clear_flash_ms = 260
        self.colors = {pt: c for pt, c in self.colors.items() if self.obs.board[pt[0]][pt[1]]}
        if -1 not in self.obs.pieces:
            self.tray_number += 1
        self.moves += 1
        self.last_reward = result.reward
        self.best_score = max(self.best_score, self.obs.score)
        self.terminated = result.terminated
        self.legal = set(self.env.legal_actions())
        self.selected_slot = self._first_available_slot()
        # Floating score popup centered over placement
        cx = self.ORIGIN[0] + int((col + len(shape[0]) / 2.0) * self.PITCH)
        cy = self.ORIGIN[1] + int((row + len(shape) / 2.0) * self.PITCH)
        self.popup_text = f'COMBO x{self.obs.combo}  +{result.reward}' if (cleared and self.obs.combo > 1) else f'+{result.reward}'
        self.popup_pos = (cx, cy)
        self.popup_ms = 750
        return True

    def handle(self, event):
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.app.open_menu()
            elif event.key == pygame.K_r:
                self.reset(self.seed)
            elif event.key == pygame.K_n:
                self.reset(self.seed + 1)
            elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                slot = event.key - pygame.K_1
                if self.obs.pieces[slot] != -1:
                    self.selected_slot = slot
                    self.dragging_slot = None
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if not self.terminated:
                for slot, rect in enumerate(self.tray_rects):
                    if rect.collidepoint(event.pos) and self.obs.pieces[slot] != -1:
                        self.selected_slot = slot
                        self.dragging_slot = slot
                        self.drag_origin = event.pos
                        self.drag_pos = event.pos
                        self.drag_moved = False
                        return True
        elif event.type == pygame.MOUSEMOTION and self.dragging_slot is not None:
            self.drag_pos = event.pos
            if self.drag_origin is not None:
                if abs(event.pos[0] - self.drag_origin[0]) > 6 or abs(event.pos[1] - self.drag_origin[1]) > 6:
                    self.drag_moved = True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.dragging_slot is not None:
                slot = self.dragging_slot
                was_drag = self.drag_moved
                self.dragging_slot = None
                self.drag_origin = None
                self.drag_moved = False
                if was_drag:
                    anchor = self.hover_anchor(event.pos, slot)
                    if anchor is not None:
                        self.try_place(slot, anchor[0], anchor[1])
                return True
            for key, rect in self.buttons.items():
                if rect.collidepoint(event.pos):
                    if key == 'restart':
                        self.reset(self.seed)
                    elif key == 'next':
                        self.reset(self.seed + 1)
                    elif key == 'menu':
                        self.app.open_menu()
                    return True
            for slot, rect in enumerate(self.tray_rects):
                if rect.collidepoint(event.pos) and self.obs.pieces[slot] != -1:
                    self.selected_slot = slot
                    return True
            anchor = self.hover_anchor(event.pos)
            if anchor is not None:
                self.try_place(self.selected_slot, anchor[0], anchor[1])
        return True

    def tick(self, elapsed):
        if self.clear_flash_ms > 0:
            self.clear_flash_ms = max(0, self.clear_flash_ms - elapsed)
            if self.clear_flash_ms == 0:
                self.clear_flash_cells.clear()
        if self.popup_ms > 0:
            self.popup_ms = max(0, self.popup_ms - elapsed)

    def draw(self, screen, fonts):
        screen.fill(BG)
        mouse = pygame.mouse.get_pos()

        # Top bar (matches centered Arcade-v2 header)
        draw_text(screen, fonts['title'], 'Block Blast', 188, 18)
        draw_text(screen, fonts['small'], 'Classic puzzle · Human Play', 190, 58, MUTED)
        for key, label in (('restart', 'New game'), ('next', 'Next seed'), ('menu', 'Menu [Esc]')):
            rect = self.buttons[key]
            draw_button(screen, fonts['small'], rect, label, hover=rect.collidepoint(mouse))

        # Centered elevated arcade card
        pygame.draw.rect(screen, PANEL, self.CARD_RECT, border_radius=18)
        pygame.draw.rect(screen, BORDER, self.CARD_RECT, 1, border_radius=18)

        # Score / Combo / Best strip above board
        draw_text(screen, fonts['small'], 'Score', 344, 107, MUTED)
        draw_text(screen, fonts['section'], f'{self.obs.score:,}', 394, 102, INK)
        if self.obs.combo > 0:
            draw_text(screen, fonts['small'], f'COMBO x{self.obs.combo}  ({self.obs.combo_expires}/3)',
                      528, 107, GOLD, center=True)
        else:
            draw_text(screen, fonts['small'], f'Seed {self.seed}', 528, 107, MUTED, center=True)
        draw_text(screen, fonts['section'], f'{self.best_score:,}', 712, 102, GOLD, right=True)
        best_w = fonts['section'].size(f'{self.best_score:,}')[0]
        draw_text(screen, fonts['small'], 'Best', 704 - best_w, 107, MUTED, right=True)

        # 8x8 board well
        board_well = pygame.Rect(self.ORIGIN[0] - 8, self.ORIGIN[1] - 8, 8 * self.PITCH + 14, 8 * self.PITCH + 14)
        pygame.draw.rect(screen, BOARD, board_well, border_radius=12)
        pygame.draw.rect(screen, '#22385c', board_well, 2, border_radius=12)

        active_slot = self.dragging_slot if self.dragging_slot is not None else self.selected_slot
        active_pos = self.drag_pos if self.dragging_slot is not None else mouse
        anchor = self.hover_anchor(active_pos, active_slot)
        preview, preview_legal, clear_preview = set(), False, set()
        if anchor is not None and active_slot is not None:
            piece = self.obs.pieces[active_slot]
            preview = set(blocks(SHAPES[piece], anchor[0], anchor[1]))
            preview_legal = Action(active_slot, anchor[0], anchor[1]) in self.legal
            if preview_legal:
                clear_preview = self._preview_clears(active_slot, anchor)

        for r in range(8):
            for c in range(8):
                rect = pygame.Rect(self.ORIGIN[0] + c * self.PITCH, self.ORIGIN[1] + r * self.PITCH,
                                   self.PITCH - 2, self.PITCH - 2)
                if self.obs.board[r][c]:
                    draw_tile(screen, rect, self.colors.get((r, c), PALETTE[0]))
                else:
                    pygame.draw.rect(screen, CELL, rect, border_radius=5)

                if (r, c) in self.clear_flash_cells and self.clear_flash_ms > 0:
                    alpha = min(230, int(230 * (self.clear_flash_ms / 260)))
                    flash = pygame.Surface(rect.size, pygame.SRCALPHA)
                    flash.fill((255, 224, 130, alpha))
                    screen.blit(flash, rect.topleft)

                if (r, c) in clear_preview:
                    pygame.draw.rect(screen, GOLD, rect.inflate(-1, -1), 2, border_radius=5)

                if (r, c) in preview:
                    if preview_legal:
                        # Soft colored translucent fill + crisp white snap outline (Arcade-v2 style)
                        tint = pygame.Color(self.slot_color(active_slot))
                        ghost = pygame.Surface(rect.size, pygame.SRCALPHA)
                        ghost.fill((tint.r, tint.g, tint.b, 125))
                        screen.blit(ghost, rect.topleft)
                        pygame.draw.rect(screen, '#ffffff', rect.inflate(-1, -1), 2, border_radius=5)
                    else:
                        pygame.draw.rect(screen, ROSE, rect.inflate(-2, -2), 2, border_radius=5)

        # 3 tray cards centered directly below the board
        for slot, rect in enumerate(self.tray_rects):
            piece = self.obs.pieces[slot]
            selected = slot == self.selected_slot and piece != -1
            lifted = slot == self.dragging_slot and self.drag_moved
            pygame.draw.rect(screen, '#1c3558' if selected else '#12243e', rect, border_radius=12)
            pygame.draw.rect(screen, MINT if selected else '#273f64', rect, 2 if selected else 1, border_radius=12)
            if piece == -1 or lifted:
                continue
            shape = SHAPES[piece]
            max_dim = max(len(shape), len(shape[0]))
            sz = 18 if max_dim <= 3 else (15 if max_dim == 4 else 13)
            left = rect.centerx - (len(shape[0]) * sz) // 2
            top = rect.centery - (len(shape) * sz) // 2
            for r, c in blocks(shape):
                draw_tile(screen, pygame.Rect(left + c * sz, top + r * sz, sz - 1, sz - 1), self.slot_color(slot))

        # Status footer inside card
        if self.terminated:
            hint, hint_col = f'GAME OVER · Final score {self.obs.score:,} — Press R for a new game', ROSE
        elif self.dragging_slot is not None and self.drag_moved:
            hint = 'Release to place!' if preview_legal else 'Move over an open spot on the board.'
            hint_col = MINT if preview_legal else MUTED
        elif self.selected_slot is not None:
            hint = f'Piece {self.selected_slot + 1} selected. Drag onto the board or click a square.'
            hint_col = MUTED
        else:
            hint, hint_col = 'Drag a piece onto the board to play.', MUTED
        draw_text(screen, fonts['small'], hint, 528, 628, hint_col, center=True)

        # Floating score popup
        if self.popup_ms > 0 and self.popup_text:
            rise = int((1.0 - self.popup_ms / 750.0) * 34)
            draw_text(screen, fonts['section'], self.popup_text,
                      self.popup_pos[0], self.popup_pos[1] - rise, GOLD, center=True)

        # Full-size floating dragged piece following cursor smoothly
        if self.dragging_slot is not None and self.drag_moved:
            piece = self.obs.pieces[self.dragging_slot]
            if piece != -1:
                shape = SHAPES[piece]
                sz = self.PITCH - 4
                left = self.drag_pos[0] - (len(shape[0]) * sz) // 2
                top = self.drag_pos[1] - (len(shape) * sz) // 2
                color = self.slot_color(self.dragging_slot)
                for r, c in blocks(shape):
                    tile_rect = pygame.Rect(int(left + c * sz), int(top + r * sz), sz - 2, sz - 2)
                    shadow = pygame.Surface(tile_rect.size, pygame.SRCALPHA)
                    shadow.fill((0, 0, 0, 90))
                    screen.blit(shadow, (tile_rect.x + 4, tile_rect.y + 6))
                    draw_tile(screen, tile_rect, color)


class TrainSetupView:
    ID_CHARS = 'abcdefghijklmnopqrstuvwxyz0123456789_-'
    INT_CHARS = '0123456789-'
    POS_INT_CHARS = '0123456789'
    FLOAT_CHARS = '0123456789.'

    def __init__(self, app, prefill=None):
        self.app = app
        self.models = list_models(self.app.models_dir)
        self.mode = 'auto'          # auto | scratch | resume | fork
        self.algorithm = 'td'       # td | sarsa
        self.feature_set = 'v2'     # v1 | v2
        self.tray_search = False
        self.budget_kind = 'episodes'  # episodes | steps
        self.show_advanced = False
        self.fork_index = 0
        self.error = ''
        self._build_fields()
        if prefill:
            self._apply_prefill(prefill)
        self._build_buttons()

    def _build_fields(self):
        self.normal_fields = {
            'agent': TextField('Agent name (saved to models/<name>.json)', 'my-agent', (54, 148, 330, 38),
                               allowed=self.ID_CHARS, max_len=40),
            'budget': TextField('Episodes to train', '200', (54, 240, 170, 38),
                                allowed=self.POS_INT_CHARS, max_len=8),
            'viz_delay': TextField('Live delay (s/move, 0 = fast)', '0.15', (246, 240, 180, 38),
                                   allowed=self.FLOAT_CHARS, max_len=8),
        }
        self.advanced_fields = {
            'alpha': TextField('Alpha (learning rate)', '0.035', (54, 376, 175, 36),
                               allowed=self.FLOAT_CHARS, max_len=10),
            'alpha_count_c': TextField('Visit decay C (0 = off)', '0', (248, 376, 175, 36),
                                       allowed=self.FLOAT_CHARS, max_len=10),
            'gamma': TextField('Gamma (discount)', '0.95', (442, 376, 175, 36),
                               allowed=self.FLOAT_CHARS, max_len=10),
            'reward_scale': TextField('Reward scale (pts/unit)', str(REWARD_SCALE), (636, 376, 175, 36),
                                      allowed=self.FLOAT_CHARS, max_len=10),
            'seed': TextField('Training seed', '42', (830, 376, 170, 36),
                              allowed=self.INT_CHARS, max_len=10),
            'epsilon_start': TextField('Epsilon start', '0.35', (54, 456, 140, 36),
                                       allowed=self.FLOAT_CHARS, max_len=10),
            'epsilon_end': TextField('Epsilon end', '0.05', (208, 456, 140, 36),
                                     allowed=self.FLOAT_CHARS, max_len=10),
            'epsilon_decay': TextField('Epsilon decay', '400', (362, 456, 140, 36),
                                       allowed=self.POS_INT_CHARS, max_len=10),
            'max_steps': TextField('Max steps', '300', (516, 456, 140, 36),
                                   allowed=self.POS_INT_CHARS, max_len=10),
        }

    def _apply_prefill(self, prefill):
        if 'agent' in prefill:
            self.normal_fields['agent'].value = prefill['agent']
        if 'mode' in prefill:
            self.mode = prefill['mode']
        if 'algorithm' in prefill:
            self.algorithm = prefill['algorithm']
        if 'feature_set' in prefill:
            self.feature_set = prefill['feature_set']
        if 'tray_search' in prefill:
            self.tray_search = prefill['tray_search']

    def _build_buttons(self):
        self.mode_buttons = {
            'auto': pygame.Rect(420, 148, 108, 38),
            'scratch': pygame.Rect(536, 148, 108, 38),
            'resume': pygame.Rect(652, 148, 108, 38),
            'fork': pygame.Rect(768, 148, 108, 38),
        }
        self.fork_source_btn = pygame.Rect(884, 148, 120, 38)
        self.algo_buttons = {
            'td': pygame.Rect(458, 240, 118, 38),
            'sarsa': pygame.Rect(584, 240, 118, 38),
        }
        self.budget_buttons = {
            'episodes': pygame.Rect(738, 240, 128, 38),
            'steps': pygame.Rect(874, 240, 130, 38),
        }
        self.feature_buttons = {
            'v1': pygame.Rect(674, 456, 76, 36),
            'v2': pygame.Rect(756, 456, 76, 36),
        }
        self.tray_buttons = {
            False: pygame.Rect(850, 456, 72, 36),
            True: pygame.Rect(928, 456, 72, 36),
        }
        self.adv_toggle = pygame.Rect(42, 304, 972, 38)
        self.action_buttons = {
            'start': pygame.Rect(42, 594, 260, 48),
            'reset': pygame.Rect(322, 594, 180, 48),
            'menu': pygame.Rect(834, 594, 180, 48),
        }

    def visible_fields(self):
        fields = list(self.normal_fields.values())
        if self.show_advanced:
            fields.extend(self.advanced_fields.values())
        return fields

    def _set_focus(self, target):
        for f in list(self.normal_fields.values()) + list(self.advanced_fields.values()):
            f.focused = (f is target)

    def _focused_field(self):
        for f in self.visible_fields():
            if f.focused:
                return f
        return None

    def _cycle_focus(self, reverse=False):
        fields = self.visible_fields()
        current = self._focused_field()
        if current not in fields:
            self._set_focus(fields[-1 if reverse else 0])
            return
        idx = fields.index(current)
        self._set_focus(fields[(idx + (-1 if reverse else 1)) % len(fields)])

    def reset_defaults(self):
        self.mode = 'auto'
        self.algorithm = 'td'
        self.feature_set = 'v2'
        self.tray_search = False
        self.budget_kind = 'episodes'
        self.error = ''
        for f in list(self.normal_fields.values()) + list(self.advanced_fields.values()):
            f.reset()
        self.normal_fields['budget'].label = 'Episodes to train'

    def build_trainer_config(self):
        """Validate form fields and build (trainer, save_path, budget_kwargs, delay)."""
        name = self.normal_fields['agent'].value.strip()
        if not valid_agent_name(name):
            raise ValueError('Agent name must be 1–64 lowercase letters, digits, _ or - (starting with letter/digit).')
        save_path = Path(self.app.models_dir) / f'{name}.json'
        pretrained = Path(self.app.models_dir) / 'pretrained.json'
        if save_path.resolve() == pretrained.resolve():
            raise ValueError('pretrained is read-only. Choose another agent name (or use Fork from pretrained).')
        exists = save_path.exists()
        if self.mode == 'resume' and not exists:
            raise ValueError(f'No existing checkpoint for "{name}" to resume.')
        if self.mode == 'scratch' and exists:
            raise ValueError(f'Checkpoint "{name}" already exists; choose another name or Resume/Auto.')
        if self.mode == 'fork' and exists:
            raise ValueError(f'Checkpoint "{name}" already exists; choose a new name to fork into.')
        if self.mode == 'fork' and not self.models:
            raise ValueError('No existing models found to fork from.')

        def parse_int(field, label, minimum=None):
            try:
                val = int(field.value.strip())
            except ValueError as exc:
                raise ValueError(f'{label} must be an integer.') from exc
            if minimum is not None and val < minimum:
                raise ValueError(f'{label} must be at least {minimum}.')
            return val

        def parse_float(field, label):
            try:
                val = float(field.value.strip())
            except ValueError as exc:
                raise ValueError(f'{label} must be a number.') from exc
            if not math.isfinite(val):
                raise ValueError(f'{label} must be finite.')
            return val

        budget_val = parse_int(self.normal_fields['budget'], 'Budget', 1)
        delay = parse_float(self.normal_fields['viz_delay'], 'Live delay')
        if not 0 <= delay <= 5:
            raise ValueError('Live delay must be between 0 and 5 seconds.')

        adv = self.advanced_fields
        alpha = parse_float(adv['alpha'], 'Alpha')
        alpha_count_c = parse_float(adv['alpha_count_c'], 'Visit decay C')
        gamma = parse_float(adv['gamma'], 'Gamma')
        reward_scale = parse_float(adv['reward_scale'], 'Reward scale')
        seed = parse_int(adv['seed'], 'Training seed')
        eps_start = parse_float(adv['epsilon_start'], 'Epsilon start')
        eps_end = parse_float(adv['epsilon_end'], 'Epsilon end')
        eps_decay = parse_int(adv['epsilon_decay'], 'Epsilon decay', 1)
        max_steps = parse_int(adv['max_steps'], 'Max steps', 1)

        settings = dict(
            alpha=alpha, alpha_count_c=alpha_count_c, gamma=gamma, reward_scale=reward_scale,
            epsilon_start=eps_start, epsilon_end=eps_end, epsilon_decay=eps_decay,
            max_steps=max_steps, algorithm=self.algorithm,
            feature_set=self.feature_set, tray_search=self.tray_search,
        )
        source = None
        if self.mode == 'fork':
            source = self.models[self.fork_index % len(self.models)].path
        elif self.mode == 'resume' or (self.mode == 'auto' and exists):
            source = save_path

        if source is not None:
            # When resuming/forking, keep the checkpoint's seed unless user explicitly changed it on a fresh run.
            trainer = Trainer.resume(source, **settings)
        else:
            trainer = Trainer(seed=seed, **settings)
        budget_kwargs = {'episodes': budget_val} if self.budget_kind == 'episodes' else {'steps': budget_val}
        return trainer, save_path, budget_kwargs, delay

    def handle(self, event):
        if event.type == pygame.KEYDOWN:
            focused = self._focused_field()
            if event.key == pygame.K_ESCAPE:
                if focused:
                    self._set_focus(None)
                else:
                    self.app.open_menu()
                return True
            if event.key == pygame.K_TAB:
                self._cycle_focus(reverse=bool(event.mod & pygame.KMOD_SHIFT))
                return True
            if focused is not None:
                focused.handle_key(event)
                return True
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self._try_start()
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            pos = event.pos
            clicked_field = None
            for field in self.visible_fields():
                if field.rect.collidepoint(pos):
                    clicked_field = field
                    break
            self._set_focus(clicked_field)
            if clicked_field is not None:
                return True
            for key, rect in self.mode_buttons.items():
                if rect.collidepoint(pos):
                    self.mode = key
                    return True
            if self.mode == 'fork' and self.models and self.fork_source_btn.collidepoint(pos):
                self.fork_index = (self.fork_index + 1) % len(self.models)
                return True
            for key, rect in self.algo_buttons.items():
                if rect.collidepoint(pos):
                    self.algorithm = key
                    return True
            for key, rect in self.budget_buttons.items():
                if rect.collidepoint(pos):
                    if self.budget_kind != key:
                        self.budget_kind = key
                        self.normal_fields['budget'].label = 'Episodes to train' if key == 'episodes' else 'Min steps to train'
                        if key == 'steps' and self.normal_fields['budget'].value == '200':
                            self.normal_fields['budget'].value = '5000'
                        elif key == 'episodes' and self.normal_fields['budget'].value == '5000':
                            self.normal_fields['budget'].value = '200'
                    return True
            if self.adv_toggle.collidepoint(pos):
                self.show_advanced = not self.show_advanced
                return True
            if self.show_advanced:
                for key, rect in self.feature_buttons.items():
                    if rect.collidepoint(pos):
                        self.feature_set = key
                        return True
                for key, rect in self.tray_buttons.items():
                    if rect.collidepoint(pos):
                        self.tray_search = key
                        return True
            if self.action_buttons['start'].collidepoint(pos):
                self._try_start()
            elif self.action_buttons['reset'].collidepoint(pos):
                self.reset_defaults()
            elif self.action_buttons['menu'].collidepoint(pos):
                self.app.open_menu()
        return True

    def _try_start(self):
        try:
            trainer, save_path, budget_kwargs, delay = self.build_trainer_config()
        except (ValueError, OSError) as exc:
            self.error = str(exc)
            return
        self.error = ''
        self.app.open_live_training(trainer, save_path, budget_kwargs, delay)

    def tick(self, elapsed):
        pass

    def draw(self, screen, fonts):
        screen.fill(BG)
        mouse = pygame.mouse.get_pos()
        draw_text(screen, fonts['title'], 'Train Model', 42, 22)
        draw_text(screen, fonts['small'], 'CONFIGURE NORMAL AND ADVANCED HYPERPARAMETERS, THEN LAUNCH LIVE TRAINING', 44, 68, MUTED)

        # Normal Options panel
        pygame.draw.rect(screen, PANEL, (42, 98, 972, 194), border_radius=12)
        draw_text(screen, fonts['small'], 'NORMAL OPTIONS', 54, 108, MINT)
        for f in self.normal_fields.values():
            f.draw(screen, fonts)

        draw_text(screen, fonts['small'], 'Checkpoint mode', 420, 128, MUTED)
        for key, label in (('auto', 'Auto'), ('scratch', 'Scratch'), ('resume', 'Resume'), ('fork', 'Fork')):
            rect = self.mode_buttons[key]
            draw_button(screen, fonts['small'], rect, label, active=self.mode == key, hover=rect.collidepoint(mouse))
        if self.mode == 'fork':
            draw_text(screen, fonts['small'], 'Source (click)', 884, 128, MUTED)
            src_label = self.models[self.fork_index % len(self.models)].name[:12] if self.models else 'none'
            draw_button(screen, fonts['small'], self.fork_source_btn, src_label,
                        disabled=not self.models, hover=self.fork_source_btn.collidepoint(mouse))

        draw_text(screen, fonts['small'], 'Algorithm', 458, 220, MUTED)
        for key, label in (('td', 'TD (afterstate)'), ('sarsa', 'SARSA')):
            rect = self.algo_buttons[key]
            draw_button(screen, fonts['small'], rect, label, active=self.algorithm == key, hover=rect.collidepoint(mouse))

        draw_text(screen, fonts['small'], 'Budget unit', 738, 220, MUTED)
        for key, label in (('episodes', 'Episodes'), ('steps', 'Steps')):
            rect = self.budget_buttons[key]
            draw_button(screen, fonts['small'], rect, label, active=self.budget_kind == key, hover=rect.collidepoint(mouse))

        # Advanced Options toggle bar
        arrow = 'v' if self.show_advanced else '>'
        toggle_hover = self.adv_toggle.collidepoint(mouse)
        pygame.draw.rect(screen, '#1d375c' if toggle_hover else PANEL, self.adv_toggle, border_radius=10)
        pygame.draw.rect(screen, GOLD if self.show_advanced else BORDER, self.adv_toggle, 1, border_radius=10)
        draw_text(screen, fonts['body'],
                  f'[{arrow}] Advanced Options  (alpha, visit decay C, gamma, reward scale, epsilon, max steps, seed)',
                  58, 314, GOLD if self.show_advanced else INK)

        if self.show_advanced:
            pygame.draw.rect(screen, PANEL, (42, 348, 972, 166), border_radius=12)
            for f in self.advanced_fields.values():
                f.draw(screen, fonts)
            draw_text(screen, fonts['small'], 'Features', 674, 436, MUTED)
            for key, label in (('v1', 'v1 (10)'), ('v2', 'v2 (12)')):
                rect = self.feature_buttons[key]
                draw_button(screen, fonts['small'], rect, label, active=self.feature_set == key, hover=rect.collidepoint(mouse))
            draw_text(screen, fonts['small'], 'Tray search', 850, 436, MUTED)
            for key, label in ((False, 'Off'), (True, 'On')):
                rect = self.tray_buttons[key]
                draw_button(screen, fonts['small'], rect, label, active=self.tray_search == key, hover=rect.collidepoint(mouse))
        else:
            adv = self.advanced_fields
            tray_txt = 'on' if self.tray_search else 'off'
            summary = (f"Current: alpha={adv['alpha'].value} · C={adv['alpha_count_c'].value} · "
                       f"gamma={adv['gamma'].value} · scale={adv['reward_scale'].value} · "
                       f"eps={adv['epsilon_start'].value}->{adv['epsilon_end'].value}/{adv['epsilon_decay'].value} · "
                       f"features={self.feature_set} · tray_search={tray_txt}")
            draw_text(screen, fonts['small'], summary, 54, 360, MUTED)

        if self.error:
            pygame.draw.rect(screen, '#3b1c2a', (42, 530, 972, 44), border_radius=8)
            pygame.draw.rect(screen, ROSE, (42, 530, 972, 44), 1, border_radius=8)
            draw_text(screen, fonts['body'], self.error[:100], 56, 543, ROSE)

        draw_button(screen, fonts['body'], self.action_buttons['start'], 'Start Training  [Enter]',
                    accent=True, hover=self.action_buttons['start'].collidepoint(mouse))
        draw_button(screen, fonts['body'], self.action_buttons['reset'], 'Reset Defaults',
                    hover=self.action_buttons['reset'].collidepoint(mouse))
        draw_button(screen, fonts['body'], self.action_buttons['menu'], 'Back to Menu',
                    hover=self.action_buttons['menu'].collidepoint(mouse))


class LiveTrainingView:
    PITCH = 43

    def __init__(self, app, trainer, save_path, budget_kwargs, delay):
        self.app = app
        self.trainer = trainer
        self.save_path = Path(save_path)
        self.agent = self.save_path.stem
        self.budget_kwargs = budget_kwargs
        self.delay = round(delay * 1000)
        self.iterator = trainer.iter_frames(**budget_kwargs)
        self.frame = None
        self.paused = False
        self.fast_forward = False
        self.step_requested = False
        self.saved = False
        self.elapsed = 0
        self.scores = deque(maxlen=GRAPH_COUNT)
        self.run_min_score = None
        self.run_max_score = None
        self.board_colors = {}
        self.placed, self.cleared = set(), set()
        self.buttons = {
            'pause': pygame.Rect(28, 566, 128, 36),
            'step': pygame.Rect(162, 566, 86, 36),
            'slower': pygame.Rect(254, 566, 44, 36),
            'faster': pygame.Rect(304, 566, 44, 36),
            'fast': pygame.Rect(28, 610, 128, 36),
            'stop': pygame.Rect(162, 610, 114, 36),
            'menu': pygame.Rect(282, 610, 94, 36),
        }
        self.done_buttons = {
            'watch': pygame.Rect(28, 566, 200, 40),
            'more': pygame.Rect(236, 566, 140, 40),
            'menu': pygame.Rect(28, 614, 348, 36),
        }

    def _apply_frame(self, frame):
        if self.frame is None or frame.episode != self.frame.episode:
            self.board_colors.clear()
        self.frame = frame
        action = frame.action
        color = PALETTE[(frame.episode + action.slot * 2 + (frame.move - 1) // 3) % len(PALETTE)]
        self.placed = set(blocks(SHAPES[frame.before.pieces[action.slot]], action.row, action.col))
        for pt in self.placed:
            self.board_colors[pt] = color
        current = frame.result.observation.board
        before = frame.before.board
        self.cleared = {(r, c) for r in range(8) for c in range(8)
                        if not current[r][c] and (before[r][c] or (r, c) in self.placed)}
        for pt in self.cleared:
            self.board_colors.pop(pt, None)
        if frame.episode_ended:
            score = frame.result.observation.score
            self.scores.append((frame.episode, score))
            self.run_min_score = score if self.run_min_score is None else min(self.run_min_score, score)
            self.run_max_score = score if self.run_max_score is None else max(self.run_max_score, score)

    def _advance_one(self):
        if self.saved:
            return False
        try:
            frame = next(self.iterator)
        except StopIteration:
            self._finish_and_save()
            return False
        self._apply_frame(frame)
        return True

    def _finish_and_save(self):
        if not self.saved:
            self.trainer.save(self.save_path)
            self.saved = True
            self.fast_forward = False
            self.paused = False

    def stop_and_save(self):
        if self.saved:
            return
        # Finish the current episode cleanly so checkpoint stays on an episode boundary.
        while self.frame is not None and not self.frame.episode_ended:
            if not self._advance_one():
                return
        self._finish_and_save()

    def error_text(self, frame):
        label = 'SARSA' if frame.algorithm == 'sarsa' else 'TD'
        errors = ' / '.join(f'{error:+.1f}' for error in frame.td_errors)
        return f'{label} error (target − prediction): {errors} pts' if errors else f'{label} update: waiting for a previous move'

    def tick(self, elapsed):
        if self.saved:
            return
        if self.step_requested:
            self.step_requested = False
            self._advance_one()
            return
        if self.paused:
            return
        if self.fast_forward:
            for _ in range(120):
                if not self._advance_one():
                    break
            return
        self.elapsed += elapsed
        if self.frame is None or self.elapsed >= self.delay:
            self.elapsed = 0
            self._advance_one()

    def handle(self, event):
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.stop_and_save()
                self.app.open_menu()
                return True
            if self.saved:
                return True
            if event.key == pygame.K_SPACE:
                self.paused = not self.paused
                self.fast_forward = False
            elif event.key == pygame.K_RIGHT:
                self.paused = True
                self.fast_forward = False
                self.step_requested = True
            elif event.key == pygame.K_DOWN:
                self.fast_forward = False
                self.delay = min(5000, max(40, round(self.delay * 1.5)))
            elif event.key == pygame.K_UP:
                self.delay = max(0, round(self.delay / 1.5) if self.delay > 25 else 0)
            elif event.key == pygame.K_f:
                self.paused = False
                self.fast_forward = not self.fast_forward
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            pos = event.pos
            if self.saved:
                if self.done_buttons['watch'].collidepoint(pos):
                    self.app.open_ai_play(self.save_path, tray_search=self.trainer.tray_search)
                elif self.done_buttons['more'].collidepoint(pos):
                    self.app.open_train_setup(prefill={
                        'agent': self.agent, 'mode': 'resume', 'algorithm': self.trainer.algorithm,
                        'feature_set': self.trainer.model.feature_set, 'tray_search': self.trainer.tray_search,
                    })
                elif self.done_buttons['menu'].collidepoint(pos):
                    self.app.open_menu()
                return True
            if self.buttons['pause'].collidepoint(pos):
                self.paused = not self.paused
                self.fast_forward = False
            elif self.buttons['step'].collidepoint(pos):
                self.paused = True
                self.fast_forward = False
                self.step_requested = True
            elif self.buttons['slower'].collidepoint(pos):
                self.fast_forward = False
                self.delay = min(5000, max(40, round(self.delay * 1.5)))
            elif self.buttons['faster'].collidepoint(pos):
                self.delay = max(0, round(self.delay / 1.5) if self.delay > 25 else 0)
            elif self.buttons['fast'].collidepoint(pos):
                self.paused = False
                self.fast_forward = not self.fast_forward
            elif self.buttons['stop'].collidepoint(pos):
                self.stop_and_save()
            elif self.buttons['menu'].collidepoint(pos):
                self.stop_and_save()
                self.app.open_menu()
        return True

    def draw(self, screen, fonts):
        screen.fill(BG)
        mouse = pygame.mouse.get_pos()
        draw_text(screen, fonts['title'], 'Block Blast / Live training', 28, 22)
        algo = (self.frame.algorithm if self.frame else self.trainer.algorithm).upper()
        draw_text(screen, fonts['small'], f'AGENT  {self.agent[:32]}  ·  {algo}', 30, 65, MUTED)
        if self.saved:
            state, state_color = 'CHECKPOINT SAVED', MINT
        elif self.paused:
            state, state_color = 'PAUSED', GOLD
        elif self.fast_forward:
            state, state_color = 'FAST-FORWARD', GOLD
        else:
            state, state_color = 'TRAINING LIVE', MINT
        draw_text(screen, fonts['body'], state, 1027, 33, state_color, right=True)
        if self.frame:
            draw_text(screen, fonts['small'], f'{self.frame.total_moves:,} total training moves', 1027, 66, MUTED, right=True)

        # Board & tray
        frame = self.frame
        obs = frame.result.observation if frame else None
        draw_text(screen, fonts['section'],
                  f'Episode {frame.episode}  ·  Move {frame.move}' if frame else 'Starting training...', 28, 99)
        draw_text(screen, fonts['body'], f'Score {obs.score:,}' if obs else 'Score 0', 374, 102, GOLD, right=True)
        pygame.draw.rect(screen, BOARD, (23, 130, 356, 355), border_radius=12)
        for r in range(8):
            for c in range(8):
                cell = pygame.Rect(29 + c * self.PITCH, 136 + r * self.PITCH, self.PITCH - 2, self.PITCH - 2)
                pt = r, c
                if obs and obs.board[r][c]:
                    draw_tile(screen, cell, self.board_colors.get(pt, PALETTE[0]))
                else:
                    pygame.draw.rect(screen, CELL, cell, border_radius=5)
                if pt in self.cleared or pt in self.placed:
                    pygame.draw.rect(screen, GOLD if pt in self.cleared else MINT, cell.inflate(-3, -3), 2, border_radius=4)
        for slot in range(3):
            card = pygame.Rect(28 + slot * 117, 496, 112, 58)
            pygame.draw.rect(screen, PANEL, card, border_radius=9)
            if not obs or obs.pieces[slot] == -1:
                continue
            shape = SHAPES[obs.pieces[slot]]
            color = PALETTE[(frame.episode + slot * 2 + frame.move // 3) % len(PALETTE)]
            left = card.centerx - len(shape[0]) * 5
            top = card.centery - len(shape) * 5
            for r, c in blocks(shape):
                draw_tile(screen, pygame.Rect(left + c * 10, top + r * 10, 9, 9), color)

        if self.saved:
            draw_button(screen, fonts['small'], self.done_buttons['watch'], 'Watch Agent Play',
                        accent=True, hover=self.done_buttons['watch'].collidepoint(mouse))
            draw_button(screen, fonts['small'], self.done_buttons['more'], 'Train More',
                        hover=self.done_buttons['more'].collidepoint(mouse))
            draw_button(screen, fonts['small'], self.done_buttons['menu'], 'Back to Menu  [Esc]',
                        hover=self.done_buttons['menu'].collidepoint(mouse))
        else:
            for key, label in (
                ('pause', 'Resume [Space]' if self.paused else 'Pause [Space]'),
                ('step', 'Step [>]'),
                ('slower', '-'),
                ('faster', '+'),
                ('fast', 'Normal [F]' if self.fast_forward else 'Fast [F]'),
                ('stop', 'Stop & Save'),
                ('menu', 'Menu'),
            ):
                rect = self.buttons[key]
                draw_button(screen, fonts['small'], rect, label,
                            active=(key == 'fast' and self.fast_forward),
                            hover=rect.collidepoint(mouse))
            speed = 'Fast-forward' if self.fast_forward else f'{self.delay / 1000:.2f} s/move'
            draw_text(screen, fonts['small'], f'{speed}  ·  Esc saves & returns to menu', 28, 652, MUTED)

        # Right panels: Last decision, Weights, Episode score
        self._draw_decision(screen, fonts)
        self._draw_weights(screen, fonts)
        self._draw_scores(screen, fonts)

    def _draw_decision(self, screen, fonts):
        pygame.draw.rect(screen, PANEL, (400, 95, 630, 129), border_radius=12)
        draw_text(screen, fonts['section'], 'Last decision', 420, 109)
        f = self.frame
        if f is None:
            return
        mode = 'EXPLORE  ·  random legal move' if f.explored else 'EXPLOIT  ·  best estimated move'
        draw_text(screen, fonts['small'], mode, 1010, 113, GOLD if f.explored else MINT, right=True)
        a = f.action
        draw_text(screen, fonts['body'],
                  f'Slot {a.slot + 1} to row {a.row + 1}, column {a.col + 1}  ·  {f.legal_count} legal moves  ·  exploration {f.epsilon:.0%}',
                  420, 143)
        draw_text(screen, fonts['body'],
                  f'Reward {f.result.reward:+,} points  ·  Estimated future {f.future_points:+.1f} points before update',
                  420, 170, GOLD)
        draw_text(screen, fonts['small'], self.error_text(f), 420, 198, MUTED)

    def _draw_weights(self, screen, fonts):
        pygame.draw.rect(screen, PANEL, (400, 234, 630, 286), border_radius=12)
        draw_text(screen, fonts['section'], 'Value model weights', 420, 247)
        draw_text(screen, fonts['small'], 'FEATURE', 420, 281, MUTED)
        draw_text(screen, fonts['small'], 'WEIGHT', 808, 281, MUTED, right=True)
        draw_text(screen, fonts['small'], 'CHANGE THIS MOVE', 1010, 281, MUTED, right=True)
        if self.frame is None:
            return
        peak = max(abs(change) for change in self.frame.weight_changes)
        names = self.frame.feature_names
        step = 17 if len(names) > 10 else 20
        top = 302 if len(names) > 10 else 305
        for i, (feature, weight, change) in enumerate(zip(names, self.frame.weights, self.frame.weight_changes)):
            y = top + step * i
            if i % 2 == 0:
                pygame.draw.rect(screen, '#12243e', (414, y - 2, 601, step - 1), border_radius=3)
            draw_text(screen, fonts['small'], LABELS.get(feature, feature), 420, y)
            draw_text(screen, fonts['small'], f'{weight:+.5f}', 808, y, right=True)
            sign_color = MINT if change > 0 else ROSE if change < 0 else MUTED
            if peak and change:
                length = max(1, round(abs(change) / peak * 33))
                x = 872 if change > 0 else 872 - length
                pygame.draw.rect(screen, sign_color, (x, y + 4, length, 7), border_radius=2)
            draw_text(screen, fonts['small'], f'{change:+.4g}' if change else '-', 1010, y, sign_color, right=True)

    def _draw_scores(self, screen, fonts):
        pygame.draw.rect(screen, PANEL, (400, 530, 630, 125), border_radius=12)
        draw_text(screen, fonts['section'], 'Episode score', 420, 542)
        if not self.scores:
            draw_text(screen, fonts['body'], 'A point is added at the end of each episode.', 420, 582, MUTED)
            return
        draw_text(screen, fonts['small'],
                  f'Min {self.run_min_score:,}  ·  Max {self.run_max_score:,}',
                  1008, 547, GOLD, right=True)
        values = list(self.scores)
        top = max(1, max(score for _, score in values))
        left, right, y0, y1 = 480, 1008, 576, 625
        draw_text(screen, fonts['small'], f'{top:,}', left - 8, y0 - 5, MUTED, right=True)
        draw_text(screen, fonts['small'], '0', left - 8, y1 - 9, MUTED, right=True)
        pygame.draw.line(screen, '#4c6280', (left, y1), (right, y1))
        points = [(round(left + (right - left) * i / max(1, len(values) - 1)),
                   round(y1 - (y1 - y0) * score / top)) for i, (_, score) in enumerate(values)]
        if len(points) > 1:
            pygame.draw.lines(screen, MINT, False, points, 2)
        pygame.draw.circle(screen, GOLD, points[-1], 4)
        draw_text(screen, fonts['small'], f'Episode {values[0][0]}', left, 634, MUTED)
        draw_text(screen, fonts['small'],
                  f'Last {values[-1][1]:,}  ·  Mean {sum(score for _, score in values) / len(values):,.0f}',
                  right, 634, MUTED, right=True)


class ModelSelectView:
    def __init__(self, app):
        self.app = app
        self.models = list_models(self.app.models_dir)
        self.selected = 0
        self.tray_search = False
        self.limit_enabled = True
        self.limit_button = pygame.Rect(788, 318, 182, 36)
        self.error = ''
        self.fields = {
            'seed': TextField('Starting seed', '101', (650, 178, 320, 36), allowed='0123456789-', max_len=10),
            'delay': TextField('Delay (seconds / move)', '0.35', (650, 248, 320, 36), allowed='0123456789.', max_len=8),
            'max_steps': TextField('Max moves per game', '300', (650, 318, 126, 36), allowed='0123456789', max_len=8),
        }
        self.tray_buttons = {
            False: pygame.Rect(650, 388, 154, 36),
            True: pygame.Rect(816, 388, 154, 36),
        }
        self.buttons = {
            'watch': pygame.Rect(650, 458, 320, 48),
            'refresh': pygame.Rect(650, 520, 152, 42),
            'menu': pygame.Rect(818, 520, 152, 42),
        }

    def _row_rect(self, index):
        return pygame.Rect(54, 148 + index * 58, 536, 50)

    def _launch(self):
        if not self.models:
            self.error = 'No checkpoints found in models/.'
            return
        try:
            seed = int(self.fields['seed'].value.strip())
            delay = float(self.fields['delay'].value.strip())
            if not math.isfinite(delay) or delay < 0:
                raise ValueError
        except ValueError:
            self.error = 'Enter an integer seed and nonnegative delay.'
            return
        max_steps = None
        if self.limit_enabled:
            try:
                max_steps = int(self.fields['max_steps'].value.strip())
                if max_steps < 1:
                    raise ValueError
            except ValueError:
                self.error = 'Enter a positive move limit or turn it off.'
                return
        self.error = ''
        info = self.models[self.selected]
        self.app.open_ai_play(info.path, seed=seed, delay=delay, max_steps=max_steps, tray_search=self.tray_search)

    def handle(self, event):
        if event.type == pygame.KEYDOWN:
            focused = next((f for f in self.fields.values() if f.focused), None)
            if event.key == pygame.K_ESCAPE:
                if focused:
                    focused.focused = False
                else:
                    self.app.open_menu()
                return True
            if focused:
                focused.handle_key(event)
                return True
            if event.key == pygame.K_UP and self.models:
                self.selected = (self.selected - 1) % len(self.models)
            elif event.key == pygame.K_DOWN and self.models:
                self.selected = (self.selected + 1) % len(self.models)
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self._launch()
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            pos = event.pos
            clicked = None
            if self.limit_button.collidepoint(pos):
                self.limit_enabled = not self.limit_enabled
                self.error = ''
                for f in self.fields.values():
                    f.focused = False
                return True
            for f in self.fields.values():
                if f is self.fields['max_steps'] and not self.limit_enabled:
                    continue
                if f.rect.collidepoint(pos):
                    clicked = f
            for f in self.fields.values():
                f.focused = (f is clicked)
            if clicked:
                return True
            for i in range(min(len(self.models), 8)):
                if self._row_rect(i).collidepoint(pos):
                    self.selected = i
                    return True
            for key, rect in self.tray_buttons.items():
                if rect.collidepoint(pos):
                    self.tray_search = key
                    return True
            if self.buttons['watch'].collidepoint(pos):
                self._launch()
            elif self.buttons['refresh'].collidepoint(pos):
                self.models = list_models(self.app.models_dir)
                self.selected = min(self.selected, max(0, len(self.models) - 1))
            elif self.buttons['menu'].collidepoint(pos):
                self.app.open_menu()
        return True

    def tick(self, elapsed):
        pass

    def draw(self, screen, fonts):
        screen.fill(BG)
        mouse = pygame.mouse.get_pos()
        draw_text(screen, fonts['title'], 'Use Existing Model', 42, 22)
        draw_text(screen, fonts['small'], 'SELECT A SAVED CHECKPOINT TO WATCH IT PLAY', 44, 68, MUTED)

        pygame.draw.rect(screen, PANEL, (42, 104, 560, 520), border_radius=14)
        draw_text(screen, fonts['small'], f'SAVED MODELS ({len(self.models)})', 58, 118, MINT)
        if not self.models:
            draw_text(screen, fonts['body'], 'No saved models found in models/.', 58, 168, MUTED)
        for i, info in enumerate(self.models[:8]):
            rect = self._row_rect(i)
            active = i == self.selected
            hovered = rect.collidepoint(mouse)
            pygame.draw.rect(screen, BTN_ACTIVE if active else (BTN_HOVER if hovered else BOARD), rect, border_radius=8)
            if active:
                pygame.draw.rect(screen, MINT, rect, 2, border_radius=8)
            draw_text(screen, fonts['body'], info.name[:24], rect.x + 14, rect.y + 7, INK)
            meta = f'{info.algorithm.upper()} · {info.feature_set} · {info.episodes} eps · {info.moves:,} moves · gamma={info.gamma:g}'
            draw_text(screen, fonts['small'], meta, rect.x + 14, rect.y + 29, MUTED)

        pygame.draw.rect(screen, PANEL, (624, 104, 390, 520), border_radius=14)
        draw_text(screen, fonts['small'], 'PLAYBACK SETTINGS', 650, 118, GOLD)
        for key, field in self.fields.items():
            if key == 'max_steps' and not self.limit_enabled:
                draw_text(screen, fonts['small'], field.label, field.rect.x, field.rect.y - 20, MUTED)
                pygame.draw.rect(screen, BOARD, field.rect, border_radius=6)
                draw_text(screen, fonts['body'], 'Unlimited', field.rect.x + 10, field.rect.y + 8, MUTED)
            else:
                field.draw(screen, fonts)
        draw_button(screen, fonts['small'], self.limit_button, 'Limit: On' if self.limit_enabled else 'Limit: Off',
                    active=self.limit_enabled, hover=self.limit_button.collidepoint(mouse))
        draw_text(screen, fonts['small'], 'Tray lookahead (2–3 ply beam search)', 650, 368, MUTED)
        for key, label in ((False, 'Off (1-step)'), (True, 'On (tray)')):
            rect = self.tray_buttons[key]
            draw_button(screen, fonts['small'], rect, label, active=self.tray_search == key, hover=rect.collidepoint(mouse))
        if self.error:
            draw_text(screen, fonts['small'], self.error[:48], 650, 432, ROSE)
        draw_button(screen, fonts['body'], self.buttons['watch'], 'Watch Play  [Enter]',
                    accent=True, disabled=not self.models, hover=self.buttons['watch'].collidepoint(mouse))
        draw_button(screen, fonts['body'], self.buttons['refresh'], 'Refresh',
                    hover=self.buttons['refresh'].collidepoint(mouse))
        draw_button(screen, fonts['body'], self.buttons['menu'], 'Menu  [Esc]',
                    hover=self.buttons['menu'].collidepoint(mouse))


class AIPlayView:
    ORIGIN = (46, 114)
    PITCH = 48

    def __init__(self, app, checkpoint_path, seed=101, delay=0.35, max_steps=300, tray_search=False):
        self.app = app
        self.checkpoint_path = Path(checkpoint_path)
        self.policy, meta = LinearPolicy.read_checkpoint(self.checkpoint_path)
        self.label = self.checkpoint_path.stem
        self.algorithm = str(meta.get('algorithm', 'td')).upper()
        self.tray_search = tray_search
        self.max_steps = max_steps
        self.interval = max(40, round(delay * 1000))
        self.buttons = {
            'pause': pygame.Rect(508, 360, 232, 42),
            'step': pygame.Rect(756, 360, 232, 42),
            'restart': pygame.Rect(508, 414, 232, 42),
            'next': pygame.Rect(756, 414, 232, 42),
            'slower': pygame.Rect(508, 468, 232, 42),
            'faster': pygame.Rect(756, 468, 232, 42),
            'models': pygame.Rect(508, 526, 232, 42),
            'menu': pygame.Rect(756, 526, 232, 42),
        }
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
        for pt in blocks(SHAPES[obs.pieces[action.slot]], action.row, action.col):
            self.colors[pt] = self.color(action.slot)
        outcome = self.player.step(action)
        self.colors = {pt: c for pt, c in self.colors.items() if outcome.observation.board[pt[0]][pt[1]]}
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
        command = None
        if event.type == pygame.KEYDOWN:
            command = {
                pygame.K_ESCAPE: 'menu', pygame.K_SPACE: 'pause', pygame.K_RIGHT: 'step',
                pygame.K_r: 'restart', pygame.K_n: 'next', pygame.K_DOWN: 'slower', pygame.K_UP: 'faster',
            }.get(event.key)
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            command = next((k for k, rect in self.buttons.items() if rect.collidepoint(event.pos)), None)
        if command == 'pause' and not self.player.done:
            self.paused = not self.paused
        elif command == 'step' and not self.player.done:
            self.paused = True
            self.step()
        elif command == 'restart':
            self.reset(self.seed)
        elif command == 'next':
            self.reset(self.seed + 1)
        elif command == 'slower':
            self.interval = min(3000, round(self.interval * 1.5))
        elif command == 'faster':
            self.interval = max(40, round(self.interval / 1.5))
        elif command == 'models':
            self.app.open_model_select()
        elif command == 'menu':
            self.app.open_menu()
        return True

    def draw(self, screen, fonts):
        obs = self.player.observation
        mouse = pygame.mouse.get_pos()
        screen.fill(BG)
        draw_text(screen, fonts['title'], 'Block Blast / Model Playback', 46, 26)
        tray_tag = '  ·  TRAY SEARCH' if self.tray_search else ''
        draw_text(screen, fonts['small'], f'AGENT  {self.label[:32]}  ·  {self.algorithm} · {self.policy.feature_set}{tray_tag}', 48, 74, MUTED)
        pygame.draw.rect(screen, BOARD, (38, 106, 400, 400), border_radius=12)
        preview = set()
        if self.pending is not None:
            a = self.pending
            preview = set(blocks(SHAPES[obs.pieces[a.slot]], a.row, a.col))
        for r, line in enumerate(obs.board):
            for c, filled in enumerate(line):
                rect = pygame.Rect(self.ORIGIN[0] + c * self.PITCH, self.ORIGIN[1] + r * self.PITCH,
                                   self.PITCH - 3, self.PITCH - 3)
                if filled:
                    draw_tile(screen, rect, self.colors[(r, c)])
                else:
                    pygame.draw.rect(screen, CELL, rect, border_radius=5)
                if (r, c) in preview:
                    pygame.draw.rect(screen, self.color(self.pending.slot), rect.inflate(-3, -3), 2, border_radius=5)
        for slot, piece in enumerate(obs.pieces):
            card = pygame.Rect(46 + slot * 134, 520, 126, 86)
            pygame.draw.rect(screen, PANEL, card, border_radius=10)
            if piece == -1:
                continue
            if self.pending and self.pending.slot == slot:
                pygame.draw.rect(screen, MINT, card, 2, border_radius=10)
            shape = SHAPES[piece]
            sz = 12
            left = card.centerx - (len(shape[0]) * sz) // 2
            top = card.centery - (len(shape) * sz) // 2
            for r, c in blocks(shape):
                draw_tile(screen, pygame.Rect(left + c * sz, top + r * sz, sz - 1, sz - 1), self.color(slot))

        pygame.draw.rect(screen, PANEL, (478, 106, 540, 496), border_radius=16)
        if self.player.done:
            status = 'GAME OVER' if self.player.terminated else 'MOVE CAP REACHED'
        else:
            status = 'PAUSED' if self.paused else 'AUTOPLAY'
        draw_text(screen, fonts['small'], status, 508, 126, MINT)
        draw_text(screen, fonts['small'], 'SCORE', 508, 158, MUTED)
        draw_text(screen, fonts['score'], f'{obs.score:,}', 504, 178, GOLD)
        draw_text(screen, fonts['body'], f'Move {self.player.steps}  |  Combo {obs.combo}', 508, 250)
        move_text = f'Last move: +{self.reward}' if self.last_action else 'Outline marks the next move.'
        draw_text(screen, fonts['body'], move_text, 508, 282, MUTED)
        draw_text(screen, fonts['small'], f'Seed {self.seed}  ·  {self.interval / 1000:.2f} s/move', 508, 316, MUTED)
        captions = {
            'pause': 'Resume  [Space]' if self.paused else 'Pause  [Space]',
            'step': 'Step  [Right]', 'restart': 'Restart  [R]', 'next': 'Next seed  [N]',
            'slower': 'Slower  [Down]', 'faster': 'Faster  [Up]',
            'models': 'Switch Model', 'menu': 'Back to Menu  [Esc]',
        }
        for key, label in captions.items():
            rect = self.buttons[key]
            disabled = self.player.done and key in ('pause', 'step')
            draw_button(screen, fonts['small'], rect, label, disabled=disabled, hover=rect.collidepoint(mouse))


class SolverView:
    """Custom 8x8 board + 3-figure editor with step-by-step safe placement solver."""
    BOARD_ORIGIN = (66, 152)
    BOARD_PITCH = 44
    FIG_ORIGINS = ((498, 178), (674, 178), (850, 178))
    FIG_PITCH = 28

    def __init__(self, app):
        self.app = app
        self.models = list_models(self.app.models_dir)
        # Index 0..len(models)-1 selects that model; len(models) selects built-in heuristic.
        self.model_index = 0
        self.board = [[0] * 8 for _ in range(8)]
        self.figures = [[[0] * 5 for _ in range(5)] for _ in range(3)]
        self.drag_target = None  # ('board', val) or ('fig', idx, val)
        self.mode = 'edit'       # 'edit' | 'result'
        self.result = None
        self.error = ''
        self.mirror_window = None
        self.mirror_state = None
        self.mirror_surf = None
        self.mirror_cal = DragCalibration.load()
        self.mirror_step_index = 0
        self.mirror_step_states = []
        self.mirror_auto = False
        self.mirror_recovering = False
        self.mirror_watch = False
        self.mirror_cooldown = 0
        self._watch_pending_sig = None
        self.mirror_status = ''
        self._mirror_tmp = tempfile.TemporaryDirectory()
        self.edit_buttons = {
            'clear_all': pygame.Rect(36, 588, 134, 46),
            'clear_figs': pygame.Rect(182, 588, 148, 46),
            'capture': pygame.Rect(344, 588, 224, 46),
            'solve': pygame.Rect(582, 588, 236, 46),
            'menu': pygame.Rect(840, 588, 180, 46),
            'model': pygame.Rect(498, 408, 492, 42),
        }
        self.fig_clear_buttons = [pygame.Rect(x + 25, 330, 90, 30) for x, _ in self.FIG_ORIGINS]
        self.result_buttons = {
            'exec_step': pygame.Rect(36, 588, 200, 46),
            'auto': pygame.Rect(248, 588, 168, 46),
            'recapture': pygame.Rect(428, 588, 152, 46),
            'next_turn': pygame.Rect(592, 588, 132, 46),
            'edit': pygame.Rect(736, 588, 114, 46),
            'menu': pygame.Rect(862, 588, 158, 46),
        }
        self.cooked_buttons = {
            'edit': pygame.Rect(278, 446, 236, 48),
            'clear': pygame.Rect(542, 446, 236, 48),
            'menu': pygame.Rect(410, 514, 236, 44),
        }

    def _reset_mirror_steps(self):
        count = len(self.result.steps) if (self.result and self.result.solvable) else 0
        self.mirror_step_index = 0
        self.mirror_step_states = ['pending'] * count
        self.mirror_auto = False

    def capture_from_iphone(self, *, auto_solve=True):
        """Capture live iPhone Mirroring window, populate 8x8 board & 3 figures, and optionally solve."""
        self.mirror_auto = False
        try:
            win = find_mirror_window()
            if win is None:
                self.error = 'iPhone Mirroring window not found on screen. Open it first.'
                return False
            shot_path = Path(self._mirror_tmp.name) / 'gui_board.png'
            surf, state = capture_stable_state(win, shot_path, max_wait_frames=3, interval=0.18)
        except (RuntimeError, OSError, PermissionError) as exc:
            self.error = str(exc)[:90]
            return False

        self.mirror_window = win
        self.mirror_surf = surf
        self.mirror_state = state
        self.board = [list(row) for row in state.board]
        self.figures = [[[0] * 5 for _ in range(5)] for _ in range(3)]
        for idx, sh in enumerate(state.shapes):
            if sh is None:
                continue
            for r, row in enumerate(sh[:5]):
                for c, bit in enumerate(row[:5]):
                    self.figures[idx][r][c] = 1 if bit else 0
        self.error = ''
        if not any(state.shapes):
            self.mirror_status = 'Captured board (no tray pieces detected).'
            self.mode = 'edit'
            return False
        self.mirror_status = f'Captured iPhone ({win.width:.0f}x{win.height:.0f}) — Live Watch ON: drag Step 1 or click Auto.'
        self.mirror_watch = True
        self._watch_pending_sig = None
        if auto_solve:
            self.run_solve(keep_mirror=True)
        return True

    def poll_live_mirror(self):
        """Watch live iPhone Mirroring for manual moves; auto-verify steps and advance rounds."""
        if self.mirror_window is None or self.mirror_state is None:
            return
        try:
            shot_path = Path(self._mirror_tmp.name) / 'gui_watch.png'
            surf = capture_window(self.mirror_window, shot_path)
            state = parse_mirror_surface(surf, self.mirror_window)
        except (RuntimeError, OSError):
            return

        cur_sig = (state.board, state.shapes)
        prev_sig = (self.mirror_state.board, self.mirror_state.shapes)
        if cur_sig == prev_sig:
            self._watch_pending_sig = None
            return

        # Require two consecutive identical captures so mid-drag frames or animations settle first.
        if cur_sig != self._watch_pending_sig:
            self._watch_pending_sig = cur_sig
            return
        self._watch_pending_sig = None

        # Live board/tray has cleanly changed!
        self.mirror_surf = surf
        self.mirror_state = state

        if self.result and self.result.solvable and self.mirror_step_index < len(self.result.steps):
            step = self.result.steps[self.mirror_step_index]
            slot = step.figure_index
            expected_board = tuple(
                tuple(1 if (step.board_after & (1 << (r * 8 + c))) else 0 for c in range(8))
                for r in range(8)
            )
            # Check if the user completed the expected step (either exact board match or expected slot used).
            slot_consumed = (state.shapes[slot] is None)
            all_refilled = (
                self.mirror_step_index == len(self.result.steps) - 1
                and all(s is not None for s in state.shapes)
            )
            if state.board == expected_board and (slot_consumed or all_refilled):
                self.mirror_step_states[self.mirror_step_index] = 'done'
                self.mirror_step_index += 1
                if self.mirror_step_index < len(self.result.steps):
                    self.mirror_status = f'Verified Step {self.mirror_step_index}! Now place Step {self.mirror_step_index + 1}.'
                    return
                # Final step of this round done! If new tray already spawned, solve next round immediately.
                if any(state.shapes):
                    self.board = [list(row) for row in state.board]
                    self.figures = [[[0] * 5 for _ in range(5)] for _ in range(3)]
                    for idx, sh in enumerate(state.shapes):
                        if sh is not None:
                            for r, row in enumerate(sh[:5]):
                                for c, bit in enumerate(row[:5]):
                                    self.figures[idx][r][c] = 1 if bit else 0
                    self.run_solve(keep_mirror=True)
                    self.mirror_status = 'Round complete! Auto-captured & solved next round — follow Step 1.'
                else:
                    self.mirror_status = 'All steps verified! Waiting for next tray...'
                return

        # If all steps were already done and a new tray arrived, or user played a different move -> re-solve!
        if any(state.shapes):
            self.board = [list(row) for row in state.board]
            self.figures = [[[0] * 5 for _ in range(5)] for _ in range(3)]
            for idx, sh in enumerate(state.shapes):
                if sh is not None:
                    for r, row in enumerate(sh[:5]):
                        for c, bit in enumerate(row[:5]):
                            self.figures[idx][r][c] = 1 if bit else 0
            self.run_solve(keep_mirror=True)
            self.mirror_status = 'Board updated on iPhone — re-solved live! Follow Step 1.'

    def execute_next_mirror_step(self):
        """Strictly execute ONLY the current step (Step 1 before Step 2, etc.) and verify on iPhone."""
        if not (self.result and self.result.solvable):
            return False
        if self.mirror_step_index >= len(self.result.steps):
            return self.capture_from_iphone(auto_solve=True)
        if self.mirror_window is None or self.mirror_state is None or self.mirror_surf is None:
            if not self.capture_from_iphone(auto_solve=False):
                return False
        step = self.result.steps[self.mirror_step_index]
        shot_path = Path(self._mirror_tmp.name) / 'gui_board.png'
        mid_path = Path(self._mirror_tmp.name) / 'gui_mid.png'
        try:
            focus_mirror_window(self.mirror_window)
            self.mirror_surf, self.mirror_state = capture_stable_state(self.mirror_window, shot_path)
            ok, new_surf, new_state, msg, ver = execute_mirror_step(
                self.mirror_window, self.mirror_state, self.mirror_surf, step,
                self.mirror_cal, shot_path, mid_path,
            )
        except PermissionError as exc:
            self.mirror_auto = False
            self.mirror_recovering = False
            self.mirror_step_states[self.mirror_step_index] = 'failed'
            self.mirror_status = ' '.join(str(exc).split())
            if 'macOS Accessibility permission' in self.mirror_status:
                self.mirror_status = (
                    'Enable macOS Accessibility for your terminal/app in System Settings → Privacy & Security → Accessibility.'
                )
            return False
        except (RuntimeError, OSError) as exc:
            if self.mirror_auto:
                self.wait_for_mirror_capture(str(exc))
                return False
            self.mirror_step_states[self.mirror_step_index] = 'failed'
            self.mirror_status = f'Step {self.mirror_step_index + 1} error: {str(exc)[:70]}'
            self.mirror_auto = False
            return False

        self.mirror_surf, self.mirror_state = new_surf, new_state
        if ok:
            if ver is not None and not ver.matched:
                if self.mirror_auto:
                    self.wait_for_mirror_capture('Shifted drop; checking the real board')
                    return False
                # Manual Run Step also needs a new plan after a verified shift.
                self.board = [list(row) for row in new_state.board]
                self.figures = [[[0] * 5 for _ in range(5)] for _ in range(3)]
                for idx, sh in enumerate(new_state.shapes):
                    if sh is not None:
                        for r, row in enumerate(sh[:5]):
                            for c, bit in enumerate(row[:5]):
                                self.figures[idx][r][c] = 1 if bit else 0
                if any(new_state.shapes):
                    self.run_solve(keep_mirror=True)
                    self.mirror_status = 'Shift verified; re-solved from the captured board.'
                else:
                    self.mirror_step_states[self.mirror_step_index] = 'done'
                    self.mirror_step_index += 1
                    self.mirror_status = f'Check: {msg}'
                return True
            self.mirror_step_states[self.mirror_step_index] = 'done'
            self.mirror_step_index += 1
            if self.mirror_step_index >= len(self.result.steps):
                self.mirror_status = f'All {len(self.result.steps)} step(s) verified exact! Capturing next round...'
            else:
                self.mirror_status = f'Step {self.mirror_step_index} verified exact! Ready for Step {self.mirror_step_index + 1}.'
            return True

        # User explicitly aborted (Esc or mouse takeover) -> stop Auto Mirror immediately.
        if msg.startswith('ABORTED:'):
            self.mirror_step_states[self.mirror_step_index] = 'failed'
            self.mirror_status = msg
            self.mirror_auto = False
            return False

        if self.mirror_auto:
            self.wait_for_mirror_capture(msg)
            return False

        self.mirror_step_states[self.mirror_step_index] = 'failed'
        self.mirror_status = f'Step {self.mirror_step_index + 1} did not land ({msg}). Retry before next step.'
        self.mirror_auto = False
        return False

    def wait_for_mirror_capture(self, reason):
        self.mirror_recovering = True
        self.mirror_cooldown = 1000
        self.mirror_status = f'Re-capturing: {reason[:74]} · Esc to stop'

    def selected_policy(self):
        if self.model_index < len(self.models):
            return LinearPolicy.load(self.models[self.model_index].path)
        return None

    def selected_model_label(self):
        if self.model_index < len(self.models):
            info = self.models[self.model_index]
            return f'{info.name}  ({info.algorithm.upper()} · {info.feature_set})'
        return 'Built-in safety heuristic'

    def clear_all(self):
        self.board = [[0] * 8 for _ in range(8)]
        self.clear_figures()
        self.error = ''

    def clear_figures(self):
        self.figures = [[[0] * 5 for _ in range(5)] for _ in range(3)]
        self.error = ''

    def apply_final_board_for_next_turn(self):
        if self.result and self.result.solvable:
            mask = self.result.final_board
            self.board = [[1 if (mask & (1 << (r * 8 + c))) else 0 for c in range(8)] for r in range(8)]
            self.clear_figures()
            self.mode = 'edit'
            self.result = None

    def run_solve(self, *, keep_mirror=False):
        shapes = [crop_shape(fig) for fig in self.figures]
        if not any(shapes):
            self.error = 'Draw at least one figure on the right before solving.'
            return
        self.error = ''
        policy = self.selected_policy()
        self.result = solve_board(self.board, shapes, policy=policy)
        self.result_model_label = self.selected_model_label()
        self.mode = 'result'
        if not keep_mirror:
            self.mirror_window = None
            self.mirror_state = None
            self.mirror_surf = None
            self.mirror_status = ''
        self._reset_mirror_steps()

    def _board_cell_at(self, pos):
        x, y = pos[0] - self.BOARD_ORIGIN[0], pos[1] - self.BOARD_ORIGIN[1]
        if 0 <= x < 8 * self.BOARD_PITCH and 0 <= y < 8 * self.BOARD_PITCH:
            return y // self.BOARD_PITCH, x // self.BOARD_PITCH
        return None

    def _fig_cell_at(self, pos):
        for idx, (ox, oy) in enumerate(self.FIG_ORIGINS):
            x, y = pos[0] - ox, pos[1] - oy
            if 0 <= x < 5 * self.FIG_PITCH and 0 <= y < 5 * self.FIG_PITCH:
                return idx, y // self.FIG_PITCH, x // self.FIG_PITCH
        return None

    def handle(self, event):
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                if self.mirror_auto:
                    self.mirror_auto = False
                    self.mirror_status = 'Auto Mirror stopped (Esc pressed).'
                elif self.mode == 'result':
                    self.mode = 'edit'
                else:
                    self.app.open_menu()
                return True
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.mirror_auto = False
                if self.mode == 'edit':
                    self.run_solve()
                else:
                    self.apply_final_board_for_next_turn()
                return True
        elif self.mode == 'edit':
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                cell = self._board_cell_at(event.pos)
                if cell is not None:
                    r, c = cell
                    val = 0 if self.board[r][c] else 1
                    self.board[r][c] = val
                    self.drag_target = ('board', val)
                    return True
                fcell = self._fig_cell_at(event.pos)
                if fcell is not None:
                    idx, r, c = fcell
                    val = 0 if self.figures[idx][r][c] else 1
                    self.figures[idx][r][c] = val
                    self.drag_target = ('fig', idx, val)
                    return True
            elif event.type == pygame.MOUSEMOTION and self.drag_target is not None:
                if self.drag_target[0] == 'board':
                    cell = self._board_cell_at(event.pos)
                    if cell is not None:
                        self.board[cell[0]][cell[1]] = self.drag_target[1]
                else:
                    fcell = self._fig_cell_at(event.pos)
                    if fcell is not None and fcell[0] == self.drag_target[1]:
                        self.figures[fcell[0]][fcell[1]][fcell[2]] = self.drag_target[2]
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                was_dragging = self.drag_target is not None
                self.drag_target = None
                if was_dragging:
                    return True
                pos = event.pos
                for idx, rect in enumerate(self.fig_clear_buttons):
                    if rect.collidepoint(pos):
                        self.figures[idx] = [[0] * 5 for _ in range(5)]
                        return True
                if self.edit_buttons['clear_all'].collidepoint(pos):
                    self.clear_all()
                elif self.edit_buttons['clear_figs'].collidepoint(pos):
                    self.clear_figures()
                elif self.edit_buttons['capture'].collidepoint(pos):
                    self.capture_from_iphone(auto_solve=True)
                elif self.edit_buttons['model'].collidepoint(pos):
                    self.model_index = (self.model_index + 1) % (len(self.models) + 1)
                elif self.edit_buttons['solve'].collidepoint(pos):
                    self.run_solve()
                elif self.edit_buttons['menu'].collidepoint(pos):
                    self.app.open_menu()
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            pos = event.pos
            if self.result and self.result.solvable:
                if self.result_buttons['exec_step'].collidepoint(pos):
                    self.mirror_auto = False
                    self.execute_next_mirror_step()
                elif self.result_buttons['auto'].collidepoint(pos):
                    self.mirror_auto = not self.mirror_auto
                    self.mirror_recovering = self.mirror_auto
                    self.mirror_cooldown = 0
                elif self.result_buttons['recapture'].collidepoint(pos):
                    self.capture_from_iphone(auto_solve=True)
                elif self.result_buttons['next_turn'].collidepoint(pos):
                    self.mirror_auto = False
                    self.apply_final_board_for_next_turn()
                elif self.result_buttons['edit'].collidepoint(pos):
                    self.mirror_auto = False
                    self.mode = 'edit'
                elif self.result_buttons['menu'].collidepoint(pos):
                    self.mirror_auto = False
                    self.app.open_menu()
            else:
                if self.cooked_buttons['edit'].collidepoint(pos):
                    self.mirror_auto = False
                    self.mode = 'edit'
                elif self.cooked_buttons['clear'].collidepoint(pos):
                    self.mirror_auto = False
                    self.clear_all()
                    self.mode = 'edit'
                    self.result = None
                elif self.cooked_buttons['menu'].collidepoint(pos):
                    self.app.open_menu()
        return True

    def tick(self, elapsed):
        if self.mirror_auto:
            if is_escape_pressed():
                self.mirror_auto = False
                self.mirror_status = 'Auto Mirror stopped (Esc). Live Watch active — drag Step manually!'
                return
            self.mirror_cooldown -= elapsed
            if self.mirror_cooldown > 0:
                return
            if (self.mirror_recovering or self.mode != 'result' or not self.result
                    or not self.result.solvable or self.mirror_step_index >= len(self.result.steps)):
                captured = self.capture_from_iphone(auto_solve=True)
                self.mirror_auto = True  # Manual capture resets the toggle; this is an automatic capture.
                if captured and self.result and self.result.solvable:
                    self.mirror_recovering = False
                    self.mirror_cooldown = 450
                    self.mirror_status = 'Fresh board and tray solved. Continuing Auto Mirror.'
                else:
                    self.wait_for_mirror_capture('Waiting for a readable board and solvable tray')
            elif self.execute_next_mirror_step():
                self.mirror_cooldown = 450
            return
        if self.mode != 'result':
            return
        # Co-pilot Live Watch: when Auto is OFF, poll iPhone every ~550ms to verify manual drags!
        if self.mirror_watch and self.mirror_window is not None:
            self.mirror_cooldown -= elapsed
            if self.mirror_cooldown <= 0:
                self.mirror_cooldown = 550
                self.poll_live_mirror()

    def draw(self, screen, fonts):
        screen.fill(BG)
        if self.mode == 'edit':
            self._draw_edit(screen, fonts)
        elif self.result and self.result.solvable:
            self._draw_steps(screen, fonts)
        else:
            self._draw_cooked(screen, fonts)
        if self.mirror_auto and (self.mode != 'result' or not self.result or not self.result.solvable):
            draw_text(screen, fonts['small'], 'Auto Mirror is waiting for a playable board. Esc to stop.',
                      SIZE[0] // 2, SIZE[1] - 24, GOLD, center=True)

    def _draw_edit(self, screen, fonts):
        mouse = pygame.mouse.get_pos()
        draw_text(screen, fonts['title'], 'Block Blast / Board Solver', 36, 20)
        draw_text(screen, fonts['small'], 'FILL YOUR CURRENT BOARD AND UP TO 3 FIGURES TO GET SAFE OPTIMAL PLACEMENTS', 38, 66, MUTED)

        # Left card: Initial 8x8 grid
        pygame.draw.rect(screen, PANEL, (36, 98, 412, 464), border_radius=14)
        draw_text(screen, fonts['section'], 'Fill the initial grid', 242, 114, INK, center=True)
        ox, oy = self.BOARD_ORIGIN
        pygame.draw.rect(screen, BOARD, (ox - 6, oy - 6, 8 * self.BOARD_PITCH + 10, 8 * self.BOARD_PITCH + 10), border_radius=10)
        for r in range(8):
            for c in range(8):
                rect = pygame.Rect(ox + c * self.BOARD_PITCH, oy + r * self.BOARD_PITCH,
                                   self.BOARD_PITCH - 2, self.BOARD_PITCH - 2)
                if self.board[r][c]:
                    draw_tile(screen, rect, '#9c77ec')
                else:
                    pygame.draw.rect(screen, CELL, rect, border_radius=4)
        filled_count = sum(sum(row) for row in self.board)
        draw_text(screen, fonts['small'], f'{filled_count}/64 cells filled  ·  Click & drag to paint',
                  242, 524, MUTED, center=True)

        # Right card: 3 custom 5x5 figures
        pygame.draw.rect(screen, PANEL, (468, 98, 552, 464), border_radius=14)
        draw_text(screen, fonts['section'], 'Fill the 3 figures', 744, 114, INK, center=True)
        for idx, (fx, fy) in enumerate(self.FIG_ORIGINS):
            draw_text(screen, fonts['body'], f'Figure {idx + 1}', fx + 70, fy - 28, MUTED, center=True)
            pygame.draw.rect(screen, BOARD, (fx - 4, fy - 4, 5 * self.FIG_PITCH + 6, 5 * self.FIG_PITCH + 6), border_radius=8)
            for r in range(5):
                for c in range(5):
                    rect = pygame.Rect(fx + c * self.FIG_PITCH, fy + r * self.FIG_PITCH,
                                       self.FIG_PITCH - 2, self.FIG_PITCH - 2)
                    if self.figures[idx][r][c]:
                        draw_tile(screen, rect, '#ff9553')
                    else:
                        pygame.draw.rect(screen, CELL, rect, border_radius=4)
            cbtn = self.fig_clear_buttons[idx]
            draw_button(screen, fonts['small'], cbtn, 'Clear', hover=cbtn.collidepoint(mouse))

        draw_text(screen, fonts['small'], 'Value model for board safety & scoring (click to cycle):', 498, 386, MUTED)
        mbtn = self.edit_buttons['model']
        draw_button(screen, fonts['body'], mbtn, self.selected_model_label(), hover=mbtn.collidepoint(mouse))
        draw_text(screen, fonts['small'], 'Optimizes line clears, trained value, and next-round piece survival (40 shapes).',
                  498, 466, MUTED)
        if self.error:
            draw_text(screen, fonts['body'], self.error, 498, 504, ROSE)

        draw_button(screen, fonts['body'], self.edit_buttons['clear_all'], 'Clear All',
                    hover=self.edit_buttons['clear_all'].collidepoint(mouse))
        draw_button(screen, fonts['body'], self.edit_buttons['clear_figs'], 'Clear Figures',
                    hover=self.edit_buttons['clear_figs'].collidepoint(mouse))
        draw_button(screen, fonts['body'], self.edit_buttons['capture'], 'Capture iPhone',
                    active=self.mirror_window is not None, hover=self.edit_buttons['capture'].collidepoint(mouse))
        draw_button(screen, fonts['body'], self.edit_buttons['solve'], 'Solve  [Enter]',
                    accent=True, hover=self.edit_buttons['solve'].collidepoint(mouse))
        draw_button(screen, fonts['body'], self.edit_buttons['menu'], 'Menu  [Esc]',
                    hover=self.edit_buttons['menu'].collidepoint(mouse))

    def _draw_steps(self, screen, fonts):
        mouse = pygame.mouse.get_pos()
        res = self.result
        draw_text(screen, fonts['title'], 'Placement Steps', 36, 20)
        font = fonts['small']
        label = self.result_model_label
        if label != 'Built-in safety heuristic':
            label = f'Agent: {label}'
        right = SIZE[0] - 36
        full_label = label
        while font.size(label)[0] > right - 330:
            full_label = full_label[:-1]
            label = full_label + '...'
        draw_text(screen, font, label, right - font.size(label)[0], 32, MUTED)
        safety_color = MINT if res.fit_count >= 36 else GOLD if res.fit_count >= 24 else ROSE
        summary = (f'+{res.total_reward} pts  ·  {res.total_lines} cleared line(s)  ·  '
                   f'Next-round safety: {res.fit_count}/{res.total_standard} pieces fit ({res.critical_fit}/5 big)  ·  '
                   f'{res.isolated_holes} isolated hole(s)')
        draw_text(screen, fonts['small'], summary, 38, 68, safety_color)

        pygame.draw.rect(screen, PANEL, (36, 100, 984, 464), border_radius=16)
        count = len(res.steps)
        pitch = 33
        board_px = 8 * pitch
        gap = 36
        total_w = count * board_px + (count - 1) * gap
        start_x = (SIZE[0] - total_w) // 2
        board_y = 206

        for i, step in enumerate(res.steps):
            bx = start_x + i * (board_px + gap)
            cx = bx + board_px // 2
            st_flag = self.mirror_step_states[i] if i < len(self.mirror_step_states) else 'pending'
            if st_flag == 'done':
                badge_txt, badge_col = 'DONE', MINT
            elif st_flag == 'failed':
                badge_txt, badge_col = 'RETRY', ROSE
            elif i == self.mirror_step_index:
                badge_txt, badge_col = 'NEXT', GOLD
            else:
                badge_txt, badge_col = 'LOCKED', MUTED
            draw_text(screen, fonts['section'], f'Step {i + 1} (Fig {step.figure_index + 1})', cx, 118, INK, center=True)
            draw_text(screen, fonts['small'], f'[{badge_txt}]  Lines: {step.lines_cleared}  (+{step.reward} pts)',
                      cx, 152, badge_col, center=True)
            pygame.draw.rect(screen, BOARD, (bx - 5, board_y - 5, board_px + 8, board_px + 8), border_radius=10)
            if i == self.mirror_step_index and st_flag != 'done':
                pygame.draw.rect(screen, GOLD, (bx - 6, board_y - 6, board_px + 10, board_px + 10), 2, border_radius=10)
            elif st_flag == 'done':
                pygame.draw.rect(screen, MINT, (bx - 6, board_y - 6, board_px + 10, board_px + 10), 2, border_radius=10)
            placed_only = step.board_placed ^ step.board_before
            for r in range(8):
                for c in range(8):
                    bit = 1 << (r * 8 + c)
                    rect = pygame.Rect(bx + c * pitch, board_y + r * pitch, pitch - 2, pitch - 2)
                    if placed_only & bit:
                        draw_tile(screen, rect, '#ff9553')
                    elif step.board_before & bit:
                        draw_tile(screen, rect, '#64a0ff')
                    else:
                        pygame.draw.rect(screen, CELL, rect, border_radius=4)
                    if step.cleared_mask & bit:
                        pygame.draw.rect(screen, GOLD, rect, 2, border_radius=4)
            draw_text(screen, fonts['small'], f'Row {step.row + 1}, Col {step.col + 1}',
                      cx, board_y + board_px + 14, MUTED, center=True)

        footer = (
            self.mirror_status if self.mirror_auto and self.mirror_recovering else
            'AUTO MIRROR RUNNING — press Esc or move mouse to stop immediately' if self.mirror_auto else
            (self.mirror_status or 'Orange = placed piece  ·  Blue = existing blocks  ·  Gold outline = cleared line(s)')
        )
        draw_text(screen, fonts['small'], footer[:112], SIZE[0] // 2, 528,
                  ROSE if self.mirror_auto else (MINT if self.mirror_status else MUTED), center=True)

        step_label = (f'Run Step {self.mirror_step_index + 1}' if self.mirror_step_index < len(res.steps)
                      else 'Capture Next Round')
        draw_button(screen, fonts['body'], self.result_buttons['exec_step'], step_label,
                    accent=True, hover=self.result_buttons['exec_step'].collidepoint(mouse))
        auto_rect = self.result_buttons['auto']
        if self.mirror_auto:
            pygame.draw.rect(screen, '#7a2538', auto_rect, border_radius=8)
            pygame.draw.rect(screen, ROSE, auto_rect, 2, border_radius=8)
            draw_text(screen, fonts['body'], 'STOP [Esc]', auto_rect.centerx, auto_rect.y + 12, INK, center=True)
        else:
            draw_button(screen, fonts['body'], auto_rect, 'Auto Mirror',
                        hover=auto_rect.collidepoint(mouse))
        draw_button(screen, fonts['small'], self.result_buttons['recapture'], 'Re-Capture',
                    hover=self.result_buttons['recapture'].collidepoint(mouse))
        draw_button(screen, fonts['small'], self.result_buttons['next_turn'], 'Next Turn',
                    hover=self.result_buttons['next_turn'].collidepoint(mouse))
        draw_button(screen, fonts['small'], self.result_buttons['edit'], 'Edit Board',
                    hover=self.result_buttons['edit'].collidepoint(mouse))
        draw_button(screen, fonts['small'], self.result_buttons['menu'], 'Menu  [Esc]',
                    hover=self.result_buttons['menu'].collidepoint(mouse))

    def _draw_cooked(self, screen, fonts):
        mouse = pygame.mouse.get_pos()
        draw_text(screen, fonts['title'], 'Block Blast / Board Solver', 36, 20)
        card = pygame.Rect(198, 148, 660, 210)
        pygame.draw.rect(screen, '#2c1726', card, border_radius=18)
        pygame.draw.rect(screen, ROSE, card, 2, border_radius=18)
        draw_text(screen, fonts['hero'], 'You are cooked!', SIZE[0] // 2, 198, ROSE, center=True)
        draw_text(screen, fonts['body'], 'No legal placement sequence exists for these figures on this board.',
                  SIZE[0] // 2, 286, INK, center=True)
        draw_text(screen, fonts['section'], 'Ready for next turn?', SIZE[0] // 2, 392, MUTED, center=True)
        draw_button(screen, fonts['body'], self.cooked_buttons['edit'], 'Edit Board',
                    accent=True, hover=self.cooked_buttons['edit'].collidepoint(mouse))
        draw_button(screen, fonts['body'], self.cooked_buttons['clear'], 'Clear & Start Fresh',
                    hover=self.cooked_buttons['clear'].collidepoint(mouse))
        draw_button(screen, fonts['body'], self.cooked_buttons['menu'], 'Back to Menu  [Esc]',
                    hover=self.cooked_buttons['menu'].collidepoint(mouse))


class DashboardApp:
    """Top-level unified Pygame application hosting all views."""
    def __init__(self, screen, models_dir=DEFAULT_MODELS_DIR):
        self.screen = screen
        self.models_dir = Path(models_dir)
        self.fonts = {
            name: pygame.font.Font(None, px)
            for name, px in (('hero', 64), ('title', 40), ('score', 64), ('section', 28), ('body', 23), ('small', 19))
        }
        self.view = MenuView(self)

    def open_menu(self):
        self.view = MenuView(self)

    def open_human(self, seed=101):
        self.view = HumanPlayView(self, seed=seed)

    def open_train_setup(self, prefill=None):
        self.view = TrainSetupView(self, prefill=prefill)

    def open_live_training(self, trainer, save_path, budget_kwargs, delay):
        self.view = LiveTrainingView(self, trainer, save_path, budget_kwargs, delay)

    def open_model_select(self):
        self.view = ModelSelectView(self)

    def open_ai_play(self, checkpoint_path, seed=101, delay=0.35, max_steps=300, tray_search=False):
        self.view = AIPlayView(self, checkpoint_path, seed=seed, delay=delay, max_steps=max_steps, tray_search=tray_search)

    def open_solver(self):
        self.view = SolverView(self)

    def handle(self, event):
        if event.type == pygame.QUIT:
            if isinstance(self.view, LiveTrainingView):
                self.view.stop_and_save()
            return False
        return self.view.handle(event)

    def tick(self, elapsed):
        self.view.tick(elapsed)

    def draw(self):
        self.view.draw(self.screen, self.fonts)


def run_dashboard(models_dir=DEFAULT_MODELS_DIR):
    try:
        pygame.display.init()
        pygame.font.init()
        screen = pygame.display.set_mode(SIZE)
        pygame.display.set_caption('Block Blast — RL Studio')
        app = DashboardApp(screen, models_dir=models_dir)
        clock = pygame.time.Clock()
        print(f'Block Blast Studio opened ({pygame.display.get_driver()}).', flush=True)
        while True:
            elapsed = clock.tick(60)
            if not all(app.handle(event) for event in pygame.event.get()):
                break
            app.tick(elapsed)
            app.draw()
            pygame.display.flip()
    except pygame.error as exc:
        raise RuntimeError(f'Could not open or run the Pygame dashboard: {exc}') from exc
    finally:
        pygame.quit()
