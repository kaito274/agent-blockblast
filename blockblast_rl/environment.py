"""Seeded access to the existing game plus a fast, read-only lookahead."""
from copy import deepcopy
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from random import Random
from typing import NamedTuple

engine_path = Path(__file__).resolve().parents[1] / 'Block-Blast-App' / 'game.py'
if not engine_path.is_file():
    raise ImportError(f'Clone Block-Blast-App alongside blockblast_rl: {engine_path} is missing')
_spec = spec_from_file_location('_blockblast_upstream', engine_path)
_engine = module_from_spec(_spec)
_spec.loader.exec_module(_engine)

SIZE = 8
FULL = (1 << 64) - 1
ROWS = tuple(255 << (SIZE * r) for r in range(SIZE))
COLS = tuple(0x0101010101010101 << c for c in range(SIZE))


class _SeededGame(_engine.BlockBlast):
    def __init__(self, seed):
        self.rng = Random(seed)
        super().__init__()

    def _refreshActions(self):
        self.actions = [self.rng.randrange(self.TOTAL_BLOCKS) for _ in range(3)]


class Action(NamedTuple):
    slot: int
    row: int
    col: int


@dataclass(frozen=True)
class Observation:
    board: tuple
    pieces: tuple
    combo: int
    combo_expires: int
    score: int


@dataclass(frozen=True)
class Transition:
    observation: Observation
    reward: int
    terminated: bool


@dataclass(frozen=True)
class Candidate:
    action: Action
    board: int
    reward: int
    combo: int
    combo_expires: int
    pieces_left: int  # Before any random tray refill.


def pack(board):
    return sum(1 << (r * SIZE + c) for r, row in enumerate(board) for c, v in enumerate(row) if v)


def _placement_table():
    table = {}
    for piece, shape in _engine.BlockBlast.BLOCKS.items():
        h, w = len(shape), len(shape[0])
        base = pack(shape)
        table[piece] = tuple(
            (row, col, base << (SIZE * row + col), ROWS[row:row + h] + COLS[col:col + w])
            for row in range(SIZE - h + 1) for col in range(SIZE - w + 1)
        )
    return table


PLACEMENTS = _placement_table()
SHAPES = {piece: tuple(map(tuple, shape)) for piece, shape in _engine.BlockBlast.BLOCKS.items()}
BLOCK_SIZES = _engine.BlockBlast.BLOCKS_SIZE
COMBO_EXPIRE = _engine.BlockBlast.COMBO_EXPIRE


def _legal(pieces, board):
    for slot, piece in enumerate(pieces):
        if piece != -1:
            for row, col, mask, touched in PLACEMENTS[piece]:
                if not board & mask:
                    yield slot, piece, row, col, mask, touched


class Environment:
    def __init__(self, seed=None):
        self.reset(seed)

    def reset(self, seed=None):
        self.game = _SeededGame(seed)
        return self.observation()

    def observation(self):
        g = self.game
        return Observation(tuple(map(tuple, g.board)), tuple(g.actions), g.combo, g.comboExpires, g.score)

    def legal_actions(self):
        return [Action(slot, row, col) for slot, _, row, col, _, _ in _legal(self.game.actions, pack(self.game.board))]

    def step(self, action):
        slot, row, col = action
        if not (0 <= slot < 3 and 0 <= row < SIZE and 0 <= col < SIZE):
            raise ValueError(f'Out-of-range action: {action}')
        before = self.game.score
        if not self.game.placePiece(slot, col, row):
            raise ValueError(f'Illegal placement: {action}')
        obs = self.observation()
        game_over = next(_legal(obs.pieces, pack(obs.board)), None) is None
        return Transition(obs, obs.score - before, game_over)

    def copy(self):
        return deepcopy(self)


def candidate_moves(observation):
    """Predict immediate results without mutating the game or sampling future pieces."""
    board = pack(observation.board)
    pieces_left = sum(piece != -1 for piece in observation.pieces) - 1
    for slot, piece, row, col, mask, touched in _legal(observation.pieces, board):
        filled = board | mask
        removed, lines = 0, 0
        for line in touched:
            if filled & line == line:
                removed |= line
                lines += 1
        after = filled ^ removed
        combo = observation.combo
        reward = BLOCK_SIZES[piece]
        if lines:
            # The engine increases the multiplier once for each simultaneous line.
            reward += 10 * (lines * combo + lines * (lines + 1) // 2)
            reward += 300 if not after else 0
            combo += lines
            expires = COMBO_EXPIRE
        else:
            expires = observation.combo_expires - 1
            if expires == 0:
                combo, expires = 0, COMBO_EXPIRE
        yield Candidate(Action(slot, row, col), after, reward, combo, expires, pieces_left)
