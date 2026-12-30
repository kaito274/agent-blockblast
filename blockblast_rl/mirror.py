"""macOS iPhone Mirroring vision parser, closed-loop drag controller, and auto-player.

Zero extra pip dependencies beyond the project's Pygame CE:
- CoreGraphics (ctypes) locates the iPhone Mirroring window and posts smooth mouse drags.
- macOS `screencapture` + Pygame parses the 8x8 board and 3 tray pieces directly.
- Closed-loop visual servoing while holding the mouse guarantees exact tile placement.
- Uses `blockblast_rl.solver.solve_board` + any trained RL checkpoint to play automatically.

Permissions required in macOS System Settings -> Privacy & Security:
  - Accessibility (for mouse drags)
  - Screen Recording (for reading the iPhone Mirroring window)
"""
import argparse
import ctypes
import ctypes.util
import json
import math
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .policy import LinearPolicy
from .solver import solve_board

CALIBRATION_PATH = Path.home() / '.blockblast_rl_mirror.json'
MODELS_DIR = Path(__file__).resolve().parents[1] / 'models'

# CoreGraphics constants
kCGEventMouseMoved = 5
kCGEventLeftMouseDown = 1
kCGEventLeftMouseUp = 2
kCGEventLeftMouseDragged = 6
kCGMouseButtonLeft = 0
kCGHIDEventTap = 0
kCGMouseEventDeltaX = 4
kCGMouseEventDeltaY = 5
kCGEventSourceStateCombinedSessionState = 0
kVK_Escape = 53

# Empirically measured iPhone Mirroring Block Blast drag response
DEFAULT_GAIN_X = 1.22
DEFAULT_GAIN_Y = 1.58
DEFAULT_LIFT_Y = -70.0


class CGPoint(ctypes.Structure):
    _fields_ = [('x', ctypes.c_double), ('y', ctypes.c_double)]


@dataclass(frozen=True)
class MirrorWindow:
    window_id: int
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class ParsedMirrorState:
    board: tuple[tuple[int, ...], ...]
    shapes: tuple  # 3-tuple of cropped 2D tuples or None
    slot_centers: tuple  # 3-tuple of (screen_x, screen_y) or None
    board_rect_px: tuple[int, int, int, int]  # (x0, y0, x1, y1) in captured image px
    scale_x: float
    scale_y: float


def _load_cg():
    cg = ctypes.cdll.LoadLibrary(ctypes.util.find_library('CoreGraphics'))
    cf = ctypes.cdll.LoadLibrary(ctypes.util.find_library('CoreFoundation'))
    app = ctypes.cdll.LoadLibrary(ctypes.util.find_library('ApplicationServices'))

    app.AXIsProcessTrusted.restype = ctypes.c_bool

    cg.CGEventCreate.argtypes = [ctypes.c_void_p]
    cg.CGEventCreate.restype = ctypes.c_void_p
    cg.CGEventGetLocation.argtypes = [ctypes.c_void_p]
    cg.CGEventGetLocation.restype = CGPoint
    cg.CGEventCreateMouseEvent.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, CGPoint, ctypes.c_uint32
    ]
    cg.CGEventCreateMouseEvent.restype = ctypes.c_void_p
    cg.CGEventSetIntegerValueField.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int64]
    cg.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    cg.CGEventSourceKeyState.argtypes = [ctypes.c_int32, ctypes.c_uint16]
    cg.CGEventSourceKeyState.restype = ctypes.c_bool
    cg.CFRelease.argtypes = [ctypes.c_void_p]
    cg.CGWindowListCopyWindowInfo.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    cg.CGWindowListCopyWindowInfo.restype = ctypes.c_void_p

    cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
    cf.CFArrayGetCount.restype = ctypes.c_long
    cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
    cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
    cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cf.CFDictionaryGetValue.restype = ctypes.c_void_p
    cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
    cf.CFStringGetCString.restype = ctypes.c_bool
    cf.CFNumberGetValue.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    cf.CFNumberGetValue.restype = ctypes.c_bool
    return cg, cf, app


def is_accessibility_trusted():
    _, _, app = _load_cg()
    return bool(app.AXIsProcessTrusted())


def mouse_position():
    """Return current global macOS screen cursor coordinates (x, y)."""
    cg, _, _ = _load_cg()
    ev = cg.CGEventCreate(None)
    try:
        pt = cg.CGEventGetLocation(ev)
        return pt.x, pt.y
    finally:
        cg.CFRelease(ev)


def find_mirror_window():
    """Locate the on-screen macOS iPhone Mirroring window via CoreGraphics."""
    cg, cf, _ = _load_cg()

    def cfstr(text):
        return cf.CFStringCreateWithCString(None, text.encode('utf-8'), 0x08000100)

    def py_str(ptr):
        if not ptr:
            return ''
        buf = ctypes.create_string_buffer(256)
        return buf.value.decode('utf-8', errors='ignore') if cf.CFStringGetCString(ptr, buf, 256, 0x08000100) else ''

    def py_num(ptr):
        if not ptr:
            return None
        val = ctypes.c_double()
        return val.value if cf.CFNumberGetValue(ptr, 13, ctypes.byref(val)) else None

    k_owner, k_bounds, k_num = cfstr('kCGWindowOwnerName'), cfstr('kCGWindowBounds'), cfstr('kCGWindowNumber')
    k_x, k_y, k_w, k_h = cfstr('X'), cfstr('Y'), cfstr('Width'), cfstr('Height')
    arr = cg.CGWindowListCopyWindowInfo(1 | 16, 0)  # kCGWindowListOptionOnScreenOnly | ExcludeDesktopElements
    if not arr:
        return None
    try:
        for i in range(cf.CFArrayGetCount(arr)):
            entry = cf.CFArrayGetValueAtIndex(arr, i)
            owner = py_str(cf.CFDictionaryGetValue(entry, k_owner))
            if 'iphone mirroring' in owner.lower():
                bounds = cf.CFDictionaryGetValue(entry, k_bounds)
                w = py_num(cf.CFDictionaryGetValue(bounds, k_w)) or 0.0
                h = py_num(cf.CFDictionaryGetValue(bounds, k_h)) or 0.0
                if w > 180 and h > 350:
                    return MirrorWindow(
                        window_id=int(py_num(cf.CFDictionaryGetValue(entry, k_num)) or 0),
                        x=py_num(cf.CFDictionaryGetValue(bounds, k_x)) or 0.0,
                        y=py_num(cf.CFDictionaryGetValue(bounds, k_y)) or 0.0,
                        width=w,
                        height=h,
                    )
    finally:
        cg.CFRelease(arr)
    return None


def capture_window(window, out_path):
    """Capture the iPhone Mirroring window to PNG and return a Pygame Surface."""
    import pygame

    res = subprocess.run(
        ['screencapture', '-x', '-o', '-l', str(window.window_id), str(out_path)],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f'screencapture failed (grant Screen Recording permission): {res.stderr.strip()}')
    return pygame.image.load(str(out_path))


def _color_dist(c1, c2):
    return abs(c1[0] - c2[0]) + abs(c1[1] - c2[1]) + abs(c1[2] - c2[2])


def _sample_bg(surf):
    w, h = surf.get_size()
    # Clean side margin above the board (avoids score text and heart icon).
    samples = [
        surf.get_at((int(w * 0.06), int(h * 0.24)))[:3],
        surf.get_at((int(w * 0.94), int(h * 0.24)))[:3],
        surf.get_at((int(w * 0.06), int(h * 0.70)))[:3],
        surf.get_at((int(w * 0.94), int(h * 0.70)))[:3],
    ]
    return tuple(sorted(s[i] for s in samples)[len(samples) // 2] for i in range(3))


def detect_board_rect(surf, bg=None):
    """Auto-detect the exact square 8x8 board pixel bounds (x0, y0, x1, y1)."""
    w, h = surf.get_size()
    if bg is None:
        bg = _sample_bg(surf)
    bg_lum = sum(bg)

    def is_board_pixel(c):
        # Works whether cells are dark empty squares OR bright filled tiles!
        return abs(sum(c) - bg_lum) > 42 or _color_dist(c, bg) > 48

    # Find horizontal bounds across the central band of the board (y = 34%..62%).
    board_cols = []
    for x in range(int(w * 0.04), int(w * 0.96)):
        cnt = sum(1 for y in range(int(h * 0.34), int(h * 0.62), 4) if is_board_pixel(surf.get_at((x, y))[:3]))
        if cnt > 40:
            board_cols.append(x)
    if not board_cols:
        raise RuntimeError('Could not detect the 8x8 Block Blast board in the iPhone Mirroring window.')
    x0, x1 = min(board_cols), max(board_cols)
    board_size = x1 - x0

    # Find the clean bottom edge y1 (below y1 is pure tray background, never header/score UI),
    # then derive y0 = y1 - board_size since the 8x8 board is a perfect square.
    y1 = None
    for y in range(int(h * 0.69), int(h * 0.45), -1):
        cnt = sum(1 for x in range(x0 + 10, x1 - 10, 4) if is_board_pixel(surf.get_at((x, y))[:3]))
        if cnt > 60:
            y1 = y
            break
    if y1 is None:
        raise RuntimeError('Could not detect the bottom edge of the 8x8 board.')
    y0 = max(0, y1 - board_size)

    # A bright decorative frame and its shadow also differ from the phone
    # background. Look inside those coarse bounds for the shared transition
    # from a bright rim to the darker playfield, not individual tile bevels.
    margin = max(1, round(board_size * 0.045))
    sample_x = range(x0 + 2 * margin, x1 - 2 * margin, 4)
    sample_y = range(y0 + 2 * margin, y1 - 2 * margin, 4)

    def inner_edge(candidates, across, vertical, entering):
        best_pos, best_jump = None, 80
        for p in candidates:
            jumps = []
            for q in across:
                a, b = ((p - 1, q), (p, q)) if vertical else ((q, p - 1), (q, p))
                jump = sum(surf.get_at(a)[:3]) - sum(surf.get_at(b)[:3])
                jumps.append(jump if entering else -jump)
            jumps.sort()
            if jumps and jumps[len(jumps) // 2] > best_jump:
                best_pos, best_jump = p, jumps[len(jumps) // 2]
        return best_pos

    # The coarse bounds are inclusive, and a transition at p compares p - 1 to p.
    left = inner_edge(range(max(1, x0), min(w, x0 + margin + 1)), sample_y, True, True)
    right = inner_edge(range(max(1, x1 - margin + 1), min(w, x1 + 2)), sample_y, True, False)
    bottom = inner_edge(range(y1 - margin + 1, y1 + 1), sample_x, False, False)
    if left is not None and right is not None and bottom is not None:
        # Only use the inset if the top rim independently confirms a square.
        square_top = bottom - (right - left)
        tolerance = max(2, round(board_size * 0.01))
        top = inner_edge(range(max(1, square_top - tolerance), square_top + tolerance + 1),
                         sample_x, False, True)
        if top is not None:
            return left, top, right - 1, bottom - 1
    return x0, y0, x1, y1


def parse_mirror_surface(surf, window):
    """Parse 8x8 board occupancy and up to 3 custom tray shapes from a window capture."""
    w, h = surf.get_size()
    scale_x = w / window.width
    scale_y = h / window.height
    bg = _sample_bg(surf)
    x0, y0, x1, y1 = detect_board_rect(surf, bg)
    cw = (x1 - x0 + 1) / 8.0
    ch = (y1 - y0 + 1) / 8.0

    # Sample the bevel ring as well as the interior for 3D tiles.
    def cell_patch(cx0, cy0, w_step, h_step, offsets=(0.16, 0.50, 0.84)):
        return [
            surf.get_at((int(cx0 + fx * w_step), int(cy0 + fy * h_step)))[:3]
            for fy in offsets
            for fx in offsets
        ]

    patches = []
    for r in range(8):
        for c in range(8):
            cx, cy = x0 + c * cw, y0 + r * ch
            pts = cell_patch(cx, cy, cw, ch)
            interior = cell_patch(cx, cy, cw, ch, (0.28, 0.50, 0.72))
            patches.append((r, c, pts, sorted(map(sum, interior))[4]))
    # Rank by interior brightness, rather than by flatness: empty wells can have textured rims.
    # Keep the sample small so empty wells still form a majority on an 85%-full board.
    darkest = sorted(patches, key=lambda item: item[3])[:16]
    empty_patch = [tuple(sorted(rgb[i] for rgb in samples)[len(darkest) // 2] for i in range(3))
                   for samples in zip(*(item[2] for item in darkest))]

    board = [[0] * 8 for _ in range(8)]
    for r, c, pts, _ in patches:
        lums = list(map(sum, pts))
        spread = max(lums) - min(lums)
        # Compare corresponding points so repeating texture is not mistaken for a tile bevel.
        hits = sum(
            1 for rgb, empty_rgb in zip(pts, empty_patch)
            if _color_dist(rgb, empty_rgb) > 55 or sum(rgb) - sum(empty_rgb) > 48
        )
        if hits >= 4 or (spread > 65 and hits >= 2):
            board[r][c] = 1

    # Parse 3 tray slots strictly inside the board's horizontal span (x0..x1) and above the ad banner,
    # so the iPhone's outer bezel and bottom ad banner never leak into the tray bounding box.
    bw = x1 - x0 + 1
    ty0 = min(h - 1, y1 + int(ch * 0.65))
    # The tray's lower edge is window-relative, not tied to the board cell size.
    ty1 = min(h - 1, int(h * 0.85))
    mini_cell = cw * 0.437  # Official Block Blast tray mini-tile is ~43.7% of board cell size.

    # Read the background beside the tray at the same height as each sample.
    # A theme or gradient can make the tray brighter than the header background.
    margin_x = (max(0, x0 - 8), max(0, x0 - 3), min(w - 1, x1 + 3), min(w - 1, x1 + 8))
    tray_background = {}
    for y in range(ty0, ty1):
        samples = [surf.get_at((x, y))[:3] for x in margin_x]
        tray_background[y] = min(samples, key=lambda rgb: sum(_color_dist(rgb, other) for other in samples))

    def is_tray_color(rgb, local_bg):
        lum = sum(rgb)
        local_lum = sum(local_bg)
        return lum > local_lum + 36 or (_color_dist(rgb, local_bg) > 52 and lum > local_lum - 18)

    def is_tray_bevel(x, y):
        rgb = surf.get_at((x, y))[:3]
        local_bg = tray_background[y]
        if is_tray_color(rgb, local_bg):
            return True
        if x + 2 < x1 and y + 2 < ty1:
            rx = surf.get_at((x + 2, y))[:3]
            ry = surf.get_at((x, y + 2))[:3]
            if _color_dist(rgb, rx) + _color_dist(rgb, ry) > 48 and _color_dist(rgb, local_bg) > 25:
                return True
        return False

    shapes = []
    slot_centers = []
    slot_x_ranges = (
        (x0, x0 + int(bw * 0.34)),
        (x0 + int(bw * 0.34), x0 + int(bw * 0.66)),
        (x0 + int(bw * 0.66), x1),
    )
    for sx0, sx1 in slot_x_ranges:
        pts = [
            (x, y)
            for y in range(ty0, ty1, 2)
            for x in range(sx0, sx1, 2)
            if is_tray_bevel(x, y)
        ]
        if len(pts) < 25:
            shapes.append(None)
            slot_centers.append(None)
            continue
        px0, px1 = min(p[0] for p in pts), max(p[0] for p in pts)
        py0, py1 = min(p[1] for p in pts), max(p[1] for p in pts)
        cols = max(1, min(5, round((px1 - px0 + 1) / mini_cell)))
        rows = max(1, min(5, round((py1 - py0 + 1) / mini_cell)))
        step_x = (px1 - px0 + 1) / cols
        step_y = (py1 - py0 + 1) / rows
        grid = []
        for r in range(rows):
            row_bits = []
            for c in range(cols):
                c_pts = cell_patch(px0 + c * step_x, py0 + r * step_y, step_x, step_y)
                c_lums = [sum(p) for p in c_pts]
                c_spread = max(c_lums) - min(c_lums)
                backgrounds = [tray_background[int(py0 + (r + frac) * step_y)]
                               for frac in (0.16, 0.50, 0.84) for _ in range(3)]
                hits = sum(is_tray_color(rgb, local) for rgb, local in zip(c_pts, backgrounds))
                contrast = any(_color_dist(rgb, local) > 25 for rgb, local in zip(c_pts, backgrounds))
                filled = int(hits >= 3 or (c_spread > 48 and contrast))
                row_bits.append(filled)
            grid.append(tuple(row_bits))
        # Crop any empty border rows/columns so shapes are always tight.
        coords = [(r, c) for r, row in enumerate(grid) for c, v in enumerate(row) if v]
        if not coords:
            shapes.append(None)
            slot_centers.append(None)
        else:
            r0, r1 = min(r for r, _ in coords), max(r for r, _ in coords)
            c0, c1 = min(c for _, c in coords), max(c for _, c in coords)
            cropped = tuple(tuple(grid[r][c] for c in range(c0, c1 + 1)) for r in range(r0, r1 + 1))
            shapes.append(cropped)
            center_x = window.x + ((px0 + px1) / 2.0) / scale_x
            center_y = window.y + ((py0 + py1) / 2.0) / scale_y
            slot_centers.append((center_x, center_y))

    return ParsedMirrorState(
        board=tuple(tuple(row) for row in board),
        shapes=tuple(shapes),
        slot_centers=tuple(slot_centers),
        board_rect_px=(x0, y0, x1, y1),
        scale_x=scale_x,
        scale_y=scale_y,
    )


def _post_mouse(cg, event_type, x, y, dx=0, dy=0):
    ev = cg.CGEventCreateMouseEvent(None, event_type, CGPoint(x, y), kCGMouseButtonLeft)
    try:
        if dx or dy:
            cg.CGEventSetIntegerValueField(ev, kCGMouseEventDeltaX, int(round(dx)))
            cg.CGEventSetIntegerValueField(ev, kCGMouseEventDeltaY, int(round(dy)))
        cg.CGEventPost(kCGHIDEventTap, ev)
    finally:
        cg.CFRelease(ev)


def focus_mirror_window(window):
    """Click a safe neutral spot above the board to bring iPhone Mirroring into focus."""
    cg, _, app = _load_cg()
    if not app.AXIsProcessTrusted():
        raise PermissionError(
            'macOS Accessibility permission is not granted.\n'
            'Enable your terminal/app in: System Settings -> Privacy & Security -> Accessibility'
        )
    fx = window.x + window.width * 0.5
    fy = window.y + window.height * 0.23
    _post_mouse(cg, kCGEventMouseMoved, fx, fy)
    time.sleep(0.04)
    _post_mouse(cg, kCGEventLeftMouseDown, fx, fy)
    time.sleep(0.04)
    _post_mouse(cg, kCGEventLeftMouseUp, fx, fy)
    time.sleep(0.18)


class MirrorAborted(Exception):
    """Raised immediately when the user presses Esc or grabs/moves the mouse during a drag."""


def is_escape_pressed():
    """Global macOS check for Escape key (works even when iPhone Mirroring has focus)."""
    cg, _, _ = _load_cg()
    return bool(cg.CGEventSourceKeyState(kCGEventSourceStateCombinedSessionState, kVK_Escape))


def check_user_abort(expected_pos=None, takeover_px=45.0):
    """Raise MirrorAborted if user pressed Esc, hit top-left fail-safe, or pulled the mouse away."""
    if is_escape_pressed():
        raise MirrorAborted('Stopped by Escape key')
    mx, my = mouse_position()
    if mx < 10 and my < 10:
        raise MirrorAborted('Stopped by top-left fail-safe')
    if expected_pos is not None:
        if abs(mx - expected_pos[0]) > takeover_px or abs(my - expected_pos[1]) > takeover_px:
            raise MirrorAborted('Stopped: you moved the mouse')


def _drag_step_to(cg, cur_x, cur_y, target_x, target_y, steps=20, duration=0.25):
    distance = math.hypot(target_x - cur_x, target_y - cur_y)
    steps = max(1, steps, math.ceil(1.5 * distance / 12.0))
    duration = max(duration, distance / 400.0)
    step_delay = duration / max(1, steps)
    px, py = cur_x, cur_y
    for i in range(1, steps + 1):
        check_user_abort(expected_pos=(px, py))
        t = i / steps
        eased = t * t * (3.0 - 2.0 * t)
        nx = cur_x + (target_x - cur_x) * eased
        ny = cur_y + (target_y - cur_y) * eased
        _post_mouse(cg, kCGEventLeftMouseDragged, nx, ny, dx=nx - px, dy=ny - py)
        px, py = nx, ny
        time.sleep(step_delay)
    return target_x, target_y


def _find_floating_piece_center(before_surf, mid_surf, board_rect_px, window, scale_x, scale_y,
                                expected_size_px=None):
    """Locate the floating piece center in screen coords by diffing mid-drag vs pre-drag.

    Returns ('glow', None) if a full-row/col line-clear preview glow is detected (meaning the
    piece is already snapped onto a valid clearing target!), or (cx, cy) / None.
    """
    x0, y0, x1, y1 = board_rect_px
    # Stay strictly inside the 8x8 board so the pulsing score/heart UI above y0 never interferes.
    pts = []
    for y in range(y0 + 2, y1 - 2, 3):
        for x in range(x0 + 2, x1 - 2, 3):
            c1 = mid_surf.get_at((x, y))[:3]
            c0 = before_surf.get_at((x, y))[:3]
            # Isolate bright or richly colored floating tiles while ignoring faint snap shadows.
            if sum(c1) - sum(c0) > 110 or _color_dist(c1, c0) > 135:
                pts.append((x, y))
    if len(pts) < 12:
        return None
    px0, px1 = min(p[0] for p in pts), max(p[0] for p in pts)
    py0, py1 = min(p[1] for p in pts), max(p[1] for p in pts)
    if expected_size_px is not None:
        exp_w, exp_h, cell_px = expected_size_px
        # If the bright diff suddenly spans far wider/taller than the piece itself, Block Blast
        # is highlighting a full row/column line-clear preview — stop nudging and release!
        if (px1 - px0) > exp_w + 1.4 * cell_px or (py1 - py0) > exp_h + 1.4 * cell_px:
            return ('glow', None)
    cx = window.x + ((px0 + px1) / 2.0) / scale_x
    cy = window.y + ((py0 + py1) / 2.0) / scale_y
    return cx, cy


@dataclass
class DragCalibration:
    gain_x: float = DEFAULT_GAIN_X
    gain_y: float = DEFAULT_GAIN_Y
    lift_y: float = DEFAULT_LIFT_Y
    bias_x: float = 0.0

    def save(self, path=CALIBRATION_PATH):
        try:
            Path(path).write_text(json.dumps({
                'gain_x': round(self.gain_x, 4),
                'gain_y': round(self.gain_y, 4),
                'lift_y': round(self.lift_y, 2),
                'bias_x': round(self.bias_x, 2),
            }, indent=2) + '\n', encoding='utf-8')
        except OSError:
            pass

    @classmethod
    def load(cls, path=CALIBRATION_PATH):
        try:
            data = json.loads(Path(path).read_text(encoding='utf-8'))
            if not isinstance(data, dict):
                return cls()
            gx = float(data.get('gain_x', DEFAULT_GAIN_X))
            gy = float(data.get('gain_y', DEFAULT_GAIN_Y))
            ly = float(data.get('lift_y', DEFAULT_LIFT_Y))
            bx = float(data.get('bias_x', 0.0))
            if 1.0 <= gx <= 1.55 and 1.05 <= gy <= 1.85 and -165.0 <= ly <= -45.0 and -24.0 <= bx <= 24.0:
                return cls(gain_x=gx, gain_y=gy, lift_y=ly, bias_x=bx)
        except (OSError, ValueError, TypeError, KeyError):
            pass
        return cls()


def _clamp_to_window(window, x, y):
    return (
        max(window.x + 3.0, min(window.x + window.width - 3.0, x)),
        max(window.y + 50.0, min(window.y + window.height - 4.0, y)),
    )


def _auto_calibrate_drag(window, state, before_surf, slot, cal, tmp_path):
    """Probe drag response near the board center, then return the held piece to the tray."""
    cg, _, _ = _load_cg()
    sx, sy = state.slot_centers[slot]
    bx0, by0, bx1, by1 = state.board_rect_px
    mid_x = window.x + ((bx0 + bx1) / 2.0) / state.scale_x
    mid_y = window.y + ((by0 + by1) / 2.0) / state.scale_y
    cell_x = (bx1 - bx0 + 1) / (8 * state.scale_x)
    cell_y = (by1 - by0 + 1) / (8 * state.scale_y)
    center_x = sx + (mid_x - sx - cal.bias_x) / cal.gain_x
    center_y = sy + (mid_y - sy - cal.lift_y) / cal.gain_y
    span_x, span_y = min(28.0, cell_x), min(28.0, cell_y)
    p1 = _clamp_to_window(window, center_x - span_x / 2, center_y)
    p2 = _clamp_to_window(window, center_x + span_x / 2, center_y)
    p3 = _clamp_to_window(window, center_x + span_x / 2, center_y + span_y)

    _post_mouse(cg, kCGEventMouseMoved, sx, sy)
    time.sleep(0.05)
    _post_mouse(cg, kCGEventLeftMouseDown, sx, sy)
    time.sleep(0.10)
    cx, cy = sx, sy
    observed = []
    try:
        shape = state.shapes[slot]
        cell_px = cell_x * state.scale_x
        size = (len(shape[0]) * cell_px, len(shape) * cell_px, cell_px)
        for tx, ty in (p1, p2, p3):
            cx, cy = _drag_step_to(cg, cx, cy, tx, ty, steps=18, duration=0.24)
            time.sleep(0.14)
            mid_surf = capture_window(window, tmp_path)
            actual = _find_floating_piece_center(
                before_surf, mid_surf, state.board_rect_px, window, state.scale_x, state.scale_y,
                expected_size_px=size,
            )
            observed.append((tx, ty, actual if actual and actual[0] != 'glow' else None))
        # Cancel the probe below the board.
        cx, cy = _drag_step_to(cg, cx, cy, sx, min(window.y + window.height - 15.0, sy + 40.0), steps=12, duration=0.20)
        time.sleep(0.05)
    finally:
        _post_mouse(cg, kCGEventLeftMouseUp, *mouse_position())
    time.sleep(0.25)

    (x1, y1, a1), (x2, y2, a2), (x3, y3, a3) = observed
    if a1 and a2 and abs(x2 - x1) > 20 and abs(a2[0] - a1[0]) > 10:
        gx = (a2[0] - a1[0]) / (x2 - x1)
        if 1.0 <= gx <= 1.55:
            cal.gain_x = gx
    if a2 and a3 and abs(y3 - y2) > 20 and abs(a3[1] - a2[1]) > 10:
        gy = (a3[1] - a2[1]) / (y3 - y2)
        if 1.05 <= gy <= 1.85:
            cal.gain_y = gy
    if a2:
        lift = a2[1] - (sy + cal.gain_y * (y2 - sy))
        if -165.0 <= lift <= -45.0:
            cal.lift_y = lift
        bx = a2[0] - (sx + cal.gain_x * (x2 - sx))
        if -24.0 <= bx <= 24.0:
            cal.bias_x = bx
        else:
            cal.bias_x = 0.0
    cal.save()
    print(f'  [auto-calibrated] gain_x={cal.gain_x:.3f}, gain_y={cal.gain_y:.3f}, lift_y={cal.lift_y:.1f}, bias_x={cal.bias_x:.1f}', flush=True)


def drag_piece_closed_loop(window, state, before_surf, slot, shape, target_row, target_col,
                           *, tmp_path, cal=None, max_iters=7, nudge_bias=(0.0, 0.0)):
    """Grab tray slot, drag to target (row, col), visually servo while holding, then drop."""
    if cal is None:
        cal = DragCalibration.load()
    cg, _, app = _load_cg()
    if not app.AXIsProcessTrusted():
        raise PermissionError('macOS Accessibility permission is not granted.')
    sx, sy = state.slot_centers[slot]
    bx0, by0, bx1, by1 = state.board_rect_px
    cell_w = ((bx1 - bx0 + 1) / 8.0) / state.scale_x
    cell_h = ((by1 - by0 + 1) / 8.0) / state.scale_y
    h_cells, w_cells = len(shape), len(shape[0])

    # Target bounding-box center of the piece in global screen coordinates.
    target_cx = window.x + (bx0 / state.scale_x) + (target_col + w_cells / 2.0) * cell_w + nudge_bias[0]
    target_cy = window.y + (by0 / state.scale_y) + (target_row + h_cells / 2.0) * cell_h + nudge_bias[1]

    # Initial cursor destination using live calibration.
    init_x, init_y = _clamp_to_window(
        window,
        sx + (target_cx - sx - cal.bias_x) / cal.gain_x,
        sy + (target_cy - sy - cal.lift_y) / cal.gain_y,
    )

    _post_mouse(cg, kCGEventMouseMoved, sx, sy)
    time.sleep(0.05)
    _post_mouse(cg, kCGEventLeftMouseDown, sx, sy)
    time.sleep(0.10)
    cur_x, cur_y = sx, sy
    try:
        cur_x, cur_y = _drag_step_to(cg, sx, sy, init_x, init_y, steps=26, duration=0.32)

        cell_px = (bx1 - bx0 + 1) / 8.0
        expected_size_px = (w_cells * cell_px, h_cells * cell_px, cell_px)
        prev_cursor, prev_actual = None, None
        for _ in range(max_iters):
            check_user_abort(expected_pos=(cur_x, cur_y))
            time.sleep(0.11)
            mid_surf = capture_window(window, tmp_path)
            actual = _find_floating_piece_center(
                before_surf, mid_surf, state.board_rect_px, window, state.scale_x, state.scale_y,
                expected_size_px=expected_size_px,
            )
            if actual is None or actual[0] == 'glow':
                break
            # Online gain refinement from consecutive servo steps.
            if prev_cursor is not None and prev_actual is not None:
                dcx, dcy = cur_x - prev_cursor[0], cur_y - prev_cursor[1]
                dax, day = actual[0] - prev_actual[0], actual[1] - prev_actual[1]
                if abs(dcx) > 12 and abs(dax) > 6 and 1.0 <= dax / dcx <= 1.55:
                    cal.gain_x = 0.7 * cal.gain_x + 0.3 * (dax / dcx)
                if abs(dcy) > 12 and abs(day) > 6 and 1.05 <= day / dcy <= 1.85:
                    cal.gain_y = 0.7 * cal.gain_y + 0.3 * (day / dcy)
            err_x = target_cx - actual[0]
            err_y = target_cy - actual[1]
            # Tighten mid-drag pixel tolerance to ~0.08 cells (~3 px) before releasing.
            if abs(err_x) < cell_w * 0.08 and abs(err_y) < cell_h * 0.08:
                break
            prev_cursor, prev_actual = (cur_x, cur_y), actual
            dx_cmd, dy_cmd = 0.65 * err_x / cal.gain_x, 0.65 * err_y / cal.gain_y
            damping = max(1.0, math.hypot(dx_cmd, dy_cmd) / min(14.0, 0.35 * min(cell_w, cell_h)))
            dx_cmd, dy_cmd = dx_cmd / damping, dy_cmd / damping
            nxt_x, nxt_y = _clamp_to_window(window, cur_x + dx_cmd, cur_y + dy_cmd)
            if abs(nxt_x - cur_x) < 1.0 and abs(nxt_y - cur_y) < 1.0:
                break
            cur_x, cur_y = _drag_step_to(cg, cur_x, cur_y, nxt_x, nxt_y, steps=10, duration=0.18)

        check_user_abort(expected_pos=(cur_x, cur_y))
        time.sleep(0.14)
        _post_mouse(cg, kCGEventLeftMouseUp, cur_x, cur_y)
    except BaseException:
        # Always release the mouse button cleanly so nothing stays stuck held down.
        mx, my = mouse_position()
        _post_mouse(cg, kCGEventLeftMouseUp, mx, my)
        raise


def smooth_drag(start_x, start_y, end_x, end_y, *, duration=0.40, steps=28,
                hold_down=0.08, hold_before_release=0.10):
    """Low-level smooth interpolated left-click drag with delta fields."""
    cg, _, app = _load_cg()
    if not app.AXIsProcessTrusted():
        raise PermissionError('macOS Accessibility permission is not granted.')
    _post_mouse(cg, kCGEventMouseMoved, start_x, start_y)
    time.sleep(0.05)
    _post_mouse(cg, kCGEventLeftMouseDown, start_x, start_y)
    time.sleep(hold_down)
    _drag_step_to(cg, start_x, start_y, end_x, end_y, steps=steps, duration=duration)
    time.sleep(hold_before_release)
    _post_mouse(cg, kCGEventLeftMouseUp, end_x, end_y)


def _format_board(board):
    return '\n'.join(' '.join('■' if cell else '·' for cell in row) for row in board)


@dataclass(frozen=True)
class MoveVerification:
    matched: bool
    kind: str  # 'exact' | 'shifted' | 'vision_mismatch' | 'unchanged'
    shift: tuple[int, int] | None  # (d_row, d_col) if shifted
    missing_cells: tuple[tuple[int, int], ...]
    extra_cells: tuple[tuple[int, int], ...]
    summary: str


def _board_to_bits(board):
    return sum(1 << (r * 8 + c) for r, row in enumerate(board) for c, v in enumerate(row) if v)


def _bits_to_coords(mask):
    return tuple((idx // 8, idx % 8) for idx in range(64) if mask & (1 << idx))


def verify_move_outcome(before_board, expected_after_bits, actual_board, step):
    """Compare expected post-move board against reality to distinguish drag shift vs vision error."""
    before_bits = _board_to_bits(before_board)
    actual_bits = _board_to_bits(actual_board)
    if actual_bits == expected_after_bits:
        return MoveVerification(True, 'exact', None, (), (), 'Exact match with expected board')
    if actual_bits == before_bits:
        return MoveVerification(False, 'unchanged', None, (), (), 'Board unchanged after drop')

    missing = _bits_to_coords(expected_after_bits & ~actual_bits)
    extra = _bits_to_coords(actual_bits & ~expected_after_bits)

    # Check if the placed piece landed cleanly with a pure (d_row, d_col) shift (no line clears).
    exp_added = _bits_to_coords(step.board_placed & ~step.board_before)
    act_added = _bits_to_coords(actual_bits & ~before_bits)
    if step.lines_cleared == 0 and not (before_bits & ~actual_bits) and len(exp_added) == len(act_added) and exp_added:
        dr = act_added[0][0] - exp_added[0][0]
        dc = act_added[0][1] - exp_added[0][1]
        if all((r + dr, c + dc) in act_added for r, c in exp_added):
            return MoveVerification(
                False, 'shifted', (dr, dc), missing, extra,
                f'Drag shifted by ({dr:+d} row, {dc:+d} col) -> re-tuning calibration & re-solving'
            )

    return MoveVerification(
        False, 'vision_mismatch', None, missing, extra,
        f'Board/tile capture mismatch ({len(missing)} missing, {len(extra)} extra) -> re-solving from reality'
    )


def capture_stable_state(window, shot_path, *, max_wait_frames=4, interval=0.25):
    """Capture until two consecutive frames parse identically (waits out combo banners/animations)."""
    prev_state = None
    for attempt in range(max_wait_frames):
        if attempt:
            time.sleep(interval)
        try:
            cur_surf = capture_window(window, shot_path)
            cur_state = parse_mirror_surface(cur_surf, window)
        except (RuntimeError, OSError):
            prev_state = None
            continue
        if prev_state and (cur_state.board, cur_state.shapes, cur_state.board_rect_px) == (
                prev_state.board, prev_state.shapes, prev_state.board_rect_px):
            return cur_surf, cur_state
        prev_state = cur_state
    raise RuntimeError('Board and tray did not stabilize; wait for the animation or recapture.')


def execute_mirror_step(window, state, before_surf, step, cal, shot_path, mid_path,
                        *, step_delay=0.50, clear_delay=0.90, max_retries=5):
    """Execute one SolverStep on iPhone Mirroring, verify expected vs reality, and tune on drift.

    Returns (succeeded: bool, new_surf, new_state, status_message: str, verification: MoveVerification | None).
    """
    slot = step.figure_index
    if (_board_to_bits(state.board) != step.board_before or state.shapes[slot] != step.shape
            or state.slot_centers[slot] is None):
        return False, before_surf, state, 'STALE: board or planned tray slot changed before drag', None

    biases = ((0.0, 0.0), (0.0, 0.0), (3.0, 0.0), (-3.0, 0.0), (0.0, 3.0), (0.0, -3.0))[:max_retries + 1]
    for attempt, bias in enumerate(biases, 1):
        try:
            check_user_abort()
            if attempt == 2:
                print('  Drop missed on alive board -> re-focusing & auto-calibrating drag...', flush=True)
                focus_mirror_window(window)
                _auto_calibrate_drag(window, state, before_surf, slot, cal, mid_path)
                try:
                    fresh_surf, fresh_state = capture_stable_state(window, shot_path)
                except RuntimeError as exc:
                    return False, before_surf, state, f'UNCERTAIN: {exc}', None
                if (fresh_state.board, fresh_state.shapes) != (state.board, state.shapes):
                    return False, fresh_surf, fresh_state, 'STALE: board or tray changed during calibration', None
                before_surf, state = fresh_surf, fresh_state
            elif attempt > 2:
                print(f'  Retry {attempt} with micro-bias {bias}...', flush=True)
            print(f'  Drag slot {slot + 1} -> row {step.row + 1}, col {step.col + 1} '
                  f'(clears {step.lines_cleared})', flush=True)
            drag_piece_closed_loop(
                window, state, before_surf, slot, step.shape, step.row, step.col,
                tmp_path=mid_path, cal=cal, max_iters=6 if attempt > 1 else 5, nudge_bias=bias,
            )
        except MirrorAborted as exc:
            return False, before_surf, state, f'ABORTED: {exc}', None
        # Multi-line clears play a longer celebration banner ("GREAT!" / "UNBELIEVABLE!") over the board.
        wait = (clear_delay + 0.55) if step.lines_cleared >= 2 else (clear_delay if step.lines_cleared else step_delay)
        time.sleep(wait)
        try:
            check_surf, check_state = capture_stable_state(window, shot_path, max_wait_frames=4, interval=0.22)
        except RuntimeError as exc:
            return False, before_surf, state, f'UNCERTAIN: {exc}', None
        if check_state.board != state.board or check_state.shapes != state.shapes:
            ver = verify_move_outcome(state.board, step.board_after, check_state.board, step)
            other_slots = tuple(i for i in range(3) if i != slot)
            consumed = check_state.shapes[slot] is None and all(
                check_state.shapes[i] == state.shapes[i] for i in other_slots)
            refilled = all(state.shapes[i] is None for i in other_slots) and all(check_state.shapes)
            if not (consumed or refilled) or ver.kind not in ('exact', 'shifted'):
                return False, check_surf, check_state, f'UNCERTAIN: board and tray do not confirm the drop ({ver.kind})', ver
            if ver.kind == 'shifted' and ver.shift is not None:
                # Auto-adjust BOTH vertical lift_y and horizontal bias_x within safe bounds.
                bx0, by0, bx1, by1 = state.board_rect_px
                cell_w = ((bx1 - bx0 + 1) / 8.0) / state.scale_x
                cell_h = ((by1 - by0 + 1) / 8.0) / state.scale_y
                dr, dc = ver.shift
                # Increasing the estimated offset moves the next cursor target in the opposite direction.
                dy = max(-5.0, min(5.0, dr * cell_h * 0.15))
                dx = max(-5.0, min(5.0, dc * cell_w * 0.15))
                cal.lift_y = max(-165.0, min(-45.0, cal.lift_y + dy))
                cal.bias_x = max(-24.0, min(24.0, cal.bias_x + dx))
                cal.save()
                print(f'  [shift-tuned] dr={dr:+d}, dc={dc:+d} -> lift_y={cal.lift_y:.1f}, bias_x={cal.bias_x:.1f}', flush=True)
            elif ver.kind == 'exact':
                cal.save()
            print(f'  [verify] {ver.summary}', flush=True)
            return True, check_surf, check_state, ver.summary, ver
    # Reset calibration to clean defaults if all attempts missed so bad drift never persists.
    cal.gain_x, cal.gain_y, cal.lift_y, cal.bias_x = DEFAULT_GAIN_X, DEFAULT_GAIN_Y, DEFAULT_LIFT_Y, 0.0
    cal.save()
    return False, before_surf, state, f'Slot {slot + 1} did not land after {len(biases)} attempts (reset calibration)', None


def play_mirror(*, agent=None, rounds=1, step_delay=0.55, clear_delay=0.95):
    """Capture iPhone Mirroring, solve each tray with RL + safety solver, and drag pieces live.

    Set rounds=0 (or None) to keep playing until game over, fail-safe, or Ctrl+C.
    """
    window = find_mirror_window()
    if window is None:
        raise RuntimeError('iPhone Mirroring window not found on screen. Open iPhone Mirroring first.')
    policy = LinearPolicy.load(MODELS_DIR / f'{agent}.json') if agent else None
    unlimited = not rounds or rounds <= 0
    print(f'Connected to iPhone Mirroring (id={window.window_id}, {window.width:.0f}x{window.height:.0f})', flush=True)
    print(f'Policy: {agent or "built-in safety heuristic"} | Rounds: {"until game over" if unlimited else rounds}', flush=True)
    print('Fail-safe: move mouse to top-left corner (x<10, y<10) or press Ctrl+C to stop.\n', flush=True)

    focus_mirror_window(window)
    cal = DragCalibration.load()

    with tempfile.TemporaryDirectory() as tmp:
        shot_path = Path(tmp) / 'board.png'
        mid_path = Path(tmp) / 'mid.png'
        round_idx = 0
        consecutive_misses = 0
        while unlimited or round_idx < rounds:
            round_idx += 1
            mx, my = mouse_position()
            if mx < 10 and my < 10:
                print('Fail-safe triggered (cursor at top-left). Stopping.')
                return
            surf, state = capture_stable_state(window, shot_path, max_wait_frames=3, interval=0.20)
            if not any(state.shapes):
                time.sleep(1.0)
                surf, state = capture_stable_state(window, shot_path)
            if not any(state.shapes):
                print(f'Round {round_idx}: No tray pieces detected (game over or ad/transition). Stopping.')
                return

            result = solve_board(state.board, state.shapes, policy=policy)
            print(f'=== Round {round_idx} ===')
            print(_format_board(state.board))
            if not result.solvable:
                print('No solvable placement sequence found (Game Over / You are cooked!). Stopping.')
                return
            print(f'Plan: +{result.total_reward} pts, {result.total_lines} line(s), '
                  f'next-round safety {result.fit_count}/{result.total_standard} pieces fit', flush=True)

            round_progressed = False
            for step_num, step in enumerate(result.steps, 1):
                if step_num > 1:
                    surf, state = capture_stable_state(window, shot_path, max_wait_frames=3, interval=0.18)
                ok, surf, state, msg, ver = execute_mirror_step(
                    window, state, surf, step, cal, shot_path, mid_path,
                    step_delay=step_delay, clear_delay=clear_delay,
                )
                if not ok:
                    print(f'  Step {step_num} failed: {msg}', flush=True)
                    if msg.startswith(('ABORTED:', 'UNCERTAIN:')):
                        return
                    break
                round_progressed = True
                if ver is not None and not ver.matched:
                    # Reality differed from expected board -> abort stale remaining steps & re-solve!
                    print('  Reality diverged from plan -> re-capturing and re-solving remaining tray.', flush=True)
                    break

            if round_progressed:
                consecutive_misses = 0
            else:
                consecutive_misses += 1
                if consecutive_misses >= 2:
                    print('Unable to land a piece after recalibration (check window focus or overlay). Stopping.')
                    return
            time.sleep(0.6)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m blockblast_rl.mirror', description=__doc__)
    subs = parser.add_subparsers(dest='cmd', required=True)
    subs.add_parser('status', help='check macOS Accessibility trust and iPhone Mirroring window')
    subs.add_parser('inspect', help='capture iPhone Mirroring and print parsed board, 3 pieces, and solver plan')
    play = subs.add_parser('play', help='auto-play Block Blast on iPhone Mirroring')
    play.add_argument('--agent', default='pretrained',
                      help='checkpoint name in models/ (default: pretrained; use "none" for built-in heuristic)')
    play.add_argument('--rounds', type=int, default=1, help='number of 3-piece rounds (0 = until game over)')
    play.add_argument('--until-game-over', action='store_true', help='keep playing until game over or fail-safe')
    play.add_argument('--step-delay', type=float, default=0.55, help='pause after normal placement (seconds)')
    play.add_argument('--clear-delay', type=float, default=0.95, help='pause after line-clearing placement (seconds)')

    args = parser.parse_args(argv)
    if args.cmd == 'status':
        trusted = is_accessibility_trusted()
        win = find_mirror_window()
        x, y = mouse_position()
        print(f'Accessibility trusted: {trusted}')
        print(f'iPhone Mirroring window: {win}')
        print(f'Current mouse position: ({x:.1f}, {y:.1f})')
    elif args.cmd == 'inspect':
        win = find_mirror_window()
        if win is None:
            sys.exit('iPhone Mirroring window not found on screen.')
        with tempfile.TemporaryDirectory() as tmp:
            surf = capture_window(win, Path(tmp) / 'inspect.png')
            state = parse_mirror_surface(surf, win)
        print('Parsed 8x8 board:')
        print(_format_board(state.board))
        for i, (sh, center) in enumerate(zip(state.shapes, state.slot_centers), 1):
            print(f'Slot {i} (center={center}): {sh}')
        policy = LinearPolicy.load(MODELS_DIR / 'pretrained.json') if (MODELS_DIR / 'pretrained.json').exists() else None
        res = solve_board(state.board, state.shapes, policy=policy)
        print(f'\nSolver plan (solvable={res.solvable}, +{res.total_reward} pts, {res.total_lines} lines, safety={res.fit_count}/40):')
        for idx, step in enumerate(res.steps, 1):
            print(f'  Step {idx}: slot {step.figure_index + 1} -> row {step.row + 1}, col {step.col + 1} (clears {step.lines_cleared})')
    elif args.cmd == 'play':
        agent = None if args.agent.lower() == 'none' else args.agent
        rounds = 0 if args.until_game_over else args.rounds
        play_mirror(agent=agent, rounds=rounds, step_delay=args.step_delay, clear_delay=args.clear_delay)


if __name__ == '__main__':
    main()
