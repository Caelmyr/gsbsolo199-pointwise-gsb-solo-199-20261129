"""Procedural transmission-proof worksheet and separately photographed re-presses.

The worksheet carries the three 16-cell rulers (fixed, orange, blue) whose
coloured dots encode the mother screen wavevectors, the main proofing field
and two single-colour registration marks that retain the mother screens.
Two re-press frames render the marks as grey phase-difference patches:
one fully confirmable press and one retake press mixing unsupported,
confirming and contradicting readings.
"""

from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene
from .proofing import MARK_CENTRES, PATCH_HALF, PATCH_STRIDE, RULER_CELLS, RULER_ORIGINS, SEGMENT_OFFSETS

WIDTH, HEIGHT = 192, 224
FIELD_BOUNDS = [76, 40, WIDTH - 44, HEIGHT - 24]
PROOF_SOURCE = "matfolio-transmission-proof-v1"
PROOF_LABEL = "T-77 · Tri-screen transmission proofing sheet"

# Mother wavevectors in cycles per unit (one ruler cell = 0.25 cycles/unit).
# Fixed (12,0); orange (5,10); blue (1,9).  At the mother normal angles
# (orange 63.43 deg, blue 83.66 deg) the blue-minus-orange moire fringe drops
# to 0.532 cycles/unit, below the 0.8 acceptance limit, so the original
# orientation pair cannot be signed as printed.
DOT_CELLS = {"fixed": (12, 0), "orange": (5, 10), "blue": (1, 9)}
SCREEN_SCALE = 0.25
DOT_COLOURS = {
    "fixed": (128, 132, 128),
    "orange": (214, 128, 46),
    "blue": (52, 96, 208),
}


def _empty(paper=(236, 233, 222)):
    return np.full((HEIGHT, WIDTH, 3), paper, dtype=np.uint8)


def _draw_rulers(image):
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    for name, (ox, oy) in RULER_ORIGINS.items():
        span = RULER_CELLS - 1
        left, top, right, bottom = ox, oy - span, ox + span, oy
        draw.rectangle((left, top, right, bottom), outline=(96, 98, 92))
        for step in range(1, RULER_CELLS):
            draw.line((left + step, top, left + step, bottom), fill=(196, 194, 182))
            draw.line((left, top + step, right, top + step), fill=(196, 194, 182))
        cell_x, cell_y = DOT_CELLS[name]
        dot_x, dot_y = ox + cell_x, oy - cell_y
        # Filled mark kept fully inside its cell so no edge merges with ruler lines.
        draw.rectangle((dot_x - 1, dot_y - 1, dot_x + 1, dot_y + 1), fill=DOT_COLOURS[name])
    return np.asarray(canvas)


def _draw_field_texture(image):
    """Faint mother-screen texture behind the main field for visual context."""
    left, top, right, bottom = FIELD_BOUNDS
    yy, xx = np.mgrid[top:bottom + 1, left:right + 1]
    x = 2.0 * (xx - left) / max(1, right - left) - 1.0
    y = 1.0 - 2.0 * (yy - top) / max(1, bottom - top)
    q_fixed = _mother("fixed")
    q_orange = _mother("orange")
    q_blue = _mother("blue")
    shade = 0.05 * (
        np.cos(2 * np.pi * (q_fixed[0] * x + q_fixed[1] * y))
        + np.cos(2 * np.pi * (q_orange[0] * x + q_orange[1] * y))
        + np.cos(2 * np.pi * (q_blue[0] * x + q_blue[1] * y + y * y))
    )
    region = image[top:bottom + 1, left:right + 1].astype(float)
    image[top:bottom + 1, left:right + 1] = np.clip(region + shade[..., None] * 255.0, 0, 255).astype(np.uint8)


def _draw_marks(image):
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    for name, (cx, cy) in MARK_CENTRES.items():
        colour = DOT_COLOURS[name]
        draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), outline=colour, width=1)
    return np.asarray(canvas)


def proof_sheet():
    image = _empty()
    _draw_field_texture(image)
    image = _draw_rulers(image)
    image = _draw_marks(image)
    canvas = Image.fromarray(image)
    ImageDraw.Draw(canvas).text((76, 26), "T-77 PROOF SHEET", fill=(70, 74, 68))
    return np.asarray(canvas), np.ones((HEIGHT, WIDTH), dtype=bool)


def _mother(name):
    cell_x, cell_y = DOT_CELLS[name]
    return np.array([cell_x * SCREEN_SCALE, cell_y * SCREEN_SCALE], dtype=float)


def _grey_for_phase(fraction):
    # Half-sixteenth boundaries carry toward the larger phase, matching the
    # receipt decoder; level 0 wraps back to a full cycle.
    sixteenths = int(np.floor(fraction * 16.0 + 0.5)) % 16
    return 16 * sixteenths


def _paint_patch(image, support, cx, cy, grey, unsupported):
    x0, x1 = cx - PATCH_HALF, cx + PATCH_HALF + 1
    y0, y1 = cy - PATCH_HALF, cy + PATCH_HALF + 1
    if unsupported:
        support[y0:y1, x0:x1] = False
        image[y0:y1, x0:x1] = (48, 52, 58)
    else:
        image[y0:y1, x0:x1] = (grey, grey, grey)


def proof_press(kind):
    """kind is 'pass' (fully confirmable) or 'retake' (unknown plus contradiction)."""
    image = _empty(paper=(228, 228, 224))
    support = np.ones((HEIGHT, WIDTH), dtype=bool)
    plan = {"orange": [None, None, None], "blue": [None, None, None]}
    for name in ("orange", "blue"):
        anchor_x, anchor_y = MARK_CENTRES[name]
        mother = _mother(name)
        for index, offset in enumerate(SEGMENT_OFFSETS):
            fraction = float(np.dot(mother, np.array(offset, dtype=float))) % 1.0
            grey = _grey_for_phase(fraction)
            unsupported = False
            if kind == "retake":
                if name == "orange" and index == 0:
                    unsupported = True
                if name == "blue" and index == 2:
                    shifted = (int(np.floor(fraction * 16.0 + 0.5)) + 3) % 16
                    grey = 16 * shifted
            plan[name][index] = (grey, unsupported)
            cx = anchor_x + PATCH_STRIDE * index
            _paint_patch(image, support, cx, anchor_y, grey, unsupported)
    canvas = Image.fromarray(image)
    ImageDraw.Draw(canvas).text((76, 8), "T-77 RE-PRESS " + kind.upper(), fill=(64, 66, 60))
    return np.asarray(canvas), support, plan


def _scene(name, index, light_mode, notes):
    when = datetime(2026, 11, 29, 9, 0, tzinfo=timezone.utc)
    return Scene.read({
        "name": name,
        "captured_at": (when + timedelta(minutes=index * 7)).isoformat(),
        "orientation": "upright", "light_mode": light_mode,
        "instrument": "T-77 transmission proof bench",
        "specimen_kind": "mat-reference", "specimen_part": "whole-specimen",
        "mm_per_pixel": 0.1, "notes": notes,
    }, synthetic=True)


def proof_frames():
    sheet_rgb, sheet_support = proof_sheet()
    pass_rgb, pass_support, _ = proof_press("pass")
    retake_rgb, retake_support, _ = proof_press("retake")
    frames = [
        Frame(sheet_rgb, sheet_support,
              _scene("T-77 · Original proofing sheet", 0, "transmitted",
                     "Three 16-cell ruler dots encode the fixed, orange and blue mother screens.")),
        Frame(pass_rgb, pass_support,
              _scene("T-77 · Confirming re-press", 1, "transmitted",
                     "Grey registration patches retain sub-cycle mother screen phase differences.")),
        Frame(retake_rgb, retake_support,
              _scene("T-77 · Retake re-press", 2, "transmitted",
                     "One unsupported orange patch and a contradicted blue diagonal reading.")),
    ]
    return frames
