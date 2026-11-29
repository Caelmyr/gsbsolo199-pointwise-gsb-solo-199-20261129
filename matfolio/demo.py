"""Procedural marked paper-mat scans with native support."""

from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene
from .tab_receipt import grid_config, pixels_for, sites_config


WIDTH, HEIGHT = 466, 288
BOUNDS = [70, 53, 406, 224]
TRAINING_SOURCE = "matfolio-opening-p31-v1"
TRAINING_LABEL = "P-31 · Paper mat and mounted tab guides"

# Original ink marks on the paper stock card. Four large marks yield two
# 1.0 mm² wet-test portions each; the small mark yields one.
INK_MARKS = (
    ("M1", 100, 172, 9),
    ("M2", 170, 172, 9),
    ("M3", 240, 172, 9),
    ("M4", 310, 172, 9),
    ("M5", 380, 172, 7),
)
INK_COLOUR = (62, 60, 52)
# Polygon enclosing only the five ink marks, clear of the printed grid dots.
INK_MARK_SCOPE = [[46, 158], [423, 158], [423, 183], [46, 183]]


def sample_mat(index):
    y, x = np.indices((HEIGHT, WIDTH))
    paper = np.full((HEIGHT, WIDTH, 3), [52, 56, 53], dtype=float)
    stock = (x >= 44) & (x <= 425) & (y >= 37) & (y <= 252)
    grain = 3.5 * np.sin((x + y) / 20) + 2 * np.cos(x / 8) + 3 * np.cos(y / 13)
    paper[stock] = [203, 191, 161] + grain[stock, None]
    dark = (x - 80) ** 2 + (y - 204) ** 2 < 80
    paper[dark] = [64, 65, 58]
    for col, color in ((76, [53, 101, 152]), (388, [163, 91, 61]), (411, [101, 140, 114])):
        paper[(abs(x - col) < 8) & (y >= 51) & (y <= 61)] = color
    grid = grid_config(BOUNDS, {})
    terminals, stamp = sites_config(grid, {})
    good = {(i, line) for i in range(5) for line in (0, 4)} | {(2, i) for i in range(1, 4)}
    cross = {(line, i) for i in range(5) for line in (0, 4)} | {(i, 2) for i in range(1, 4)}
    gray = (124, 122, 112)
    green = (51, 172, 63)
    cells = good if index in (0, 1) else cross if index == 2 else set()
    for row in range(grid["grid_rows"]):
        for column in range(grid["grid_columns"]):
            cx, cy = pixels_for((column, row), grid)
            roi = (abs(x - cx) <= 2) & (abs(y - cy) <= 2)
            paper[roi] = green if (column, row) in cells else gray
    for label, cell in terminals.items():
        cx, cy = pixels_for(cell, grid)
        paper[cy, cx + 2] = (207, 51, 60) if label.startswith("A") else (44, 69, 216)
    if index in (0, 3):
        cx, cy = pixels_for(stamp, grid)
        paper[cy, cx] = (44, 69, 216)
    if index == 3:
        for _, cx, cy, radius in INK_MARKS:
            paper[(x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2] = INK_COLOUR
    result = Image.fromarray(np.rint(paper.clip(0, 255)).astype(np.uint8))
    draw = ImageDraw.Draw(result)
    draw.text((94, 46), "P-31  /  PHOTO MAT", fill=(64, 69, 66))
    draw.text((90, 236), "ORIGINAL STRIP POSITIONS    /    PAPER STOCK", fill=(64, 69, 66))
    return np.asarray(result)


def survey_frames():
    when = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)
    labels = ("P-31 · Original mat guides", "P-31 · Mounted tab observations",
              "P-31 · Alternate mount observations", "P-31 · Paper stock reference")
    frames = []
    for index, name in enumerate(labels):
        native = np.ones((HEIGHT, WIDTH), dtype=bool)
        if index in (1, 2):
            native[225:230, 58 + index * 12:70 + index * 12] = False
        scene = Scene.read({
            "name": name, "captured_at": (when + timedelta(minutes=index * 5)).isoformat(),
            "orientation": "upright", "light_mode": "reflected",
            "instrument": "P-31 native mat registration",
            "specimen_kind": "mat-reference" if index == 0 else "strip-receipt" if index < 3 else "mat-stock",
            "specimen_part": "mat-field", "mm_per_pixel": .1,
            "notes": "Procedural registered paper cells, fixed coloured tags, and original acquisition support.",
        }, synthetic=True)
        frames.append(Frame(sample_mat(index), native, scene))
    return frames
