"""Cut the advertiser's picture out of an Ad Library screenshot.

The files in ``data/raw/ad_images`` are 1920x912 browser screenshots, not
pictures. The ad card covers a small part of each and shows the page name, the
avatar and the ad text next to the picture. Some screenshots show no ad at all:

* ``error``  - the browser's "This page isn't working" screen;
* ``notice`` - Meta's "this ad was run by an account ... we later disabled";
  this states the label and must never reach a model;
* ``no_video`` - "Sorry, we're having trouble with playing this video";
* ``blank``  - no card was drawn.

``locate_creative`` returns the status and, for ``ok``/``fallback``, the crop
box. ``fallback`` means that no full-width picture was found (for example a
product on a white background), so the card below its header is used.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from PIL import Image

HEADER_PX = 52          # avatar, page name, "Sponsored", library id
FOOTER_PX = 48          # link title and button
NOTICE_MAX_HEIGHT = 235  # a card with a notice instead of an ad is this short
MIN_CREATIVE_PX = 60
CARD_WIDTH = (230, 380)
MIN_RUN_PX = 6          # shorter runs are separator lines
LONGEST_FOOTER_PX = 120  # more than this below the picture means that its lower part is white
MIN_PLAYER_PX = 30
PLAYER_GREY = (110, 150)
WHITE = 246


class Creative(NamedTuple):
    status: str                                  # ok | fallback | notice | error | no_video | blank
    box: tuple[int, int, int, int] | None        # left, top, right, bottom


def _span(mask: np.ndarray, min_run: int) -> tuple[int, int]:
    """From the first to the last run of at least ``min_run`` True values."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(int)))
    runs = [(a, b) for a, b in edges.reshape(-1, 2) if b - a >= min_run]
    return (int(runs[0][0]), int(runs[-1][1])) if runs else (0, 0)


def _find_card(gray: np.ndarray) -> tuple[int, int, int, int] | None:
    """The card is the outlined box in the middle; the page around it is white."""
    height, width = gray.shape
    area = gray[:, : int(width * 0.98)] < WHITE  # skip the scroll bar
    cols = np.flatnonzero(area.sum(axis=0) > 40)
    if len(cols) == 0:
        return None
    left, right = int(cols[0]), int(cols[-1]) + 1
    rows = np.flatnonzero(area[:, left:right].any(axis=1))
    return left, int(rows[0]), right, int(rows[-1]) + 1


def locate_creative(image: Image.Image) -> Creative:
    gray = np.asarray(image.convert("L"))
    if np.median(gray[:, : gray.shape[1] // 4]) < 100:
        return Creative("error", None)
    card = _find_card(gray)
    if card is None:
        return Creative("blank", None)
    left, top, right, bottom = card
    if not CARD_WIDTH[0] <= right - left <= CARD_WIDTH[1]:
        return Creative("blank", None)

    # Text leaves a white margin at both card edges; a picture reaches at least one,
    # though not always over its whole height.
    inner = gray[top:bottom, left:right] < WHITE
    edge = np.maximum(inner[:, 3:9].mean(axis=1), inner[:, -9:-3].mean(axis=1)) > 0.5
    edge[:HEADER_PX] = False
    edge[-3:] = False  # the card's own border
    start, stop = _span(edge, MIN_RUN_PX)
    values = np.bincount(gray[top + start:top + stop, left + 2:right - 2].ravel(), minlength=256)
    if stop - start >= MIN_PLAYER_PX and values[slice(*PLAYER_GREY)].max() > 0.6 * values.sum():
        return Creative("no_video", None)
    if stop - start >= MIN_CREATIVE_PX:
        if bottom - top - stop > LONGEST_FOOTER_PX:
            stop = bottom - top - FOOTER_PX
        return Creative("ok", (left + 2, top + start, right - 2, top + stop))
    if bottom - top <= NOTICE_MAX_HEIGHT:
        return Creative("notice", None)
    return Creative("fallback", (left + 2, top + HEADER_PX, right - 2, bottom - FOOTER_PX))
