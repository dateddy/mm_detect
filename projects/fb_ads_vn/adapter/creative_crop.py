"""Cut the advertiser's picture out of an Ad Library screenshot.

The files in ``data/raw/ad_images`` are 1920x912 browser screenshots, not
pictures. The ad card covers a small part of each and shows the page name, the
avatar and the ad text next to the picture. Some screenshots show no ad at all:

* ``error``  - the browser's "This page isn't working" screen;
* ``notice`` - Meta's "this ad was run by an account ... we later disabled";
  this states the label and must never reach a model;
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
CARD_WIDTH = (280, 380)
WHITE = 246


class Creative(NamedTuple):
    status: str                                  # ok | fallback | notice | error | blank
    box: tuple[int, int, int, int] | None        # left, top, right, bottom


def _longest_run(mask: np.ndarray, max_gap: int = 6) -> tuple[int, int]:
    """Longest run of True, bridging gaps of at most ``max_gap``."""
    rows = np.flatnonzero(mask)
    if len(rows) == 0:
        return 0, 0
    parts = np.split(rows, np.flatnonzero(np.diff(rows) > max_gap + 1) + 1)
    best = max(parts, key=lambda p: p[-1] - p[0])
    return int(best[0]), int(best[-1]) + 1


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

    # Text leaves a white margin at both card edges; a picture does not.
    inner = gray[top:bottom, left:right] < WHITE
    edge = np.concatenate([inner[:, 3:9], inner[:, -9:-3]], axis=1).mean(axis=1) > 0.5
    edge[:HEADER_PX] = False
    start, stop = _longest_run(edge)
    if stop - start >= MIN_CREATIVE_PX:
        return Creative("ok", (left + 2, top + start, right - 2, top + stop))
    if bottom - top <= NOTICE_MAX_HEIGHT:
        return Creative("notice", None)
    return Creative("fallback", (left + 2, top + HEADER_PX, right - 2, bottom - FOOTER_PX))
