"""The committed v2 screenshots exist, are non-blank and have the right size."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtGui import QImage

SHOTS = Path(__file__).resolve().parents[1] / "docs" / "screenshots"
NAMES = ("main_v2.png", "progress_v2.png", "settings_v2.png", "virtual_card_v2.png")


@pytest.mark.parametrize("name", NAMES)
def test_screenshot_non_blank(name):
    path = SHOTS / name
    assert path.is_file(), f"missing screenshot {path}"
    assert path.stat().st_size > 20_000
    image = QImage(str(path))
    assert not image.isNull()
    assert image.width() >= 1000 and image.height() >= 800
    colors = set()
    for x in range(0, image.width(), 13):
        for y in range(0, image.height(), 13):
            colors.add(image.pixel(x, y))
    assert len(colors) > 25, f"{name} looks blank"
