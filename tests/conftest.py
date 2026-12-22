import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def pixel_outline(xy):
    """Round exact (x, y) positions along a curve to pixels, as an OpenCV contour."""
    pixels = np.round(xy).astype(np.int32)
    changed = np.any(pixels != np.roll(pixels, 1, axis=0), axis=1)
    return pixels[changed][:, np.newaxis]


def ellipse_outline(a, b, center=(1000.3, 1000.7)):
    t = np.linspace(0, 2 * np.pi, 200_000, endpoint=False)
    return pixel_outline(np.column_stack([a * np.cos(t), b * np.sin(t)]) + center)


def disc_image(radius, size, center=None, background=40, brightness=220):
    """A photo-like BGR image (height, width) of a solid disc."""
    image = np.full((*size, 3), background, np.uint8)
    center = center or (size[1] // 2, size[0] // 2)
    cv2.circle(image, center, radius, (brightness,) * 3, -1)
    return image


@pytest.fixture(autouse=True)
def no_windows(monkeypatch):
    """Fail instead of opening a real window. Tests of interactive code replace these."""
    def fail(*args, **kwargs):
        raise AssertionError("A test tried to use a real OpenCV window")
    for name in ("imshow", "waitKey", "selectROI", "destroyWindow", "destroyAllWindows", "getWindowProperty"):
        monkeypatch.setattr(cv2, name, fail)
