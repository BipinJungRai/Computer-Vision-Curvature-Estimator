import csv
import os

import cv2
import numpy as np
import pytest

from csv_writer import save_curvature_to_csv
from curvature_converter import convert_curvature_to_meters
from image_loader import load_image, preprocess_image
from visualizer import draw_curvature

CAMERA = (1.5, 35.0, 36.0)


# --- Unit conversion

def test_plate_example_from_readme():
    # The 36 mm sensor sees 36 / 35 * 1.5 m = 1.542857 m across 1352 pixels, so a plate with
    # a diameter of 20 cm has a radius of 0.1 m * 1352 / 1.542857 m = 87.63 pixels.
    curvatures, pixels_per_meter = convert_curvature_to_meters([1 / 87.6296], *CAMERA, 1352)
    assert pixels_per_meter == pytest.approx(876.296, rel=1e-5)
    assert curvatures == pytest.approx([10.0], rel=1e-5)


def test_conversion_scales_with_the_camera():
    near, _ = convert_curvature_to_meters([0.01], 1.0, 35.0, 36.0, 1000)
    far, _ = convert_curvature_to_meters([0.01], 2.0, 35.0, 36.0, 1000)
    assert near[0] == pytest.approx(2 * far[0])


@pytest.mark.parametrize("position", range(4))
def test_conversion_rejects_zero(position):
    setup = [1.5, 35.0, 36.0, 1000]
    setup[position] = 0
    with pytest.raises(ValueError, match="positive"):
        convert_curvature_to_meters([0.01], *setup)


# --- CSV

def test_csv_content(tmp_path):
    points = [(1.5, 2.5), (3.0, 4.0)]
    path = save_curvature_to_csv(points, [2.0, 4.0], "plate", *CAMERA, 876.3, str(tmp_path / "new"))
    assert path == str(tmp_path / "new" / "plate.csv")
    with open(path, newline="") as f:
        rows = [row for row in csv.reader(f) if row]
    data = [row for row in rows if not row[0].startswith("#")]
    assert data[0] == ["x (pixels)", "y (pixels)", "curvature (meters^-1)"]
    assert [tuple(map(float, row)) for row in data[1:]] == [(1.5, 2.5, 2.0), (3.0, 4.0, 4.0)]
    comments = [row[0] for row in rows if row[0].startswith("#")]
    assert "# Camera Height (meters): 1.5" in comments
    assert "# Mean Curvature (meters^-1): 3.0000" in comments
    assert "# Max Curvature (meters^-1): 4.0000" in comments


@pytest.mark.parametrize("points, curvatures", [([], []), ([(1, 2)], []), ([(1, 2)], [1.0, 2.0])])
def test_csv_rejects_bad_data_without_leaving_a_file(tmp_path, points, curvatures):
    with pytest.raises(ValueError):
        save_curvature_to_csv(points, curvatures, "bad", *CAMERA, 876.3, str(tmp_path))
    assert os.listdir(tmp_path) == []


# --- Loading

def test_load_and_preprocess(tmp_path):
    path = str(tmp_path / "image.png")
    cv2.imwrite(path, np.full((20, 30, 3), 100, np.uint8))
    gray, blurred = preprocess_image(load_image(path))
    assert gray.shape == blurred.shape == (20, 30)


def test_load_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(str(tmp_path / "missing.png"))
    for name in ("photo.heic", "text.png"):
        (tmp_path / name).write_text("not an image")
        with pytest.raises(ValueError):
            load_image(str(tmp_path / name))


# --- Colors

@pytest.mark.parametrize("unit", [1, 1000])
def test_colors_show_differences_in_any_unit(unit):
    image = np.zeros((20, 60, 3), np.uint8)
    points = [(10, 10), (30, 10), (50, 10)]
    output = draw_curvature(image, points, [0.0, 0.01 * unit, 0.02 * unit])
    greens = [int(output[y, x, 1]) for x, y in points]
    assert greens[0] == 0
    assert 100 < greens[1] < 160
    assert greens[2] == 255
    assert not image.any()  # The input is not drawn on


def test_colors_of_a_straight_line():
    output = draw_curvature(np.zeros((20, 20, 3), np.uint8), [(10, 10)], [0.0])
    assert output[10, 10].tolist() == [0, 0, 255]
