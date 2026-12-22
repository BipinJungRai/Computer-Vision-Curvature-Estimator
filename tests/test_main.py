import json
import os

import cv2
import numpy as np
import pytest

import main
from conftest import disc_image

PROJECT = os.path.dirname(os.path.abspath(main.__file__))


class FakeWindows:
    """Stands in for OpenCV's windows. Keys are pressed one by one; None closes the window."""

    def __init__(self, monkeypatch, roi=(0, 0, 0, 0), keys=()):
        self.open, self.shown, self.keys = set(), [], list(keys)
        for name in ("imshow", "waitKey", "getWindowProperty", "destroyWindow", "destroyAllWindows"):
            monkeypatch.setattr(cv2, name, getattr(self, name))
        monkeypatch.setattr(cv2, "selectROI", lambda title, image: self.open.add(title) or roi)

    def imshow(self, title, image):
        self.open.add(title)
        self.shown.append(title)

    def waitKey(self, delay=0):
        assert self.open, "Waiting for a key with no window open would hang"
        assert self.keys, "The program is still waiting after the last key"
        if self.keys[0] is None and delay > 0 and not getattr(self, "seen", False):
            self.seen = True  # The window is visible once before the user closes it
            return -1
        key = self.keys.pop(0)
        if key is None:
            self.open.clear()
            return -1
        return ord(key) if isinstance(key, str) else key

    def getWindowProperty(self, title, prop):
        if title not in self.open:
            raise cv2.error("NULL window")  # What the macOS version does
        return 1.0

    def destroyWindow(self, title):
        self.open.remove(title)

    def destroyAllWindows(self):
        self.open.clear()


@pytest.fixture
def project(tmp_path, monkeypatch):
    """An image folder with two images, and answers for the menu: mode 1, image 2."""
    folder = tmp_path / "test_image"
    folder.mkdir()
    cv2.imwrite(str(folder / "a.png"), np.zeros((50, 50, 3), np.uint8))
    image = disc_image(100, (400, 600), center=(150, 200))
    cv2.circle(image, (450, 200), 50, (220,) * 3, -1)
    cv2.imwrite(str(folder / "b.png"), image)
    monkeypatch.setattr(main, "TEST_IMAGE_FOLDER", str(folder))
    answers = iter(["9", "x", "1", "0", "2"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    return tmp_path


def run_interactive(project):
    return main.main(["--output-dir", str(project / "out")])


def test_interactive_run(project, monkeypatch, capsys):
    windows = FakeWindows(monkeypatch, roi=(0, 0, 600, 400), keys=["n", "p", "n", "y", "x", "q"])
    assert run_interactive(project) == 0
    assert windows.shown[-4:] == ["Original", "Grayscale", "Edges", "Curvature Estimation"]
    assert not windows.open and not windows.keys
    assert os.listdir(project / "out") == ["b.csv"]
    output = capsys.readouterr().out
    # The second contour is the smaller disc with a radius of 50 px
    median = float(output.split("Median Curvature (pixels^-1): ")[1].split()[0])
    assert median * 50 == pytest.approx(1, abs=0.03)
    assert output.index("pressing 'q'") > output.index("Curvature data saved")


def test_closing_the_result_window_ends_the_program(project, monkeypatch):
    windows = FakeWindows(monkeypatch, roi=(0, 0, 600, 400), keys=["y", None])
    assert run_interactive(project) == 0
    assert not windows.keys


def test_cancelled_region(project, monkeypatch, capsys):
    FakeWindows(monkeypatch, roi=(0, 0, 0, 0))
    assert run_interactive(project) == 0
    assert "No region selected" in capsys.readouterr().out
    assert not (project / "out").exists()


@pytest.mark.parametrize("key", [27, None])
def test_cancelled_contour(project, monkeypatch, capsys, key):
    FakeWindows(monkeypatch, roi=(0, 0, 600, 400), keys=[key])
    assert run_interactive(project) == 0
    assert "No contour selected" in capsys.readouterr().out
    assert not (project / "out").exists()


def test_region_without_edges(project, monkeypatch, capsys):
    FakeWindows(monkeypatch, roi=(300, 0, 50, 50))
    assert run_interactive(project) == 1
    assert "Error: No contours found" in capsys.readouterr().out


@pytest.mark.parametrize("existing", [True, False])
def test_no_images_to_choose_from(tmp_path, monkeypatch, capsys, existing):
    folder = tmp_path / "test_image"
    if existing:
        folder.mkdir()
    monkeypatch.setattr(main, "TEST_IMAGE_FOLDER", str(folder))
    monkeypatch.setattr("builtins.input", lambda prompt: "1")
    assert main.main([]) == 1
    assert "No images found" in capsys.readouterr().out


def test_image_from_the_command_line(tmp_path, capsys):
    # At 0.9 m with a 24 mm lens the scene is 1.35 m wide, so 2000 px / 1.35 m * 0.1 m = 148 px
    cv2.imwrite(str(tmp_path / "plate.jpg"), disc_image(148, (1500, 2000)))
    assert main.main([
        "--image", str(tmp_path / "plate.jpg"), "--output-dir", str(tmp_path), "--roi", "700", "450", "600", "600",
        "--camera-height", "0.9", "--focal-length", "24", "--sensor-width", "36",
    ]) == 0
    median = float(capsys.readouterr().out.split("Median Curvature (meters^-1): ")[1].split()[0])
    assert median == pytest.approx(10, rel=0.02)
    assert (tmp_path / "plate.csv").exists()


def test_missing_image_on_the_command_line(tmp_path, capsys):
    assert main.main(["--image", str(tmp_path / "missing.png")]) == 1
    assert "not found" in capsys.readouterr().out


# Error of the median curvature in percent before the smoothing, fit and line fixes
OLD_ERRORS = {10: 5.192, 25: 30.937, 50: 7.784, 100: 1.378, 150: 0.664, 200: 2.332}


def test_verification_is_better_than_before_for_every_radius(tmp_path):
    errors = main.run_verification(str(tmp_path))
    assert errors.keys() == OLD_ERRORS.keys()
    for radius, error in errors.items():
        assert error < OLD_ERRORS[radius], f"radius {radius}"
    assert np.mean(list(errors.values())) < 1.5


def test_notebook_runs_from_top_to_bottom(monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    monkeypatch.chdir(PROJECT)
    with open("showcase.ipynb", encoding="utf-8") as f:
        cells = json.load(f)["cells"]
    namespace = {}
    for cell in cells:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), namespace)
    assert max(namespace["errors"]) < 5
