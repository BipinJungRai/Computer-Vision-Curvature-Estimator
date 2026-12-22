import cv2
import numpy as np
import pytest

from conftest import disc_image
from curvature_simulator import generate_circle_image
from pipeline import CameraSettings, process_image


@pytest.mark.parametrize("background, brightness", [(40, 220), (220, 40)])
def test_plate_of_known_size(background, brightness):
    # Scene width 1.542857 m on 2000 px: 1296.3 px per meter, so a 0.1 m radius is 129.63 px
    image = disc_image(130, (1500, 2000), background=background, brightness=brightness)
    result = process_image(image)
    assert result.pixels_per_meter == pytest.approx(1296.296, rel=1e-5)
    assert np.median(result.curvatures_meters) == pytest.approx(10.0, rel=0.02)
    assert np.max(result.curvatures_meters) == pytest.approx(10.0, rel=0.1)


@pytest.mark.parametrize("radius", [100, 400, 600])
def test_large_objects(radius):
    result = process_image(disc_image(radius, (2 * radius + 100,) * 2))
    assert np.median(result.curvatures) * radius == pytest.approx(1, abs=0.02)
    assert np.max(result.curvatures) * radius == pytest.approx(1, abs=0.1)


def test_noisy_photo():
    image = disc_image(200, (600, 800)).astype(float)
    image += np.random.default_rng(0).normal(0, 15, image.shape)
    result = process_image(np.clip(image, 0, 255).astype(np.uint8))
    assert np.median(result.curvatures) * 200 == pytest.approx(1, abs=0.03)


def test_drawn_line():
    image = cv2.cvtColor(generate_circle_image(100, thickness=3)[0], cv2.COLOR_GRAY2BGR)
    assert np.median(process_image(image).curvatures) * 100 == pytest.approx(1, abs=0.02)


@pytest.mark.parametrize("radius", [60, 150])
@pytest.mark.parametrize("thickness", [2, 3])
def test_drawn_open_line_is_measured_without_its_tips(radius, thickness):
    image = np.zeros((500, 500, 3), np.uint8)
    cv2.ellipse(image, (250, 300), (radius, radius), 0, 200, 340, (255,) * 3, thickness)
    curvatures = np.array(process_image(image).curvatures) * radius
    assert np.median(curvatures) == pytest.approx(1, abs=0.03)
    assert curvatures.max() < 1.3  # A tip has a radius of about 3 px, so 20 or more


def test_region_uses_the_scale_of_the_full_image():
    image = disc_image(100, (800, 1000), center=(300, 300))
    cv2.circle(image, (750, 550), 200, (220,) * 3, -1)
    result = process_image(image, roi=(150, 150, 300, 300))
    assert result.image.shape == (300, 300, 3)
    assert result.pixels_per_meter == pytest.approx(process_image(image).pixels_per_meter)
    assert np.median(result.curvatures) * 100 == pytest.approx(1, abs=0.02)


def test_region_that_cuts_the_object():
    result = process_image(disc_image(150, (500, 500)), roi=(90, 90, 320, 130))
    assert np.median(result.curvatures) * 150 == pytest.approx(1, abs=0.03)


def test_portrait_photo_has_the_same_scale_as_landscape():
    image = disc_image(130, (1500, 2000))
    landscape = process_image(image)
    portrait = process_image(np.rot90(image).copy())
    assert portrait.pixels_per_meter == landscape.pixels_per_meter


def test_contour_selection():
    image = disc_image(100, (400, 600), center=(150, 200))
    cv2.circle(image, (450, 200), 50, (220,) * 3, -1)
    result = process_image(image, select_contour=lambda region, contours: contours[1])
    assert np.median(result.curvatures) * 50 == pytest.approx(1, abs=0.03)
    assert process_image(image, select_contour=lambda region, contours: None) is None


@pytest.mark.parametrize("roi", [(0, 0, 0, 0), (10, 10, 5, 0), (-5, 0, 50, 50), (350, 0, 100, 100)])
def test_bad_region(roi):
    with pytest.raises(ValueError, match="Region"):
        process_image(disc_image(100, (400, 400)), roi=roi)


def test_blank_image():
    with pytest.raises(ValueError, match="No contours"):
        process_image(np.full((100, 100, 3), 128, np.uint8))


def test_object_too_small_to_measure():
    image = np.full((100, 100, 3), 0, np.uint8)
    image[50:52, 50:53] = 255
    with pytest.raises(ValueError, match="too short"):
        process_image(image)


def test_bad_camera():
    with pytest.raises(ValueError, match="positive"):
        process_image(disc_image(100, (400, 400)), CameraSettings(focal_length_mm=0))
