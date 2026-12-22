import cv2
import numpy as np
import pytest

from conftest import ellipse_outline, pixel_outline
from contour_utils import (
    center_on_stroke, estimate_curvature, extract_open_path, find_contours,
    find_largest_contour, fit_circle_to_points, resample_contour, smooth_contour,
)
from curvature_simulator import generate_circle_image, generate_rounded_rect_image


def radii(contour, center=(1000.3, 1000.7)):
    return np.linalg.norm(contour[:, 0] - center, axis=1)


# --- Finding contours

def test_no_edges_gives_no_contours():
    edges = np.zeros((50, 50), np.uint8)
    assert find_contours(edges) == []
    with pytest.raises(ValueError, match="No contours"):
        find_largest_contour(edges)


def test_long_open_edge_ranks_above_small_loop():
    edges = np.zeros((400, 400), np.uint8)
    cv2.ellipse(edges, (200, 350), (150, 150), 0, 200, 340, 255, 1)
    cv2.circle(edges, (200, 300), 8, 255, 1)
    contours = find_contours(edges)
    assert len(contours) == 2
    assert cv2.boundingRect(contours[0])[2] > 200


# --- Smoothing

@pytest.mark.parametrize("radius", [25, 50, 100, 200])
def test_smoothing_removes_pixel_noise_without_shrinking(radius):
    contour = ellipse_outline(radius, radius)
    before, after = radii(contour), radii(smooth_contour(contour, sigma=5.0))
    assert after.std() < before.std() / 3
    assert after.mean() == pytest.approx(radius, rel=0.005)


def test_smoothing_a_closed_contour_does_not_depend_on_its_start():
    contour = ellipse_outline(60, 40)
    rolled = smooth_contour(np.roll(contour, 37, axis=0), sigma=5.0)
    np.testing.assert_allclose(rolled, np.roll(smooth_contour(contour, sigma=5.0), 37, axis=0))


def test_smoothing_an_open_line_keeps_it_in_place():
    line = np.column_stack([np.arange(50), 2 * np.arange(50)])[:, np.newaxis]
    np.testing.assert_allclose(smooth_contour(line, sigma=5.0, closed=False), line, atol=1e-9)


def test_resampling_gives_even_spacing():
    pts = resample_contour(ellipse_outline(100, 100))[:, 0]
    gaps = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
    assert gaps.max() < 1.1
    assert gaps.min() > 0.6  # Shorter only where a chord cuts a pixel corner


# --- Circle fitting

@pytest.mark.parametrize("radius", [3.0, 100.0, 5000.0])
@pytest.mark.parametrize("arc", [0.2, 2 * np.pi])
def test_fit_exact_circle(radius, arc):
    t = np.linspace(0, arc, 50, endpoint=False)
    points = np.column_stack([radius * np.cos(t), radius * np.sin(t)]) + [3000, 2000]
    assert fit_circle_to_points(points) == pytest.approx(radius, rel=1e-5)


@pytest.mark.parametrize("points", [
    [[x, 63] for x in range(100, 181)],
    [[63, y] for y in range(100, 181)],
    [[x, x] for x in range(100, 181)],
    [[x, 0.3 * x + 7] for x in range(100, 181)],
    [[5, 5]] * 10,
    [[1, 2], [3, 4]],
])
def test_fit_without_a_circle_gives_infinite_radius(points):
    assert fit_circle_to_points(np.array(points)) == float("inf")


def test_fit_is_not_biased_on_short_noisy_arcs():
    rng = np.random.default_rng(1)
    t = np.linspace(-0.2, 0.2, 81)
    arc = 200 * np.column_stack([np.cos(t), np.sin(t)])
    fits = [fit_circle_to_points(arc + rng.normal(0, 0.5, arc.shape)) for _ in range(300)]
    assert np.median(fits) == pytest.approx(200, rel=0.02)


# --- Curvature against exact values

@pytest.mark.parametrize("radius", [10, 25, 50, 100, 200, 400, 800])
def test_curvature_of_circle(radius):
    points, curvatures = estimate_curvature(ellipse_outline(radius, radius))
    assert len(points) == len(curvatures)
    assert np.median(curvatures) * radius == pytest.approx(1, abs=0.02)
    # No local value may be far off either, all the way round the circle
    assert np.abs(np.array(curvatures) * radius - 1).max() < 0.25


@pytest.mark.parametrize("a, b", [(100, 50), (150, 80), (200, 100), (600, 300)])
def test_curvature_along_ellipse(a, b):
    points, curvatures = estimate_curvature(ellipse_outline(a, b))
    x, y = (np.array(points) - (1000.3, 1000.7)).T
    t = np.arctan2(y / b, x / a)
    exact = a * b / ((a * np.sin(t)) ** 2 + (b * np.cos(t)) ** 2) ** 1.5
    error = np.abs(np.array(curvatures) / exact - 1)
    assert error.mean() < 0.08
    # A window has some length, so the sharpest point is averaged with its surroundings
    assert max(curvatures) == pytest.approx(a / b ** 2, rel=0.15)
    assert min(curvatures) == pytest.approx(b / a ** 2, rel=0.25)


def test_rounded_rectangle_is_flat_on_the_sides_and_curved_at_the_corners():
    edges = cv2.Canny(generate_rounded_rect_image(radius=40), 50, 150)
    contour = center_on_stroke(find_largest_contour(edges), edges)
    points, curvatures = map(np.array, estimate_curvature(contour))
    middle_of_top = (np.abs(points[:, 0] - 250) < 60) & (points[:, 1] < 160)
    assert middle_of_top.any()
    assert curvatures[middle_of_top].max() < 1e-3
    assert curvatures.max() == pytest.approx(1 / 40, rel=0.1)


def open_arc(radius):
    """The trace of an open 160 degree arc: from one end to the other and back again."""
    t = np.radians(np.linspace(10, 170, 100_000))
    there = pixel_outline(np.column_stack([radius * np.cos(t), radius * np.sin(t)]) + [1000.3, 1000.7])
    return np.vstack([there, there[-2:0:-1]])


@pytest.mark.parametrize("start", [0, 100])
def test_open_arc_is_measured_once_without_turning_around_at_the_ends(start):
    contour = np.roll(open_arc(400), start, axis=0)
    path = extract_open_path(contour)
    assert len(path) == len(contour) // 2 + 1
    points, curvatures = estimate_curvature(contour)
    assert len(points) < len(path)
    # A turn at an end would show up as a curvature many times higher
    assert np.abs(np.array(curvatures) * 400 - 1).max() < 0.1


def test_short_open_arc():
    _, curvatures = estimate_curvature(open_arc(150))
    assert np.median(curvatures) * 150 == pytest.approx(1, abs=0.03)
    assert np.abs(np.array(curvatures) * 150 - 1).max() < 0.25


@pytest.mark.parametrize("a, b", [(3, 3), (5, 5), (10, 10), (50, 50), (60, 20)])
def test_closed_contour_has_no_open_path(a, b):
    assert extract_open_path(ellipse_outline(a, b)) is None


def test_too_short_contour_gives_empty_lists():
    dot = np.array([[[5, 5]], [[6, 5]], [[6, 6]]], np.int32)
    assert estimate_curvature(dot) == ([], [])
    assert estimate_curvature(dot[:1]) == ([], [])
    assert estimate_curvature(ellipse_outline(10, 10), window=1001) == ([], [])


def test_window_must_allow_a_circle_fit():
    with pytest.raises(ValueError, match="window"):
        estimate_curvature(ellipse_outline(10, 10), window=1)


# --- Drawn lines

@pytest.mark.parametrize("radius", [10, 25, 50, 100, 200])
def test_drawn_circle_is_measured_along_the_middle_of_the_line(radius):
    edges = cv2.Canny(generate_circle_image(radius)[0], 50, 150)
    outline = find_largest_contour(edges)
    assert fit_circle_to_points(outline[:, 0]) > radius + 1
    assert fit_circle_to_points(center_on_stroke(outline, edges)[:, 0]) == pytest.approx(radius, abs=0.2)


def test_outline_of_solid_object_is_left_alone():
    edges = cv2.Canny(generate_circle_image(100, thickness=-1)[0], 50, 150)
    outline = find_largest_contour(edges)
    assert center_on_stroke(outline, edges) is outline


def test_mark_inside_a_small_object_is_not_the_other_side_of_a_line():
    edges = np.zeros((60, 60), np.uint8)
    cv2.circle(edges, (30, 30), 8, 255, 1)
    edges[30, 30] = 255
    outline = find_largest_contour(edges)
    assert center_on_stroke(outline, edges) is outline
