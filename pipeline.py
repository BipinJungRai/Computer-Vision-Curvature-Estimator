from dataclasses import dataclass

import numpy as np

from contour_utils import center_on_stroke, estimate_curvature, find_contours
from curvature_converter import convert_curvature_to_meters
from edge_detector import detect_edges
from image_loader import preprocess_image

# This file connects the processing steps, from an image to curvature values.
# It opens no windows and writes no files, so it can be used from other code and tests.


@dataclass
class CameraSettings:
    """Camera setup used to convert pixels to meters. See "Camera Calibration" in README.md."""
    height_m: float = 1.5  # Distance from the camera to the object in meters
    focal_length_mm: float = 35.0  # Camera focal length in mm
    sensor_width_mm: float = 36.0  # Camera sensor width (its long side) in mm


@dataclass
class CurvatureResult:
    image: np.ndarray  # The part of the input image that was processed
    gray: np.ndarray
    edges: np.ndarray
    points: list  # (x, y) positions in `image`
    curvatures: list  # pixels^-1
    curvatures_meters: list  # meters^-1
    pixels_per_meter: float


def process_image(image, camera=None, roi=None, select_contour=None, window=None):
    """
    Measure the curvature along one contour of an image.

    Args:
        image (numpy.ndarray): The full BGR image as loaded from disk.
        camera (CameraSettings): Camera setup. Default settings if None.
        roi (tuple): Region (x, y, width, height) to process. The whole image if None.
        select_contour (callable): Called with (region image, contours, largest first) and
                                   returns one of the contours, or None to cancel. The
                                   largest contour is used if no function is given.
        window (int): Number of points per circle fit. Adaptive if None.

    Returns:
        CurvatureResult or None: The result, or None if select_contour cancelled.

    Raises:
        ValueError: If the region is empty or no usable contour is found in it.
    """
    camera = camera or CameraSettings()

    region = image
    if roi is not None:
        x, y, w, h = map(int, roi)
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
            raise ValueError(f"Region {(x, y, w, h)} is empty or not inside the image.")
        region = image[y:y+h, x:x+w]

    gray, blurred = preprocess_image(region)
    edges = detect_edges(blurred)

    contours = find_contours(edges)
    if not contours:
        raise ValueError("No contours found. Try an image or region with more contrast.")
    contour = contours[0] if select_contour is None else select_contour(region, contours)
    if contour is None:
        return None

    points, curvatures = estimate_curvature(center_on_stroke(contour, edges), window=window)
    if not curvatures:
        raise ValueError("The contour is too short to measure its curvature.")

    # The sensor width is its long side, which is the image height for a portrait photo.
    # The full image is needed here because a region covers only part of the sensor.
    curvatures_meters, pixels_per_meter = convert_curvature_to_meters(
        curvatures, camera.height_m, camera.focal_length_mm, camera.sensor_width_mm,
        max(image.shape[:2])
    )
    return CurvatureResult(region, gray, edges, points, curvatures, curvatures_meters, pixels_per_meter)
