import numpy as np
import cv2

# This file handles contour-related operations:
# 1. Finds the contours in an edge-detected image, largest first.
# 2. Moves the outline of a thin drawn line onto the middle of that line.
# 3. Estimates the curvature of a contour using a robust circle fitting approach.

# Two parallel edges closer than this (in pixels) are the two sides of one drawn line.
MAX_STROKE_WIDTH_PX = 8.0

# Sigma is limited to 1/20 of the contour length so that small contours keep their shape.
MIN_SIGMAS_PER_CONTOUR = 20

# Fewest points a circle is fitted to when the window size is chosen automatically.
MIN_WINDOW = 25


def _hull_area(contour):
    return cv2.contourArea(cv2.convexHull(contour))

def find_contours(edges):
    """
    Find all contours in an edge-detected image, largest first.

    Contours are ranked by the area of their convex hull. The enclosed area itself is
    close to zero for an edge that does not form a loop, however long that edge is.

    Args:
        edges (numpy.ndarray): Edge-detected image.

    Returns:
        list: List of contours found. Empty if there are none.
    """
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return sorted(contours, key=lambda c: (_hull_area(c), len(c)), reverse=True)

def find_largest_contour(edges):
    """
    Find the largest contour in an edge-detected image.

    Args:
        edges (numpy.ndarray): Edge-detected image.

    Returns:
        numpy.ndarray: The largest contour (see find_contours for the ranking).

    Raises:
        ValueError: If no contours are found in the image.
    """
    contours = find_contours(edges)
    if not contours:
        raise ValueError("No contours found.")
    return contours[0]

def center_on_stroke(contour, edges):
    """
    Move the outline of a thin closed line onto the middle of the line.

    Edge detection finds both sides of a drawn line, and find_contours returns the outer
    one, which has a larger radius than the line itself. If a second edge runs inside the
    whole contour at no more than MAX_STROKE_WIDTH_PX, each point is moved halfway towards
    it. The contour of a solid object has no such edge and is returned unchanged.

    Args:
        contour (numpy.ndarray): Contour points of shape (N, 1, 2), from find_contours(edges).
        edges (numpy.ndarray): The edge image the contour was found in.

    Returns:
        numpy.ndarray: Contour points of shape (N, 1, 2).
    """
    x, y = contour[:, 0, 0], contour[:, 0, 1]

    # Edge pixels enclosed by the contour that are not part of the contour's own edge
    enclosed = np.zeros(edges.shape[:2], dtype=np.uint8)
    cv2.drawContours(enclosed, [contour], -1, 255, cv2.FILLED)
    _, labels = cv2.connectedComponents((edges > 0).astype(np.uint8))
    inner = (enclosed > 0) & (labels > 0) & (labels != labels[y[0], x[0]])
    if not inner.any():
        return contour

    inner = inner.astype(np.uint8)

    # The inner edge must go round with the contour, not be a mark in the middle of a small
    # object: the hole has to be at least half as wide as the outline (a quarter of its area)
    if _hull_area(find_largest_contour(inner)) < _hull_area(contour) / 4:
        return contour

    # For every pixel: the distance to the nearest inner edge pixel, and which one it is
    distance, nearest = cv2.distanceTransformWithLabels(
        1 - inner, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    if distance[y, x].max() > MAX_STROKE_WIDTH_PX:
        return contour

    inner_y, inner_x = np.nonzero(inner)
    position = np.zeros((nearest.max() + 1, 2))
    position[nearest[inner_y, inner_x]] = np.column_stack([inner_x, inner_y])
    return ((contour[:, 0] + position[nearest[y, x]]) / 2)[:, np.newaxis]

def extract_open_path(contour):
    """
    Recover the single path of an edge or a thin drawn line that does not form a loop.

    findContours always walks around the outside, so it follows an open edge to its end and
    then comes back along the same pixels, or along the other side of a drawn line.

    Args:
        contour (numpy.ndarray): Contour points of shape (N, 1, 2).

    Returns:
        numpy.ndarray or None: Points of shape (M, 1, 2) from one end to the other, along the
        middle of the line, or None if the contour is a closed loop.
    """
    pts = contour[:, 0]
    n = len(pts)

    # The walk turns around at an end, so points a few steps before and after it are close
    # together. Take the point in the middle of each such turn.
    reach = min(int(1.5 * MAX_STROKE_WIDTH_PX), n // 4)
    gap = np.linalg.norm(np.roll(pts, reach, axis=0) - np.roll(pts, -reach, axis=0), axis=1)
    smallest_nearby = np.min([np.roll(gap, i) for i in range(-reach, reach + 1)], axis=0)
    turns = np.flatnonzero((gap == smallest_nearby) & (gap <= MAX_STROKE_WIDTH_PX))

    for start in turns:
        # The other end is the turn closest to half way round the walk
        ahead = (turns - start) % n
        half = ahead[np.argmin(np.abs(ahead - n / 2))]
        if half == 0:
            continue
        walk = np.vstack([np.roll(pts, -start, axis=0), pts[start]])
        there, back = walk[:half + 1], walk[half:][::-1]

        # The two sides differ in length on a bend, so pair their points up proportionally
        steps = np.linspace(0, len(back) - 1, len(there))
        back = np.column_stack([np.interp(steps, np.arange(len(back)), back[:, i]) for i in (0, 1)])
        width = np.linalg.norm(there - back, axis=1)
        # A small round object is also narrow, but not compared to its length
        if np.mean(width <= MAX_STROKE_WIDTH_PX) >= 0.95 and width.mean() < len(there) / 4:
            return ((there + back) / 2)[:, np.newaxis]
    return None

def smooth_contour(contour, sigma=1.0, closed=True):
    """
    Smooths the contour using a Gaussian filter, without shrinking it.

    A plain Gaussian filter pulls a curve towards its inside, which makes small circles
    smaller. Smoothing the part that the first pass removed and adding it back cancels
    this to first order.

    Args:
        contour (numpy.ndarray): Contour points of shape (N, 1, 2).
        sigma (float): Standard deviation for Gaussian kernel, in points.
        closed (bool): Whether the last point connects back to the first.

    Returns:
        numpy.ndarray: Smoothed contour points of shape (N, 1, 2).
    """
    pts = contour[:, 0].astype(np.float64)
    if sigma <= 0 or len(pts) < 3:
        return pts[:, np.newaxis]

    half = int(np.ceil(4 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    # Beyond an open end, continue the curve by point reflection so that the end stays put
    padding = {"mode": "wrap"} if closed else {"mode": "reflect", "reflect_type": "odd"}

    def gaussian(values):
        padded = np.pad(values, ((half, half), (0, 0)), **padding)
        return np.column_stack([np.convolve(padded[:, i], kernel, mode="valid") for i in (0, 1)])

    smoothed = gaussian(pts)
    smoothed += gaussian(pts - smoothed)
    return smoothed[:, np.newaxis]

def resample_contour(contour, closed=True):
    """
    Space the points of a contour evenly, about one pixel apart.

    Contour pixels are 1 px apart along the axes but 1.41 px apart along diagonals.

    Args:
        contour (numpy.ndarray): Contour points of shape (N, 1, 2).
        closed (bool): Whether the last point connects back to the first.

    Returns:
        numpy.ndarray: Contour points of shape (M, 1, 2).
    """
    pts = contour[:, 0]
    if closed:
        pts = np.vstack([pts, pts[:1]])
    position = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    length = position[-1]
    if length < 1:
        return contour
    targets = np.linspace(0, length, int(round(length)) + 1)
    if closed:
        targets = targets[:-1]  # The end is the start again
    return np.column_stack(
        [np.interp(targets, position, pts[:, i]) for i in (0, 1)]
    )[:, np.newaxis]

def fit_circle_to_points(points):
    """
    Fits a circle to a set of 2D points using Taubin's algebraic least squares method.

    Unlike the simpler fit of x^2 + y^2 = 2x*xc + 2y*yc + C, this has almost no bias
    towards small circles on short noisy arcs, and it can represent a straight line.

    Args:
        points (numpy.ndarray): Array of points of shape (N, 2).

    Returns:
        float: Radius of the fitted circle. Returns inf if points are collinear.
    """
    points = np.asarray(points, dtype=np.float64)
    centered = points - points.mean(axis=0)
    z = np.sum(centered ** 2, axis=1)
    size = np.sqrt(z.mean())
    if len(points) < 3 or size == 0:
        return float('inf')

    # Fit a*(x^2 + y^2) + b*x + c*y + d = 0, with coordinates scaled to unit size.
    # The best (a, b, c) is the singular vector with the smallest singular value.
    centered /= size
    z = z / size ** 2
    _, _, vectors = np.linalg.svd(np.column_stack([(z - 1) / 2, centered]), full_matrices=False)
    a, b, c = vectors[-1]
    a /= 2
    if abs(a) < 1e-9:
        return float('inf')  # A straight line
    return float(size * np.sqrt(b ** 2 + c ** 2 + 4 * a ** 2) / (2 * abs(a)))

def estimate_curvature(contour, window=None, smooth_sigma=5.0):
    """
    Estimate the curvature of a contour using a sliding window circle fit.

    Closed contours get a value all the way round. On an open edge, the points within half
    a window of either end have no full window around them and are left out.

    Args:
        contour (numpy.ndarray): Contour points of shape (N, 1, 2).
        window (int): Number of points to use for circle fitting (at least 3; even numbers
                      are rounded up). Points are about one pixel apart.
                      If None, it is calculated adaptively based on contour length.
        smooth_sigma (float): Sigma for Gaussian smoothing before estimation.

    Returns:
        tuple: A tuple containing:
            - points (list of tuple): List of (x, y) coordinates of the contour points (smoothed).
            - curvatures (list of float): List of curvature values for the corresponding points.
        Both lists are empty if the contour is shorter than the window.
    """
    if window is not None and window < 3:
        raise ValueError("window must be at least 3 points.")

    open_path = extract_open_path(contour)
    closed = open_path is None
    if not closed:
        contour = open_path

    # Smooth the contour first to reduce noise
    sigma = min(smooth_sigma, len(contour) / MIN_SIGMAS_PER_CONTOUR)
    pts = resample_contour(smooth_contour(contour, sigma, closed), closed)[:, 0]
    num_points = len(pts)

    if window is None:
        # Use ~10% of the contour length so that accuracy does not depend on image resolution
        window = max(MIN_WINDOW, int(num_points * 0.10))
    half_window = window // 2
    window = 2 * half_window + 1

    # We need at least 'window' points to fit
    if num_points < window:
        return [], []

    if closed:
        centers = pts
        padded = np.pad(pts, ((half_window, half_window), (0, 0)), mode="wrap")
    else:
        centers = pts[half_window:num_points - half_window]
        padded = pts

    # Curvature = 1 / Radius, which is 0 for a straight line (infinite radius)
    curvatures = [
        1.0 / fit_circle_to_points(padded[i:i + window]) for i in range(len(centers))
    ]
    return [tuple(p) for p in centers.tolist()], curvatures
