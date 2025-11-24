import numpy as np
import cv2

# This file handles contour-related operations:
# 1. Finds the largest contour in an edge-detected image.
# 2. Estimates the curvature of a contour using a robust circle fitting approach.

def find_contours(edges):
    """
    Find all contours in an edge-detected image.
    
    Args:
        edges (numpy.ndarray): Edge-detected image.
        
    Returns:
        list: List of contours found.
    """
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("No contours found.")
    
    # Sort contours by area, descending
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    return contours

def find_largest_contour(edges):
    """
    Find the largest contour in an edge-detected image.

    Args:
        edges (numpy.ndarray): Edge-detected image.

    Returns:
        numpy.ndarray: The largest contour based on area.

    Raises:
        ValueError: If no contours are found in the image.
    """
    contours = find_contours(edges)
    return contours[0]

def smooth_contour(contour, sigma=1.0):
    """
    Smooths the contour using a Gaussian filter.
    
    Args:
        contour (numpy.ndarray): Contour points of shape (N, 1, 2).
        sigma (float): Standard deviation for Gaussian kernel.
        
    Returns:
        numpy.ndarray: Smoothed contour points.
    """
    # Extract x and y coordinates
    x = contour[:, 0, 0]
    y = contour[:, 0, 1]
    
    # Apply Gaussian smoothing
    # We use a window size of roughly 6*sigma rounded to odd
    ksize = int(6 * sigma) | 1
    x_smooth = cv2.GaussianBlur(x.astype(np.float32), (ksize, 1), sigma)
    y_smooth = cv2.GaussianBlur(y.astype(np.float32), (ksize, 1), sigma)
    
    # Reconstruct contour
    smoothed_contour = np.stack([x_smooth, y_smooth], axis=2)
    return smoothed_contour

def fit_circle_to_points(points):
    """
    Fits a circle to a set of 2D points using least squares.
    
    Args:
        points (numpy.ndarray): Array of points of shape (N, 2).
        
    Returns:
        float: Radius of the fitted circle. Returns inf if points are collinear.
    """
    x = points[:, 0]
    y = points[:, 1]
    
    # Formulate the linear system for circle fitting
    # (x - xc)^2 + (y - yc)^2 = R^2
    # x^2 - 2x*xc + xc^2 + y^2 - 2y*yc + yc^2 = R^2
    # 2x*xc + 2y*yc + (R^2 - xc^2 - yc^2) = x^2 + y^2
    # Ax = b
    
    A = np.column_stack((2 * x, 2 * y, np.ones_like(x)))
    b = x**2 + y**2
    
    try:
        # Solve for [xc, yc, C] where C = R^2 - xc^2 - yc^2
        solution, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        xc, yc, C = solution
        
        R_squared = C + xc**2 + yc**2
        if R_squared <= 0:
            return float('inf') # Invalid fit
            
        return np.sqrt(R_squared)
    except np.linalg.LinAlgError:
        return float('inf')

def estimate_curvature(contour, window=None, smooth_sigma=5.0):
    """
    Estimate the curvature of a contour using a sliding window circle fit.

    Args:
        contour (numpy.ndarray): Contour points.
        window (int): Number of points to use for circle fitting (must be odd). 
                      If None, it is calculated adaptively based on contour length.
        smooth_sigma (float): Sigma for Gaussian smoothing before estimation.

    Returns:
        tuple: A tuple containing:
            - points (list of tuple): List of (x, y) coordinates of the contour points (smoothed).
            - curvatures (list of float): List of curvature values for the corresponding points.
    """
    # Smooth the contour first to reduce noise
    smoothed_contour = smooth_contour(contour, sigma=smooth_sigma)
    
    curvatures = []
    points = []
    
    num_points = len(smoothed_contour)
    
    # Adaptive window size logic
    if window is None:
        # Use ~10% of the contour length, but clamp between 15 and 81
        window = int(num_points * 0.10)
        window = max(15, min(window, 81))
        # Ensure window is odd
        if window % 2 == 0:
            window += 1
    
    half_window = window // 2
    
    # We need at least 'window' points to fit
    if num_points < window:
        return [], []

    # Iterate through the contour points
    for i in range(half_window, num_points - half_window):
        # Extract the window of points
        window_points = smoothed_contour[i - half_window : i + half_window + 1, 0, :]
        
        # Fit circle
        radius = fit_circle_to_points(window_points)
        
        # Curvature = 1 / Radius
        if radius == 0:
            curvature = float('inf') 
        elif radius == float('inf'):
            curvature = 0.0
        else:
            curvature = 1.0 / radius
            
        curvatures.append(curvature)
        points.append(smoothed_contour[i, 0])

    return points, curvatures