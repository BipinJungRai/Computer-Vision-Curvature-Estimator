import cv2
import numpy as np

# This file handles visualization of the results:
# 1. Displays the original image, grayscale image, edges, and curvature visualization.
# 2. Draws circles on the image based on curvature intensity.

ESC = 27


def wait_for_key(window_name):
    """
    Wait until a key is pressed or the given window is closed with the mouse.

    cv2.waitKey(0) alone would wait forever once there is no window left to receive a key.

    Returns:
        int or None: The key code, or None if the window was closed.
    """
    was_visible = False
    while True:
        key = cv2.waitKey(50)
        if key != -1:
            return key & 0xFF
        try:
            visible = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:  # Raised by some platforms if the window no longer exists
            visible = False
        if was_visible and not visible:
            return None
        was_visible = was_visible or visible

def draw_curvature(image, points, curvatures):
    """
    Draw the measured points on a copy of the image, from red (straight) to green (most curved).

    The colors are relative to this contour, so they do not depend on the unit. The scale ends
    at the 95th percentile so that a few extreme points do not make all others look the same.
    """
    output = image.copy()
    scale = np.percentile(curvatures, 95) if len(curvatures) else 0
    for (x, y), curv in zip(points, curvatures):
        intensity = int(255 * min(curv / scale, 1)) if scale > 0 else 0
        cv2.circle(output, (int(round(x)), int(round(y))), 2, (0, intensity, 255 - intensity), -1)
    return output

def visualize_results(image, gray, edges, points, curvatures):
    """
    Show the results until the user presses 'q' or ESC, or closes the curvature window.
    """
    # Display the original image
    cv2.imshow("Original", image)
    # Display the grayscale version of the image
    cv2.imshow("Grayscale", gray)
    # Display the edges detected in the image
    cv2.imshow("Edges", edges)
    # Display the image with curvature estimation visualization
    cv2.imshow("Curvature Estimation", draw_curvature(image, points, curvatures))

    while wait_for_key("Curvature Estimation") not in (ord('q'), ESC, None):
        pass
    # Close all OpenCV windows
    cv2.destroyAllWindows()
