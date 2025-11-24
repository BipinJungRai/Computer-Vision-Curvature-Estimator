import cv2
import numpy as np
import os

def generate_circle_image(radius, image_size=(500, 500), thickness=2):
    """
    Generates a binary image with a white circle on a black background.
    
    Args:
        radius (int): Radius of the circle in pixels.
        image_size (tuple): Size of the image (height, width).
        thickness (int): Thickness of the circle outline.
        
    Returns:
        tuple: (image, true_curvature)
            - image: The generated image.
            - true_curvature: The theoretical curvature (1/radius).
    """
    image = np.zeros(image_size, dtype=np.uint8)
    center = (image_size[1] // 2, image_size[0] // 2)
    
    # Draw the circle
    cv2.circle(image, center, radius, 255, thickness)
    
    true_curvature = 1.0 / radius
    return image, true_curvature

def generate_sine_wave_image(frequency=1, amplitude=50, image_size=(500, 500), thickness=2):
    """
    Generates a binary image with a sine wave.
    
    Args:
        frequency (float): Frequency of the sine wave.
        amplitude (int): Amplitude of the sine wave.
        image_size (tuple): Size of the image (height, width).
        thickness (int): Thickness of the line.
        
    Returns:
        image: The generated image.
    """
    image = np.zeros(image_size, dtype=np.uint8)
    points = []
    
    for x in range(image_size[1]):
        # y = A * sin(B * x) + C
        # Normalize x to be roughly 0 to 2pi * freq across the image
        norm_x = (x / image_size[1]) * 2 * np.pi * frequency
        y = int(amplitude * np.sin(norm_x) + image_size[0] // 2)
        points.append((x, y))
    
    points = np.array(points, np.int32)
    points = points.reshape((-1, 1, 2))
    
    cv2.polylines(image, [points], False, 255, thickness)
    return image

def generate_ellipse_image(axes, angle=0, image_size=(500, 500), thickness=2):
    """
    Generates a binary image with an ellipse.
    
    Args:
        axes (tuple): (major_axis_length, minor_axis_length).
        angle (float): Rotation angle in degrees.
        image_size (tuple): Size of the image.
        thickness (int): Thickness of the outline.
    """
    image = np.zeros(image_size, dtype=np.uint8)
    center = (image_size[1] // 2, image_size[0] // 2)
    cv2.ellipse(image, center, axes, angle, 0, 360, 255, thickness)
    return image

def generate_spiral_image(turns=3, image_size=(500, 500), thickness=2):
    """
    Generates a binary image with an Archimedean spiral.
    """
    image = np.zeros(image_size, dtype=np.uint8)
    center = (image_size[1] // 2, image_size[0] // 2)
    
    points = []
    # r = a + b * theta
    # We want to fill the image roughly
    max_radius = min(image_size) // 2 - 10
    max_theta = turns * 2 * np.pi
    b = max_radius / max_theta
    
    for theta in np.linspace(0, max_theta, 1000):
        r = b * theta
        x = int(center[0] + r * np.cos(theta))
        y = int(center[1] + r * np.sin(theta))
        points.append((x, y))
        
    points = np.array(points, np.int32)
    points = points.reshape((-1, 1, 2))
    cv2.polylines(image, [points], False, 255, thickness)
    return image

def generate_rounded_rect_image(rect_size=(300, 200), radius=30, image_size=(500, 500), thickness=2):
    """
    Generates a binary image with a rounded rectangle.
    """
    image = np.zeros(image_size, dtype=np.uint8)
    center = (image_size[1] // 2, image_size[0] // 2)
    
    # Top-left corner of the rectangle
    x = center[0] - rect_size[0] // 2
    y = center[1] - rect_size[1] // 2
    w, h = rect_size
    
    # Draw straight lines
    # Top
    cv2.line(image, (x + radius, y), (x + w - radius, y), 255, thickness)
    # Bottom
    cv2.line(image, (x + radius, y + h), (x + w - radius, y + h), 255, thickness)
    # Left
    cv2.line(image, (x, y + radius), (x, y + h - radius), 255, thickness)
    # Right
    cv2.line(image, (x + w, y + radius), (x + w, y + h - radius), 255, thickness)
    
    # Draw arcs
    cv2.ellipse(image, (x + radius, y + radius), (radius, radius), 180, 0, 90, 255, thickness)
    cv2.ellipse(image, (x + w - radius, y + radius), (radius, radius), 270, 0, 90, 255, thickness)
    cv2.ellipse(image, (x + radius, y + h - radius), (radius, radius), 90, 0, 90, 255, thickness)
    cv2.ellipse(image, (x + w - radius, y + h - radius), (radius, radius), 0, 0, 90, 255, thickness)
    
    return image

def save_synthetic_dataset(output_dir="test_image/synthetic"):
    """
    Generates a set of synthetic images and saves them.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # 1. Circles (Constant Curvature)
    radii = [50, 100, 150, 200, 25, 10] # Added smaller radii for high curvature
    for r in radii:
        img, k = generate_circle_image(r)
        filename = f"circle_r{r}_k{k:.5f}.png"
        cv2.imwrite(os.path.join(output_dir, filename), img)
        print(f"Saved {filename}")

    # 2. Sine Wave (Varying Curvature)
    sine_img = generate_sine_wave_image(frequency=2, amplitude=100)
    cv2.imwrite(os.path.join(output_dir, "sine_wave.png"), sine_img)
    print("Saved sine_wave.png")
    
    # 3. Ellipses (Varying Curvature)
    ellipses = [(100, 50), (200, 100), (150, 80)]
    for i, axes in enumerate(ellipses):
        img = generate_ellipse_image(axes, angle=30)
        cv2.imwrite(os.path.join(output_dir, f"ellipse_{i}.png"), img)
        print(f"Saved ellipse_{i}.png")
        
    # 4. Spirals (Continuously Changing Curvature)
    spiral_img = generate_spiral_image(turns=4)
    cv2.imwrite(os.path.join(output_dir, "spiral.png"), spiral_img)
    print("Saved spiral.png")
    
    # 5. Rounded Rectangle (Zero -> High -> Zero Curvature)
    rect_img = generate_rounded_rect_image(radius=40)
    cv2.imwrite(os.path.join(output_dir, "rounded_rect.png"), rect_img)
    print("Saved rounded_rect.png")

if __name__ == "__main__":
    save_synthetic_dataset()
