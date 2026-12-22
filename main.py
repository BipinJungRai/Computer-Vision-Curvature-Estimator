import argparse
import os
import sys
import cv2
import numpy as np
from image_loader import load_image
from edge_detector import detect_edges
from contour_utils import center_on_stroke, find_contours, estimate_curvature
from csv_writer import save_curvature_to_csv
from pipeline import CameraSettings, process_image
from visualizer import ESC, visualize_results, wait_for_key
from curvature_simulator import save_synthetic_dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_IMAGE_FOLDER = os.path.join(BASE_DIR, 'test_image')

def select_contour_interactively(image, contours):
    """
    Interactively select a contour from the list.
    """
    print("\n" + "="*50)
    print("Interactive Contour Selection:")
    print("- Press 'n' to view the next contour.")
    print("- Press 'p' to view the previous contour.")
    print("- Press 'y' or ENTER to select the current contour.")
    print("- Press ESC to cancel.")
    print("="*50)

    idx = 0
    while True:
        # Create a copy of the image to draw on
        display_img = image.copy()
        
        # Draw the current contour in green
        cv2.drawContours(display_img, contours, idx, (0, 255, 0), 2)
        
        # Add text
        cv2.putText(display_img, f"Contour {idx+1}/{len(contours)}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(display_img, "Press 'y' to select, 'n' for next", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow("Select Contour", display_img)
        
        key = wait_for_key("Select Contour")
        
        if key == ord('n'):
            idx = (idx + 1) % len(contours)
        elif key == ord('p'):
            idx = (idx - 1) % len(contours)
        elif key == ord('y') or key == 13: # 13 is Enter
            cv2.destroyWindow("Select Contour")
            return contours[idx]
        elif key == ESC:
            cv2.destroyWindow("Select Contour")
            return None
        elif key is None: # The window was closed
            return None

def run_verification(output_dir=None):
    """
    Runs verification on synthetic data.

    Args:
        output_dir (str): Where to write the synthetic images. test_image/synthetic if None.

    Returns:
        dict: Error of the median curvature in percent, for each circle radius in pixels.
    """
    print("\n" + "="*50)
    print("Running Verification on Synthetic Data...")
    
    # Generate synthetic data
    synthetic_dir = output_dir or os.path.join(TEST_IMAGE_FOLDER, 'synthetic')
    save_synthetic_dataset(synthetic_dir)
    
    # List files, named by radius and curvature: circle_r50_k0.02000.png
    radii = {int(f.split('_')[1][1:]): f for f in os.listdir(synthetic_dir) if f.startswith("circle_r")}
    
    errors = {}
    
    for radius, f in sorted(radii.items()):
        true_k = 1.0 / radius  # The curvature in the filename is rounded
        image = load_image(os.path.join(synthetic_dir, f))
        # The synthetic images have no noise, so they are not blurred
        edges = detect_edges(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        
        contours = find_contours(edges)
        if not contours:
            print(f"Failed to find contours in {f}")
            continue
            
        # Assume largest contour is the circle
        contour = center_on_stroke(contours[0], edges)
        
        _, curvatures = estimate_curvature(contour, smooth_sigma=5.0)
        
        if not curvatures:
            print(f"Failed to estimate curvature for {f}")
            continue
            
        est_k = np.median(curvatures) # Use median for robustness
        errors[radius] = float(abs(est_k - true_k) / true_k * 100)
        
        print(f"File: {f} | True K: {true_k:.5f} | Est K: {est_k:.5f} | Error: {errors[radius]:.2f}%")
        
    print("-" * 50)
    if errors:
        print(f"Average Error: {np.mean(list(errors.values())):.2f}%")
    else:
        print("No valid verification files processed.")
    print("="*50)
    return errors

def ask_number(prompt, highest):
    """
    Ask until the user enters a whole number from 1 to highest.
    """
    while True:
        try:
            number = int(input(prompt))
        except ValueError:
            print("Invalid input. Please enter a valid number.")
            continue
        if 1 <= number <= highest:
            return number
        print(f"Please enter a number between 1 and {highest}.")

def choose_test_image():
    """
    Let the user pick one of the images in the test_image folder.

    Returns:
        str: Path to the image.
    """
    os.makedirs(TEST_IMAGE_FOLDER, exist_ok=True)
    available_images = sorted(
        f for f in os.listdir(TEST_IMAGE_FOLDER) if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    )
    if not available_images:
        raise FileNotFoundError(f"No images found. Add a .png or .jpg file to {TEST_IMAGE_FOLDER}")

    print("\n" + "="*50)
    print("Available images in 'test_image' folder:")
    for idx, img_name in enumerate(available_images, start=1):
        print(f"{idx}. {img_name}")
    print("="*50)

    choice = ask_number("Enter the number corresponding to the image you want to process: ", len(available_images))
    print(f"Selected image: {available_images[choice - 1]}")
    return os.path.join(TEST_IMAGE_FOLDER, available_images[choice - 1])

def select_roi_interactively(image):
    """
    Let the user draw a rectangle on the image.

    Returns:
        tuple: (x, y, width, height). Width and height are 0 if the user cancelled.
    """
    print("\n" + "="*50)
    print("Instructions for ROI Selection:")
    print("- Use the mouse to draw a rectangle over the region of interest.")
    print("- You can reposition or redraw the rectangle as needed.")
    print("- Press ENTER or SPACE to confirm the selection.")
    print("- Press 'c' to cancel the selection.")
    print("="*50)
    
    window_title = "Select ROI - Draw a rectangle and press ENTER or SPACE to confirm"
    roi = cv2.selectROI(window_title, image)
    cv2.destroyWindow(window_title)  # Close the ROI selection window automatically
    return tuple(map(int, roi))

def save_and_report(result, image_path, camera, output_folder=None):
    """
    Save the curvature values to a CSV file and print a summary.
    """
    csv_path = save_curvature_to_csv(
        result.points,
        result.curvatures_meters,
        os.path.splitext(os.path.basename(image_path))[0],
        camera.height_m,
        camera.focal_length_mm,
        camera.sensor_width_mm,
        result.pixels_per_meter,
        output_folder
    )
    
    print("\n" + "="*50)
    print("Processing Results:")
    print(f"Conversion factor (pixels_per_meter): {result.pixels_per_meter:.4f}")
    print(f"Curvature data saved to: {csv_path}")
    for unit, values in (("meters^-1", result.curvatures_meters), ("pixels^-1", result.curvatures)):
        print(f"Median Curvature ({unit}): {np.median(values):.4f}")
        print(f"Mean Curvature ({unit}): {np.mean(values):.4f}")
        print(f"Max Curvature ({unit}): {np.max(values):.4f}")
    print("="*50)

def run_interactive(camera, window=None, output_folder=None):
    """
    Process an image from the test_image folder, with windows to select what to measure.
    """
    image_path = choose_test_image()
    image = load_image(image_path)
    
    roi = select_roi_interactively(image)
    if roi[2] == 0 or roi[3] == 0:
        print("No region selected. Exiting.")
        return

    # Offer the 5 largest contours
    result = process_image(
        image, camera, roi, lambda region, contours: select_contour_interactively(region, contours[:5]), window
    )
    if result is None:
        print("No contour selected. Exiting.")
        return
    save_and_report(result, image_path, camera, output_folder)

    print("\n" + "="*50)
    print("Showing the results:")
    print("- Close the OpenCV windows by pressing 'q'.")
    print("="*50)
    visualize_results(result.image, result.gray, result.edges, result.points, result.curvatures_meters)

def parse_args(argv):
    defaults = CameraSettings()
    parser = argparse.ArgumentParser(description="Estimate curvature from images. Without --image or --verify, an interactive menu is shown.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--image", help="process this image without opening any windows, using its largest contour")
    mode.add_argument("--verify", action="store_true", help="run the verification on synthetic data")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="with --image: only process this region, in pixels")
    parser.add_argument("--camera-height", type=float, default=defaults.height_m, metavar="M", help="distance from camera to object in meters (default: %(default)s)")
    parser.add_argument("--focal-length", type=float, default=defaults.focal_length_mm, metavar="MM", help="focal length in mm (default: %(default)s)")
    parser.add_argument("--sensor-width", type=float, default=defaults.sensor_width_mm, metavar="MM", help="width of the sensor in mm (default: %(default)s)")
    parser.add_argument("--window", type=int, metavar="N", help="points per circle fit (default: 10%% of the contour)")
    parser.add_argument("--output-dir", help="folder for the CSV file (default: csv_output)")
    args = parser.parse_args(argv)
    if args.roi and not args.image:
        parser.error("--roi needs --image")
    return args

def main(argv=None):
    """
    Main entry point of the program.

    Returns:
        int: Exit code, 0 if successful.
    """
    args = parse_args(argv)
    camera = CameraSettings(args.camera_height, args.focal_length, args.sensor_width)

    try:
        if args.image:
            result = process_image(load_image(args.image), camera, args.roi, window=args.window)
            save_and_report(result, args.image, camera, args.output_dir)
            return 0
        if args.verify:
            run_verification()
            return 0

        print("\n" + "="*50)
        print("Curvature Estimator Tool")
        print("1. Process an Image")
        print("2. Run Verification (Synthetic Data)")
        print("="*50)
        if ask_number("Enter your choice (1 or 2): ", 2) == 1:
            run_interactive(camera, args.window, args.output_dir)
        else:
            run_verification()
        return 0
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
