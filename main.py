import os
import cv2
import numpy as np
from image_loader import load_image, preprocess_image
from edge_detector import detect_edges
from contour_utils import find_contours, estimate_curvature
from csv_writer import save_curvature_to_csv
from visualizer import visualize_results
from curvature_converter import convert_curvature_to_meters
from curvature_simulator import save_synthetic_dataset

def select_contour_interactively(image, contours):
    """
    Interactively select a contour from the list.
    """
    print("\n" + "="*50)
    print("Interactive Contour Selection:")
    print("- Press 'n' to view the next contour.")
    print("- Press 'p' to view the previous contour.")
    print("- Press 'y' or ENTER to select the current contour.")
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
        
        key = cv2.waitKey(0) & 0xFF
        
        if key == ord('n'):
            idx = (idx + 1) % len(contours)
        elif key == ord('p'):
            idx = (idx - 1) % len(contours)
        elif key == ord('y') or key == 13: # 13 is Enter
            cv2.destroyWindow("Select Contour")
            return contours[idx]
        elif key == 27: # ESC
            cv2.destroyWindow("Select Contour")
            return None

def run_verification():
    """
    Runs verification on synthetic data.
    """
    print("\n" + "="*50)
    print("Running Verification on Synthetic Data...")
    
    # Generate synthetic data
    synthetic_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_image', 'synthetic')
    save_synthetic_dataset(synthetic_dir)
    
    # List files
    files = [f for f in os.listdir(synthetic_dir) if f.startswith("circle_")]
    
    errors = []
    
    for f in files:
        # Parse true curvature from filename: circle_r50_k0.02000.png
        try:
            parts = f.split('_')
            k_part = parts[2] # k0.02000.png
            true_k = float(k_part[1:-4])
        except:
            continue
            
        path = os.path.join(synthetic_dir, f)
        image = cv2.imread(path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        contours = find_contours(edges)
        if not contours:
            print(f"Failed to find contours in {f}")
            continue
            
        # Assume largest contour is the circle
        contour = contours[0]
        
        _, curvatures = estimate_curvature(contour, smooth_sigma=5.0)
        
        if not curvatures:
            print(f"Failed to estimate curvature for {f}")
            continue
            
        est_k = np.median(curvatures) # Use median for robustness
        
        error = abs(est_k - true_k)
        percent_error = (error / true_k) * 100
        errors.append(percent_error)
        
        print(f"File: {f} | True K: {true_k:.5f} | Est K: {est_k:.5f} | Error: {percent_error:.2f}%")
        
    print("-" * 50)
    if errors:
        print(f"Average Error: {np.mean(errors):.2f}%")
    else:
        print("No valid verification files processed.")
    print("="*50)

def main():
    """
    Main entry point of the program.
    """
    print("\n" + "="*50)
    print("Curvature Estimator Tool")
    print("1. Process an Image")
    print("2. Run Verification (Synthetic Data)")
    print("="*50)
    
    while True:
        try:
            choice = int(input("Enter your choice (1 or 2): "))
            if choice == 1:
                break
            elif choice == 2:
                run_verification()
                return
            else:
                print("Invalid choice.")
        except ValueError:
            print("Invalid input.")

    # Locate the computervision_module directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    test_image_folder = os.path.join(base_dir, 'test_image')

    # Ensure the test_image folder exists
    if not os.path.exists(test_image_folder):
        raise FileNotFoundError(f"The folder 'test_image' was not found in {base_dir}. Please create it and add images.")

    # List all available images in the test_image folder
    print("\n" + "="*50)
    print("Available images in 'test_image' folder:")
    available_images = [f for f in os.listdir(test_image_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not available_images:
        raise FileNotFoundError(f"No images found in the folder: {test_image_folder}")

    # Display the list of images with corresponding numbers
    for idx, img_name in enumerate(available_images, start=1):
        print(f"{idx}. {img_name}")
    print("="*50)

    # Prompt the user to select an image
    while True:
        try:
            image_choice = int(input("Enter the number corresponding to the image you want to process: "))
            if 1 <= image_choice <= len(available_images):
                image_name = available_images[image_choice - 1]
                break
            else:
                print(f"Please enter a number between 1 and {len(available_images)}.")
        except ValueError:
            print("Invalid input. Please enter a valid number.")

    # Construct the full path to the selected image
    image_path = os.path.join(test_image_folder, image_name)
    print(f"Selected image: {image_name}")

    # Define camera parameters (Update these based on your specific camera setup)
    camera_height_m = 1.5  # Camera height from the table in meters
    focal_length_mm = 35.0  # Camera focal length in mm
    sensor_width_mm = 36.0  # Camera sensor width in mm

    # Extract the image name (without extension) for saving results
    image_name_no_ext = os.path.splitext(image_name)[0]

    # Step 1: Load the image
    image = load_image(image_path)

    # Step 2: Allow the user to select a region of interest (ROI)
    print("\n" + "="*50)
    print("Instructions for ROI Selection:")
    print("- Use the mouse to draw a rectangle over the region of interest.")
    print("- You can reposition or redraw the rectangle as needed.")
    print("- Press ENTER or SPACE to confirm the selection.")
    print("- Press ESC to cancel the selection.")
    print("="*50)
    
    # Display the image with a descriptive window title
    window_title = "Select ROI - Draw a rectangle and press ENTER or SPACE to confirm"
    roi = cv2.selectROI(window_title, image)
    cv2.destroyWindow(window_title)  # Close the ROI selection window automatically

    # Crop the image to the selected ROI
    x, y, w, h = map(int, roi)
    cropped_image = image[y:y+h, x:x+w]

    # Step 3: Preprocess the cropped image (convert to grayscale and apply Gaussian blur)
    gray, blurred = preprocess_image(cropped_image)

    # Step 4: Detect edges in the preprocessed image
    edges = detect_edges(blurred)

    # Step 5: Find contours
    contours = find_contours(edges)
    
    # Step 5.1: Interactive Selection
    # Keep top 5 largest contours
    top_contours = contours[:5]
    contour = select_contour_interactively(cropped_image, top_contours)
    
    if contour is None:
        print("No contour selected. Exiting.")
        return

    # Step 6: Estimate the curvature of the largest contour
    points, curvatures = estimate_curvature(contour, smooth_sigma=5.0)

    # Step 6.1: Convert curvature from pixels^-1 to meters^-1
    image_width_px = image.shape[1]
    curvatures_meters, pixels_per_meter = convert_curvature_to_meters(
        curvatures, camera_height_m, focal_length_mm, sensor_width_mm, image_width_px
    )
    print(f"Conversion factor (pixels_per_meter): {pixels_per_meter:.4f}")

    # Step 7: Save the curvature data (points and curvatures) to a CSV file
    csv_path = save_curvature_to_csv(
        points, 
        curvatures_meters, 
        image_name_no_ext, 
        camera_height_m, 
        focal_length_mm, 
        sensor_width_mm, 
        pixels_per_meter
    )
    
    # Step 8: Print curvature statistics (mean and maximum curvature)
    print("\n" + "="*50)
    print("Processing Results:")
    print(f"Curvature data saved to: {csv_path}")
    print(f"Mean Curvature (meters^-1): {np.mean(curvatures_meters):.4f}")
    print(f"Max Curvature (meters^-1): {np.max(curvatures_meters):.4f}")
    print(f"Mean Curvature (pixels^-1): {np.mean(curvatures):.4f}")
    print(f"Max Curvature (pixels^-1): {np.max(curvatures):.4f}")
    print("="*50)

    # Step 9: Visualize the results (original image, grayscale, edges, and curvature)
    visualize_results(cropped_image, gray, edges, points, curvatures_meters)

    # Add a message to guide the user
    print("\n" + "="*50)
    print("Visualization Complete:")
    print("- Close the OpenCV windows by pressing 'q'.")
    print("="*50)

    # Wait for the user to press 'q' to exit
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):  # Check if 'q' is pressed
            print("Exiting program...")
            cv2.destroyAllWindows()  # Close all OpenCV windows
            break

if __name__ == "__main__":
    """
    Entry point of the script.
    """
    main()