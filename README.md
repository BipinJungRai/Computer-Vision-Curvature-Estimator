# Computer Vision Curvature Estimator

A Python-based application for estimating and analyzing curvature from images using computer vision techniques. This tool is designed for researchers, engineers, and developers working on image processing, robotics, or related fields.

---

## Table of Contents

1. [Overview](#overview)
2. [Features](#features)
3. [Installation](#installation)
4. [Usage](#usage)
5. [Project Structure](#project-structure)
6. [Dependencies](#dependencies)
7. [Contributing](#contributing)
8. [License](#license)

---

## Overview

The **Computer Vision Curvature Estimator** processes images to detect edges, extract contours, and compute curvature values. It outputs the results in a CSV file and provides visualization for better analysis. This project is modular, making it easy to extend or integrate into larger systems.

---

## Features

- **Image Preprocessing**: Load and preprocess images for analysis.
- **Robust Estimation**: Uses adaptive sliding window algorithms to accurately estimate curvature even in noisy images.
- **Interactive Selection**: Cycle through detected contours to select the exact curve you want to analyze.
- **Verification Mode**: Built-in simulation engine to generate synthetic data and verify the tool's accuracy.
- **Curvature Conversion**: Convert curvature values to real-world units.
- **CSV Export**: Save curvature data and metadata to a CSV file.
- **Visualization**: Visualize contours and curvature for better understanding.

---

## How It Works

### System Architecture

The curvature estimator processes images through a multi-stage pipeline:

```mermaid
flowchart TD
    A[Input Image] --> B[Image Loader]
    B --> C[Preprocessor<br/>Grayscale + Blur]
    C --> D[Edge Detector<br/>Canny Algorithm]
    D --> E[Contour Finder]
    E --> F{Multiple<br/>Contours?}
    F -->|Yes| G[Interactive Selection<br/>User picks contour]
    F -->|No| H[Use Largest Contour]
    G --> I[Smooth Contour<br/>Gaussian Filter]
    H --> I
    I --> J[Curvature Estimation<br/>Adaptive Window + Circle Fitting]
    J --> K[Unit Conversion<br/>Pixels to Meters]
    K --> L[CSV Export]
    K --> M[Visualization]
    L --> N[csv_output/]
    M --> O[Display Results]
```

### Processing Pipeline

1. **Image Loading** (`image_loader.py`): Loads the image and converts it to grayscale
2. **Preprocessing**: Applies Gaussian blur to reduce noise
3. **Edge Detection** (`edge_detector.py`): Uses Canny edge detection to find boundaries
4. **Contour Extraction** (`contour_utils.py`): Identifies closed curves in the edge map
5. **Interactive Selection** (`main.py`): If multiple contours are found, user can cycle through and select the target curve
6. **Smoothing**: Applies Gaussian smoothing to the contour points to reduce discretization noise
7. **Curvature Calculation**: Uses an adaptive sliding window approach:
   - Window size scales with contour length (10% of points, clamped to 15-81)
   - Fits circles to local point windows using least-squares optimization
   - Computes curvature as k = 1/R
8. **Unit Conversion** (`curvature_converter.py`): Converts pixel-based curvature to real-world units (m⁻¹)
9. **Export & Visualization**: Saves data to CSV and displays color-coded results

---

## Image Requirements & Best Practices

### Supported Image Formats

The tool accepts standard image formats:
- ✅ **Supported**: `.jpg`, `.jpeg`, `.png`
- ❌ **Not Supported**: `.heic` (Apple HEIC format)

**Resolution & Aspect Ratio**: Any resolution and aspect ratio will work. Higher resolution images generally provide more accurate curvature estimates.

### Image Quality Guidelines

For best results, your images should have:

#### 1. **Clear, Distinct Edges**
- The object whose curvature you want to measure should have well-defined boundaries
- Avoid fuzzy or blurry edges that make contour detection difficult

#### 2. **Good Contrast with Background**
- High contrast between the object and background improves edge detection
- Example: Dark object on light background, or vice versa
- Avoid backgrounds with similar colors/tones to your object

#### 3. **Adequate Lighting**
- Use even, diffuse lighting when possible
- Avoid harsh shadows that create false edges
- Avoid overexposure (blown-out highlights) or underexposure (too dark)

#### 4. **Object Size in Frame**
- Object should be reasonably large in the frame (not too small)
- Larger objects in the image = more pixels = better accuracy
- Use the ROI (Region of Interest) selection to crop to your target area

#### 5. **Image Sharpness**
- Avoid motion blur from camera shake or moving objects
- Use a tripod or stable surface when possible
- Ensure proper focus on the object

### What Affects Accuracy?

Understanding these factors helps you capture better images:

| Factor | Impact on Accuracy | Recommendation |
|--------|-------------------|----------------|
| **Image Resolution** | Higher resolution = more pixels per curve = better precision | Use at least 1080p (1920×1080) |
| **Object Distance** | Closer objects = larger in frame = more detail | Position camera to make object fill 30-70% of frame |
| **Lighting Quality** | Poor lighting = weak edges = detection failures | Use soft, even lighting |
| **Background Clutter** | Busy backgrounds = multiple contours = harder selection | Use plain, contrasting backgrounds |
| **Edge Sharpness** | Blurry edges = inaccurate contour points | Ensure sharp focus |

### Camera Setup Recommendations

While the tool works with any camera, following these guidelines improves results:

- **Distance**: No specific distance required, but closer is generally better (within focus limits)
- **Angle**: Perpendicular to the object's surface is ideal to minimize perspective distortion
- **Stability**: Use a tripod or stable mount to avoid motion blur
- **Lens**: Avoid extreme wide-angle lenses that introduce significant distortion

### Common Issues & Solutions

| Problem | Likely Cause | Solution |
|---------|--------------|----------|
| No contours detected | Poor contrast, bad lighting | Improve lighting, increase contrast |
| Wrong contour selected | Background clutter | Use plain background, careful ROI selection |
| Noisy curvature values | Low resolution, blurry edges | Use higher resolution, ensure sharp focus |
| Inaccurate real-world units | Wrong camera calibration | Update camera parameters (see Camera Calibration section) |

---

## Module Reference

### Core Modules

#### `image_loader.py`
**Purpose**: Load and preprocess images for analysis  
**Key Functions**:
- `load_image(path)`: Loads image and converts to BGR
- `preprocess_image(image)`: Converts to grayscale and applies Gaussian blur

#### `edge_detector.py`
**Purpose**: Detect edges using the Canny algorithm  
**Key Functions**:
- `detect_edges(gray)`: Returns binary edge map

#### `contour_utils.py`
**Purpose**: Extract and analyze contours  
**Key Functions**:
- `find_contours(edges)`: Finds all contours in edge image, sorted by area
- `smooth_contour(contour, sigma)`: Applies Gaussian smoothing to contour points
- `fit_circle_to_points(points)`: Fits a circle using least-squares, returns radius
- `estimate_curvature(contour, window, smooth_sigma)`: Main estimation function with adaptive windowing

#### `curvature_converter.py`
**Purpose**: Convert pixel curvature to real-world units  
**Key Functions**:
- `convert_curvature_to_real_world(...)`: Converts pixel⁻¹ to meter⁻¹ using camera parameters

#### `csv_writer.py`
**Purpose**: Export curvature data  
**Key Functions**:
- `write_to_csv(points, curvatures, metadata, filename)`: Saves data with metadata header

#### `visualizer.py`
**Purpose**: Display results  
**Key Functions**:
- `visualize_results(image, gray, edges, points, curvatures)`: Shows original, edges, and color-coded curvature

### Utility Modules

#### `curvature_simulator.py`
**Purpose**: Generate synthetic test data for verification  
**Key Functions**:
- `generate_circle_image(radius)`: Creates perfect circle with known curvature
- `generate_ellipse_image(axes, angle)`: Creates ellipse for testing variable curvature
- `generate_spiral_image(turns)`: Creates Archimedean spiral
- `generate_rounded_rect_image(...)`: Creates shape with zero→high→zero curvature transitions
- `save_synthetic_dataset()`: Generates full test suite

#### `main.py`
**Purpose**: Application entry point and orchestration  
**Key Functions**:
- `select_contour_interactively(image, contours)`: User interface for contour selection
- `run_verification()`: Automated accuracy testing on synthetic data
- `main()`: Main application loop

---

## Showcase Notebook

The `showcase.ipynb` Jupyter notebook provides an **interactive demonstration** of the curvature estimator's capabilities:

**Contents**:
1. **Theory Introduction**: Mathematical definition of curvature
2. **Basic Demo**: Step-by-step estimation on a synthetic circle
3. **Complex Shapes**: Visualizing variable curvature on ellipses using heatmaps
4. **Robustness Analysis**: Stress-testing the algorithm with increasing noise levels
5. **Performance Graphs**: Plotting error vs. radius and error vs. noise

**Use Cases**:
- **Demonstration**: Show the tool's accuracy to collaborators
- **Education**: Learn how the algorithm works step-by-step
- **Development**: Test modifications and see immediate visual feedback

**Running the Notebook**:
```bash
source venv/bin/activate
jupyter notebook showcase.ipynb
```

---

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/Computer-Vision-Curvature-Estimator.git
   cd Computer-Vision-Curvature-Estimator
   ```

2. Create a virtual environment (optional but recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

1. Place your input image in the `test_image/` directory.
2. Run the main script:
   ```bash
   python main.py
   ```
3. **Select Mode**:
   - Enter `1` to process an image.
   - Enter `2` to run the verification suite on synthetic data.

4. **Interactive Selection** (if processing an image):
   - The tool will highlight detected contours.
   - Press `n` for next, `p` for previous.
   - Press `y` or `ENTER` to confirm your selection.

5. The processed results will be saved in:
   - **CSV Output**: `csv_output/`
   - **Visualization**: Displayed on the screen.

6. Close the OpenCV windows by pressing the `q` key.

---

## Camera Calibration

### Overview

The tool provides curvature measurements in **two units**:
1. **Pixels⁻¹**: Curvature in pixel space (always available, no calibration needed)
2. **Meters⁻¹**: Real-world curvature (requires camera calibration)

> [!IMPORTANT]
> **When do you need calibration?**
> - ✅ **Need calibration**: If you want real-world measurements (e.g., "curvature is 0.05 m⁻¹")
> - ❌ **Don't need calibration**: If you only need relative comparisons (e.g., "curve A is 2× more curved than curve B")

### Camera Parameters

The tool uses three camera parameters to convert pixel measurements to real-world units. These are defined in `main.py` (lines 171-173):

```python
camera_height_m = 1.5  # Camera height from the table in meters
focal_length_mm = 35.0  # Camera focal length in mm
sensor_width_mm = 36.0  # Camera sensor width in mm
```

#### Parameter Definitions

| Parameter | Description | How to Find It |
|-----------|-------------|----------------|
| `camera_height_m` | Distance from camera lens to the object plane (in meters) | Measure with a ruler/tape measure |
| `focal_length_mm` | Camera lens focal length (in millimeters) | Check camera specs, EXIF data, or lens markings |
| `sensor_width_mm` | Physical width of the camera sensor (in millimeters) | Check camera specs or sensor size tables |

### How to Find Your Camera Parameters

#### 1. **Camera Height** (`camera_height_m`)
- **What it is**: The perpendicular distance from your camera lens to the object you're measuring
- **How to measure**: Use a ruler or tape measure
- **Example**: If your camera is on a tripod 1.5 meters above a table, and the object is on the table, `camera_height_m = 1.5`

#### 2. **Focal Length** (`focal_length_mm`)

**For Smartphones:**
- Check the phone's specifications online (search "[phone model] camera specs")
- Common values:
  - iPhone 13/14/15: ~26mm (main camera)
  - Samsung Galaxy S21/S22/S23: ~26mm (main camera)
  - Google Pixel 6/7/8: ~25mm (main camera)

**For DSLR/Mirrorless Cameras:**
- Check the lens barrel (usually printed on the lens)
- For zoom lenses, use the focal length you shot at (check EXIF data)

**For Webcams:**
- Check manufacturer specifications
- Typical range: 3-5mm

**From EXIF Data:**
```bash
# On Mac/Linux with exiftool installed
exiftool your_image.jpg | grep "Focal Length"
```

#### 3. **Sensor Width** (`sensor_width_mm`)

**For Smartphones:**
- Search "[phone model] camera sensor size"
- Common values:
  - iPhone 13/14/15: ~9.8mm (1/1.65" sensor)
  - Samsung Galaxy S23: ~11.2mm (1/1.3" sensor)
  - Google Pixel 8: ~10.5mm (1/1.31" sensor)

**For DSLR/Mirrorless Cameras:**
- Full Frame: 36mm
- APS-C (Canon): 22.3mm
- APS-C (Nikon/Sony): 23.5mm
- Micro Four Thirds: 17.3mm

**Common Sensor Sizes:**

| Sensor Type | Width (mm) | Common Cameras |
|-------------|------------|----------------|
| Full Frame | 36.0 | Canon 5D, Sony A7, Nikon Z6 |
| APS-C (Canon) | 22.3 | Canon 90D, Rebel T7i |
| APS-C (Nikon/Sony) | 23.5 | Nikon D7500, Sony A6400 |
| Micro 4/3 | 17.3 | Olympus OM-D, Panasonic GH5 |
| 1" | 13.2 | Sony RX100 |
| 1/1.3" (phone) | ~11.0 | High-end smartphones |
| 1/2.3" (phone) | ~6.2 | Budget smartphones |

### Updating Camera Parameters

**Option 1: Edit `main.py` directly**

Open `main.py` and modify lines 171-173 with your camera's values:

```python
# Example for iPhone 14 Pro at 1.2m height
camera_height_m = 1.2   # Measured distance to object
focal_length_mm = 26.0  # iPhone 14 Pro main camera
sensor_width_mm = 9.8   # iPhone 14 Pro sensor width
```

**Option 2: Make parameters configurable (for developers)**

You could modify the code to accept these as command-line arguments or user input. This would make the tool more flexible without editing code each time.

### Validation

To verify your calibration is correct:

1. Photograph an object with **known dimensions** (e.g., a circular plate with known diameter)
2. Run the tool and check if the estimated curvature matches the expected value
3. For a circle: `curvature = 1 / radius`
   - Example: A plate with 20cm diameter has radius = 0.1m, so curvature = 10 m⁻¹

### When Calibration Doesn't Matter

You can skip calibration if you're:
- Comparing relative curvatures (which curve is more/less curved)
- Only interested in the shape, not absolute measurements
- Working with synthetic/simulated data

In these cases, the pixel-based curvature values are sufficient.

---

## Project Structure

```
Computer-Vision-Curvature-Estimator/
├── README.md
├── contour_utils.py         # Contour extraction and curvature estimation
├── csv_writer.py            # Save curvature data to CSV
├── curvature_converter.py   # Convert curvature to real-world units
├── curvature_simulator.py   # Generate synthetic data for verification
├── edge_detector.py         # Edge detection logic
├── image_loader.py          # Image loading and preprocessing
├── main.py                  # Main entry point of the application
├── requirements.txt         # Python dependencies
├── showcase.ipynb           # Jupyter notebook demonstration
├── visualizer.py            # Visualization of results
├── csv_output/              # Directory for CSV outputs
└── test_image/              # Directory for input images
```

---

## Dependencies

The project uses the following Python libraries:
- `numpy`
- `opencv-python`
- `matplotlib`

Install all dependencies using the `requirements.txt` file:
```bash
pip install -r requirements.txt
```

---

## Contributing

Contributions are welcome! Please follow these steps:
1. Fork the repository.
2. Create a new branch for your feature or bug fix:
   ```bash
   git checkout -b feature-name
   ```
3. Commit your changes and push to your fork:
   ```bash
   git commit -m "Add feature-name"
   git push origin feature-name
   ```
4. Open a pull request.

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## Contact

For questions or feedback, please contact:
- **Name**: Bipindra Rai
- **Email**: Bipindrarai@outlook.com
- **GitHub**: [BipinJungRai](https://github.com/BipinJungRai)
