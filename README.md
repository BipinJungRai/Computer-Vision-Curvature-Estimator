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
- **Command Line Mode**: Process an image without opening any windows.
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
    E --> F{Interactive?}
    F -->|Yes| G[Interactive Selection<br/>User picks contour]
    F -->|No| H[Use Largest Contour]
    G --> S[Center on Drawn Line]
    H --> S
    S --> I[Smooth Contour<br/>Gaussian Filter]
    I --> J[Curvature Estimation<br/>Adaptive Window + Circle Fitting]
    J --> K[Unit Conversion<br/>Pixels to Meters]
    K --> L[CSV Export]
    K -->|Interactive| M[Visualization]
    L --> N[csv_output/]
    M --> O[Display Results]
```

### Processing Pipeline

`pipeline.py` runs steps 2 to 8. `main.py` adds the menu, the windows and the CSV export.

1. **Image Loading** (`image_loader.py`): Loads the image
2. **Preprocessing** (`image_loader.py`): Converts to grayscale and applies Gaussian blur to reduce noise
3. **Edge Detection** (`edge_detector.py`): Uses Canny edge detection to find boundaries
4. **Contour Extraction** (`contour_utils.py`): Traces the edges and sorts them by the area of their convex hull, so that a long edge with a gap in it still ranks high
5. **Interactive Selection** (`main.py`): The user cycles through the 5 largest contours and selects the target curve
6. **Centering and Smoothing** (`contour_utils.py`):
   - If the contour runs around a thin drawn line (its two edges are at most 8 pixels apart), it is moved to the middle of the line. This works for loops and for lines with two ends. Solid objects are measured along their outline.
   - Gaussian smoothing reduces pixel noise, with a correction so that small circles do not shrink
7. **Curvature Calculation** (`contour_utils.py`): Uses an adaptive sliding window approach:
   - Window size scales with contour length (10% of points, at least 25)
   - Fits circles to local point windows using Taubin's least-squares method
   - Computes curvature as k = 1/R, which is 0 on a straight line
   - On closed contours the window continues past the start. On open edges, points near the two ends are left out.
8. **Unit Conversion** (`curvature_converter.py`): Converts pixel-based curvature to real-world units (m⁻¹)
9. **Export & Visualization**: Saves data to CSV and displays color-coded results (red is the straightest part of the contour, green the most curved)

### Accuracy

Verification mode measures drawn circles with a known radius. The error is that of the median curvature:

| Radius (pixels) | 10 | 25 | 50 | 100 | 150 | 200 |
|---|---|---|---|---|---|---|
| Error | 0.73% | 0.46% | 1.31% | 0.23% | 0.64% | 0.44% |

Known limits:
- Single values vary more than the median. For circles with a radius up to 50 pixels, and for short open arcs, they can be about 20% off. At a radius of 200 pixels this drops below 5%.
- A feature much shorter than the window is averaged with its surroundings. The sharp ends of an ellipse twice as long as wide read about 10% low. Use `--window` with a smaller number for small details on a large outline.
- Drawn lines need to be about 3 pixels wide or more. The blur makes thinner ones too faint to detect. Lines wider than about 5 pixels are measured along their outline, like any object, which includes the tips of the line.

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
| No contours found | Poor contrast, bad lighting, or very thin lines | Improve lighting, increase contrast, use a higher resolution |
| Wrong contour selected | Background clutter | Use plain background, careful ROI selection |
| Noisy curvature values | Low resolution, blurry edges | Use higher resolution, ensure sharp focus |
| Inaccurate real-world units | Wrong camera calibration | Update camera parameters (see Camera Calibration section) |

---

## Module Reference

### Core Modules

#### `pipeline.py`
**Purpose**: Run all processing steps, without windows or files  
**Key Functions**:
- `process_image(image, camera, roi, select_contour, window)`: Takes an image and returns a `CurvatureResult` with the points and curvatures
- `CameraSettings(height_m, focal_length_mm, sensor_width_mm)`: Camera setup with the default values

#### `image_loader.py`
**Purpose**: Load and preprocess images for analysis  
**Key Functions**:
- `load_image(image_path)`: Loads image in BGR format
- `preprocess_image(image)`: Converts to grayscale and applies Gaussian blur

#### `edge_detector.py`
**Purpose**: Detect edges using the Canny algorithm  
**Key Functions**:
- `detect_edges(blurred_image)`: Returns binary edge map

#### `contour_utils.py`
**Purpose**: Extract and analyze contours  
**Key Functions**:
- `find_contours(edges)`: Finds all contours in edge image, largest first
- `center_on_stroke(contour, edges)`: Moves the outline of a thin drawn line to the middle of the line
- `smooth_contour(contour, sigma, closed)`: Applies Gaussian smoothing to contour points
- `fit_circle_to_points(points)`: Fits a circle using least-squares, returns radius
- `estimate_curvature(contour, window, smooth_sigma)`: Main estimation function with adaptive windowing

#### `curvature_converter.py`
**Purpose**: Convert pixel curvature to real-world units  
**Key Functions**:
- `convert_curvature_to_meters(...)`: Converts pixel⁻¹ to meter⁻¹ using camera parameters

#### `csv_writer.py`
**Purpose**: Export curvature data  
**Key Functions**:
- `save_curvature_to_csv(points, curvatures, image_name, ...)`: Saves data with metadata header. Positions are in pixels from the top left corner of the selected region.

#### `visualizer.py`
**Purpose**: Display results  
**Key Functions**:
- `draw_curvature(image, points, curvatures)`: Draws color-coded curvature on a copy of the image
- `visualize_results(image, gray, edges, points, curvatures)`: Shows original, grayscale, edges, and color-coded curvature

### Utility Modules

#### `curvature_simulator.py`
**Purpose**: Generate synthetic test data for verification  
**Key Functions**:
- `generate_circle_image(radius)`: Creates perfect circle with known curvature
- `generate_ellipse_image(axes, angle)`: Creates ellipse for testing variable curvature
- `generate_sine_wave_image(frequency, amplitude)`: Creates a sine wave
- `generate_spiral_image(turns)`: Creates Archimedean spiral
- `generate_rounded_rect_image(...)`: Creates shape with zero→high→zero curvature transitions
- `save_synthetic_dataset(output_dir)`: Saves a set of these images

#### `main.py`
**Purpose**: Application entry point and orchestration  
**Key Functions**:
- `select_contour_interactively(image, contours)`: User interface for contour selection
- `run_verification()`: Automated accuracy testing on synthetic data
- `main()`: Interactive menu and command line options

---

## Showcase Notebook

The `showcase.ipynb` Jupyter notebook provides an **interactive demonstration** of the curvature estimator's capabilities:

**Contents**:
1. **Theory Introduction**: Mathematical definition of curvature
2. **Basic Demo**: Step-by-step estimation on a synthetic circle
3. **Complex Shapes**: Visualizing variable curvature on ellipses using heatmaps
4. **Robustness Analysis**: Stress-testing the algorithm with increasing noise levels
5. **Performance Graph**: Plotting error vs. noise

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
   git clone https://github.com/BipinJungRai/Computer-Vision-Curvature-Estimator.git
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

4. **Region Selection** (if processing an image):
   - Draw a rectangle around the object with the mouse.
   - Press `ENTER` or `SPACE` to confirm, or `c` to cancel.

5. **Interactive Selection**:
   - The tool will highlight detected contours.
   - Press `n` for next, `p` for previous.
   - Press `y` or `ENTER` to confirm your selection, or `ESC` to cancel.

6. The processed results will be saved in:
   - **CSV Output**: `csv_output/`, named after the image. An existing file with the same name is replaced.
   - **Visualization**: Displayed on the screen.

7. Close the OpenCV windows by pressing the `q` key.

### Without Windows

```bash
python main.py --image photo.jpg --camera-height 1.2 --focal-length 26 --sensor-width 34.6
python main.py --verify
```

`--image` measures the largest contour, in the whole image or in the region given by `--roi X Y W H`. Run `python main.py --help` for all options.

### Running the Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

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

The tool uses three camera parameters to convert pixel measurements to real-world units. **The default values are only an example and will give wrong meters for your camera.**

| Parameter | Option | Default |
|-----------|--------|---------|
| `height_m` | `--camera-height` | 1.5 |
| `focal_length_mm` | `--focal-length` | 35.0 |
| `sensor_width_mm` | `--sensor-width` | 36.0 |

#### Parameter Definitions

| Parameter | Description | How to Find It |
|-----------|-------------|----------------|
| `height_m` | Distance from camera lens to the object plane (in meters) | Measure with a ruler/tape measure |
| `focal_length_mm` | Camera lens focal length (in millimeters) | Check camera specs, EXIF data, or lens markings |
| `sensor_width_mm` | Width (long side) of the camera sensor (in millimeters) | Check camera specs or sensor size tables |

### How to Find Your Camera Parameters

#### 1. **Camera Height** (`height_m`)
- **What it is**: The perpendicular distance from your camera lens to the object you're measuring
- **How to measure**: Use a ruler or tape measure
- **Example**: If your camera is on a tripod 1.5 meters above a table, and the object is on the table, use `--camera-height 1.5`

#### 2. **Focal Length and Sensor Width** (`focal_length_mm`, `sensor_width_mm`)

> [!WARNING]
> Focal lengths are given in two ways: the **real** one, and the **35mm equivalent**. Phone makers advertise the equivalent ("26mm main camera"), but the real lens is only a few millimeters long. Never combine an equivalent focal length with the real sensor width: the result would be wrong by a factor of 3 or more.

Use one of these two pairs:

| | Focal length | Sensor width |
|---|---|---|
| **35mm equivalent** (easiest for phones) | "Focal Length In 35mm Format" in EXIF, or the advertised value | 34.6 for 4:3 photos (most phones), 36.0 for 3:2 photos |
| **Real** (easiest for DSLR/mirrorless) | "Focal Length" in EXIF, or the value on the lens | The real sensor width, see the table below |

The equivalent is defined by the diagonal of the image, which is 43.3mm for 35mm film. A 4:3 photo with that diagonal is 34.6mm wide.

**From EXIF Data:**
```bash
# On Mac/Linux with exiftool installed
exiftool your_image.jpg | grep "Focal Length"
```

**Use the original photo.** The conversion assumes that the image covers the full sensor, so photos that were cropped or taken with digital zoom give wrong meters. To measure only part of a photo, select a region in the tool instead. Resizing the whole photo is fine, and so are portrait photos.

**Common Sensor Sizes:**

| Sensor Type | Width (mm) | Common Cameras |
|-------------|------------|----------------|
| Full Frame | 36.0 | Canon 5D, Sony A7, Nikon Z6 |
| APS-C (Canon) | 22.3 | Canon 90D, Rebel T7i |
| APS-C (Nikon/Sony) | 23.5 | Nikon D7500, Sony A6400 |
| Micro 4/3 | 17.3 | Olympus OM-D, Panasonic GH5 |
| 1" | 13.2 | Sony RX100 |
| 1/1.3" (phone) | ~9.8 | High-end smartphones |
| 1/2.3" (phone) | ~6.2 | Budget smartphones |

### Setting Camera Parameters

Pass the values when you start the tool. This works in interactive mode too:

```bash
# Phone with a 26mm equivalent main camera, 4:3 photo, taken from 1.2m
python main.py --camera-height 1.2 --focal-length 26 --sensor-width 34.6
```

To change the defaults, edit `CameraSettings` in `pipeline.py`.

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
├── pipeline.py              # All processing steps, without windows or files
├── requirements.txt         # Python dependencies
├── requirements-dev.txt     # Adds what is needed to run the tests
├── showcase.ipynb           # Jupyter notebook demonstration
├── visualizer.py            # Visualization of results
├── tests/                   # Automated tests
├── csv_output/              # Directory for CSV outputs (created when needed)
└── test_image/              # Directory for input images
```

---

## Dependencies

The project uses the following Python libraries:
- `numpy`
- `opencv-python`
- `matplotlib` and `jupyter` (for the showcase notebook)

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

This project is licensed under the MIT License.

---

## Contact

For questions or feedback, please contact:
- **Name**: Bipindra Rai
- **Email**: Bipindrarai@outlook.com
- **GitHub**: [BipinJungRai](https://github.com/BipinJungRai)
