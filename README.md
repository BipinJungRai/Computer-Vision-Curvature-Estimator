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
