# Tracking Error Analysis

A comprehensive Python toolkit for analyzing tracking errors from ROS2 bag files in MCAP format. The suite consists of two main components: an extractor for processing MCAP files and a plotter for generating visualizations and statistical analysis.

## Installation

```bash
pip install mcap numpy pandas matplotlib
```

## Components

### 1. Tracking Error Extractor (`tracking_error_extractor.py`)

Extracts data from MCAP files and saves to CSV format.

**Usage:**
```bash
# Extract from default folder
python tracking_error_extractor.py --folder ~/ros2bag/test_folder --output tracking_data.csv

# Custom configuration
python tracking_error_extractor.py \
    --folder /path/to/mcap/files \
    --output my_data.csv \
    --base-frame golfcart/base_link \
    --map-frame golfcart/map
```

### 2. Tracking Error Plotter (`tracking_error_plotter.py`)

Analyzes CSV data and generates visualizations and reports.

**Usage:**
```bash
# Generate histogram analysis (default)
python tracking_error_plotter.py --input tracking_data.csv --output analysis.png

# Generate color-coded path visualization
python tracking_error_plotter.py --input tracking_data.csv --plot-type path --output paths.png

# Generate all available plots
python tracking_error_plotter.py --input tracking_data.csv --time-series --trajectory

# Summary report only
python tracking_error_plotter.py --input tracking_data.csv --summary-only
```

## Visualization Examples

### Histogram Analysis
Shows error distribution across different time intervals with fixed 2-row layout.

![Histogram Example](images/front_histogram.png)
![Histogram Example](images/front_overall_histogram.png)

### Color-coded Path Visualization
Displays vehicle trajectory colored by tracking error intensity (green = low error, red = high error) with start/end markers.

![Path Visualization Example](images/front_color_path.png)

## Output Files

### CSV Data (from extractor)
- `timestamp`: Message timestamp (seconds)
- `lateral_error`: Lateral tracking error (meters)  
- `heading_error`: Heading tracking error (radians)
- `x`, `y`: Robot position in map frame
- `trailer_x`, `trailer_y`: Trailer position in map frame
- `distance_traveled`: Cumulative distance (meters)
- `estimated_wheel_base_value`: Trailer wheel base estimate

### Visualization Files (from plotter)
- Main analysis plots (histogram or path)
- Time series plots (`*_timeseries.png`)
- Trajectory plots (`*_trajectory.png`)  
- First vs second half comparison (`*_first_vs_second_half_comparison.png`)
- Summary report (`*_summary_report.txt`)

## Configuration

### Time Intervals
Configure analysis periods by editing `time_interval_map` in the `tracking_error_plotter.py`, example:

```python
# for trials which the wheels are fixed at the a specific position
time_interval_map = {
    "fixed_front_1": [1767714667, 1767714701],     # False (all the way front)
    "fixed_front_2": [1767715199,  1767715240],   # False (all the way front)
    "fixed_front_3": [1767715832, 1767715864],     # False (all the way front)
    "estimated_front_1": [1767716556, 1767716584],    # True (all the way front)
    "estimated_front_2": [1767717173, 1767717210],    # True (all the way front)
    "estimated_front_3": [1767717653, 1767717683],    # True (all the way front)
}
```
### Plot Customization
- **Histogram bins**: 0.05m spacing from 0 to 0.8m
- **Color range**: Fixed scale 0.0 to 0.7 for consistent comparison
- **Layout**: Always 2-row layout for consistent presentation
- **Distance resolution**: Configurable resampling interval (default: 0.5m)