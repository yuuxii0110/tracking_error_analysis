#!/usr/bin/env python3
"""
Tracking Error Plotter and Analyzer

This script analyzes tracking error data from CSV files (produced by tracking_error_extractor.py)
and provides statistical summaries and visualizations.

Features:
- Reads CSV files containing tracking error data
- Analyzes data in configurable time intervals
- Resamples data by distance traveled for consistent analysis
- Generates statistical summaries (max, min, mean) for errors
- Creates histogram plots for error distributions
- Supports custom time intervals and analysis configurations

Dependencies:
- numpy
- pandas
- matplotlib

Usage:
    # Analyze CSV data with default settings
    python tracking_error_plotter.py --input tracking_errors.csv
    
    # Use custom time intervals and output
    python tracking_error_plotter.py --input data.csv --output analysis.png
    
    # Generate summary report only (no plots)
    python tracking_error_plotter.py --input data.csv --summary-only

Author: Generated for autonomous vehicle tracking error analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
from pathlib import Path

def ExtractTableInTheInterval(table, dist_resolution, time_start, time_end):
    """
    Extract data within time interval and resample by distance resolution
    Uses trailer_x, trailer_y to compute distance traveled
    """
    if table.empty:
        return pd.DataFrame()
    
    # Filter by time interval
    time_filtered = table[(table['timestamp'] >= time_start) & (table['timestamp'] <= time_end)].copy()
    
    if time_filtered.empty:
        return pd.DataFrame()
    
    # Check if trailer position columns exist
    if 'trailer_x' not in time_filtered.columns or 'trailer_y' not in time_filtered.columns:
        print("Warning: trailer_x or trailer_y columns not found, falling back to table distance_traveled")
        # Fallback to original method
        resampled_data = []
        current_distance = 0.0
        
        for _, row in time_filtered.iterrows():
            if row['distance_traveled'] >= current_distance:
                resampled_data.append(row)
                current_distance += dist_resolution
        
        return pd.DataFrame(resampled_data)
    
    # Resample by distance resolution using trailer position
    resampled_data = []
    current_distance = 0.0
    prev_trailer_pos = None
    cumulative_distance = 0.0
    
    for _, row in time_filtered.iterrows():
        # Calculate distance traveled using trailer position
        if prev_trailer_pos is not None:
            dx = row['trailer_x'] - prev_trailer_pos[0]
            dy = row['trailer_y'] - prev_trailer_pos[1]
            cumulative_distance += (dx * dx + dy * dy) ** 0.5
        
        prev_trailer_pos = (row['trailer_x'], row['trailer_y'])
        
        # Add row if we've traveled enough distance
        if cumulative_distance >= current_distance:
            resampled_data.append(row)
            current_distance += dist_resolution
    
    return pd.DataFrame(resampled_data)

def SummarizeTable(table):
    """
    Summarize the table with max, min, mean and std of absolute lateral and angular errors,
    plus average estimated wheel base value
    """
    if table.empty:
        return {
            'lateral_max': 0.0, 'lateral_min': 0.0, 'lateral_mean': 0.0, 'lateral_std': 0.0,
            'heading_max': 0.0, 'heading_min': 0.0, 'heading_mean': 0.0, 'heading_std': 0.0,
            'estimated_wheel_base_avg': 0.0, 'estimated_wheel_base_max': 0.0, 'estimated_wheel_base_std': 0.0,
            'data_points': 0
        }
    
    # Calculate absolute errors
    abs_lateral = table['lateral_error'].abs()
    abs_heading = table['heading_error'].abs()
    
    # Calculate estimated wheel base statistics if column exists
    wheel_base_stats = {}
    if 'estimated_wheel_base_value' in table.columns:
        wheel_base_data = table['estimated_wheel_base_value']
        wheel_base_stats = {
            'estimated_wheel_base_avg': wheel_base_data.mean(),
            'estimated_wheel_base_max': wheel_base_data.max(),
            'estimated_wheel_base_std': wheel_base_data.std()
        }
    else:
        wheel_base_stats = {
            'estimated_wheel_base_avg': 0.0,
            'estimated_wheel_base_max': 0.0, 
            'estimated_wheel_base_std': 0.0
        }
    
    summary = {
        'lateral_max': abs_lateral.max(),
        'lateral_min': abs_lateral.min(), 
        'lateral_mean': abs_lateral.mean(),
        'lateral_std': abs_lateral.std(),
        'heading_max': abs_heading.max(),
        'heading_min': abs_heading.min(),
        'heading_mean': abs_heading.mean(),
        'heading_std': abs_heading.std(),
        'data_points': len(table),
        **wheel_base_stats
    }
    
    return summary

def PlotColorCodedPath(table, table_name, ax, row, column):
    """
    Plot color-coded path showing vehicle trajectory colored by combined tracking error
    Higher error = red, lower error = green
    Marks start and end points
    """
    if table.empty or 'x' not in table.columns or 'y' not in table.columns:
        print(f"No position data to plot color-coded path for {table_name}")
        return
    
    # Calculate combined tracking error (linear combination of lateral and heading)
    # Normalize both errors to similar scales before combining
    abs_lateral = table['lateral_error'].abs()
    abs_heading = table['heading_error'].abs()
    
    # Combine with weights (you can adjust these weights as needed)
    # Using 1.0 for lateral and 0.5 for heading to balance their typical magnitudes
    combined_error = abs_lateral
    
    # Get the subplot
    subplot = ax[row, column] if ax.ndim > 1 else ax[column]
    
    # Create scatter plot with color coding
    # Use colormap where green = low error, red = high error
    scatter = subplot.scatter(table['trailer_x'], table['trailer_y'], 
                             c=combined_error, 
                             cmap='RdYlGn_r',  # Red-Yellow-Green reversed (red for high values)
                             s=20, alpha=0.7,
                             vmin=0.0, vmax=0.7)  # Fixed color range
    
    # Mark start and end points
    start_x, start_y = table['trailer_x'].iloc[0], table['trailer_y'].iloc[0]
    end_x, end_y = table['trailer_x'].iloc[-1], table['trailer_y'].iloc[-1]

    # Plot start point (green circle with 'S')
    subplot.scatter(start_x, start_y, c='green', s=100, marker='o', 
                   edgecolors='black', linewidth=2, zorder=10, label='Start')
    subplot.text(start_x, start_y, 'S', ha='center', va='center', 
                fontweight='bold', fontsize=10, color='white', zorder=11)
    
    # Plot end point (red square with 'E')
    subplot.scatter(end_x, end_y, c='red', s=100, marker='s', 
                   edgecolors='black', linewidth=2, zorder=10, label='End')
    subplot.text(end_x, end_y, 'E', ha='center', va='center', 
                fontweight='bold', fontsize=10, color='white', zorder=11)
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=subplot, shrink=0.8)
    cbar.set_label('Combined Tracking Error', fontsize=8)
    
    subplot.set_title(f'{table_name} - Color-coded Path')
    subplot.set_xlabel('X Position (m)')
    subplot.set_ylabel('Y Position (m)')
    subplot.grid(True, alpha=0.3)
    subplot.axis('equal')
    subplot.legend(loc='upper right', fontsize=8)
    
    # Add error statistics as text
    max_error = combined_error.max()
    mean_error = combined_error.mean()
    subplot.text(0.02, 0.98, f'Max: {max_error:.3f}\nMean: {mean_error:.3f}', 
                transform=subplot.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                fontsize=8)

def Plot(table, table_name, ax, row, column):
    """
    Plot histogram of error distributions for lateral and angular errors
    """
    if table.empty:
        print(f"No data to plot for {table_name}")
        return
    
    # Create subplots for lateral and heading errors
    lateral_subplot = ax[row, column] if ax.ndim > 1 else ax[column]
    heading_subplot = ax[row, column + 1] if ax.ndim > 1 and column + 1 < ax.shape[1] else ax[column + 1] if column + 1 < len(ax) else ax[column]
    
    # Define bins with 0.05 spacing from 0 to 0.8
    bins = np.arange(0, 0.85, 0.05)  # 0.85 to include the 0.8 edge
    
    # Plot lateral error histogram
    lateral_subplot.hist(table['lateral_error'].abs(), bins=bins, alpha=0.7, color='blue', edgecolor='black')
    lateral_subplot.set_title(f'{table_name} - Lateral Error')
    lateral_subplot.set_xlabel('Absolute Lateral Error (m)')
    lateral_subplot.set_ylabel('Frequency')
    lateral_subplot.set_xlim(0, 0.8)
    lateral_subplot.grid(True, alpha=0.3)
    
    # Plot heading error histogram  
    heading_subplot.hist(table['heading_error'].abs(), bins=bins, alpha=0.7, color='red', edgecolor='black')
    heading_subplot.set_title(f'{table_name} - Heading Error')
    heading_subplot.set_xlabel('Absolute Heading Error (rad)')
    heading_subplot.set_ylabel('Frequency')
    heading_subplot.set_xlim(0, 0.4)
    heading_subplot.grid(True, alpha=0.3)

def PlotTimeSeries(table, output_path):
    """
    Plot time series of tracking errors
    """
    if table.empty:
        print("No data to plot time series")
        return
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot lateral error over time
    ax1.plot(table['timestamp'], table['lateral_error'], 'b-', alpha=0.7, linewidth=0.8)
    ax1.set_ylabel('Lateral Error (m)')
    ax1.set_title('Tracking Errors Over Time')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Plot heading error over time
    ax2.plot(table['timestamp'], table['heading_error'], 'r-', alpha=0.7, linewidth=0.8)
    ax2.set_ylabel('Heading Error (rad)')
    ax2.set_xlabel('Timestamp (s)')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(output_path.replace('.png', '_timeseries.png'), dpi=300, bbox_inches='tight')
    print(f"Time series plot saved to: {output_path.replace('.png', '_timeseries.png')}")

def PlotTrajectory(table, output_path):
    """
    Plot vehicle trajectory
    """
    if table.empty or 'x' not in table.columns or 'y' not in table.columns:
        print("No position data to plot trajectory")
        return
    
    plt.figure(figsize=(10, 8))
    
    # Color code by lateral error magnitude
    colors = table['lateral_error'].abs()
    scatter = plt.scatter(table['x'], table['y'], c=colors, cmap='viridis', s=1, alpha=0.7)
    
    plt.colorbar(scatter, label='Abs Lateral Error (m)')
    plt.xlabel('X Position (m)')
    plt.ylabel('Y Position (m)')
    plt.title('Vehicle Trajectory (colored by lateral error magnitude)')
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path.replace('.png', '_trajectory.png'), dpi=300, bbox_inches='tight')
    print(f"Trajectory plot saved to: {output_path.replace('.png', '_trajectory.png')}")

def PlotFirstHalfSecondHalfComparison(time_interval_map, main_table, dist_resolution, output_path):
    """
    Plot comparison between first half and second half trials
    Combines data from multiple trials and creates histogram comparison
    """
    # Separate trials into first half and second half based on naming pattern
    first_half_trials = []
    second_half_trials = []
    
    for trial_name, time_interval in time_interval_map.items():
        if 'fixed' in trial_name.lower():
            first_half_trials.append((trial_name, time_interval))
        elif 'estimated' in trial_name.lower():
            second_half_trials.append((trial_name, time_interval))
    
    # Combine data for first half
    first_half_combined = []
    for trial_name, time_interval in first_half_trials:
        sub_table = ExtractTableInTheInterval(
            main_table, 
            dist_resolution=dist_resolution,
            time_start=time_interval[0], 
            time_end=time_interval[1]
        )
        if not sub_table.empty:
            first_half_combined.append(sub_table)
    
    # Combine data for second half
    second_half_combined = []
    for trial_name, time_interval in second_half_trials:
        sub_table = ExtractTableInTheInterval(
            main_table, 
            dist_resolution=dist_resolution,
            time_start=time_interval[0], 
            time_end=time_interval[1]
        )
        if not sub_table.empty:
            second_half_combined.append(sub_table)
    
    # Create combined dataframes
    first_half_df = pd.concat(first_half_combined, ignore_index=True) if first_half_combined else pd.DataFrame()
    second_half_df = pd.concat(second_half_combined, ignore_index=True) if second_half_combined else pd.DataFrame()
    
    if first_half_df.empty and second_half_df.empty:
        print("No data available for first/second half comparison")
        return
    
    # Create comparison plot with 4 separate histograms
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('First Half vs Second Half Comparison', fontsize=16)
    
    # Define bins
    bins = np.arange(0, 0.85, 0.05)
    
    # Left column: Lateral errors (first half top, second half bottom)
    # Plot lateral error - first half (top left)
    if not first_half_df.empty:
        axes[0, 0].hist(first_half_df['lateral_error'].abs(), bins=bins, alpha=0.7, 
                       color='blue', edgecolor='black')
        first_lateral_summary = first_half_df['lateral_error'].abs()
        axes[0, 0].text(0.6, 0.8, f'Mean: {first_lateral_summary.mean():.3f}\nStd: {first_lateral_summary.std():.3f}\nMax: {first_lateral_summary.max():.3f}', 
                       transform=axes[0, 0].transAxes, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    axes[0, 0].set_title('Lateral Error - First Half (Fixed)')
    axes[0, 0].set_xlabel('Absolute Lateral Error (m)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_xlim(0, 0.8)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot lateral error - second half (bottom left)
    if not second_half_df.empty:
        axes[1, 0].hist(second_half_df['lateral_error'].abs(), bins=bins, alpha=0.7, 
                       color='red', edgecolor='black')
        second_lateral_summary = second_half_df['lateral_error'].abs()
        axes[1, 0].text(0.6, 0.8, f'Mean: {second_lateral_summary.mean():.3f}\nStd: {second_lateral_summary.std():.3f}\nMax: {second_lateral_summary.max():.3f}', 
                       transform=axes[1, 0].transAxes, bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
    
    axes[1, 0].set_title('Lateral Error - Second Half (Estimated)')
    axes[1, 0].set_xlabel('Absolute Lateral Error (m)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_xlim(0, 0.8)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Right column: Heading errors (first half top, second half bottom)
    # Plot heading error - first half (top right)
    if not first_half_df.empty:
        axes[0, 1].hist(first_half_df['heading_error'].abs(), bins=bins, alpha=0.7, 
                       color='blue', edgecolor='black')
        first_heading_summary = first_half_df['heading_error'].abs()
        axes[0, 1].text(0.6, 0.8, f'Mean: {first_heading_summary.mean():.3f}\nStd: {first_heading_summary.std():.3f}\nMax: {first_heading_summary.max():.3f}', 
                       transform=axes[0, 1].transAxes, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    axes[0, 1].set_title('Heading Error - First Half (Fixed)')
    axes[0, 1].set_xlabel('Absolute Heading Error (rad)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_xlim(0, 0.4)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot heading error - second half (bottom right)
    if not second_half_df.empty:
        axes[1, 1].hist(second_half_df['heading_error'].abs(), bins=bins, alpha=0.7, 
                       color='red', edgecolor='black')
        second_heading_summary = second_half_df['heading_error'].abs()
        axes[1, 1].text(0.6, 0.8, f'Mean: {second_heading_summary.mean():.3f}\nStd: {second_heading_summary.std():.3f}\nMax: {second_heading_summary.max():.3f}', 
                       transform=axes[1, 1].transAxes, bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
    
    axes[1, 1].set_title('Heading Error - Second Half (Estimated)')
    axes[1, 1].set_xlabel('Absolute Heading Error (rad)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_xlim(0, 0.4)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    comparison_path = output_path.replace('.png', '_first_vs_second_half_comparison.png')
    plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
    print(f"First vs Second half comparison saved to: {comparison_path}")

def GenerateSummaryReport(summary_data, output_path):
    """
    Generate a summary report and save as text file
    """
    report_path = output_path.replace('.png', '_summary_report.txt')
    
    with open(report_path, 'w') as f:
        f.write("TRACKING ERROR ANALYSIS SUMMARY REPORT\n")
        f.write("=" * 50 + "\n\n")
        
        for summary in summary_data:
            f.write(f"{summary['trial_name'].upper()}:\n")
            f.write(f"  Data Points: {summary['data_points']}\n")
            f.write(f"  Lateral Error:\n")
            f.write(f"    Max: {summary['lateral_max']:.3f} m\n")
            f.write(f"    Mean: {summary['lateral_mean']:.3f} m\n")
            f.write(f"    Std: {summary['lateral_std']:.3f} m\n")
            f.write(f"  Heading Error:\n")
            f.write(f"    Max: {summary['heading_max']:.3f} rad\n")
            f.write(f"    Mean: {summary['heading_mean']:.3f} rad\n")
            f.write(f"    Std: {summary['heading_std']:.3f} rad\n")
            f.write(f"  Estimated Wheel Base:\n")
            f.write(f"    Average: {summary['estimated_wheel_base_avg']:.3f} m\n")
            f.write(f"    Max: {summary['estimated_wheel_base_max']:.3f} m\n")
            f.write(f"    Std: {summary['estimated_wheel_base_std']:.3f} m\n")
            f.write("\n")
    
    print(f"Summary report saved to: {report_path}")

if __name__ == "__main__":
    # Command line argument parsing
    parser = argparse.ArgumentParser(description='Analyze and plot tracking errors from CSV data')
    parser.add_argument('--input', '-i', required=True,
                       help='Input CSV file containing tracking error data')
    parser.add_argument('--output', '-o', default="tracking_error_analysis.png",
                       help='Output plot filename (default: tracking_error_analysis.png)')
    parser.add_argument('--plot-type', choices=['histogram', 'path'], default='histogram',
                       help='Type of plot to generate: histogram or color-coded path (default: histogram)')
    parser.add_argument('--summary-only', action='store_true',
                       help='Generate summary report only (no plots)')
    parser.add_argument('--time-series', action='store_true',
                       help='Generate time series plots')
    parser.add_argument('--trajectory', action='store_true',
                       help='Generate trajectory plot')
    parser.add_argument('--dist-resolution', type=float, default=0.5,
                       help='Distance resolution for resampling (default: 0.5m)')
    
    args = parser.parse_args()
    
    # Load data
    try:
        main_table = pd.read_csv(args.input)
        print(f"Loaded {len(main_table)} data points from {args.input}")
    except Exception as e:
        print(f"Error loading CSV file: {e}")
        exit(1)
    
    # Validate data
    required_columns = ['timestamp', 'lateral_error', 'heading_error', 'distance_traveled', 'estimated_wheel_base_value']
    missing_columns = [col for col in required_columns if col not in main_table.columns]
    if missing_columns:
        print(f"Error: Missing required columns: {missing_columns}")
        print(f"Available columns: {list(main_table.columns)}")
        exit(1)
    
    print(f"Time range: {main_table['timestamp'].min():.2f} to {main_table['timestamp'].max():.2f} seconds")

    # for trials which the wheels are fixed at the front
    time_interval_map = {
        "fixed_front_1": [1767714667, 1767714701],     # False (all the way front)
        "fixed_front_2": [1767715199,  1767715240],   # False (all the way front)
        "fixed_front_3": [1767715832, 1767715864],     # False (all the way front)
        "estimated_front_1": [1767716556, 1767716584],    # True (all the way front)
        "estimated_front_2": [1767717173, 1767717210],    # True (all the way front)
        "estimated_front_3": [1767717653, 1767717683],    # True (all the way front)
    }

    # for trials which the wheels are fixed at the middle
    # time_interval_map = {
    #     "fixed_middle_1": [1767719985, 1767720019],  # False (middle)
    #     "fixed_middle_2": [1767720286, 1767720323],  # False (middle)
    #     "fixed_middle_3": [1767720590, 1767720620],  # False (middle)
    #     "estimated_middle_1": [1767718664, 1767718689],     # True (middle)
    #     "estimated_middle_2": [1767719182, 1767719241],     # True (middle)
    #     "estimated_middle_3": [1767719666, 1767719698],   # True (middle)
    # }

    # for trials which the wheels are fixed at the back
    # time_interval_map = {
    #     "fixed_back_1": [1767721383, 1767721481],   # False (all the way back)
    #     "fixed_back_2": [1767721931, 1767721963],   # False (all the way back)
    #     "estimated_back_1": [1767722411, 1767722448],   # True (all the way back)
    #     "estimated_back_2": [1767723077, 1767723118],  # True (all the way back)
    # }

    # Generate additional plots if requested
    if args.time_series:
        PlotTimeSeries(main_table, args.output)
    
    if args.trajectory:
        PlotTrajectory(main_table, args.output)
    
    # Always generate first vs second half comparison
    print("Generating first half vs second half comparison...")
    PlotFirstHalfSecondHalfComparison(time_interval_map, main_table, args.dist_resolution, args.output)
    
    if args.summary_only:
        print("Generating summary report only...")
        
        overall_summary = []
        for table_name, time_interval in time_interval_map.items():
            sub_table = ExtractTableInTheInterval(
                main_table, 
                dist_resolution=args.dist_resolution,
                time_start=time_interval[0], 
                time_end=time_interval[1]
            )
            
            summary = SummarizeTable(sub_table)
            summary['trial_name'] = table_name
            overall_summary.append(summary)
            
            print(f"{table_name}: {summary['data_points']} points, "
                  f"Lat: {summary['lateral_mean']:.3f}±{summary['lateral_std']:.3f}m, "
                  f"Head: {summary['heading_mean']:.3f}±{summary['heading_std']:.3f}rad, "
                  f"Wheel Base: {summary['estimated_wheel_base_avg']:.3f}±{summary['estimated_wheel_base_std']:.3f}m")
        
        GenerateSummaryReport(overall_summary, args.output)
        
    else:
        print("Generating analysis plots...")
        
        # Create matplotlib subplots - always use exactly 2 rows
        num_trials = len(time_interval_map)
        rows = 2  # Fixed to always use 2 rows
        cols = (num_trials + rows - 1) // rows  # Calculate needed columns
        
        if args.plot_type == 'histogram':
            # For histograms, we need 2 subplots per trial (lateral and heading)
            fig, axes = plt.subplots(rows, cols * 2, figsize=(18, 4 * rows))
            fig.suptitle('Tracking Error Analysis - Histograms', fontsize=16)
            subplot_multiplier = 2
        else:  # path plot
            # For path plots, we need 1 subplot per trial
            fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
            fig.suptitle('Tracking Error Analysis - Color-coded Paths', fontsize=16)
            subplot_multiplier = 1
        
        # Handle single row case
        if rows == 1:
            if isinstance(axes, np.ndarray):
                axes = axes.reshape(1, -1)
            else:
                axes = np.array([[axes]])
        elif (cols * subplot_multiplier) == 1:
            axes = axes.reshape(-1, 1)
        
        plot_idx = 0
        overall_summary = []
        
        for table_name, time_interval in time_interval_map.items():
            print(f"\nProcessing {table_name} (t={time_interval[0]}s to {time_interval[1]}s)...")
            
            sub_table = ExtractTableInTheInterval(
                main_table, 
                dist_resolution=args.dist_resolution,
                time_start=time_interval[0], 
                time_end=time_interval[1]
            )
            
            if sub_table.empty:
                print(f"  No data found for {table_name}")
                continue
                
            summary = SummarizeTable(sub_table)
            summary['trial_name'] = table_name
            overall_summary.append(summary)
            
            print(f"  Data points: {summary['data_points']}")
            print(f"  Lateral error - Max: {summary['lateral_max']:.3f}, Mean: {summary['lateral_mean']:.3f}±{summary['lateral_std']:.3f}")
            print(f"  Heading error - Max: {summary['heading_max']:.3f}, Mean: {summary['heading_mean']:.3f}±{summary['heading_std']:.3f}")
            print(f"  Estimated wheel base - Avg: {summary['estimated_wheel_base_avg']:.3f}, Max: {summary['estimated_wheel_base_max']:.3f}±{summary['estimated_wheel_base_std']:.3f}")
            
            # Calculate plot position
            if args.plot_type == 'histogram':
                row = plot_idx // cols
                col = (plot_idx % cols) * 2  # *2 because we plot 2 histograms per trial
                
                if rows == 1:
                    ax_lateral = axes[0, col] if col < axes.shape[1] else None
                    ax_heading = axes[0, col + 1] if col + 1 < axes.shape[1] else None
                else:
                    ax_lateral = axes[row, col] if col < axes.shape[1] else None
                    ax_heading = axes[row, col + 1] if col + 1 < axes.shape[1] else None
                
                # Plot if we have valid axes
                if ax_lateral is not None and ax_heading is not None:
                    Plot(sub_table, table_name, axes, row, col)
                    
            else:  # path plot
                row = plot_idx // cols
                col = plot_idx % cols
                
                if rows == 1:
                    ax_path = axes[0, col] if col < axes.shape[1] else None
                else:
                    ax_path = axes[row, col] if col < axes.shape[1] else None
                
                # Plot if we have valid axis
                if ax_path is not None:
                    PlotColorCodedPath(sub_table, table_name, axes, row, col)
            
            plot_idx += 1
        
        # Hide empty subplots
        if args.plot_type == 'histogram':
            total_subplots = rows * cols * 2
            used_subplots = len([s for s in overall_summary]) * 2
        else:
            total_subplots = rows * cols
            used_subplots = len([s for s in overall_summary])
        
        if used_subplots < total_subplots:
            for i in range(used_subplots, total_subplots):
                if args.plot_type == 'histogram':
                    row = i // (cols * 2)
                    col = i % (cols * 2)
                else:
                    row = i // cols
                    col = i % cols
                    
                try:
                    if rows > 1:
                        axes[row, col].set_visible(False)
                    else:
                        axes[0, col].set_visible(False) if col < axes.shape[1] else None
                except IndexError:
                    pass  # Ignore if index is out of bounds
        
        plt.tight_layout()
        plt.savefig(args.output, dpi=300, bbox_inches='tight')
        print(f"\nResults saved to: {args.output}")
        
        # Generate summary report
        GenerateSummaryReport(overall_summary, args.output)
        
        # Print overall summary
        print("\n" + "="*60)
        print("OVERALL SUMMARY")
        print("="*60)
        
        for summary in overall_summary:
            print(f"\n{summary['trial_name'].upper()}:")
            print(f"  Lateral Error  -> Max: {summary['lateral_max']:.3f}, Mean: {summary['lateral_mean']:.3f}±{summary['lateral_std']:.3f}")
            print(f"  Heading Error  -> Max: {summary['heading_max']:.3f}, Mean: {summary['heading_mean']:.3f}±{summary['heading_std']:.3f}")
            print(f"  Estimated Wheel Base -> Avg: {summary['estimated_wheel_base_avg']:.3f}, Max: {summary['estimated_wheel_base_max']:.3f}±{summary['estimated_wheel_base_std']:.3f}")
            print(f"  Data Points: {summary['data_points']}")
        
        # Show plot (comment out if running headless)
        try:
            plt.show()
        except Exception as e:
            print(f"Cannot display plot (running headless?): {e}")
    
    print("\nAnalysis complete!")
    print("\nUsage examples:")
    print("  # Basic histogram analysis")  
    print("  python tracking_error_plotter.py --input tracking_errors.csv")
    print()
    print("  # Color-coded path visualization")
    print("  python tracking_error_plotter.py --input data.csv --plot-type path")
    print()
    print("  # Generate all plots")
    print("  python tracking_error_plotter.py --input data.csv --time-series --trajectory")
    print()
    print("  # Summary report only")
    print("  python tracking_error_plotter.py --input data.csv --summary-only")