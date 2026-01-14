#!/usr/bin/env python3
"""
Tracking Error Extractor for ROS2 MCAP Files

This script extracts tracking errors from ROS2 bag files in MCAP format
and saves them to CSV for further analysis.

Features:
- Reads MCAP files and extracts tracking error data
- Uses custom TransformBuffer for transform lookups with interpolation
- Extracts timestamp, lateral_error, heading_error, and vehicle position
- Outputs data to CSV file for downstream analysis

Dependencies:
- mcap (pip install mcap)
- mcap-ros2-support (pip install mcap-ros2-support)
- numpy
- pandas

Usage:
    # Extract data from MCAP files
    python tracking_error_extractor.py --folder /path/to/mcap/files --output tracking_data.csv
    
    # Use custom topic name and TF frames
    python tracking_error_extractor.py --topic /custom/topic --base-frame base_footprint --map-frame odom

Author: Generated for autonomous vehicle tracking error analysis
"""

from mcap.reader import make_reader
import numpy as np
import pandas as pd
import os
from pathlib import Path
from collections import defaultdict
import math

try:
    from mcap_ros2.reader import read_ros2_messages
    from mcap_ros2.decoder import DecoderFactory
    from mcap.well_known import MessageEncoding, SchemaEncoding
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False
    print("Warning: mcap_ros2 not available. Using basic mcap reader.")

decoder_factory = DecoderFactory()

class TransformBuffer:
    """
    Simple transform buffer that stores transforms and performs lookups with interpolation
    """
    def __init__(self):
        self.transforms = defaultdict(list)  # key: (parent, child), value: list of (timestamp, transform)
        
    def add_transform(self, timestamp, parent_frame, child_frame, transform):
        """Add a transform to the buffer"""
        key = (parent_frame, child_frame)
        self.transforms[key].append((timestamp, transform))
        
    def sort_transforms(self):
        """Sort all transforms by timestamp after loading"""
        for key in self.transforms:
            self.transforms[key].sort(key=lambda x: x[0])

    def GetRobotAndTrailerPose(self, timestamp, tolerance=0.1):
        """
        Returns:
        robot_x, robot_y, trailer_x, trailer_y
        Missing transforms fall back to (0,0,0)
        """

        zero = (0.0, 0.0, 0.0)

        map_to_odom = self._interpolate_transform(
            ("golfcart/map", "golfcart/odom"), timestamp, tolerance
        ) or zero

        odom_to_base = self._interpolate_transform(
            ("golfcart/odom", "golfcart/base_link"), timestamp, tolerance
        ) or zero

        base_to_trailer = self._interpolate_transform(
            ("golfcart/base_link", "trailer_base_link"), timestamp, tolerance
        ) or zero

        # map -> base_link
        map_to_base = self._compose_se2(map_to_odom, odom_to_base)

        # map -> trailer
        map_to_trailer = self._compose_se2(map_to_base, base_to_trailer)

        robot_x, robot_y, _ = map_to_base
        trailer_x, trailer_y, _ = map_to_trailer

        return robot_x, robot_y, trailer_x, trailer_y


    def _interpolate_transform(self, key, timestamp, tolerance):
        """
        Returns (x, y, yaw) or None
        """
        transforms = self.transforms.get(key, [])
        if not transforms:
            return None

        idx = self._binary_search(transforms, timestamp)

        def extract(t):
            tr = t.transform.translation
            yaw = self._yaw_from_quat(t.transform.rotation)
            return (tr.x, tr.y, yaw)

        # Exact match
        if idx < len(transforms) and abs(transforms[idx][0] - timestamp) < 1e-6:
            return extract(transforms[idx][1])

        # Nearest within tolerance
        if idx < len(transforms) and abs(transforms[idx][0] - timestamp) < tolerance:
            return extract(transforms[idx][1])

        if idx > 0 and abs(transforms[idx - 1][0] - timestamp) < tolerance:
            return extract(transforms[idx - 1][1])

        # Interpolate
        if 0 < idx < len(transforms):
            t1_time, t1 = transforms[idx - 1]
            t2_time, t2 = transforms[idx]

            if abs(t1_time - timestamp) < tolerance and abs(t2_time - timestamp) < tolerance:
                alpha = (
                    (timestamp - t1_time) / (t2_time - t1_time)
                    if t2_time != t1_time
                    else 0.0
                )

                x1, y1, yaw1 = extract(t1)
                x2, y2, yaw2 = extract(t2)

                # shortest-angle interpolation
                dyaw = math.atan2(math.sin(yaw2 - yaw1), math.cos(yaw2 - yaw1))

                x = x1 + alpha * (x2 - x1)
                y = y1 + alpha * (y2 - y1)
                yaw = yaw1 + alpha * dyaw

                return (x, y, yaw)

        return None

    def _yaw_from_quat(self, q):
        """Extract yaw from geometry_msgs Quaternion"""
        return math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )    

    def _compose_se2(self, t1, t2):
        """
        Compose two SE(2) transforms.
        Each transform is (x, y, yaw)
        """
        x1, y1, yaw1 = t1
        x2, y2, yaw2 = t2

        c = math.cos(yaw1)
        s = math.sin(yaw1)

        x = x1 + c * x2 - s * y2
        y = y1 + s * x2 + c * y2
        yaw = yaw1 + yaw2

        return (x, y, yaw)

    
    def _binary_search(self, transforms, timestamp):
        """Binary search to find insertion point for timestamp"""
        left, right = 0, len(transforms)
        
        while left < right:
            mid = (left + right) // 2
            if transforms[mid][0] < timestamp:
                left = mid + 1
            else:
                right = mid
        
        return left

def ExtractTable(folder_path, tracking_error_topic, trailer_info_topic, base_frame="golfcart/base_link", map_frame="golfcart/map"):
    """
    Extract timestamp, cross_track_error, heading_error and ego position from mcap files
    Uses custom TransformBuffer for proper transform lookups with interpolation
    Returns a pandas DataFrame with columns: timestamp, lateral_error, heading_error, x, y, distance_traveled
    """
    data_rows = []
    tracking_error_message_decoder = None
    tf_message_decoder = None
    trailer_info_message_decoder = None

    # Find all mcap files in the folder
    mcap_files = list(Path(folder_path).glob("*.mcap"))
    
    if not mcap_files:
        print(f"No MCAP files found in {folder_path}")
        return pd.DataFrame()
    
    for mcap_file in mcap_files:
        print(f"Processing {mcap_file}")

        try:
            with open(mcap_file, "rb") as f:
                reader = make_reader(f)

                # Initialize transform buffer
                tf_buffer = TransformBuffer()
                
                prev_position = None
                total_distance = 0.0

                if not ROS2_AVAILABLE:
                    print("ROS2 not available, skipping file")
                    continue

                # First pass: populate transform buffer
                print("  Loading TF transforms...")
                for schema, channel, message in reader.iter_messages(topics=["/tf"]):
                    try:
                        topic = channel.topic
                        timestamp = message.publish_time / 1e9  # seconds
                        
                        if topic in ["/tf"]:
                            if tf_message_decoder is None:
                                tf_message_decoder = decoder_factory.decoder_for(channel.message_encoding, schema)
                            
                            ros_msg = tf_message_decoder(message.data)
                            
                            # Add each transform to the buffer
                            for transform in ros_msg.transforms:
                                parent_frame = transform.header.frame_id
                                child_frame = transform.child_frame_id
                                
                                # Clean frame names (remove leading /)
                                parent_frame = parent_frame.lstrip('/')
                                child_frame = child_frame.lstrip('/')
                                
                                tf_buffer.add_transform(
                                    timestamp,
                                    parent_frame,
                                    child_frame,
                                    transform
                                )
                                
                    except Exception as e:
                        print(f"    Error loading TF: {e}")
                        continue

                # Sort transforms for efficient lookup
                tf_buffer.sort_transforms()
                print(f"  Loaded transforms for {len(tf_buffer.transforms)} frame pairs")

                print("  Processing tracking errors...")
                # Second pass: process tracking errors with TF lookups
                f.seek(0)
                reader = make_reader(f)
                estimated_wheel_base_value = 0
                
                for schema, channel, message in reader.iter_messages(topics=[tracking_error_topic, trailer_info_topic]):
                    try:
                        topic = channel.topic
                        timestamp = message.publish_time / 1e9  # seconds

                        if topic == trailer_info_topic:
                            if trailer_info_message_decoder is None:
                                trailer_info_message_decoder = decoder_factory.decoder_for(channel.message_encoding, schema)

                            ros_msg = trailer_info_message_decoder(message.data)
                            if (len(ros_msg.trailers)):
                                estimated_wheel_base_value = ros_msg.trailers[0].estimated_trailer_wheelbase # first trailer

                        # === Tracking error topic ===
                        if topic == tracking_error_topic:
                            if tracking_error_message_decoder is None:
                                tracking_error_message_decoder = decoder_factory.decoder_for(channel.message_encoding, schema)

                            ros_msg = tracking_error_message_decoder(message.data)
                            lateral_error = ros_msg.steering_tracking_err.lateral_offset
                            heading_error = ros_msg.steering_tracking_err.heading_offset
                            x, y, trailer_x, trailer_y = tf_buffer.GetRobotAndTrailerPose(timestamp, tolerance=0.5)

                            # Distance accumulation
                            if prev_position is not None and abs(x) != 0.0:
                                dx = x - prev_position[0]
                                dy = y - prev_position[1]
                                total_distance += (dx * dx + dy * dy) ** 0.5

                            prev_position = (x, y)

                            data_rows.append({
                                "timestamp": timestamp,
                                "lateral_error": lateral_error,
                                "heading_error": heading_error,
                                "x": x,
                                "y": y,
                                "trailer_x": trailer_x,
                                "trailer_y": trailer_y,
                                "distance_traveled": total_distance,
                                "estimated_wheel_base_value": estimated_wheel_base_value
                            })

                    except Exception as e:
                        print(f"    Error processing message: {e}")
                        continue

        except Exception as e:
            print(f"Failed to process {mcap_file}: {e}")
        
    return pd.DataFrame(data_rows)

if __name__ == "__main__":
    import argparse
    
    # Command line argument parsing
    parser = argparse.ArgumentParser(description='Extract tracking errors from MCAP files to CSV')
    parser.add_argument('--folder', '-f', default="~/ros2bag/test_folder", 
                       help='Folder containing MCAP files (default: ~/ros2bag/test_folder)')
    parser.add_argument('--output', '-o', default="tracking_errors.csv",
                       help='Output CSV filename (default: tracking_errors.csv)')
    parser.add_argument('--base-frame', default="golfcart/base_link",
                       help='Base frame for TF lookup (default: golfcart/base_link)')
    parser.add_argument('--map-frame', default="golfcart/map",
                       help='Map frame for TF lookup (default: golfcart/map)')

    args = parser.parse_args()
    
    folder_path = os.path.expanduser(args.folder)
    tracking_error_topic = "/steering_control_errors"
    trailer_info_topic = "/trailer_pose_estimation/info"

    print(f"Extracting tracking errors from: {folder_path}")
    print(f"Target topic: {tracking_error_topic}")
    print(f"TF frames: {args.map_frame} -> {args.base_frame}")
    print("Processing MCAP files...")
    
    main_table = ExtractTable(folder_path, tracking_error_topic, trailer_info_topic, args.base_frame, args.map_frame)

    print(f"Extracted {len(main_table)} data points")
    print(f"Time range: {main_table['timestamp'].min():.2f} to {main_table['timestamp'].max():.2f} seconds")

    # Save to CSV
    main_table.to_csv(args.output, index=False)
    print(f"Data saved to: {args.output}")
    
    # Show basic statistics
    print("\nBasic Statistics:")
    print(f"  Lateral Error  -> Min: {main_table['lateral_error'].min():.3f}, Max: {main_table['lateral_error'].max():.3f}, Mean: {main_table['lateral_error'].mean():.3f}")
    print(f"  Heading Error  -> Min: {main_table['heading_error'].min():.3f}, Max: {main_table['heading_error'].max():.3f}, Mean: {main_table['heading_error'].mean():.3f}")
    print(f"  Total Distance: {main_table['distance_traveled'].max():.1f} meters")
    
    print("\nExtraction complete!")
    print(f"Use 'python tracking_error_plotter.py --input {args.output}' to analyze and plot the data.")
