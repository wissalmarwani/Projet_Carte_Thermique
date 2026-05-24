#!/usr/bin/env python3
"""
Example 3: Calibration and Homography Mapping
===============================================
Demonstrates how to use the HomographyMapper for camera calibration
and coordinate transformation from image space to floor space.

Usage:
    python examples/03_calibration_example.py --calibration calibrations/cam_01.json
"""

import argparse
import json
from pathlib import Path
import numpy as np
from hetmaps_cv import HomographyMapper


def main():
    parser = argparse.ArgumentParser(
        description="Demonstrate camera calibration and homography mapping"
    )
    parser.add_argument(
        "--calibration",
        type=str,
        required=True,
        help="Path to calibration JSON file"
    )
    
    args = parser.parse_args()
    
    cal_file = Path(args.calibration)
    if not cal_file.exists():
        print(f"❌ Error: Calibration file not found: {cal_file}")
        return
    
    print("🚀 Hetmaps CV Core - Calibration and Homography Mapping")
    print("=" * 70)
    
    # Load calibration
    with open(cal_file) as f:
        cal_data = json.load(f)
    
    print(f"\n📋 Calibration Information:")
    print(f"   Camera ID: {cal_data.get('camera_id', 'Unknown')}")
    print(f"   Camera Position: {cal_data.get('camera_position', 'Unknown')}")
    print(f"   Frame Size: {cal_data.get('frame_width')}×{cal_data.get('frame_height')}")
    
    zones = cal_data.get('linked_zones', [])
    print(f"   Zones Defined: {len(zones)}")
    
    if not zones:
        print("\n❌ No zones found in calibration file")
        return
    
    # Use first zone for demonstration
    zone = zones[0]
    zone_name = zone.get('name', 'Unknown')
    
    image_pts = np.array(zone['video_points'], dtype=np.float32)
    floor_pts = np.array(zone['floor_points'], dtype=np.float32)
    
    print(f"\n📍 Using Zone: {zone_name}")
    print(f"   Video Points: {len(image_pts)}")
    for i, pt in enumerate(image_pts):
        print(f"     - Point {i+1}: ({pt[0]:.0f}, {pt[1]:.0f})")
    
    print(f"   Floor Points: {len(floor_pts)}")
    for i, pt in enumerate(floor_pts):
        print(f"     - Point {i+1}: ({pt[0]:.1f}, {pt[1]:.1f})")
    
    # Create homography mapper
    print("\n🔧 Computing Homography Transform...")
    try:
        mapper = HomographyMapper(
            image_points=image_pts.tolist(),
            floor_points=floor_pts.tolist()
        )
        print("✅ Homography computed successfully!")
    except ValueError as e:
        print(f"❌ Error computing homography: {e}")
        return
    
    # Test coordinate transformation
    print("\n🎯 Testing Coordinate Transformation:")
    print("-" * 70)
    
    test_points = [
        (image_pts[0][0], image_pts[0][1], "Point 1 (Reference)"),
        (image_pts[1][0], image_pts[1][1], "Point 2 (Reference)"),
        ((image_pts[0][0] + image_pts[1][0]) / 2, 
         (image_pts[0][1] + image_pts[1][1]) / 2, "Midpoint"),
    ]
    
    print(f"\n{'Image Coords':<20} → {'Floor Coords':<20}")
    print("-" * 70)
    
    for img_x, img_y, label in test_points:
        floor_x, floor_y = mapper.project(img_x, img_y)
        print(f"({img_x:7.1f}, {img_y:7.1f})   → ({floor_x:7.1f}, {floor_y:7.1f})  # {label}")
    
    # Projection statistics
    print("\n📊 Projection Statistics:")
    print("-" * 70)
    
    distances = []
    for i, (img_pt, floor_pt) in enumerate(zip(image_pts, floor_pts)):
        proj_x, proj_y = mapper.project(img_pt[0], img_pt[1])
        error = np.sqrt((proj_x - floor_pt[0])**2 + (proj_y - floor_pt[1])**2)
        distances.append(error)
        print(f"Point {i+1}: Projection error = {error:.4f}m")
    
    mean_error = np.mean(distances)
    max_error = np.max(distances)
    
    print(f"\nMean Error: {mean_error:.4f}m")
    print(f"Max Error: {max_error:.4f}m")
    
    if mean_error < 0.1:
        print("✅ Calibration quality: EXCELLENT (error < 0.1m)")
    elif mean_error < 0.5:
        print("⚠️  Calibration quality: GOOD (error < 0.5m)")
    else:
        print("❌ Calibration quality: POOR (error ≥ 0.5m) - Consider recalibrating")
    
    # Exporting calibration
    print("\n💾 Exporting Calibration Data:")
    print("-" * 70)
    
    export_path = Path("exported_calibration.json")
    export_data = {
        "camera_id": cal_data.get('camera_id'),
        "camera_position": cal_data.get('camera_position'),
        "frame_size": {
            "width": cal_data.get('frame_width'),
            "height": cal_data.get('frame_height'),
        },
        "homography_data": mapper.to_dict(),
        "statistics": {
            "mean_projection_error_m": float(mean_error),
            "max_projection_error_m": float(max_error),
        }
    }
    
    with open(export_path, 'w') as f:
        json.dump(export_data, f, indent=2)
    
    print(f"✅ Calibration exported: {export_path}")
    
    print("\n" + "=" * 70)
    print("✅ Calibration demonstration complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
