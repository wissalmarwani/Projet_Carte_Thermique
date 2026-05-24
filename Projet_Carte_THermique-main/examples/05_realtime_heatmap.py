#!/usr/bin/env python3
"""
Example 5: Real-time Heatmap Streaming
========================================
Demonstrates real-time heatmap generation and visualization for live monitoring.

Usage:
    python examples/05_realtime_heatmap.py --floor-plan floor_plan.png --output output/
"""

import argparse
import numpy as np
from pathlib import Path
from hetmaps_cv import RealtimeHeatmap
from hetmaps_cv.paths import DEFAULT_FLOOR_PLAN_PATH, DEFAULT_LIVE_HEATMAP_OUTPUT_DIR
import cv2


def main():
    parser = argparse.ArgumentParser(
        description="Demonstrate real-time heatmap visualization"
    )
    parser.add_argument(
        "--floor-plan",
        type=str,
        default=str(DEFAULT_FLOOR_PLAN_PATH),
        help="Path to floor plan image"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_LIVE_HEATMAP_OUTPUT_DIR),
        help="Output directory for frames"
    )
    
    args = parser.parse_args()
    
    floor_plan_path = Path(args.floor_plan)
    if not floor_plan_path.exists():
        print(f"❌ Error: Floor plan image not found: {floor_plan_path}")
        return
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("🚀 Hetmaps CV Core - Real-time Heatmap Streaming")
    print("=" * 70)
    
    # Initialize real-time heatmap
    print(f"\n🖼️  Loading floor plan: {floor_plan_path}")
    try:
        heatmap = RealtimeHeatmap(
            floor_plan_path=str(floor_plan_path),
            grid_cols=115,
            grid_rows=78,
            floor_width_m=57.5,
            floor_height_m=38.9,
            decay_rate=0.97,
            blur_sigma=3.0,
            alpha=0.55,
        )
        print("✅ Real-time heatmap initialized")
    except Exception as e:
        print(f"❌ Error: {e}")
        return
    
    # Define sample zones
    zones = {
        "zone_checkout": np.array([
            [0, 0], [20, 0], [20, 20], [0, 20]
        ], dtype=np.float32),
        
        "zone_aisles": np.array([
            [20, 0], [50, 0], [50, 38.9], [20, 38.9]
        ], dtype=np.float32),
        
        "zone_entrance": np.array([
            [50, 0], [57.5, 0], [57.5, 15], [50, 15]
        ], dtype=np.float32),
    }
    
    print(f"\n📍 Defining zones:")
    heatmap.set_zones(zones)
    for zone_id in zones.keys():
        print(f"   ✅ {zone_id}")
    
    # Simulate customer movements and generate frames
    print("\n🎬 Simulating customer movements and generating heatmap frames...")
    print("-" * 70)
    
    # Sample movement trajectories
    trajectories = [
        {
            "name": "Customer 1 (Checkout Path)",
            "positions": [
                (57.0, 5.0), (56.0, 5.0), (55.0, 5.0),  # Entrance
                (40.0, 10.0), (30.0, 15.0), (25.0, 20.0),  # Walking through aisles
                (10.0, 10.0), (5.0, 10.0), (2.0, 10.0),  # Checkout area
            ]
        },
        {
            "name": "Customer 2 (Shopping Path)",
            "positions": [
                (25.0, 25.0), (30.0, 25.0), (35.0, 25.0), (40.0, 25.0),
                (40.0, 20.0), (40.0, 15.0), (40.0, 10.0),
            ]
        },
        {
            "name": "Customer 3 (Quick Browse)",
            "positions": [
                (55.0, 20.0), (50.0, 20.0), (45.0, 20.0), (40.0, 20.0),
            ]
        },
    ]
    
    frame_count = 0
    max_frames = 50
    
    for frame_num in range(max_frames):
        positions = []
        
        # Collect positions from active trajectories
        for traj in trajectories:
            traj_pos = frame_num % len(traj["positions"])
            if frame_num < len(traj["positions"]) + 10:  # Add fade-out
                x, y = traj["positions"][traj_pos]
                positions.append((x, y))
                # Show which zone the customer is in
                for zone_id, zone_poly in zones.items():
                    from cv2 import pointPolygonTest
                    if pointPolygonTest(zone_poly, (float(x), float(y)), False) >= 0:
                        print(f"Frame {frame_num}: {traj['name']} → {zone_id}")
                        break
        
        # Update heatmap
        heatmap.update(positions)
        
        # Render frame
        frame = heatmap.render_cv2()
        
        # Save frame
        output_path = output_dir / f"frame_{frame_num:04d}.jpg"
        cv2.imwrite(str(output_path), frame)
        frame_count += 1
        
        if (frame_num + 1) % 10 == 0:
            print(f"Generated {frame_num + 1}/{max_frames} frames")
    
    # Get final statistics
    print("\n📊 Final Zone Statistics:")
    print("-" * 70)
    zone_counts = heatmap.get_zone_counts(list(zones.values()))
    for zone_id, count in zone_counts.items():
        print(f"   {zone_id}: {int(count)} visits")
    
    print(f"\n✅ Generated {frame_count} heatmap frames")
    print(f"   Output directory: {output_dir}")
    
    # Create video from frames (optional - requires ffmpeg or OpenCV)
    print("\n🎥 Creating video from frames...")
    try:
        frames_pattern = str(output_dir / "frame_%04d.jpg")
        # Note: This requires ffmpeg or cv2 with video writing support
        print(f"   (To create video, use one of these commands)")
        print(f"   ffmpeg -framerate 10 -i {frames_pattern} -c:v libx264 -pix_fmt yuv420p output.mp4")
        print(f"   Or use OpenCV/moviepy to combine frames")
    except Exception as e:
        print(f"   Note: {e}")
    
    print("\n" + "=" * 70)
    print("✅ Real-time heatmap streaming demonstration complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
