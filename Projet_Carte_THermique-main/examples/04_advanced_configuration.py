#!/usr/bin/env python3
"""
Example 4: Advanced Configuration
===================================
Demonstrates how to use advanced processor configuration for custom scenarios.

Usage:
    python examples/04_advanced_configuration.py --video retail.mp4 --output output/
"""

import argparse
import json
from pathlib import Path
from hetmaps_cv import VideoStopEventProcessor, HomographyMapper
from hetmaps_cv.paths import DEFAULT_BASIC_OUTPUT_DIR, DEFAULT_MODEL_PATH


def main():
    parser = argparse.ArgumentParser(
        description="Demonstrate advanced processor configuration"
    )
    parser.add_argument("--video", type=str, required=True, help="Input video file")
    parser.add_argument("--output", type=str, default=str(DEFAULT_BASIC_OUTPUT_DIR), help="Output directory")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--calibration", type=str, help="Optional calibration file")
    
    args = parser.parse_args()
    
    Path(args.output).mkdir(parents=True, exist_ok=True)
    
    print("🚀 Hetmaps CV Core - Advanced Configuration")
    print("=" * 70)
    
    # Setup optional homography mapper
    mapper = None
    spatial_zones = None
    
    if args.calibration and Path(args.calibration).exists():
        print(f"\n📍 Loading calibration: {args.calibration}")
        with open(args.calibration) as f:
            cal_data = json.load(f)
        
        zone = cal_data['linked_zones'][0]
        image_pts = [[p[0], p[1]] for p in zone['video_points']]
        floor_pts = [[p[0], p[1]] for p in zone['floor_points']]
        
        mapper = HomographyMapper(image_pts, floor_pts)
        spatial_zones = cal_data['linked_zones']
        print("✅ Homography mapper initialized")
    
    # Advanced configuration
    config = {
        'person_confidence_threshold': 0.5,
        'movement_threshold': 20.0,
        'min_stop_duration': 30,
        'confidence_threshold': 0.6,
        'interaction_dwell_seconds': 1.5,
        'headless': True,
    }
    
    # Optional: Define product zones (ROIs for interaction detection)
    product_zones = [
        {"id": "shelf_left", "x1": 0, "y1": int(360*0.3), "x2": int(640/3), "y2": int(360*0.9)},
        {"id": "shelf_center", "x1": int(640/3), "y1": int(360*0.3), "x2": int(2*640/3), "y2": int(360*0.9)},
        {"id": "shelf_right", "x1": int(2*640/3), "y1": int(360*0.3), "x2": 640, "y2": int(360*0.9)},
    ]
    
    print("\n⚙️  Processor Configuration:")
    print("-" * 70)
    for key, value in config.items():
        print(f"   {key}: {value}")
    
    print(f"\n📦 Custom Product Zones: {len(product_zones)}")
    for zone in product_zones:
        print(f"   - {zone['id']}")
    
    # Initialize processor with advanced config
    print("\n🔧 Initializing processor with advanced configuration...")
    processor = VideoStopEventProcessor(
        pose_model_path=args.model,
        product_zones=product_zones,
        spatial_zones=spatial_zones,
        homography_mapper=mapper,
        **config
    )
    print("✅ Processor initialized")
    
    # Process video
    print(f"\n📹 Processing video: {args.video}")
    results = processor.process_video(
        video_path=args.video,
        output_dir=args.output,
        save_annotated_video=False,
        show_live=False,
    )
    
    # Print detailed results
    print("\n" + "=" * 70)
    print("📊 ADVANCED PROCESSING RESULTS")
    print("=" * 70)
    
    stats = results['tracking_stats']
    print(f"\n👥 Tracking Performance:")
    print(f"   Total Persons Tracked: {stats['total_tracks']}")
    print(f"   Successfully Tracked: {stats['total_tracks'] - stats['lost_tracks']}")
    print(f"   Lost Tracks: {stats['lost_tracks']}")
    
    print(f"\n🛍️ Product Interactions:")
    print(f"   Total Interactions: {stats['total_interactions']}")
    print(f"   Unique Touched Zones: {sum(1 for e in results['stop_events'] if e)}")
    
    print(f"\n⏱️  Stop Events:")
    stop_events = results['stop_events']
    if stop_events:
        durations = [e.duration_frames / results['video_info']['fps'] for e in stop_events]
        print(f"   Total Stops: {len(stop_events)}")
        print(f"   Average Duration: {sum(durations)/len(durations):.2f}s")
        print(f"   Longest Stop: {max(durations):.2f}s")
        print(f"   Shortest Stop: {min(durations):.2f}s")
    else:
        print(f"   No stop events detected")
    
    print(f"\n💾 Output Files:")
    for name, path in results['output_paths'].items():
        if path and Path(path).exists():
            size_mb = Path(path).stat().st_size / (1024*1024)
            print(f"   ✅ {name}: {path} ({size_mb:.2f}MB)")
        elif path:
            print(f"   ❌ {name}: {path} (not found)")
    
    print("\n" + "=" * 70)
    print("✅ Advanced processing complete!")


if __name__ == "__main__":
    main()
