#!/usr/bin/env python3
"""
Example 1: Basic Video Processing
==================================
Processes a retail video and extracts person tracking,
stop events, and interaction data.

Usage:
    python examples/01_basic_video_processing.py --video path/to/video.mp4 --output output/
"""

import argparse
import json
from pathlib import Path
from hetmaps_cv import VideoStopEventProcessor
from hetmaps_cv.paths import DEFAULT_BASIC_OUTPUT_DIR, DEFAULT_MODEL_PATH


def main():
    parser = argparse.ArgumentParser(
        description="Process retail video for person tracking and stop events"
    )
    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Path to input video file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_BASIC_OUTPUT_DIR),
        help="Output directory for results"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to YOLOv8 pose model"
    )
    parser.add_argument(
        "--show-live",
        action="store_true",
        help="Show live preview during processing"
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Save annotated video output"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    Path(args.output).mkdir(parents=True, exist_ok=True)
    
    print("🚀 Hetmaps CV Core - Basic Video Processing")
    print("=" * 60)
    
    # Initialize processor
    print(f"\n📦 Initializing processor with model: {args.model}")
    processor = VideoStopEventProcessor(
        pose_model_path=args.model,
        person_confidence_threshold=0.5,
        movement_threshold=20.0,
        min_stop_duration=30,
        confidence_threshold=0.6,
        headless=not args.show_live,
    )
    
    # Process video
    print(f"\n📹 Processing video: {args.video}")
    results = processor.process_video(
        video_path=args.video,
        output_dir=args.output,
        save_annotated_video=args.save_video,
        show_live=args.show_live,
    )
    
    # Print summary
    print("\n" + "=" * 60)
    print("📊 RESULTS SUMMARY")
    print("=" * 60)
    
    video_info = results["video_info"]
    print(f"\n📺 Video Information:")
    print(f"   Duration: {video_info['duration_seconds']:.1f}s")
    print(f"   Resolution: {video_info['width']}×{video_info['height']}")
    print(f"   FPS: {video_info['fps']:.1f}")
    print(f"   Total Frames: {video_info['total_frames']}")
    
    stats = results["tracking_stats"]
    print(f"\n👥 Tracking Statistics:")
    print(f"   Total Tracks: {stats['total_tracks']}")
    print(f"   Lost Tracks: {stats['lost_tracks']}")
    print(f"   Active Tracks: {stats['active_tracks']}")
    
    print(f"\n📍 Detected Events:")
    print(f"   Stop Events: {len(results['stop_events'])}")
    print(f"   Interaction Events: {stats['total_interactions']}")
    
    print(f"\n💾 Output Files:")
    for name, path in results["output_paths"].items():
        if path:
            print(f"   {name}: {path}")
    
    print("\n✅ Processing complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
