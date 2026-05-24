#!/usr/bin/env python3
"""
Example 2: Generate Heatmaps
=============================
Generates density and dwell time heatmaps from processed video data.

Usage:
    python examples/02_generate_heatmaps.py --video output/video_1 --video-file retail.mp4
"""

import argparse
import json
from pathlib import Path
from hetmaps_cv import DensityHeatmapGenerator, DwellTimeHeatmapGenerator


def main():
    parser = argparse.ArgumentParser(
        description="Generate heatmaps from processed video data"
    )
    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Path to processed video output directory"
    )
    parser.add_argument(
        "--video-file",
        type=str,
        help="Optional path to original video file (for first frame)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="heatmaps/",
        help="Output directory for heatmaps"
    )
    
    args = parser.parse_args()
    
    video_dir = Path(args.video)
    if not video_dir.exists():
        print(f"❌ Error: Video directory not found: {video_dir}")
        return
    
    # Check for required files
    detections_file = video_dir / "detections.json"
    stop_events_file = video_dir / "stop_events.json"
    tracking_data_file = video_dir / "tracking_data.json"
    
    if not detections_file.exists():
        print(f"❌ Error: detections.json not found in {video_dir}")
        return
    
    if not stop_events_file.exists():
        print(f"❌ Error: stop_events.json not found in {video_dir}")
        return
    
    if not tracking_data_file.exists():
        print(f"❌ Error: tracking_data.json not found in {video_dir}")
        return
    
    print("🚀 Hetmaps CV Core - Heatmap Generation")
    print("=" * 70)
    
    # Create output directory
    Path(args.output).mkdir(parents=True, exist_ok=True)
    
    # Generate Density Heatmap
    print("\n🔥 Generating Density Heatmap...")
    print("-" * 70)
    
    density_gen = DensityHeatmapGenerator()
    density_results = density_gen.generate_heatmap(
        detections_json_path=str(detections_file),
        output_dir=f"{args.output}/density/",
        video_path=args.video_file,
    )
    
    if density_results:
        print(f"\n✅ Density heatmap generated successfully")
        print(f"   Output directory: {args.output}/density/")
    
    # Generate Dwell Time Heatmap
    print("\n⏱️  Generating Dwell Time Heatmap...")
    print("-" * 70)
    
    dwell_gen = DwellTimeHeatmapGenerator()
    dwell_results = dwell_gen.generate_heatmap(
        stop_events_json_path=str(stop_events_file),
        tracking_data_path=str(tracking_data_file),
        output_dir=f"{args.output}/dwell_time/",
        video_path=args.video_file,
    )
    
    if dwell_results:
        print(f"\n✅ Dwell time heatmap generated successfully")
        print(f"   Output directory: {args.output}/dwell_time/")
    
    # Summary
    print("\n" + "=" * 70)
    print("📊 HEATMAP GENERATION COMPLETE")
    print("=" * 70)
    print(f"\n📁 All outputs saved to: {args.output}/")
    print("\nGenerated files:")
    print("  ├─ density/")
    print("  │  ├─ density_heatmap_standalone.png")
    print("  │  ├─ density_heatmap_overlay.png")
    print("  │  ├─ density_heatmap.npy")
    print("  │  └─ density_statistics.json")
    print("  └─ dwell_time/")
    print("     ├─ dwell_time_heatmap_standalone.png")
    print("     ├─ dwell_time_heatmap_overlay.png")
    print("     ├─ dwell_time_heatmap.npy")
    print("     └─ dwell_time_statistics.json")
    
    print("\n✅ Done!")


if __name__ == "__main__":
    main()
