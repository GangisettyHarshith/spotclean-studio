#!/usr/bin/env python3
"""
Recursive Zero-Crop Logo Remover CLI — loops on EVERY image or video frame until the logo is gone!
Usage:
  python recursive_clean_cli.py "input.png" [--out "clean.png"] [--corner br] [--max-passes 6]
  python recursive_clean_cli.py "clip.mp4" [--out "clip_clean.mp4"] [--corner br] [--max-passes 6]
  python recursive_clean_cli.py "folder/" [--out "folder_clean/"]
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
import engine  # noqa: E402


def clean_one(src: Path, dst: Path, corner: str, max_passes: int, ring_px: float):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if engine.is_image_file(src):
        res = engine.process_image_file(src, dst, {
            "corner": corner, "method": "auto", "max_passes": max_passes, "ring_px": ring_px, "grain": True,
        })
        rm = res["recursive"]
        print(f"[IMG] {src.name} -> {dst.name} | {res['width']}x{res['height']} | passes={rm['passes']} conv={rm['converged']} fin_ncc={rm['final_ncc']} hits={len(rm['hits'])}")
    elif engine.is_video_file(src):
        res = engine.process_video_file(src, dst, {
            "corner": corner, "track_mode": "auto_recursive", "method": "auto", "max_passes": max_passes, "ring_px": ring_px, "grain": True, "crf": 14,
        }, progress_cb=lambda p: print(f"  {src.name}: {p['frame']}/{p['total']} ({p['pct']}%) ncc={p['ncc']} extra={p['extra_frames']}    ", end="\r") if p["frame"] % 10 == 0 or p["frame"] == p["total"] else None)
        print(f"\n[VID] {src.name} -> {dst.name} | {res['frames']}f | extra_star_frames={res['extra_stars_frames']} | elapsed={res['elapsed_s']}s")


def main():
    ap = argparse.ArgumentParser(description="Recursive Zero-Crop Gemini/Flow Logo Remover")
    ap.add_argument("target", help="Image, video, or folder path")
    ap.add_argument("--out", default=None, help="Output file or folder")
    ap.add_argument("--corner", default="br", choices=["br", "bl", "tr", "tl", "full"])
    ap.add_argument("--max-passes", type=int, default=6)
    ap.add_argument("--ring-px", type=float, default=2.0)
    args = ap.parse_args()

    src = Path(args.target)
    if src.is_dir():
        out_dir = Path(args.out) if args.out else src.parent / f"{src.name}_clean"
        files = sorted(p for p in src.iterdir() if engine.is_image_file(p) or engine.is_video_file(p))
        for p in files:
            clean_one(p, out_dir / p.name, args.corner, args.max_passes, args.ring_px)
    else:
        dst = Path(args.out) if args.out else src.with_name(f"{src.stem}_clean{src.suffix}")
        clean_one(src, dst, args.corner, args.max_passes, args.ring_px)


if __name__ == "__main__":
    main()
