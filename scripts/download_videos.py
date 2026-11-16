"""Download the videos listed in videos.txt at 480p (H.264 + AAC) and keep the first 20 minutes.

usage: python scripts/download_videos.py --out data/videos [--only_selected]
"""
import argparse, re, subprocess, sys
from pathlib import Path
import imageio_ffmpeg

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/videos")
ap.add_argument("--list", default=str(Path(__file__).with_name("videos.txt")))
ap.add_argument("--seconds", type=int, default=1200)
ap.add_argument("--only_selected", action="store_true", help="only the 14 videos used for questions")
args = ap.parse_args()

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
ff = imageio_ffmpeg.get_ffmpeg_exe()
fmt = "bv*[height<=480][vcodec^=avc1]+ba[ext=m4a]/b[height<=480][vcodec^=avc1]/bv*[height<=480]+ba/b[height<=480]"
for line in Path(args.list).read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    vid, *mark = line.split()
    if args.only_selected and not mark:
        continue
    dst = out / f"{vid}.mp4"
    if dst.exists():
        continue
    subprocess.run([sys.executable, "-m", "yt_dlp", f"https://www.youtube.com/watch?v={vid}", "-f", fmt,
                    "--merge-output-format", "mp4", "--ffmpeg-location", ff, "--no-playlist",
                    "-o", str(out / f"{vid}.full.%(ext)s")], check=False)
    full = out / f"{vid}.full.mp4"
    if full.exists():
        subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(full),
                        "-t", str(args.seconds), "-c", "copy", str(dst)], check=True)
        full.unlink()
        print("ok", vid)
    else:
        print("FAILED", vid)
