import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from matplotlib import colormaps, font_manager
from PIL import Image, ImageDraw, ImageFont

from .data import CLASS_COLORS, IGNORE_INDEX

BACKGROUND = (14, 17, 23)
TEXT = (226, 230, 236)
MUTED = (140, 148, 160)


def colorize_semseg(labels):
    colors = np.zeros((*labels.shape, 3), dtype=np.uint8)
    known = labels != IGNORE_INDEX
    colors[known] = CLASS_COLORS[labels[known]]
    return colors


def overlay(rgb, colors, alpha=0.55):
    return (rgb.astype(np.float32) * (1 - alpha) + colors.astype(np.float32) * alpha).round().astype(np.uint8)


def colorize_depth(depth_m, near_m=2.0, far_m=80.0, cmap="magma"):
    """Inverse-depth colormap with a fixed range so frames of a sequence stay comparable; invalid pixels black."""
    inv = 1.0 / np.clip(depth_m, near_m, far_m)
    t = (inv - 1.0 / far_m) / (1.0 / near_m - 1.0 / far_m)
    colors = (colormaps[cmap](t)[..., :3] * 255).round().astype(np.uint8)
    colors[depth_m <= 0] = 0
    return colors


def font(size):
    try:
        return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    except OSError:
        return ImageFont.load_default()


def compose_panel(rgb, labels, depth_m, titles=("input", "semantic segmentation", "depth"), gap=12, header=36):
    """RGB | segmentation overlay | depth colormap, on a dark canvas with small titles."""
    tiles = [rgb, overlay(rgb, colorize_semseg(labels)), colorize_depth(depth_m)]
    H, W = rgb.shape[:2]
    canvas = Image.new("RGB", (3 * W + 4 * gap, H + header + gap), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    title_font = font(max(12, header // 2))
    for i, (tile, title) in enumerate(zip(tiles, titles)):
        x = gap + i * (W + gap)
        canvas.paste(Image.fromarray(tile), (x, header))
        draw.text((x + 2, header // 2), title, fill=TEXT if i == 0 else MUTED, font=title_font, anchor="lm")
    return np.array(canvas)


def even_size(frame):
    H, W = frame.shape[:2]
    return frame[: H - H % 2, : W - W % 2]


def write_video(frames, path, fps=15):
    """Encode HxWx3 uint8 frames to H.264 mp4 by piping raw RGB into ffmpeg."""
    frames = [even_size(f) for f in frames]
    H, W = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(path),
    ]  # fmt: skip
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for frame in frames:
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode the video")


def write_gif(frames, path, fps=15, width=1100):
    """Looping GIF with an ffmpeg-optimized palette."""
    with tempfile.TemporaryDirectory() as tmp:
        mp4 = Path(tmp) / "frames.mp4"
        write_video(frames, mp4, fps)
        scale = f"fps={fps},scale={width}:-1:flags=lanczos"
        graph = f"{scale},split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf", graph, "-loop", "0", str(path)], check=True)


def has_ffmpeg():
    return shutil.which("ffmpeg") is not None
