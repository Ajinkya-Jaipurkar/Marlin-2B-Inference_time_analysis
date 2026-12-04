import shutil
import subprocess

import pytest


def make_video(path, seconds=12, size="320x240", fps=10):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    f"testsrc=duration={seconds}:size={size}:rate={fps}",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg missing")
needs_java = pytest.mark.skipif(shutil.which("java") is None, reason="java missing")
