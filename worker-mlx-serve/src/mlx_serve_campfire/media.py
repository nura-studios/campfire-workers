"""Media in and out of MLX-Serve's JSON: base64 PNG/JPEG and WAV in, raw RGB
frames and PCM out. ffmpeg does the conversions PIL cannot."""
from __future__ import annotations

import base64
import io
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image


class MediaError(RuntimeError):
    pass


def _ffmpeg(args: list[str]) -> None:
    run = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args],
                         capture_output=True, text=True)
    if run.returncode != 0:
        raise MediaError(f"ffmpeg failed: {run.stderr.strip()[-1500:]}")


def image_b64(data: bytes) -> str:
    """Base64 of an image MLX-Serve decodes: PNG and JPEG as they are, anything else as PNG."""
    if not (data.startswith(b"\x89PNG") or data.startswith(b"\xff\xd8")):
        out = io.BytesIO()
        Image.open(io.BytesIO(data)).save(out, format="PNG")
        data = out.getvalue()
    return base64.b64encode(data).decode("ascii")


def wav_b64(data: bytes, scratch: Path, name: str) -> str:
    """Base64 PCM16 WAV of any audio file ffmpeg reads."""
    src, dst = scratch / f"{name}.in", scratch / f"{name}.wav"
    src.write_bytes(data)
    _ffmpeg(["-i", str(src), "-vn", "-c:a", "pcm_s16le", str(dst)])
    return base64.b64encode(dst.read_bytes()).decode("ascii")


# What MLX-Serve's own UI sends for a reference clip: 24 fps, the longest side
# at most 1024, JPEG, and a frame count on H3's 17k+5 ladder.
REF_FPS = 24
REF_MAX_SIDE = 1024
REF_MIN_FRAMES = 5


def _has_audio(src: Path) -> bool:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(src)],
        capture_output=True, text=True)
    return probe.returncode == 0 and bool(probe.stdout.strip())


def video_reference(data: bytes, scratch: Path, name: str, max_frames: int, silent: bool) -> dict[str, Any]:
    """A ``ref_videos`` entry from a video file: ``{"frames": [base64 JPEG ...], "audio": base64 WAV}``.

    MLX-Serve decodes no video containers, so the clip goes as its frames, no
    more of them than the clip being generated has.
    """
    work = scratch / name
    work.mkdir()
    src = work / "clip"
    src.write_bytes(data)
    side = REF_MAX_SIDE
    _ffmpeg(["-i", str(src), "-an",
             "-vf", f"fps={REF_FPS},scale=w='if(gte(iw,ih),min({side},iw),-2)':h='if(gte(iw,ih),-2,min({side},ih))'",
             "-frames:v", str(max_frames), "-q:v", "3", str(work / "f%05d.jpg")])
    frames = sorted(work.glob("f*.jpg"))
    count = len(frames)
    count -= (count - REF_MIN_FRAMES) % 17
    if count < REF_MIN_FRAMES:
        raise MediaError(f"a reference clip needs at least {REF_MIN_FRAMES} frames at {REF_FPS} fps; "
                         f"this one has {len(frames)}")
    entry: dict[str, Any] = {"frames": [base64.b64encode(f.read_bytes()).decode("ascii") for f in frames[:count]]}
    if not silent and _has_audio(src):
        wav = work / "audio.wav"
        _ffmpeg(["-i", str(src), "-vn", "-t", f"{count / REF_FPS:.3f}", "-c:a", "pcm_s16le", str(wav)])
        entry["audio"] = base64.b64encode(wav.read_bytes()).decode("ascii")
    return entry


def encode_mp4(result: dict[str, Any], scratch: Path) -> bytes:
    """An MP4 from a video ``complete`` event: raw RGB frames in ``data``,
    and PCM in ``audio_data`` when the model made sound."""
    frames, width, height = int(result["frames"]), int(result["width"]), int(result["height"])
    fps = result.get("fps") or 24
    if result.get("format", "rgb8") != "rgb8":
        raise MediaError(f"unexpected frame format {result.get('format')!r}")
    rgb = scratch / "frames.rgb"
    rgb.write_bytes(base64.b64decode(result.pop("data")))
    if rgb.stat().st_size != frames * width * height * 3:
        raise MediaError(f"expected {frames}x{height}x{width}x3 bytes of frames, got {rgb.stat().st_size}")

    args = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", str(rgb)]
    audio = result.pop("audio_data", None)
    if audio:
        if result.get("audio_format", "pcm_s16le") != "pcm_s16le":
            raise MediaError(f"unexpected audio format {result.get('audio_format')!r}")
        pcm = scratch / "audio.pcm"
        pcm.write_bytes(base64.b64decode(audio))
        args += ["-f", "s16le", "-ar", str(result.get("audio_sample_rate") or 48000),
                 "-ac", str(result.get("audio_channels") or 2), "-i", str(pcm)]
    args += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16"]
    if audio:
        args += ["-c:a", "aac", "-b:a", "192k"]
    out = scratch / "out.mp4"
    _ffmpeg([*args, "-movflags", "+faststart", str(out)])
    return out.read_bytes()
