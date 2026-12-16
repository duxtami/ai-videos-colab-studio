#!/usr/bin/env python3
"""Push a Blender Cycles GPU render job to Kaggle T4x2, monitor it, and download the final MP4."""
import argparse
import base64
import gzip
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time


BLENDER_VER = "4.3.2"
BLENDER_URL = f"https://download.blender.org/release/Blender4.3/blender-{BLENDER_VER}-linux-x64.tar.xz"


def run(cmd, check=True):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")
    return p


def get_kaggle_username() -> str:
    out = run(["kaggle", "config", "view"]).stdout
    for line in out.splitlines():
        if "username:" in line:
            user = line.split("username:", 1)[1].strip()
            if user and user != "None":
                return user
    raise RuntimeError("Could not determine Kaggle username from `kaggle config view`.")


def build_bundle_b64(files: dict[str, Path]) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for arcname, path in files.items():
            tar.add(path, arcname=arcname)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def generate_runner_script(bundle_b64: str, width: int, height: int, fps: int, samples: int, duration: float, slug: str, has_blend: bool) -> str:
    return f'''#!/usr/bin/env python3
"""Kaggle GPU kernel runner for Blender Cycles 3D render + FFmpeg ASS/SRT mux."""
import base64, hashlib, io, json, os, shutil, subprocess, tarfile
from pathlib import Path

WORK = Path("/kaggle/working/job")
FRAMES = WORK / "frames"
OUT = Path("/kaggle/working")
FRAMES.mkdir(parents=True, exist_ok=True)

BUNDLE_B64 = {bundle_b64!r}
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode="r:gz") as tar:
    tar.extractall(WORK)

def sh(cmd, check=True):
    print("+", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    r = subprocess.run(cmd, shell=isinstance(cmd, str))
    if check and r.returncode != 0:
        raise RuntimeError(f"Exit {{r.returncode}}: {{cmd}}")
    return r

sh("nvidia-smi", check=False)
sh("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libgl1 libegl1 ffmpeg fonts-noto-core fonts-noto-extra >/dev/null")

blender_bin = Path("/opt/blender/blender")
if not blender_bin.is_file():
    tarball = Path("/tmp/blender.tar.xz")
    sh(["curl", "-fL", "-o", str(tarball), {BLENDER_URL!r}])
    Path("/opt/blender").mkdir(parents=True, exist_ok=True)
    sh(["tar", "-xf", str(tarball), "-C", "/opt/blender", "--strip-components=1"])
    tarball.unlink(missing_ok=True)

sh([str(blender_bin), "--version"])

blend_arg = ["--blend", str(WORK / "scene.blend")] if {has_blend!r} else []
sh([
    str(blender_bin), "-b", "--python-exit-code", "1",
    "--python", str(WORK / "blender_render_pipeline.py"), "--",
    *blend_arg,
    "--output-dir", str(FRAMES),
    "--width", "{width}",
    "--height", "{height}",
    "--fps", "{fps}",
    "--samples", "{samples}",
    "--duration", "{duration:.3f}",
    "--device", "AUTO",
])

# Mux video + Sarvam mix.m4a + burned-in captions.ass + soft mov_text captions.srt
mix_m4a = WORK / "mix.m4a"
ass_path = WORK / "captions.ass"
srt_path = WORK / "captions.srt"
out_mp4 = OUT / "{slug}-master.mp4"
sheet_jpg = OUT / "{slug}-sheet.jpg"

enc_check = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
if "h264_nvenc" in enc_check and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0:
    enc_flags = ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "18"]
else:
    enc_flags = ["-c:v", "libx264", "-preset", "medium", "-crf", "17"]

pngs = sorted(FRAMES.glob("frame_*.png"))
frame_dur = len(pngs) / {fps}
ap = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_format", "-of", "json", str(mix_m4a)], text=True))
audio_dur = float(ap["format"]["duration"])
total_dur = max(audio_dur, frame_dur)

vf = []
if audio_dur > frame_dur + 0.05:
    vf.append(f"tpad=stop_mode=clone:stop_duration={{audio_dur - frame_dur:.3f}}")
esc_ass = str(ass_path.resolve()).replace("\\\\", "/").replace(":", "\\\\:").replace("'", "\\\\'")
vf.append(f"ass='{{esc_ass}}'")
vf.append("format=yuv420p")

sh([
    "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
    "-framerate", "{fps}",
    "-i", str(FRAMES / "frame_%04d.png"),
    "-i", str(mix_m4a),
    "-i", str(srt_path),
    "-map", "0:v:0", "-map", "1:a:0", "-map", "2:0",
    "-vf", ",".join(vf),
    *enc_flags,
    "-r", "{fps}",
    "-c:a", "copy", "-c:s", "mov_text", "-metadata:s:s:0", "language=hin",
    "-t", f"{{total_dur:.3f}}", "-movflags", "+faststart",
    str(out_mp4),
])

sample_fps = 20.0 / max(2.0, total_dur)
sh([
    "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
    "-i", str(out_mp4), "-vf", f"fps={{sample_fps:.6f}},scale=270:-1,tile=5x4",
    "-frames:v", "1", "-q:v", "3", str(sheet_jpg),
])

probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(out_mp4)], text=True))
qc = {{
    "output_mp4": out_mp4.name,
    "bytes": out_mp4.stat().st_size,
    "sha256": hashlib.sha256(out_mp4.read_bytes()).hexdigest(),
    "width": int(probe["streams"][0]["width"]),
    "height": int(probe["streams"][0]["height"]),
    "duration_seconds": float(probe["format"]["duration"]),
    "frames_rendered": len(pngs),
}}
(OUT / "{slug}.qc.json").write_text(json.dumps(qc, indent=2) + "\\n")
shutil.copy2(srt_path, OUT / "{slug}.srt")
# Clean intermediate PNGs so Kaggle output only keeps final deliverables
shutil.rmtree(WORK, ignore_errors=True)
print("KAGGLE_RENDER_DONE", json.dumps(qc), flush=True)
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("production", type=Path, help="Production dir containing build/mix.m4a, build/captions.ass, output/<slug>-master.srt")
    p.add_argument("--slug", default=None)
    p.add_argument("--blend", type=Path, default=None, help="Optional .blend file (<1.5MB embedded)")
    p.add_argument("--width", type=int, default=1080)
    p.add_argument("--height", type=int, default=1920)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--accelerator", default="NvidiaTeslaT4")
    p.add_argument("--poll-seconds", type=int, default=20)
    p.add_argument("--push-only", action="store_true")
    args = p.parse_args()

    prod = args.production.resolve()
    slug = args.slug or prod.name
    scripts_dir = Path(__file__).resolve().parent
    mix_m4a = prod / "build" / "mix.m4a"
    ass_path = prod / "build" / "captions.ass"
    srt_path = prod / "output" / f"{slug}-master.srt"
    meta_path = prod / "build" / "audio_meta.json"
    if not (mix_m4a.is_file() and ass_path.is_file() and srt_path.is_file() and meta_path.is_file()):
        raise SystemExit("Run audio_and_captions.py --stage audio first so mix.m4a, captions.ass, .srt, and audio_meta.json exist.")

    duration = float(json.loads(meta_path.read_text(encoding="utf-8"))["duration_seconds"])
    files = {
        "blender_render_pipeline.py": scripts_dir / "blender_render_pipeline.py",
        "mix.m4a": mix_m4a,
        "captions.ass": ass_path,
        "captions.srt": srt_path,
    }
    has_blend = False
    if args.blend and args.blend.is_file():
        files["scene.blend"] = args.blend
        has_blend = True

    b64 = build_bundle_b64(files)
    if len(b64) > 15_000_000:
        raise SystemExit("Embedded bundle exceeds 15MB; split large .blend into a Kaggle Dataset.")

    username = get_kaggle_username()
    kernel_slug = f"ai-videos-{slug}".lower().replace("_", "-")
    kernel_id = f"{username}/{kernel_slug}"

    kdir = prod / "build" / "kaggle_pkg"
    kdir.mkdir(parents=True, exist_ok=True)
    runner_py = kdir / "render_job.py"
    runner_py.write_text(
        generate_runner_script(b64, args.width, args.height, args.fps, args.samples, duration, slug, has_blend),
        encoding="utf-8",
    )
    metadata = {
        "id": kernel_id,
        "title": kernel_slug,
        "code_file": "render_job.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Pushing Kaggle GPU kernel {kernel_id} ({len(b64)/1024:.1f} KB payload)...", flush=True)
    res = run(["kaggle", "kernels", "push", "-p", str(kdir), "--accelerator", args.accelerator])
    print(res.stdout, flush=True)
    if args.push_only:
        return

    while True:
        time.sleep(args.poll_seconds)
        st = run(["kaggle", "kernels", "status", kernel_id], check=False)
        line = (st.stdout + st.stderr).strip()
        print("[Status]", line, flush=True)
        low = line.lower()
        if "complete" in low and "running" not in low and "queued" not in low:
            break
        if "error" in low or "cancel" in low or "failed" in low:
            log = run(["kaggle", "kernels", "output", kernel_id, "-p", str(prod / "output")], check=False)
            raise RuntimeError(f"Kaggle kernel failed: {line}\n{log.stdout}\n{log.stderr}")

    out_dir = prod / "output"
    dl = run(["kaggle", "kernels", "output", kernel_id, "-p", str(out_dir)])
    print(dl.stdout, flush=True)


if __name__ == "__main__":
    main()
