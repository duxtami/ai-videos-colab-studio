#!/usr/bin/env python3
"""Generate/process voiceover, word/phrase ASS+SRT captions, -14 LUFS mix, and final MP4."""
import argparse
import asyncio
import base64
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import wave


SARVAM_DEFAULT_SPEAKERS = {
    "bulbul:v4-flash": "shubh_hi_stories_mixed",
    "bulbul:v3": "shubh",
}


def run(cmd, check=True):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-1800:]}")
    return proc


def probe_media(path: Path):
    out = run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]).stdout
    return json.loads(out)


def sarvam_tts(text: str, model: str, speaker: str, pace: float, language_code: str, api_key: str) -> bytes:
    if not api_key:
        raise RuntimeError("SARVAM_API_KEY is not set.")
    payload = {
        "text": text,
        "language_code": language_code,
        "model": model,
        "speaker": speaker,
        "pace": pace,
        "speech_sample_rate": 24000,
        "output_audio_codec": "wav",
    }
    conn = http.client.HTTPSConnection("api.sarvam.ai", timeout=60)
    try:
        conn.request(
            "POST",
            "/text-to-speech",
            json.dumps(payload).encode("utf-8"),
            {"Content-Type": "application/json", "api-subscription-key": api_key},
        )
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"Sarvam HTTP {resp.status}: {body.decode('utf-8', 'replace')[:400]}")
    finally:
        conn.close()
    raw = base64.b64decode("".join(json.loads(body)["audios"]), validate=True)
    with wave.open(io.BytesIO(raw)) as wav:
        if wav.getnframes() == 0:
            raise RuntimeError("Sarvam returned empty WAV audio.")
    return raw


def synthesize_sarvam_lines(lines, takes_dir: Path, model: str, speaker: str, pace: float, language_code: str, api_key: str):
    takes_dir.mkdir(parents=True, exist_ok=True)
    segments = []
    for idx, line in enumerate(lines, 1):
        sig = hashlib.sha256(json.dumps([line, model, speaker, pace, language_code]).encode()).hexdigest()[:12]
        wav_path = takes_dir / f"{idx:02d}-{sig}.wav"
        if not wav_path.is_file():
            wav_path.write_bytes(sarvam_tts(line, model, speaker, pace, language_code, api_key))
        with wave.open(str(wav_path)) as w:
            dur = w.getnframes() / float(w.getframerate())
        segments.append({"line": line, "wav": wav_path, "duration": dur})
    return segments


async def _edge_tts_line(text: str, voice: str, rate: str, mp3_path: Path):
    import edge_tts

    comm = edge_tts.Communicate(text, voice=voice, rate=rate, boundary="WordBoundary")
    words = []
    audio_chunks = []
    async for msg in comm.stream():
        mtype = msg.get("type")
        if mtype == "audio":
            audio_chunks.append(msg["data"])
        elif mtype == "WordBoundary":
            t0 = msg["offset"] / 10_000_000.0
            dt = msg["duration"] / 10_000_000.0
            words.append({"w": msg["text"], "t0": t0, "t1": t0 + dt})
    raw = b"".join(audio_chunks)
    if not raw:
        raise RuntimeError("edge-tts returned empty audio stream.")
    mp3_path.write_bytes(raw)
    return words


def synthesize_gtts_lines(lines, takes_dir: Path, lang: str = "hi", tld: str = "co.in"):
    try:
        from gtts import gTTS
    except ImportError:
        run([sys.executable, "-m", "pip", "install", "-q", "gTTS"])
        from gtts import gTTS

    takes_dir.mkdir(parents=True, exist_ok=True)
    segments = []
    for idx, line in enumerate(lines, 1):
        sig = hashlib.sha256(json.dumps(["gtts", line, lang, tld]).encode()).hexdigest()[:12]
        mp3_path = takes_dir / f"{idx:02d}-{sig}.mp3"
        wav_path = takes_dir / f"{idx:02d}-{sig}.wav"
        if not wav_path.is_file():
            gTTS(text=line, lang=lang, tld=tld).save(str(mp3_path))
            run(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(mp3_path), "-ar", "24000", "-ac", "1", str(wav_path)])
        with wave.open(str(wav_path)) as w:
            dur = w.getnframes() / float(w.getframerate())
        segments.append({"line": line, "wav": wav_path, "duration": dur})
    return segments


def synthesize_silent_lines(lines, takes_dir: Path):
    takes_dir.mkdir(parents=True, exist_ok=True)
    rate = 24000
    segments = []
    for idx, line in enumerate(lines, 1):
        dur = max(1.8, len(line.split()) / 2.4)
        wav_path = takes_dir / f"{idx:02d}-silent.wav"
        with wave.open(str(wav_path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(b"\x00\x00" * round(dur * rate))
        segments.append({"line": line, "wav": wav_path, "duration": dur})
    return segments


def synthesize_edge_lines(lines, takes_dir: Path, voice: str, rate: str):
    takes_dir.mkdir(parents=True, exist_ok=True)
    segments = []
    for idx, line in enumerate(lines, 1):
        sig = hashlib.sha256(json.dumps([line, voice, rate]).encode()).hexdigest()[:12]
        mp3_path = takes_dir / f"{idx:02d}-{sig}.mp3"
        wav_path = takes_dir / f"{idx:02d}-{sig}.wav"
        meta_path = takes_dir / f"{idx:02d}-{sig}.json"
        if not wav_path.is_file() or not meta_path.is_file():
            words = asyncio.run(_edge_tts_line(line, voice, rate, mp3_path))
            run(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(mp3_path), "-ar", "24000", "-ac", "1", str(wav_path)])
            meta_path.write_text(json.dumps({"words": words}, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            words = json.loads(meta_path.read_text(encoding="utf-8"))["words"]
        with wave.open(str(wav_path)) as w:
            dur = w.getnframes() / float(w.getframerate())
        segments.append({"line": line, "wav": wav_path, "duration": dur, "words": words})
    return segments


def stitch_wavs(segments, out_wav: Path, lead_in=0.35, gap=0.25, tail=0.5):
    rate = 24000
    lead_samples = round(lead_in * rate)
    gap_samples = round(gap * rate)
    tail_samples = round(tail * rate)
    pcm_parts = [b"\x00\x00" * lead_samples]
    timeline = []
    cursor = lead_samples / rate

    for i, seg in enumerate(segments):
        with wave.open(str(seg["wav"])) as w:
            if w.getframerate() != rate or w.getnchannels() != 1 or w.getsampwidth() != 2:
                tmp = seg["wav"].with_suffix(".norm.wav")
                run(["ffmpeg", "-y", "-nostdin", "-loglevel", "error", "-i", str(seg["wav"]), "-ar", str(rate), "-ac", "1", "-sample_fmt", "s16", str(tmp)])
                with wave.open(str(tmp)) as wn:
                    frames = wn.readframes(wn.getnframes())
                    dur = wn.getnframes() / rate
            else:
                frames = w.readframes(w.getnframes())
                dur = w.getnframes() / rate
        pcm_parts.append(frames)
        timeline.append({"text": seg["line"], "start": cursor, "end": cursor + dur, "words": seg.get("words")})
        cursor += dur
        if i < len(segments) - 1:
            pcm_parts.append(b"\x00\x00" * gap_samples)
            cursor += gap_samples / rate

    pcm_parts.append(b"\x00\x00" * tail_samples)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"".join(pcm_parts))
    return timeline, cursor + tail_samples / rate


def transcribe_words_whisper(audio_path: Path):
    """Best-effort word timestamps using faster-whisper if installed (e.g. on Colab)."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute = "float16" if device == "cuda" else "int8"
    except ImportError:
        device, compute = "cpu", "int8"
    model = WhisperModel("small", device=device, compute_type=compute)
    segs, _ = model.transcribe(str(audio_path), word_timestamps=True)
    words = []
    for seg in segs:
        for w in getattr(seg, "words", []) or []:
            tok = w.word.strip()
            if tok:
                words.append({"w": tok, "t0": float(w.start), "t1": float(w.end)})
    return words or None


def chunk_phrases(timeline, max_words=5):
    """Split each line/segment into crisp 3-5 word caption phrases for clean mobile readability."""
    phrases = []
    for item in timeline:
        if item.get("words"):
            wlist = item["words"]
            offset = item["start"]
            for i in range(0, len(wlist), max_words):
                grp = wlist[i : i + max_words]
                phrases.append({
                    "start": offset + grp[0]["t0"],
                    "end": offset + grp[-1]["t1"],
                    "text": " ".join(x["w"] for x in grp),
                    "words": [{"w": x["w"], "t0": offset + x["t0"], "t1": offset + x["t1"]} for x in grp],
                })
        else:
            tokens = item["text"].split()
            if not tokens:
                continue
            dur = max(0.2, item["end"] - item["start"])
            char_counts = [max(1, len(t)) for t in tokens]
            total_chars = sum(char_counts)
            t_cur = item["start"]
            word_spans = []
            for tok, cc in zip(tokens, char_counts):
                dt = dur * (cc / total_chars)
                word_spans.append({"w": tok, "t0": t_cur, "t1": t_cur + dt})
                t_cur += dt
            for i in range(0, len(word_spans), max_words):
                grp = word_spans[i : i + max_words]
                phrases.append({
                    "start": grp[0]["t0"],
                    "end": grp[-1]["t1"],
                    "text": " ".join(x["w"] for x in grp),
                    "words": grp,
                })
    # Clamp adjacent phrases so no two captions overlap
    for i in range(len(phrases) - 1):
        phrases[i]["end"] = min(phrases[i]["end"] + 0.08, phrases[i + 1]["start"])
        if phrases[i]["end"] <= phrases[i]["start"]:
            phrases[i]["end"] = phrases[i]["start"] + 0.1
    return phrases


def fmt_srt(sec: float) -> str:
    ms = max(0, round(sec * 1000))
    return f"{ms // 3600000:02d}:{(ms // 60000) % 60:02d}:{(ms // 1000) % 60:02d},{ms % 1000:03d}"


def fmt_ass(sec: float) -> str:
    cs = max(0, round(sec * 100))
    return f"{cs // 360000}:{(cs // 6000) % 60:02d}:{(cs // 100) % 60:02d}.{cs % 100:02d}"


def write_captions(phrases, srt_path: Path, ass_path: Path, width: int, height: int, font_name="Noto Sans", style="clean"):
    srt_lines = []
    for idx, p in enumerate(phrases, 1):
        srt_lines.append(f"{idx}\n{fmt_srt(p['start'])} --> {fmt_srt(p['end'])}\n{p['text']}\n")
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    # Styled ASS matching clean @Sherrybaaz mobile white-with-black-outline look
    if font_name == "Noto Sans" and any("\u0900" <= ch <= "\u097f" for p in phrases for ch in p["text"]):
        font_name = "Noto Sans Devanagari"
    font_size = max(12, round(height * 0.026))
    outline = max(1, round(height * 0.0022))
    margin_lr = max(16, round(width * 0.08))
    margin_v = round(height * 0.34)  # lower-center cinematic zone (matching reference video)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},&H00FFFFFF,&H0066CEFF,&H0008080A,&H70000000,-1,0,0,0,100,100,0,0,1,{outline},1.2,2,{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for p in phrases:
        if style == "karaoke" and p.get("words"):
            parts = []
            for w in p["words"]:
                dur_cs = max(1, round((w["t1"] - w["t0"]) * 100))
                parts.append(f"{{\\k{dur_cs}}}{w['w']}")
            text = " ".join(parts)
        else:
            text = p["text"]
        events.append(f"Dialogue: 0,{fmt_ass(p['start'])},{fmt_ass(p['end'])},Default,,0,0,0,,{text}")
    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def generate_ambient_pad(out_wav: Path, duration: float):
    """Synthesize a soft original D-minor ambient pad if no music track was supplied."""
    rate = 24000
    n = max(rate, round(rate * (duration + 0.5)))
    freqs = (146.83, 220.0, 349.23, 261.63)
    samples = bytearray()
    for i in range(n):
        t = i / rate
        env = 0.55 + 0.45 * math.sin(2.0 * math.pi * t / 6.0)
        fade = min(1.0, t / 1.2, max(0.0, (duration + 0.5 - t) / 1.2))
        val = sum(math.sin(2.0 * math.pi * f * t) * (0.35 / (k + 1)) for k, f in enumerate(freqs))
        val = max(-0.95, min(0.95, val * env * fade))
        samples += struct.pack("<h", int(val * 16000))
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples)
    return out_wav


def mix_audio(voice_wav: Path, music_path: Path | None, out_m4a: Path, target_duration: float, music_gain_db=-18.0):
    out_m4a.parent.mkdir(parents=True, exist_ok=True)
    if music_path and music_path.is_file():
        cmd = [
            "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", str(voice_wav),
            "-stream_loop", "-1", "-i", str(music_path),
            "-filter_complex",
            f"[0:a]apad=whole_dur={target_duration:.3f},asplit=2[v1][v2];"
            f"[1:a]atrim=0:{target_duration:.3f},volume={music_gain_db}dB[m];"
            f"[m][v1]sidechaincompress=threshold=0.02:ratio=6:attack=15:release=260[duck];"
            f"[v2][duck]amix=inputs=2:duration=first:normalize=0,"
            f"loudnorm=I=-14:TP=-1.5:LRA=7[out]",
            "-map", "[out]", "-ar", "48000", "-ac", "2", "-c:a", "aac", "-b:a", "192k",
            str(out_m4a),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", str(voice_wav),
            "-af", f"apad=whole_dur={target_duration:.3f},loudnorm=I=-14:TP=-1.5:LRA=7",
            "-ar", "48000", "-ac", "2", "-c:a", "aac", "-b:a", "192k",
            str(out_m4a),
        ]
    run(cmd)


def detect_h264_encoder():
    encoders = run(["ffmpeg", "-hide_banner", "-encoders"], check=False).stdout
    for candidate in ("h264_nvenc", "h264_mediacodec", "libx264"):
        if candidate in encoders:
            if candidate == "h264_nvenc":
                # Verify an NVIDIA driver is actually present before picking nvenc
                test = run(["nvidia-smi"], check=False)
                if test.returncode != 0:
                    continue
            return candidate
    return "libx264"


def mux_final_video(
    frames_dir: Path,
    audio_m4a: Path,
    srt_path: Path,
    ass_path: Path,
    out_mp4: Path,
    fps: int,
    burn_captions: bool = True,
    sub_lang: str = "hin",
):
    pngs = sorted(frames_dir.glob("frame_*.png"))
    if not pngs:
        raise RuntimeError(f"No frame_*.png files found in {frames_dir}")
    m = re.search(r"frame_(\d+)\.png$", pngs[0].name)
    start_num = int(m.group(1)) if m else 1

    a_probe = probe_media(audio_m4a)
    audio_dur = float(a_probe["format"]["duration"])
    frame_dur = len(pngs) / fps
    total_dur = max(audio_dur, frame_dur)

    encoder = detect_h264_encoder()
    enc_flags = (
        ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "18"]
        if encoder == "h264_nvenc"
        else ["-c:v", "h264_mediacodec", "-b:v", "12000000"]
        if encoder == "h264_mediacodec"
        else ["-c:v", "libx264", "-preset", "medium", "-crf", "17"]
    )

    vf_parts = []
    if audio_dur > frame_dur + 0.05:
        vf_parts.append(f"tpad=stop_mode=clone:stop_duration={audio_dur - frame_dur:.3f}")
    if burn_captions and ass_path.is_file():
        # Escape path for ffmpeg ass filter
        esc = str(ass_path.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
        vf_parts.append(f"ass='{esc}'")
    vf_parts.append("format=yuv420p")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-framerate", str(fps),
        "-start_number", str(start_num),
        "-i", str(frames_dir / "frame_%04d.png"),
        "-i", str(audio_m4a),
        "-i", str(srt_path),
        "-map", "0:v:0", "-map", "1:a:0", "-map", "2:0",
        "-vf", ",".join(vf_parts),
        *enc_flags,
        "-r", str(fps),
        "-c:a", "copy",
        "-c:s", "mov_text",
        "-metadata:s:s:0", f"language={sub_lang}",
        "-t", f"{total_dur:.3f}",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    run(cmd)
    return encoder, total_dur


def make_contact_sheet(video_mp4: Path, out_jpg: Path, duration: float = 20.0):
    sample_fps = 20.0 / max(2.0, duration)
    run([
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(video_mp4),
        "-vf", f"fps={sample_fps:.6f},scale=270:-1,tile=5x4",
        "-frames:v", "1", "-q:v", "3",
        str(out_jpg),
    ])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, help="project.json config file")
    p.add_argument("--stage", choices=["all", "audio", "mux"], default="all")
    p.add_argument("--width", type=int, default=1080)
    p.add_argument("--height", type=int, default=1920)
    p.add_argument("--frames-dir", type=Path, default=Path("./build/frames"))
    p.add_argument("--script", type=Path, default=Path("./script.txt"))
    p.add_argument("--voice-file", type=Path, default=None, help="Existing voiceover audio file")
    p.add_argument("--music-file", type=Path, default=None, help="Optional background music track")
    p.add_argument("--tts-mode", choices=["auto", "sarvam", "edge", "gtts", "silent", "custom"], default="auto")
    p.add_argument("--sarvam-model", default="bulbul:v4-flash")
    p.add_argument("--sarvam-speaker", default="shubh_hi_stories_mixed")
    p.add_argument("--edge-voice", default="hi-IN-MadhurNeural")
    p.add_argument("--language-code", default="hi-IN")
    p.add_argument("--pace", type=float, default=1.0)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--caption-style", choices=["clean", "karaoke"], default="clean")
    p.add_argument("--font-name", default="Noto Sans")
    p.add_argument("--no-burn-captions", action="store_true")
    p.add_argument("--auto-ambient", action="store_true", help="Generate soft procedural music if no music_file is given")
    p.add_argument("--output", type=Path, default=Path("./output/final-master.mp4"))
    args = p.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8")) if args.config and args.config.is_file() else {}
    frames_dir = Path(cfg.get("frames_dir", args.frames_dir)).resolve()
    build_dir = frames_dir.parent
    build_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = Path(cfg.get("output_mp4", args.output)).resolve()
    fps = int(cfg.get("fps", args.fps))
    tts_mode = cfg.get("tts_mode", args.tts_mode)
    voice_file = Path(cfg["voice_file"]) if cfg.get("voice_file") else args.voice_file
    music_file = Path(cfg["music_file"]) if cfg.get("music_file") else args.music_file
    script_path = Path(cfg.get("script_file", args.script))

    pngs = sorted(frames_dir.glob("frame_*.png"))
    if pngs:
        p_img = probe_media(pngs[0])["streams"][0]
        width, height = int(p_img["width"]), int(p_img["height"])
    else:
        width = int(cfg.get("width", args.width))
        height = int(cfg.get("height", args.height))

    srt_path = out_mp4.with_suffix(".srt")
    ass_path = build_dir / "captions.ass"
    mix_m4a = build_dir / "mix.m4a"
    audio_meta_path = build_dir / "audio_meta.json"

    if args.stage in ("all", "audio") or not (mix_m4a.is_file() and srt_path.is_file() and ass_path.is_file()):
        lines = []
        if script_path.is_file():
            lines = [ln.strip() for ln in script_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        voice_wav = build_dir / "voice.wav"
        timeline = []
        total_dur = 0.0
        mode_used = "custom"

        if voice_file and voice_file.is_file():
            if voice_file.resolve() != voice_wav.resolve():
                run(["ffmpeg", "-y", "-nostdin", "-loglevel", "error", "-i", str(voice_file), "-ar", "24000", "-ac", "1", "-sample_fmt", "s16", str(voice_wav)])
            dur = float(probe_media(voice_wav)["format"]["duration"])
            words = transcribe_words_whisper(voice_wav)
            if words:
                timeline = [{"text": " ".join(w["w"] for w in words), "start": 0.0, "end": dur, "words": words}]
            else:
                timeline = [{"text": " ".join(lines) if lines else " ", "start": 0.0, "end": dur, "words": None}]
            total_dur = dur
        else:
            if not lines:
                raise RuntimeError(f"No voice_file provided and script not found/empty at {script_path}")
            api_key = os.getenv("SARVAM_API_KEY", "").strip()
            mode = tts_mode
            if mode == "custom":
                raise RuntimeError("tts_mode=custom requires a valid voice_file.")
            if mode == "auto":
                attempts = (["sarvam"] if api_key else []) + ["edge", "gtts", "silent"]
            else:
                attempts = [mode]

            segs = None
            last_err = None
            for cand in attempts:
                try:
                    if cand == "sarvam":
                        speaker = cfg.get("sarvam_speaker", args.sarvam_speaker)
                        model = cfg.get("sarvam_model", args.sarvam_model)
                        segs = synthesize_sarvam_lines(
                            lines, build_dir / "takes", model, speaker, float(cfg.get("pace", args.pace)),
                            cfg.get("language_code", args.language_code), api_key,
                        )
                    elif cand == "edge":
                        segs = synthesize_edge_lines(lines, build_dir / "takes", cfg.get("edge_voice", args.edge_voice), "+0%")
                    elif cand == "gtts":
                        lang = cfg.get("language_code", args.language_code).split("-")[0] or "hi"
                        segs = synthesize_gtts_lines(lines, build_dir / "takes", lang=lang)
                    elif cand == "silent":
                        segs = synthesize_silent_lines(lines, build_dir / "takes")
                    mode_used = cand
                    break
                except Exception as exc:
                    last_err = exc
                    print(f"[TTS] {cand} failed ({exc}); trying fallback..." if cand != attempts[-1] else f"[TTS] {cand} failed: {exc}", file=sys.stderr, flush=True)
            if segs is None:
                raise RuntimeError(f"All TTS modes failed: {last_err}")
            timeline, total_dur = stitch_wavs(segs, voice_wav)

        phrases = chunk_phrases(timeline, max_words=int(cfg.get("caption_max_words", 5)))
        srt_path.parent.mkdir(parents=True, exist_ok=True)
        write_captions(
            phrases, srt_path, ass_path, width, height,
            font_name=cfg.get("font_name", args.font_name),
            style=cfg.get("caption_style", args.caption_style),
        )
        if (music_file is None or not music_file.is_file()) and (args.auto_ambient or cfg.get("auto_ambient", False)):
            music_file = generate_ambient_pad(build_dir / "ambient.wav", total_dur)
        mix_audio(voice_wav, music_file, mix_m4a, total_dur, music_gain_db=float(cfg.get("music_gain_db", -18.0)))
        audio_meta = {
            "duration_seconds": round(total_dur, 3),
            "phrases": len(phrases),
            "tts_mode_used": mode_used,
            "mix_m4a": str(mix_m4a),
            "srt_path": str(srt_path),
            "ass_path": str(ass_path),
        }
        audio_meta_path.write_text(json.dumps(audio_meta, indent=2) + "\n", encoding="utf-8")
        if args.stage == "audio":
            print(json.dumps(audio_meta, indent=2), flush=True)
            return
    else:
        audio_meta = json.loads(audio_meta_path.read_text(encoding="utf-8")) if audio_meta_path.is_file() else {}
        phrases = [None] * int(audio_meta.get("phrases", 0))

    encoder, final_dur = mux_final_video(
        frames_dir, mix_m4a, srt_path, ass_path, out_mp4, fps=fps,
        burn_captions=not args.no_burn_captions,
    )

    sheet_jpg = out_mp4.parent / f"{out_mp4.stem}-sheet.jpg"
    make_contact_sheet(out_mp4, sheet_jpg, final_dur)

    final_probe = probe_media(out_mp4)
    ebur = run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(out_mp4), "-af", "ebur128", "-f", "null", "-"], check=False).stderr
    lufs_match = re.findall(r"I:\s+(-?\d+\.\d+)\s+LUFS", ebur)
    qc = {
        "output_mp4": str(out_mp4),
        "bytes": out_mp4.stat().st_size,
        "sha256": hashlib.sha256(out_mp4.read_bytes()).hexdigest(),
        "encoder": encoder,
        "width": int(final_probe["streams"][0]["width"]),
        "height": int(final_probe["streams"][0]["height"]),
        "fps": fps,
        "duration_seconds": float(final_probe["format"]["duration"]),
        "integrated_lufs": float(lufs_match[-1]) if lufs_match else None,
        "phrases": len(phrases),
        "srt": str(srt_path),
        "contact_sheet": str(sheet_jpg),
    }
    out_mp4.with_suffix(".qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qc, indent=2), flush=True)


if __name__ == "__main__":
    main()
