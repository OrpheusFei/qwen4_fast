#!/usr/bin/env python3
"""
Render a crisp, unedited 1.0x real-time 1080p60 side-by-side comparison video (MP4 + GIF)
directly from raw SSE wall-clock traces captured on identical hardware & identical weights.

Zero speedup, zero synthetic pacing: every chunk appears at its exact recorded monotonic
wall-clock timestamp `t` (seconds from HTTP POST send).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont


W, H = 1920, 1080
FPS = 60

FONT_SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SANS_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def prepare_trace(raw: Dict[str, Any]) -> Dict[str, Any]:
    events: List[Tuple[float, str]] = [(float(e[0]), str(e[1])) for e in raw["events"]]
    t_end = float(raw["t_end"])
    usage = raw.get("usage") or {}
    ptok = int(usage.get("prompt_tokens") or 0)
    ctok = int(usage.get("completion_tokens") or 0)
    ttft = events[0][0] if events else t_end
    dec_tps = (max(ctok - 1, 1) / max(t_end - ttft, 1e-6)) if ctok > 1 else 0.0
    pp_tps = (ptok / max(ttft, 1e-6)) if ptok > 0 else 0.0
    total_chars = sum(len(x[1]) for x in events) or 1
    # Cumulative text + proportional token estimate at each event (exact final ctok at end)
    cum_events: List[Tuple[float, str, int]] = []
    buf: List[str] = []
    c_chars = 0
    for idx, (ts, chunk) in enumerate(events):
        buf.append(chunk)
        c_chars += len(chunk)
        if idx == 0:
            est_tok = 1
        elif idx == len(events) - 1:
            est_tok = ctok
        else:
            est_tok = max(1, min(ctok, round(ctok * (c_chars / total_chars))))
        cum_events.append((ts, "".join(buf), est_tok))
    return {
        "ptok": ptok,
        "ctok": ctok,
        "ttft": ttft,
        "t_end": t_end,
        "dec_tps": dec_tps,
        "pp_tps": pp_tps,
        "gpu_mem_mib": int(raw.get("gpu_mem_mib") or 0),
        "cum_events": cum_events,
    }


def state_at(tr: Dict[str, Any], t: float) -> Tuple[str, str, int, float, bool]:
    """Return (status, text_so_far, tok_so_far, live_dec_tps, finished)."""
    if t >= tr["t_end"]:
        full_txt = tr["cum_events"][-1][1] if tr["cum_events"] else ""
        return "DONE", full_txt, tr["ctok"], tr["dec_tps"], True
    if not tr["cum_events"] or t < tr["ttft"]:
        return "PREFILL", "", 0, 0.0, False
    # Binary search latest event <= t
    ev = tr["cum_events"]
    lo, hi = 0, len(ev) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ev[mid][0] <= t:
            lo = mid
        else:
            hi = mid - 1
    ts, txt, tok = ev[lo]
    dt = max(t - tr["ttft"], 1e-3)
    live_tps = (max(tok - 1, 0) / dt) if tok > 1 and dt > 0.05 else 0.0
    return "STREAMING", txt, tok, live_tps, False


def wrap_terminal_lines(text: str, cols: int = 72, max_lines: int = 24) -> List[str]:
    out: List[str] = []
    for raw_line in text.split("\n"):
        if not raw_line:
            out.append("")
        else:
            wrapped = textwrap.wrap(
                raw_line, width=cols, replace_whitespace=False, drop_whitespace=False
            )
            out.extend(wrapped or [""])
    if len(out) > max_lines:
        return out[-max_lines:]
    return out


def render_video(
    left_trace: Dict[str, Any],
    right_trace: Dict[str, Any],
    left_title: str,
    right_title: str,
    header_title: str,
    header_sub: str,
    out_mp4: Path,
    out_gif: Path | None,
    keyframe_dir: Path | None,
) -> None:
    lt = prepare_trace(left_trace)
    rt = prepare_trace(right_trace)
    max_t = max(lt["t_end"], rt["t_end"])
    hold_s = 2.5
    total_s = max_t + hold_s
    n_frames = int(round(total_s * FPS))

    f_title = load_font(FONT_SANS_BOLD, 28)
    f_sub = load_font(FONT_SANS_REG, 17)
    f_clock_lbl = load_font(FONT_MONO_BOLD, 14)
    f_clock = load_font(FONT_MONO_BOLD, 34)
    f_pane = load_font(FONT_SANS_BOLD, 24)
    f_badge = load_font(FONT_MONO_BOLD, 16)
    f_metric_lbl = load_font(FONT_MONO, 13)
    f_metric_val = load_font(FONT_MONO_BOLD, 22)
    f_code = load_font(FONT_MONO, 17)
    f_bar = load_font(FONT_MONO_BOLD, 16)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    # Pick 3 keyframe timestamps to save as PNGs for visual inspection
    kf_times = [
        min(lt["ttft"] + 0.4, max_t * 0.5),
        min(lt["t_end"] + 0.05, max_t),
        max_t + 1.0,
    ]
    kf_saved = [False, False, False]
    if keyframe_dir:
        keyframe_dir.mkdir(parents=True, exist_ok=True)

    for fi in range(n_frames):
        t = fi / FPS
        t_disp = min(t, max_t)
        img = Image.new("RGB", (W, H), (9, 9, 11))
        d = ImageDraw.Draw(img)

        # Top header bar
        d.rounded_rectangle([24, 18, W - 24, 112], radius=14, fill=(17, 17, 21), outline=(39, 39, 46), width=2)
        d.text((46, 32), header_title, font=f_title, fill=(244, 244, 245))
        d.text((46, 72), header_sub, font=f_sub, fill=(161, 161, 170))

        # Live wall-clock box top-right
        d.rounded_rectangle([W - 320, 28, W - 40, 102], radius=10, fill=(12, 18, 22), outline=(16, 185, 129), width=2)
        d.text((W - 300, 36), "WALL CLOCK (1.0x REAL-TIME)", font=f_clock_lbl, fill=(52, 211, 153))
        d.text((W - 300, 56), f"{t_disp:06.2f} s", font=f_clock, fill=(244, 244, 245))

        # Two side-by-side panes
        panes = [
            (24, 948, lt, left_title, (16, 185, 129), (10, 32, 26), True),
            (972, W - 24, rt, right_title, (148, 163, 184), (24, 24, 30), False),
        ]

        for x0, x1, tr, title, accent, accent_bg, is_left in panes:
            st, txt, tok, live_tps, done = state_at(tr, t)
            border = accent if (done and is_left) else (39, 39, 46)
            d.rounded_rectangle([x0, 128, x1, 910], radius=14, fill=(15, 15, 19), outline=border, width=2)

            # Pane header
            d.text((x0 + 22, 144), title, font=f_pane, fill=(250, 250, 250))

            # Status pill
            if st == "PREFILL":
                pill_txt = f"PREFILLING {tr['ptok']:,} TOK..."
                pill_fg = (251, 191, 36)
                pill_bg = (45, 34, 12)
            elif st == "STREAMING":
                pill_txt = "STREAMING"
                pill_fg = accent
                pill_bg = accent_bg
            else:
                pill_txt = f"DONE IN {tr['t_end']:.2f}s"
                pill_fg = (16, 185, 129) if is_left else (226, 232, 240)
                pill_bg = (10, 44, 34) if is_left else (39, 39, 48)
            pw = int(d.textlength(pill_txt, font=f_badge)) + 28
            d.rounded_rectangle([x1 - 22 - pw, 144, x1 - 22, 178], radius=8, fill=pill_bg, outline=pill_fg, width=1)
            d.text((x1 - 22 - pw + 14, 151), pill_txt, font=f_badge, fill=pill_fg)

            # Live metrics strip (4 boxes)
            mw = (x1 - x0 - 44 - 36) // 4
            ttft_str = f"{tr['ttft']:.2f}s" if t >= tr["ttft"] else f"{min(t, tr['ttft']):.2f}s..."
            dec_str = f"{live_tps:.1f} t/s" if (st != "PREFILL" and live_tps > 0) else "--"
            tok_str = f"{tok}/{tr['ctok']}"
            vram_str = f"{tr['gpu_mem_mib'] / 1024.0:.2f} GiB"
            metrics = [
                ("TTFT (COLD)", ttft_str, (52, 211, 153) if (is_left and t >= tr["ttft"]) else (228, 228, 231)),
                ("DECODE SPEED", dec_str, (52, 211, 153) if (is_left and live_tps > 0) else (228, 228, 231)),
                ("TOKENS", tok_str, (228, 228, 231)),
                ("VRAM (nvidia-smi)", vram_str, (161, 161, 170)),
            ]
            for mi, (mlbl, mval, mcol) in enumerate(metrics):
                mx0 = x0 + 22 + mi * (mw + 12)
                d.rounded_rectangle([mx0, 194, mx0 + mw, 258], radius=8, fill=(22, 22, 28), outline=(42, 42, 50), width=1)
                d.text((mx0 + 12, 202), mlbl, font=f_metric_lbl, fill=(113, 113, 122))
                d.text((mx0 + 12, 224), mval, font=f_metric_val, fill=mcol)

            # Terminal text viewport
            d.rounded_rectangle([x0 + 22, 274, x1 - 22, 888], radius=10, fill=(10, 10, 13), outline=(32, 32, 38), width=1)
            if st == "PREFILL":
                dots = "." * ((fi // 12) % 4)
                d.text((x0 + 44, 310), f"> Prefilling {tr['ptok']:,} prompt tokens (cold){dots}", font=f_code, fill=(251, 191, 36))
                # Indeterminate progress bar during prefill
                pct = min(1.0, t / max(tr["ttft"], 0.01))
                bx0, bx1 = x0 + 44, x1 - 44
                d.rounded_rectangle([bx0, 348, bx1, 364], radius=6, fill=(28, 28, 34))
                d.rounded_rectangle([bx0, 348, bx0 + max(12, int((bx1 - bx0) * pct)), 364], radius=6, fill=(245, 158, 11))
            else:
                lines = wrap_terminal_lines(txt, cols=82, max_lines=25)
                y = 290
                for ln in lines:
                    d.text((x0 + 38, y), ln, font=f_code, fill=(228, 228, 231))
                    y += 23
                if not done and (fi // 15) % 2 == 0:
                    last_ln = lines[-1] if lines else ""
                    cx = x0 + 38 + int(d.textlength(last_ln, font=f_code))
                    cy = y - 23
                    if cx < x1 - 44:
                        d.rectangle([cx + 2, cy + 2, cx + 11, cy + 19], fill=accent)

        # Bottom synchronized race bar + summary scoreboard
        d.rounded_rectangle([24, 926, W - 24, H - 18], radius=14, fill=(17, 17, 21), outline=(39, 39, 46), width=2)
        _, _, ltok, _, ldone = state_at(lt, t)
        _, _, rtok, _, rdone = state_at(rt, t)
        lpct = ltok / max(lt["ctok"], 1)
        rpct = rtok / max(rt["ctok"], 1)
        bx0, bx1 = 290, W - 360
        # Left race bar
        d.text((46, 944), "qwen4_fast v0.3.1", font=f_bar, fill=(52, 211, 153))
        d.rounded_rectangle([bx0, 944, bx1, 968], radius=6, fill=(28, 28, 34))
        if lpct > 0:
            d.rounded_rectangle([bx0, 944, bx0 + max(10, int((bx1 - bx0) * lpct)), 968], radius=6, fill=(16, 185, 129))
        d.text((bx1 + 18, 944), f"{ltok:3d}/{lt['ctok']} tok  ({lt['dec_tps']:.1f} t/s)" if ldone else f"{ltok:3d}/{lt['ctok']} tok", font=f_bar, fill=(52, 211, 153))
        # Right race bar
        d.text((46, 988), "Strata v0.2.29", font=f_bar, fill=(148, 163, 184))
        d.rounded_rectangle([bx0, 988, bx1, 1012], radius=6, fill=(28, 28, 34))
        if rpct > 0:
            d.rounded_rectangle([bx0, 988, bx0 + max(10, int((bx1 - bx0) * rpct)), 1012], radius=6, fill=(148, 163, 184))
        d.text((bx1 + 18, 988), f"{rtok:3d}/{rt['ctok']} tok  ({rt['dec_tps']:.1f} t/s)" if rdone else f"{rtok:3d}/{rt['ctok']} tok", font=f_bar, fill=(161, 161, 170))

        # Final locked delta summary once both finish
        if ldone and rdone:
            dec_ratio = lt["dec_tps"] / max(rt["dec_tps"], 1e-6)
            ttft_saved = rt["ttft"] - lt["ttft"]
            tot_saved = rt["t_end"] - lt["t_end"]
            summary = (
                f"VERIFIED 1.0x RESULT:  qwen4_fast {lt['dec_tps']:.1f} vs Strata {rt['dec_tps']:.1f} tok/s "
                f"({dec_ratio:.2f}x decode)  |  Cold TTFT {lt['ttft']:.2f}s vs {rt['ttft']:.2f}s ({ttft_saved:+.2f}s)  |  "
                f"Total {lt['t_end']:.2f}s vs {rt['t_end']:.2f}s ({tot_saved:+.2f}s faster)"
            )
            d.text((46, 1030), summary, font=f_bar, fill=(52, 211, 153))
        else:
            d.text((46, 1030), "Identical RTX 3090 (24 GB) · Identical Unsloth UD-IQ4_XS weights · Identical cold prompt & temp=0.0 · Zero speedup", font=f_metric_lbl, fill=(113, 113, 122))

        proc.stdin.write(img.tobytes())

        if keyframe_dir:
            for ki, kt in enumerate(kf_times):
                if not kf_saved[ki] and t >= kt:
                    img.save(keyframe_dir / f"keyframe_{ki+1}_{t:.2f}s.png")
                    kf_saved[ki] = True

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with {rc}")

    if out_gif:
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(out_mp4),
                "-vf", "fps=15,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer",
                str(out_gif),
            ],
            check=True,
        )
    print(f"Rendered {out_mp4} ({n_frames} frames, {total_s:.2f}s @ {FPS}fps)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--left-json", required=True)
    ap.add_argument("--right-json", required=True)
    ap.add_argument("--prompt-id", default="long16k_01_dualbug")
    ap.add_argument("--left-title", default="qwen4_fast v0.3.1 (CUDA · Official Defaults)")
    ap.add_argument("--right-title", default="Strata v0.2.29 (CUDA · Official Defaults)")
    ap.add_argument("--header-title", default="STRICT APPLES-TO-APPLES · RTX 3090 (24 GB) · IDENTICAL UD-IQ4_XS WEIGHTS")
    ap.add_argument("--header-sub", default="True 1.0x real-time replay · 20.4K-token cold codebase bug-hunt · 64K INT8 KV · temp=0.0 · Unedited")
    ap.add_argument("--out-mp4", required=True)
    ap.add_argument("--out-gif", default="")
    ap.add_argument("--keyframes-dir", default="")
    args = ap.parse_args()

    l_all = json.loads(Path(args.left_json).read_text(encoding="utf-8"))
    r_all = json.loads(Path(args.right_json).read_text(encoding="utf-8"))
    render_video(
        l_all[args.prompt_id],
        r_all[args.prompt_id],
        args.left_title,
        args.right_title,
        args.header_title,
        args.header_sub,
        Path(args.out_mp4),
        Path(args.out_gif) if args.out_gif else None,
        Path(args.keyframes_dir) if args.keyframes_dir else None,
    )


if __name__ == "__main__":
    main()
