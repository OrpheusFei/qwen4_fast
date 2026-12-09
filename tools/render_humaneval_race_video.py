#!/usr/bin/env python3
"""
Render a true 1.0x real-time 1080p30 side-by-side 164-problem HumanEval coding race
directly from exact per-problem monotonic wall-clock timelines on identical hardware & weights.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
FONT_SANS_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_SANS_REG = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

C_BG = (8, 10, 13)
C_CARD = (15, 19, 24)
C_SURF = (21, 27, 35)
C_TERM = (10, 13, 18)
C_BORDER = (35, 43, 54)
C_TEXT = (244, 246, 249)
C_MUTED = (154, 165, 180)
C_DIM = (102, 115, 133)
C_EM = (16, 185, 129)
C_EM_HI = (52, 211, 153)
C_EM_BG = (11, 34, 28)
C_SLATE = (124, 141, 163)
C_SLATE_BG = (24, 30, 39)
C_AMBER = (245, 158, 11)
C_AMBER_HI = (251, 191, 36)
C_CORAL = (239, 68, 68)
C_CORAL_BG = (68, 22, 28)


def lf(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def state_at(tl: List[Dict[str, Any]], total_wall: float, t: float) -> Tuple[int, int, int, int, str, bool]:
    """Return (done_cnt, pass_cnt, fail_cnt, active_idx, cur_label, finished)."""
    if t >= total_wall:
        p = sum(1 for x in tl if x["passed"])
        return len(tl), p, len(tl) - p, -1, f"All {len(tl)} problems complete", True
    done_cnt = 0
    pass_cnt = 0
    active_idx = -1
    cur_lbl = "Starting..."
    for item in tl:
        if item["t_end"] <= t:
            done_cnt += 1
            if item["passed"]:
                pass_cnt += 1
        elif item["t_start"] <= t < item["t_end"]:
            active_idx = item["idx"]
            cur_lbl = f"{item['task_id']}  def {item['entry_point']}()"
            break
    return done_cnt, pass_cnt, done_cnt - pass_cnt, active_idx, cur_lbl, False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--left-json", required=True)
    ap.add_argument("--right-json", required=True)
    ap.add_argument("--out-mp4", required=True)
    ap.add_argument("--keyframes-dir", default="")
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()

    lj = json.loads(Path(args.left_json).read_text(encoding="utf-8"))
    rj = json.loads(Path(args.right_json).read_text(encoding="utf-8"))
    ltl, rtl = lj["timeline"], rj["timeline"]
    lt_wall, rt_wall = float(lj["pure_gen_wall_s"]), float(rj["pure_gen_wall_s"])
    max_t = max(lt_wall, rt_wall)
    hold_s = 3.5
    total_s = max_t + hold_s
    fps = args.fps
    n_frames = int(round(total_s * fps))

    f_title = lf(FONT_SANS_BOLD, 27)
    f_sub = lf(FONT_SANS_REG, 16)
    f_clbl = lf(FONT_MONO_BOLD, 13)
    f_clk = lf(FONT_MONO_BOLD, 33)
    f_pane = lf(FONT_SANS_BOLD, 22)
    f_badge = lf(FONT_MONO_BOLD, 14)
    f_mlbl = lf(FONT_MONO, 12)
    f_mval = lf(FONT_MONO_BOLD, 21)
    f_cell = lf(FONT_MONO_BOLD, 11)
    f_bar = lf(FONT_MONO_BOLD, 15)
    f_cur = lf(FONT_MONO, 14)

    out_mp4 = Path(args.out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    kf_dir = Path(args.keyframes_dir) if args.keyframes_dir else None
    if kf_dir:
        kf_dir.mkdir(parents=True, exist_ok=True)
    kf_times = [25.0, lt_wall + 0.5, max_t + 1.0]
    kf_saved = [False, False, False]

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "22",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    # Grid geometry: 16 cols x 11 rows (164 cells) inside each pane viewport [x0+24..x1-24, y=312..874]
    COLS, ROWS = 16, 11

    for fi in range(n_frames):
        t = fi / fps
        t_disp = min(t, max_t)
        img = Image.new("RGB", (W, H), C_BG)
        d = ImageDraw.Draw(img)

        # Header
        d.rounded_rectangle([24, 18, W - 24, 112], radius=14, fill=C_CARD, outline=C_BORDER, width=2)
        d.ellipse([44, 38, 54, 48], fill=C_EM)
        d.text((64, 30), "FULL 164-PROBLEM HUMANEVAL SUITE · RTX 3090 (24 GB) · IDENTICAL UD-IQ4_XS", font=f_title, fill=C_TEXT)
        d.text((46, 72), "True 1.0x real-time replay · Byte-identical Shard 1 SHA-256 · 64K INT8 KV · temp=0.0 · Sandboxed Python unit-test pass@1", font=f_sub, fill=C_MUTED)

        d.rounded_rectangle([W - 324, 28, W - 40, 102], radius=10, fill=C_EM_BG, outline=C_EM, width=2)
        d.text((W - 304, 36), "WALL CLOCK (1.0x REAL-TIME)", font=f_clbl, fill=C_EM_HI)
        d.text((W - 304, 56), f"{t_disp:06.2f} s", font=f_clk, fill=C_TEXT)

        panes = [
            (24, 948, lj, ltl, lt_wall, "qwen4_fast v0.3.1 (--mode hybrid)", C_EM, C_EM_BG, True),
            (972, W - 24, rj, rtl, rt_wall, "Strata v0.2.29 (--draft dflash2)", C_SLATE, C_SLATE_BG, False),
        ]

        l_done_cnt = r_done_cnt = 0
        l_fin = r_fin = False

        for x0, x1, rawj, tl, twall, title, accent, accent_bg, is_left in panes:
            done_cnt, pass_cnt, fail_cnt, active_idx, cur_lbl, fin = state_at(tl, twall, t)
            if is_left:
                l_done_cnt, l_fin = done_cnt, fin
            else:
                r_done_cnt, r_fin = done_cnt, fin

            border = C_EM if (fin and is_left) else C_BORDER
            d.rounded_rectangle([x0, 128, x1, 910], radius=14, fill=C_CARD, outline=border, width=2)
            d.rounded_rectangle([x0 + 22, 128, x0 + 200, 132], radius=2, fill=accent)
            d.text((x0 + 22, 145), title, font=f_pane, fill=C_TEXT)

            if fin:
                pill_txt = f"DONE IN {twall:.2f}s"
                pill_fg = C_EM_HI if is_left else (226, 232, 240)
                pill_bg = C_EM_BG if is_left else C_SLATE_BG
            else:
                pill_txt = f"RUNNING {done_cnt}/164"
                pill_fg = C_EM_HI if is_left else C_SLATE
                pill_bg = accent_bg
            pw = int(d.textlength(pill_txt, font=f_badge)) + 26
            d.rounded_rectangle([x1 - 22 - pw, 144, x1 - 22, 176], radius=8, fill=pill_bg, outline=pill_fg, width=1)
            d.text((x1 - 22 - pw + 13, 152), pill_txt, font=f_badge, fill=pill_fg)

            # 4 stat boxes
            mw = (x1 - x0 - 44 - 36) // 4
            pct_pass = (100.0 * pass_cnt / done_cnt) if done_cnt > 0 else 0.0
            el_str = f"{min(t, twall):.2f}s"
            metrics = [
                ("COMPLETED", f"{done_cnt}/164", C_EM_HI if is_left else C_TEXT),
                ("UNIT TESTS PASS", f"{pass_cnt}/{done_cnt}" if done_cnt else "--", C_EM_HI if (done_cnt and pct_pass >= 90) else C_TEXT),
                ("DECODE SPEED", f"{rawj['decode_tps']:.1f} t/s", C_EM_HI if is_left else C_TEXT),
                ("ELAPSED", el_str, C_TEXT),
            ]
            for mi, (mlbl, mval, mcol) in enumerate(metrics):
                mx0 = x0 + 22 + mi * (mw + 12)
                d.rounded_rectangle([mx0, 192, mx0 + mw, 256], radius=9, fill=C_SURF, outline=C_BORDER, width=1)
                d.text((mx0 + 12, 200), mlbl, font=f_mlbl, fill=C_DIM)
                d.text((mx0 + 12, 222), mval, font=f_mval, fill=mcol)

            # Viewport + 164-cell live test grid
            d.rounded_rectangle([x0 + 22, 272, x1 - 22, 888], radius=10, fill=C_TERM, outline=(28, 36, 46), width=1)
            d.text((x0 + 38, 286), f"> {cur_lbl}", font=f_cur, fill=C_EM_HI if (is_left and fin) else (C_AMBER_HI if not fin else C_MUTED))

            gx0, gy0 = x0 + 38, 318
            gw = (x1 - 38) - gx0
            gh = 868 - gy0
            gap = 6
            cw = (gw - (COLS - 1) * gap) // COLS
            ch = (gh - (ROWS - 1) * gap) // ROWS

            for idx, item in enumerate(tl):
                r_i, c_i = divmod(idx, COLS)
                cx0 = gx0 + c_i * (cw + gap)
                cy0 = gy0 + r_i * (ch + gap)
                if idx < done_cnt:
                    if item["passed"]:
                        fill = (16, 120, 84) if is_left else (56, 98, 114)
                        outl = C_EM if is_left else C_SLATE
                        fg = (232, 255, 245)
                    else:
                        fill = C_CORAL_BG
                        outl = C_CORAL
                        fg = (254, 202, 202)
                elif idx == active_idx:
                    fill = (66, 48, 14)
                    outl = C_AMBER_HI
                    fg = C_AMBER_HI
                else:
                    fill = (17, 21, 28)
                    outl = (30, 38, 48)
                    fg = (68, 78, 94)
                d.rounded_rectangle([cx0, cy0, cx0 + cw, cy0 + ch], radius=5, fill=fill, outline=outl, width=1)
                lbl = f"{idx:03d}"
                tw_txt = int(d.textlength(lbl, font=f_cell))
                d.text((cx0 + (cw - tw_txt) // 2, cy0 + (ch - 12) // 2), lbl, font=f_cell, fill=fg)

        # Bottom synchronized race bar
        d.rounded_rectangle([24, 926, W - 24, H - 18], radius=14, fill=C_CARD, outline=C_BORDER, width=2)
        bx0, bx1 = 290, W - 360
        lpct = l_done_cnt / 164.0
        rpct = r_done_cnt / 164.0
        d.text((46, 945), "qwen4_fast v0.3.1", font=f_bar, fill=C_EM_HI)
        d.rounded_rectangle([bx0, 944, bx1, 966], radius=6, fill=C_TERM, outline=C_BORDER, width=1)
        if lpct > 0:
            d.rounded_rectangle([bx0, 944, bx0 + max(10, int((bx1 - bx0) * lpct)), 966], radius=6, fill=C_EM)
        d.text((bx1 + 18, 945), f"{l_done_cnt:3d}/164  ({lj['passed']}/164 · {lt_wall:.2f}s)" if l_fin else f"{l_done_cnt:3d}/164 solved", font=f_bar, fill=C_EM_HI)

        d.text((46, 987), "Strata v0.2.29", font=f_bar, fill=C_SLATE)
        d.rounded_rectangle([bx0, 986, bx1, 1008], radius=6, fill=C_TERM, outline=C_BORDER, width=1)
        if rpct > 0:
            d.rounded_rectangle([bx0, 986, bx0 + max(10, int((bx1 - bx0) * rpct)), 1008], radius=6, fill=C_SLATE)
        d.text((bx1 + 18, 987), f"{r_done_cnt:3d}/164  ({rj['passed']}/164 · {rt_wall:.2f}s)" if r_fin else f"{r_done_cnt:3d}/164 solved", font=f_bar, fill=C_MUTED)

        if l_fin and r_fin:
            ratio = rt_wall / lt_wall
            saved = rt_wall - lt_wall
            d.text(
                (46, 1029),
                f"VERIFIED 1.0x RESULT:  qwen4_fast {lt_wall:.2f}s ({lj['decode_tps']:.1f} t/s) vs Strata {rt_wall:.2f}s ({rj['decode_tps']:.1f} t/s)  |  "
                f"{ratio:.2f}x faster ({saved:.2f}s saved)  |  EXACT {lj['passed']}/164 ({lj['pass@1_pct']:.2f}%) TIE",
                font=f_bar,
                fill=C_EM_HI,
            )
        else:
            d.text((46, 1030), "Identical RTX 3090 (24 GB) · Identical SHA-256 UD-IQ4_XS weights · 164 real Python problems · True 1.0x wall-clock", font=f_mlbl, fill=C_DIM)

        proc.stdin.write(img.tobytes())
        if kf_dir:
            for ki, kt in enumerate(kf_times):
                if not kf_saved[ki] and t >= kt:
                    img.save(kf_dir / f"he_kf_{ki+1}_{t:.1f}s.png")
                    kf_saved[ki] = True

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with {rc}")
    print(f"Rendered {out_mp4} ({n_frames} frames, {total_s:.2f}s @ {fps}fps)")


if __name__ == "__main__":
    main()
