#!/usr/bin/env python3
"""Check exact visual prefix reuse and greedy token parity over engine stdin.

Usage: python3 tests/check_iq_vision_prefix.py [--pf-chunk 4096|8192]
       [--prefix-cache-slots N] ENGINE --model ... --mmproj ... --dflash ...
       [other engine args...]

Use a context of at least 2 * pf_chunk + 64. Test options precede ENGINE.
The test sets the engine's chunk, cache, stdin and temperature flags.
"""
import argparse
import base64
import subprocess

from check_prefix_cache import counts, make_prompt

PAD = 248056
SIDE = 128
GRID = SIDE // 32
CELLS = GRID ** 2
MAX_NEW = 16


def frame(rgb):
    return base64.b64encode(bytes(rgb) * SIDE ** 2).decode()


def make_cases(chunk):
    red, blue = frame((255, 0, 0)), frame((0, 0, 255))
    end = 2 * chunk
    first = end - CELLS // 2  # The deeper checkpoint bisects the image.
    text = make_prompt(end + 32)
    ids = text[:first] + [PAD] * CELLS + text[first + CELLS:]

    early = chunk - CELLS // 2  # This image crosses the first chunk boundary.
    other = make_prompt(end + 32, tail_seed=2)
    early_ids = other[:early] + [PAD] * CELLS + other[early + CELLS:]
    # (name, ids, p0, frames, expected reuse with the cache on)
    return [
        ("text-only checkpoint", text[:chunk + 32], 0, [], 0),
        ("red first", ids, first, [red], chunk),
        ("red repeat across mid-image checkpoint", ids, first, [red], end),
        ("blue switch", ids, first, [blue], chunk),
        ("video red/blue", ids, first, [red, blue], chunk),
        ("video second frame changed", ids, first, [red, red], chunk),
        ("same video with changed p0", ids, first + 1, [red, red], chunk),
        ("same pad tokens without frames", ids, 0, [], chunk),
        ("red after unspliced pads", ids, first, [red], chunk),
        ("image removed", text, 0, [], chunk),
        ("early span red first", early_ids, early, [red], 0),
        ("early span red repeat", early_ids, early, [red], end),
        ("early span blue switch", early_ids, early, [blue], 0),
    ]


def run(args, cases, mode, chunk, slots):
    lines = []
    for _, ids, p0, frames, _ in cases:
        if frames:
            cmd = "IMG2" if len(frames) == 2 else "IMG"
            lines.append(f"{cmd} {SIDE} {SIDE} {PAD} {GRID} {GRID} {p0} " + " ".join(frames))
        lines.append(f"GEN {mode} {MAX_NEW} - " + ",".join(map(str, ids)))
    cache_flags = ["--prefix-cache-slots", str(slots)] if slots else ["--no-prefix-cache"]
    result = subprocess.run([*args, "--serve-stdin", "--temp", "0", "--pf-chunk",
                             str(chunk), *cache_flags],
                            input="\n".join(lines + ["QUIT", ""]), text=True,
                            capture_output=True, timeout=1200)
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:])
    output = result.stdout.splitlines()
    assert output.count("READY") == 1, result.stdout[-500:]
    streams, tokens = [], []
    for line in output[output.index("READY") + 1:]:
        assert not line.startswith("ERR "), line
        if line.startswith("T "):
            tokens.extend(map(int, line[2:].split(",")))
        elif line.startswith("DONE "):
            assert len(tokens) == int(line.split()[1]) and 1 <= len(tokens) <= MAX_NEW, line
            streams.append(tokens)
            tokens = []
    assert len(streams) == len(cases) and not tokens, result.stdout[-500:]
    assert result.stderr.count("[vis] prefill groups=") == sum(bool(c[3]) for c in cases), (
        mode, slots, "missing vision splice"
    )
    expected = [(n, len(ids) - n) for _, ids, _, _, n in cases] if slots else []
    actual = counts(result.stderr)
    assert len(actual) == len(expected), (mode, slots, actual, expected)
    for case, measured, want in zip(cases, actual, expected):
        assert measured == want, (mode, case[0], measured, want)
    print(f"{mode} cache_slots={slots} reused/prefilled={actual}", flush=True)
    return streams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pf-chunk", type=int, choices=(4096, 8192), default=4096)
    parser.add_argument("--prefix-cache-slots", type=int, choices=range(2, 33), default=2,
                        metavar="N", help="2 to 32 slots (default 2)")
    parser.add_argument("engine")
    parser.add_argument("engine_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    for flag in ("--mmproj", "--dflash"):
        if flag not in args.engine_args:
            parser.error(f"{flag} is required to exercise the visual and speculative paths")

    cases = make_cases(args.pf_chunk)
    engine = [args.engine, *args.engine_args]
    reference = run(engine, cases, "nospec", args.pf_chunk, 0)
    for mode in ("nospec", "dflash2", "hybrid"):
        actual = run(engine, cases, mode, args.pf_chunk, args.prefix_cache_slots)
        for case, want, got in zip(cases, reference, actual):
            assert got == want, (mode, case[0], want, got)
    print("PASS")


if __name__ == "__main__":
    main()
