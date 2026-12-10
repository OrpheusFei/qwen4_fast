#!/usr/bin/env python3
"""
Zero-Leakage On-Policy Corpus Generator for DFlash2-Pro Self-Distillation.

Streams diverse, clean public HuggingFace prompts across 6 real-world categories
(code gen, technical prose/chat, JSON/tool-calling, code edit/refactor, 2K-4.5K
long-context multi-file/multi-doc Q&A, multi-turn chat), enforces strict 6-gram
decontamination against bench_a2a_strata.py and eval_engine.py, and generates
100% on-policy Qwen4-35B-A3B completions via `qwen4_fast --serve-stdin`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from serve import LightweightQwen4Tokenizer  # noqa: E402


# ---------------------------------------------------------------------------
# Strict 6-Gram Zero-Leakage Guard (against bench_a2a_strata + eval_engine)
# ---------------------------------------------------------------------------
def _word_ngrams(text: str, n: int = 6) -> Set[Tuple[str, ...]]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def build_forbidden_ngrams() -> Tuple[Set[Tuple[str, ...]], Set[str]]:
    ngrams: Set[Tuple[str, ...]] = set()
    banned_substrings = {
        "pipelinestage",
        "tenantratelimiter",
        "tokenbucket",
        "stage042overflowerror",
        "stage088overflowerror",
        "bplus_search",
        "humaneval",
    }
    try:
        from bench_a2a_strata import build_16_prompts
        for item in build_16_prompts():
            ngrams |= _word_ngrams(item["prompt"], 6)
    except Exception:
        pass
    eval_path = Path(__file__).resolve().parent / "eval_engine.py"
    if eval_path.exists():
        ngrams |= _word_ngrams(eval_path.read_text(errors="ignore"), 6)
    return ngrams, banned_substrings


def is_clean_prompt(text: str, banned_ngrams: Set[Tuple[str, ...]], banned_subs: Set[str]) -> bool:
    low = text.lower()
    for sub in banned_subs:
        if sub in low:
            return False
    if banned_ngrams and (_word_ngrams(text, 6) & banned_ngrams):
        return False
    return True


# ---------------------------------------------------------------------------
# Streaming Public HuggingFace Prompt Collectors
# ---------------------------------------------------------------------------
def _stream_hf(dataset_name: str, split: str = "train", name: Optional[str] = None, limit: int = 2000):
    from datasets import load_dataset
    kwargs: Dict[str, Any] = {"split": split, "streaming": True}
    if name:
        kwargs["name"] = name
    ds = load_dataset(dataset_name, **kwargs)
    for i, row in enumerate(ds):
        if i >= limit:
            break
        yield row


def collect_code_prompts(n_target: int, banned_ng: Set, banned_sub: Set, rng: random.Random) -> Tuple[List[Dict], List[str]]:
    """Returns (code_gen_prompts, raw_code_snippets_for_edits_and_longctx)."""
    prompts: List[Dict] = []
    code_snippets: List[str] = []
    seen_h: Set[str] = set()

    sources = [
        ("m-a-p/CodeFeedback-Filtered-Instruction", "train", None, "query", "answer"),
        ("ise-uiuc/Magicoder-OSS-Instruct-75K", "train", None, "problem", "solution"),
        ("iamtarun/python_code_instructions_18k_alpaca", "train", None, "instruction", "output"),
    ]
    for ds_name, split, cfg, q_col, a_col in sources:
        if len(prompts) >= n_target and len(code_snippets) >= 900:
            break
        try:
            print(f"[corpus] Streaming {ds_name}...", flush=True)
            for row in _stream_hf(ds_name, split=split, name=cfg, limit=2500):
                q = str(row.get(q_col) or "").strip()
                a = str(row.get(a_col) or "").strip()
                if len(q) < 40 or len(q) > 2200:
                    continue
                if not is_clean_prompt(q, banned_ng, banned_sub):
                    continue
                h = hashlib.sha1(q[:200].encode("utf-8", errors="ignore")).hexdigest()
                if h in seen_h:
                    continue
                seen_h.add(h)
                if len(prompts) < n_target:
                    prompts.append({
                        "category": "code",
                        "messages": [{"role": "user", "content": q}],
                        "max_new": 512,
                    })
                elif len(code_snippets) < 900 and "```" in a and 350 <= len(a) <= 2800:
                    if is_clean_prompt(a, banned_ng, banned_sub):
                        # Extract first fenced code block
                        m = re.search(r"```[a-zA-Z0-9_+#-]*\n(.*?)```", a, flags=re.S)
                        if m:
                            blk = m.group(1).strip()
                            if 250 <= len(blk) <= 2200:
                                code_snippets.append(blk)
        except Exception as e:
            print(f"[corpus] Warn: failed streaming {ds_name}: {e}", flush=True)

    rng.shuffle(prompts)
    rng.shuffle(code_snippets)
    print(f"[corpus] Collected {len(prompts)} code prompts + {len(code_snippets)} clean code snippets", flush=True)
    return prompts[:n_target], code_snippets


def collect_prose_and_multiturn(
    n_prose: int, n_multi: int, banned_ng: Set, banned_sub: Set, rng: random.Random
) -> Tuple[List[Dict], List[Dict], List[str]]:
    prose: List[Dict] = []
    multi: List[Dict] = []
    passages: List[str] = []
    seen_h: Set[str] = set()

    try:
        print("[corpus] Streaming HuggingFaceH4/ultrachat_200k...", flush=True)
        for row in _stream_hf("HuggingFaceH4/ultrachat_200k", split="train_sft", limit=3500):
            msgs = row.get("messages") or []
            if not msgs or msgs[0].get("role") != "user":
                continue
            q0 = str(msgs[0].get("content") or "").strip()
            if len(q0) < 35 or len(q0) > 2000 or not is_clean_prompt(q0, banned_ng, banned_sub):
                continue
            h = hashlib.sha1(q0[:200].encode("utf-8", errors="ignore")).hexdigest()
            if h in seen_h:
                continue
            seen_h.add(h)

            if len(multi) < n_multi and len(msgs) >= 3 and msgs[1].get("role") == "assistant" and msgs[2].get("role") == "user":
                a0 = str(msgs[1].get("content") or "").strip()
                q1 = str(msgs[2].get("content") or "").strip()
                if 80 <= len(a0) <= 1800 and 20 <= len(q1) <= 1000:
                    if is_clean_prompt(a0 + " " + q1, banned_ng, banned_sub):
                        multi.append({
                            "category": "multiturn",
                            "messages": [
                                {"role": "user", "content": q0},
                                {"role": "assistant", "content": a0},
                                {"role": "user", "content": q1},
                            ],
                            "max_new": 448,
                        })
                        continue
            if len(prose) < int(n_prose * 0.72):
                prose.append({
                    "category": "prose",
                    "messages": [{"role": "user", "content": q0}],
                    "max_new": 512,
                })
            elif len(passages) < 600 and len(msgs) >= 2:
                a0 = str(msgs[1].get("content") or "").strip()
                if 500 <= len(a0) <= 2200 and is_clean_prompt(a0, banned_ng, banned_sub):
                    passages.append(a0)
    except Exception as e:
        print(f"[corpus] Warn: ultrachat failed: {e}", flush=True)

    # Supplement with technical/reasoning prompts from Open-Orca/SlimOrca or HuggingFaceTB/smoltalk
    for ds_name, split, cfg in [
        ("HuggingFaceTB/smoltalk", "train", "everyday-conversations"),
        ("Open-Orca/SlimOrca", "train", None),
    ]:
        if len(prose) >= n_prose:
            break
        try:
            print(f"[corpus] Streaming {ds_name} ({cfg or split})...", flush=True)
            for row in _stream_hf(ds_name, split=split, name=cfg, limit=2000):
                if len(prose) >= n_prose:
                    break
                q = ""
                if "messages" in row and row["messages"]:
                    for m in row["messages"]:
                        if m.get("role") == "user":
                            q = str(m.get("content") or "").strip()
                            break
                elif "conversations" in row and row["conversations"]:
                    for m in row["conversations"]:
                        if m.get("from") in ("human", "user"):
                            q = str(m.get("value") or "").strip()
                            break
                if len(q) < 40 or len(q) > 2000 or not is_clean_prompt(q, banned_ng, banned_sub):
                    continue
                h = hashlib.sha1(q[:200].encode("utf-8", errors="ignore")).hexdigest()
                if h in seen_h:
                    continue
                seen_h.add(h)
                prose.append({
                    "category": "prose",
                    "messages": [{"role": "user", "content": q}],
                    "max_new": 512,
                })
        except Exception as e:
            print(f"[corpus] Warn: {ds_name} failed: {e}", flush=True)

    rng.shuffle(prose)
    rng.shuffle(multi)
    print(f"[corpus] Collected {len(prose)} prose, {len(multi)} multiturn, {len(passages)} passages", flush=True)
    return prose[:n_prose], multi[:n_multi], passages


def collect_json_tool_prompts(
    n_target: int, passages: List[str], banned_ng: Set, banned_sub: Set, rng: random.Random
) -> List[Dict]:
    prompts: List[Dict] = []
    seen_h: Set[str] = set()

    # 1) Try public function-calling / JSON datasets first
    fc_sources = [
        ("NousResearch/hermes-function-calling-v1", "train", "func_calling_singleturn"),
        ("Salesforce/xlam-function-calling-60k", "train", None),
        ("glaiveai/glaive-function-calling-v2", "train", None),
    ]
    for ds_name, split, cfg in fc_sources:
        if len(prompts) >= int(n_target * 0.65):
            break
        try:
            print(f"[corpus] Streaming {ds_name}...", flush=True)
            for row in _stream_hf(ds_name, split=split, name=cfg, limit=1200):
                if len(prompts) >= int(n_target * 0.65):
                    break
                sys_msg = ""
                usr_msg = ""
                if "conversations" in row and row["conversations"]:
                    for c in row["conversations"]:
                        fr = c.get("from")
                        val = str(c.get("value") or "").strip()
                        if fr == "system" and not sys_msg:
                            sys_msg = val
                        elif fr in ("human", "user") and not usr_msg:
                            usr_msg = val
                elif "query" in row and "tools" in row:
                    usr_msg = (
                        f"Available tools (JSON schema):\n{row['tools']}\n\n"
                        f"User request: {row['query']}\n"
                        f"Respond with a valid JSON object specifying the tool call(s) and arguments."
                    )
                elif "system" in row and "chat" in row:
                    sys_msg = str(row["system"] or "").strip()
                    m = re.search(r"USER:\s*(.*?)(?:\nASSISTANT:|$)", str(row["chat"] or ""), flags=re.S)
                    if m:
                        usr_msg = m.group(1).strip()
                full = (sys_msg + "\n" + usr_msg).strip()
                if len(usr_msg) < 25 or len(full) > 2600 or not is_clean_prompt(full, banned_ng, banned_sub):
                    continue
                h = hashlib.sha1(usr_msg[:200].encode("utf-8", errors="ignore")).hexdigest()
                if h in seen_h:
                    continue
                seen_h.add(h)
                msgs = []
                if sys_msg:
                    msgs.append({"role": "system", "content": sys_msg[:1400]})
                msgs.append({"role": "user", "content": usr_msg})
                prompts.append({"category": "json", "messages": msgs, "max_new": 384})
        except Exception as e:
            print(f"[corpus] Warn: {ds_name} failed: {e}", flush=True)

    # 2) Clean structured JSON extraction / schema transformation tasks from real passages
    json_templates = [
        (
            "Extract the key facts from the text below into a single valid JSON object with keys "
            "`title` (string), `summary` (string, <= 2 sentences), `topics` (list of strings), "
            "`entities` (list of objects with `name` and `type`), and `action_items` (list of strings). "
            "Output JSON only, no markdown fences.\n\nText:\n{passage}"
        ),
        (
            "Convert the technical notes below into a strict JSON array of objects, each with fields "
            "`id` (int), `claim` (string), `category` (string), `confidence` ('high'|'medium'|'low'), "
            "and `keywords` (list of 2-4 strings). Output raw valid JSON only.\n\nNotes:\n{passage}"
        ),
        (
            "Analyze the passage below and return a JSON document matching this schema:\n"
            "{{\"domain\": str, \"complexity\": \"basic\"|\"intermediate\"|\"advanced\", "
            "\"key_points\": [{{\"heading\": str, \"detail\": str}}], \"open_questions\": [str]}}\n"
            "Return only valid JSON.\n\nPassage:\n{passage}"
        ),
    ]
    for i, p in enumerate(passages):
        if len(prompts) >= n_target:
            break
        tpl = json_templates[i % len(json_templates)]
        prompts.append({
            "category": "json",
            "messages": [{"role": "user", "content": tpl.format(passage=p[:1800])}],
            "max_new": 384,
        })

    rng.shuffle(prompts)
    print(f"[corpus] Collected {len(prompts)} JSON/tool prompts", flush=True)
    return prompts[:n_target]


def build_code_edit_prompts(n_target: int, code_snippets: List[str], rng: random.Random) -> List[Dict]:
    edit_instructions = [
        "Refactor the code below to improve readability, add clear input validation and edge-case checks, and preserve the exact public behavior. Return the complete updated code.",
        "Add comprehensive type annotations, docstrings, and defensive error handling to the code below without changing its core algorithm. Output the full revised implementation.",
        "Optimize the code below for better time/memory efficiency and cleaner structure while keeping the same API. Provide the complete refactored code and briefly summarize the changes.",
        "Review the code below, fix any subtle edge cases or potential bugs, and add a small unit test suite verifying normal and boundary inputs. Output the complete updated code.",
        "Extend the code below with optional logging/metrics counters and graceful timeout or error recovery while keeping backward compatibility. Return the full updated code.",
    ]
    prompts: List[Dict] = []
    for i, snip in enumerate(code_snippets[:n_target]):
        instr = edit_instructions[i % len(edit_instructions)]
        prompts.append({
            "category": "edit",
            "messages": [{"role": "user", "content": f"{instr}\n\n```\n{snip}\n```"}],
            "max_new": 512,
        })
    rng.shuffle(prompts)
    print(f"[corpus] Built {len(prompts)} code-edit prompts", flush=True)
    return prompts


def build_long_context_prompts(
    n_target: int, code_snippets: List[str], passages: List[str], rng: random.Random
) -> List[Dict]:
    """Build realistic 2K-4.5K token multi-file code & multi-document analysis prompts (100% distinct from benchmarks)."""
    prompts: List[Dict] = []
    code_pool = code_snippets[260:] if len(code_snippets) > 320 else code_snippets
    doc_pool = passages[150:] if len(passages) > 220 else passages

    for i in range(n_target):
        use_code = (i % 2 == 0) and len(code_pool) >= 8
        if use_code:
            k = rng.randint(5, 9)
            chosen = rng.sample(code_pool, min(k, len(code_pool)))
            files = []
            for j, blk in enumerate(chosen):
                files.append(f"=== FILE src/mod_{j+1:02d}.txt ===\n{blk}\n")
            ctx = "\n".join(files)[:13500]
            target_idx = rng.randint(1, len(chosen))
            q_variants = [
                f"You are given {len(chosen)} source files above. Focus on `src/mod_{target_idx:02d}.txt`: explain its inputs, outputs, and time complexity, identify one edge case it could mishandle, and write a clean patched version of that file.",
                f"Review all {len(chosen)} files above. Produce a concise module-by-module inventory (file name, main responsibility, external dependencies), then suggest two concrete refactors for `src/mod_{target_idx:02d}.txt` with updated code.",
                f"Inspect the {len(chosen)} files above. Compare the design patterns used in `src/mod_01.txt` and `src/mod_{target_idx:02d}.txt`, and return a JSON summary listing each file's primary function/class names and potential failure modes.",
            ]
            q = q_variants[i % len(q_variants)]
            prompts.append({
                "category": "long_code",
                "messages": [{"role": "user", "content": f"{ctx}\n\nQuestion:\n{q}"}],
                "max_new": 448,
            })
        elif len(doc_pool) >= 6:
            k = rng.randint(5, 9)
            chosen = rng.sample(doc_pool, min(k, len(doc_pool)))
            docs = [f"--- DOCUMENT [{j+1}] ---\n{d}\n" for j, d in enumerate(chosen)]
            ctx = "\n".join(docs)[:13500]
            t1 = rng.randint(1, len(chosen))
            t2 = rng.randint(1, len(chosen))
            q = (
                f"Based strictly on the {len(chosen)} documents above:\n"
                f"1. Summarize the core claim of Document [{t1}] in 3 bullet points.\n"
                f"2. Identify the main differences in topic and technical depth between Document [{t1}] and Document [{t2}].\n"
                f"3. Provide a compact JSON index of all {len(chosen)} documents with `doc_id`, `topic`, and `one_line_summary`."
            )
            prompts.append({
                "category": "long_doc",
                "messages": [{"role": "user", "content": f"{ctx}\n\n{q}"}],
                "max_new": 448,
            })
    rng.shuffle(prompts)
    print(f"[corpus] Built {len(prompts)} long-context (2K-4.5K) prompts", flush=True)
    return prompts


# ---------------------------------------------------------------------------
# Fast On-Policy Generation via `qwen4_fast --serve-stdin`
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="./qwen4_fast_w24c2")
    ap.add_argument("--model", default="/root/models/nvfp4/qwen4_gpu.q4b")
    ap.add_argument("--dflash", default="/root/models/nvfp4/dflash2.q4b")
    ap.add_argument("--ple-dir", default="/root/models/nvfp4/ple_fp8")
    ap.add_argument("--tok-dir", default="/root/models/tokenizer-compat")
    ap.add_argument("--prec", default="fp4", choices=["fp4", "fp6"])
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--out-ids", default="/tmp/df_corpus_ids.txt")
    ap.add_argument("--out-pl", default="/tmp/df_corpus_pl.json")
    ap.add_argument("--out-meta", default="/tmp/df_corpus_meta.json")
    ap.add_argument("--target-total-toks", type=int, default=960000)
    ap.add_argument("--n-code", type=int, default=440)
    ap.add_argument("--n-prose", type=int, default=440)
    ap.add_argument("--n-json", type=int, default=240)
    ap.add_argument("--n-edit", type=int, default=240)
    ap.add_argument("--n-long", type=int, default=180)
    ap.add_argument("--n-multi", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    banned_ng, banned_sub = build_forbidden_ngrams()
    print(f"[corpus] Zero-leakage guard armed: {len(banned_ng):,} benchmark 6-grams blocked", flush=True)

    code_p, code_snips = collect_code_prompts(args.n_code, banned_ng, banned_sub, rng)
    prose_p, multi_p, passages = collect_prose_and_multiturn(args.n_prose, args.n_multi, banned_ng, banned_sub, rng)
    json_p = collect_json_tool_prompts(args.n_json, passages, banned_ng, banned_sub, rng)
    edit_p = build_code_edit_prompts(args.n_edit, code_snips, rng)
    long_p = build_long_context_prompts(args.n_long, code_snips, passages, rng)

    all_items = code_p + prose_p + json_p + edit_p + long_p + multi_p
    rng.shuffle(all_items)
    print(f"[corpus] Total candidate prompts: {len(all_items)}", flush=True)

    tok = LightweightQwen4Tokenizer(Path(args.tok_dir))
    stop_ids = [tok.convert_tokens_to_ids(s) for s in ("<|im_end|>", "<|endoftext|>")]
    stop_ids = [x for x in stop_ids if x >= 0]
    stop_csv = ",".join(map(str, stop_ids)) if stop_ids else "248044"

    cmd = [
        args.engine,
        "--model", args.model,
        "--dflash", args.dflash,
        "--ple-dir", args.ple_dir,
        f"--{args.prec}",
        "--max-seq", str(args.max_seq),
        "--kv", "fp8",
        "--allow-sampling",
        "--serve-stdin",
    ]
    print(f"[corpus] Launching generator engine: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    while True:
        ln = proc.stdout.readline()
        if not ln:
            raise RuntimeError("Generator engine exited before READY")
        if ln.strip() == "READY":
            break
    print("[corpus] Engine READY! Generating 100% on-policy Qwen4-35B-A3B traces...", flush=True)

    seqs: List[List[int]] = []
    prompt_lens: List[int] = []
    meta: List[Dict[str, Any]] = []
    cat_counts: Dict[str, int] = {}
    total_toks = 0
    total_gen_toks = 0
    t0 = time.perf_counter()

    for idx, item in enumerate(all_items):
        if total_toks >= args.target_total_toks:
            break
        # 25% thinking=True, 75% thinking=False; 65% greedy temp=0, 35% sampled temp=0.7
        use_think = (idx % 4 == 0) and item["category"] not in ("json",)
        use_sample = (idx % 3 == 0)
        temp = 0.7 if use_sample else 0.0
        top_p = 0.9 if use_sample else 1.0
        max_new = item["max_new"] + (192 if use_think else 0)

        try:
            pids = tok.apply_chat_template(
                item["messages"],
                add_generation_prompt=True,
                tokenize=True,
                enable_thinking=use_think,
            )
        except Exception:
            continue

        if len(pids) < 16 or len(pids) + max_new + 32 > args.max_seq:
            continue

        p_csv = ",".join(map(str, pids))
        req = f"GEN_S hybrid {max_new} {temp:.3g} {top_p:.3g} 0 {args.seed + idx} {stop_csv} {p_csv}\n"
        proc.stdin.write(req)
        proc.stdin.flush()

        gen_ids: List[int] = []
        al = 1.0
        dec_tps = 0.0
        err = False
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("Engine crashed mid-generation")
            s = line.strip()
            if s.startswith("T "):
                gen_ids.extend(int(x) for x in s[2:].split(",") if x)
            elif s.startswith("DONE "):
                parts = s.split()
                if len(parts) >= 5:
                    dec_tps = float(parts[3])
                    al = float(parts[4])
                break
            elif s.startswith("ERR "):
                err = True
                break
        if err or len(gen_ids) < 24:
            continue

        full = pids + gen_ids
        seqs.append(full)
        prompt_lens.append(len(pids))
        total_toks += len(full)
        total_gen_toks += len(gen_ids)
        cat = item["category"]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        meta.append({
            "cat": cat,
            "prompt_len": len(pids),
            "gen_len": len(gen_ids),
            "think": use_think,
            "temp": temp,
            "base_al": al,
            "base_tps": dec_tps,
        })

        if len(seqs) % 50 == 0:
            el = time.perf_counter() - t0
            avg_al = sum(m["base_al"] for m in meta[-50:]) / 50.0
            print(
                f"  [gen] {len(seqs):4d} seqs | total={total_toks:,}/{args.target_total_toks:,} toks "
                f"(gen={total_gen_toks:,}, {total_gen_toks/max(el,1e-6):.0f} gen tok/s, last50_al={avg_al:.2f}) | "
                f"{el:.0f}s | cats={cat_counts}",
                flush=True,
            )

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=10)

    with open(args.out_ids, "w") as f:
        for s in seqs:
            f.write(",".join(map(str, s)) + "\n")
    Path(args.out_pl).write_text(json.dumps(prompt_lens))
    Path(args.out_meta).write_text(json.dumps({"total_toks": total_toks, "total_gen_toks": total_gen_toks, "cats": cat_counts, "items": meta}, indent=1))
    print(
        f"[corpus] DONE! Saved {len(seqs)} sequences ({total_toks:,} total toks, {total_gen_toks:,} completion toks) "
        f"in {time.perf_counter()-t0:.1f}s -> {args.out_ids}",
        flush=True,
    )


if __name__ == "__main__":
    main()
