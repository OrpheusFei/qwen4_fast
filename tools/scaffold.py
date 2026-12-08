#!/usr/bin/env python3
"""
Interactive CLI harness & project scaffolder for qwen4_fast.

After `deploy.sh` / `deploy.ps1` installs & verifies the local Qwen4-35B-A3B engine,
this wizard lets developers:
  1. Choose how to start coding:
       [1] Browser Chat UI  (built-in at http://127.0.0.1:8080, zero extra installs)
       [2] Claude Code      (official `claude` via native Anthropic /v1/messages)
       [3] Codex CLI        (official `codex` via native OpenAI /v1/responses + ~/.codex/config.toml)
       [4] OpenCode         (terminal agent -> auto-scaffolds opencode.json)
       [5] Pi               (@earendil-works/pi-coding-agent -> updates ~/.pi/agent/models.json)
       [6] Hermes           (NousResearch Hermes Agent -> updates ~/.hermes/config.yaml)
       [7] Cline / OpenClaude / API  (OpenAI /v1 + Anthropic /v1/messages ready)
  2. Pick a new project folder name (creates ../<project>, git init, AGENTS.md, harness config)
  3. Launch `tools/serve.py` cleanly in the background and drop straight into the chosen harness!

Safe in headless/CI pipelines: when stdin is not a TTY and --harness is omitted, runs
`tools/serve.py` directly without blocking on interactive prompts.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional


MODEL_ID = "qwen4-35b-a3b"


def _can_prompt() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _ask(prompt: str, default: str = "") -> str:
    try:
        val = input(prompt).strip()
        return val if val else default
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit(0)


def resolve_project_dir(raw_name: str, repo_root: Path) -> Path:
    """Create new project sibling to qwen4_fast/ (never nested inside the engine repo unless explicit)."""
    if not raw_name:
        return Path.cwd()
    expanded = Path(os.path.expanduser(raw_name))
    if expanded.is_absolute():
        target = expanded
    else:
        cwd = Path.cwd().resolve()
        base = repo_root.parent if cwd == repo_root.resolve() else cwd
        target = (base / expanded).resolve()
    target.mkdir(parents=True, exist_ok=True)
    return target


def scaffold_project_files(project_dir: Path, harness: str, base_url: str, ctx_window: int) -> List[str]:
    """Initialize git + starter docs + exact harness config files inside project_dir."""
    created: List[str] = []

    if not (project_dir / ".git").exists() and shutil.which("git"):
        subprocess.run(["git", "init", "-q"], cwd=str(project_dir), check=False)
        created.append(".git/")

    readme = project_dir / "README.md"
    if not readme.exists():
        readme.write_text(
            f"# {project_dir.name}\n\n"
            f"Scaffolded with [qwen4_fast](https://github.com/chenwainuo/qwen4_fast) "
            f"(local `Qwen4-35B-A3B` at `{base_url}`).\n",
            encoding="utf-8",
        )
        created.append("README.md")

    agents_md = project_dir / "AGENTS.md"
    if not agents_md.exists():
        agents_md.write_text(
            f"# {project_dir.name} — Agent Instructions\n\n"
            "- Keep changes minimal, clean, and verified with tests before finishing.\n"
            "- Prefer standard library and lightweight dependencies unless requested.\n"
            f"- Local OpenAI-compatible inference server: `{base_url}` (`{MODEL_ID}`).\n",
            encoding="utf-8",
        )
        created.append("AGENTS.md")

    if harness == "opencode":
        oc_path = project_dir / "opencode.json"
        oc_cfg = {
            "$schema": "https://opencode.ai/config.json",
            "model": f"qwen4_fast/{MODEL_ID}",
            "provider": {
                "qwen4_fast": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "qwen4_fast (Local Qwen4-35B-A3B)",
                    "options": {
                        "baseURL": base_url,
                        "apiKey": "local",
                    },
                    "models": {
                        MODEL_ID: {
                            "name": "Qwen4-35B-A3B (qwen4_fast)",
                            "limit": {
                                "context": ctx_window,
                                "output": 8192,
                            },
                        }
                    },
                }
            },
        }
        oc_path.write_text(json.dumps(oc_cfg, indent=2) + "\n", encoding="utf-8")
        created.append("opencode.json")

    elif harness == "pi":
        pi_dir = Path.home() / ".pi" / "agent"
        pi_dir.mkdir(parents=True, exist_ok=True)
        models_path = pi_dir / "models.json"
        existing: Dict = {}
        if models_path.exists():
            try:
                existing = json.loads(models_path.read_text(encoding="utf-8"))
            except Exception:
                existing = {}
        existing.setdefault("$schema", "https://pi.dev/schemas/models.schema.json")
        providers = existing.setdefault("providers", {})
        providers["qwen4_fast"] = {
            "name": "qwen4_fast (Local Qwen4-35B-A3B)",
            "api": "openai-compatible",
            "baseUrl": base_url,
            "apiKey": "local",
            "models": [
                {
                    "id": MODEL_ID,
                    "name": "Qwen4-35B-A3B (qwen4_fast)",
                    "contextWindow": ctx_window,
                    "maxOutputToken": 8192,
                }
            ],
        }
        models_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        created.append(str(models_path))

    elif harness == "claude":
        env_path = project_dir / ".env.qwen4_fast"
        env_path.write_text(
            f"ANTHROPIC_BASE_URL={base_url[:-3] if base_url.endswith('/v1') else base_url}\n"
            "ANTHROPIC_AUTH_TOKEN=local\n"
            f"ANTHROPIC_MODEL={MODEL_ID}\n",
            encoding="utf-8",
        )
        created.append(".env.qwen4_fast")

    elif harness == "codex":
        codex_dir = Path.home() / ".codex"
        codex_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = codex_dir / "config.toml"
        block = (
            "\n# Added by qwen4_fast scaffold\n"
            "[model_providers.qwen4_fast]\n"
            'name = "qwen4_fast (Local Qwen4-35B-A3B)"\n'
            f'base_url = "{base_url}"\n'
            'wire_api = "responses"\n'
            'env_key = "OPENAI_API_KEY"\n'
        )
        if cfg_path.exists():
            txt = cfg_path.read_text(encoding="utf-8")
            if "[model_providers.qwen4_fast]" not in txt:
                cfg_path.write_text(txt.rstrip() + "\n" + block, encoding="utf-8")
        else:
            cfg_path.write_text(
                f'model = "{MODEL_ID}"\nmodel_provider = "qwen4_fast"\n' + block,
                encoding="utf-8",
            )
        created.append(str(cfg_path))

    elif harness == "hermes":
        h_dir = Path.home() / ".hermes"
        h_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = h_dir / "config.yaml"
        if not cfg_path.exists():
            cfg_path.write_text(
                f'model:\n  provider: "openai"\n  default: "{MODEL_ID}"\n'
                f'providers:\n  openai:\n    base_url: "{base_url}"\n    api_key: "local"\n',
                encoding="utf-8",
            )
            created.append(str(cfg_path))

    elif harness == "cline":
        vs_dir = project_dir / ".vscode"
        vs_dir.mkdir(parents=True, exist_ok=True)
        cline_note = project_dir / "CLINE_SETUP.txt"
        cline_note.write_text(
            "Connect Cline (VS Code) to local qwen4_fast:\n"
            "  API Provider : OpenAI Compatible\n"
            f"  Base URL     : {base_url}\n"
            "  API Key      : local\n"
            f"  Model ID     : {MODEL_ID}\n",
            encoding="utf-8",
        )
        created.append("CLINE_SETUP.txt")

    elif harness == "openclaude":
        env_path = project_dir / ".env.qwen4_fast"
        env_path.write_text(
            "CLAUDE_CODE_USE_OPENAI=1\n"
            f"OPENAI_BASE_URL={base_url}\n"
            "OPENAI_API_KEY=local\n"
            f"OPENAI_MODEL={MODEL_ID}\n",
            encoding="utf-8",
        )
        created.append(".env.qwen4_fast")

    return created


def ensure_harness_binary(harness: str, allow_install: bool) -> Optional[str]:
    """Locate harness CLI on PATH, optionally offering one-click install if missing."""
    bin_map = {
        "claude": "claude",
        "codex": "codex",
        "opencode": "opencode",
        "pi": "pi",
        "hermes": "hermes",
        "openclaude": "openclaude",
    }
    if harness not in bin_map:
        return None
    exe = bin_map[harness]
    found = shutil.which(exe)
    if found:
        return found

    install_cmds = {
        "claude": ["npm", "install", "-g", "@anthropic-ai/claude-code"],
        "codex": ["npm", "install", "-g", "@openai/codex"],
        "opencode": (
            ["npm", "install", "-g", "opencode-ai"]
            if shutil.which("npm")
            else ["bash", "-lc", "curl -fsSL https://opencode.ai/install | bash"]
        ),
        "pi": ["npm", "install", "-g", "--ignore-scripts", "@earendil-works/pi-coding-agent"],
        "hermes": ["pip", "install", "-U", "hermes-agent"],
        "openclaude": ["npm", "install", "-g", "@twigpine/openclaude@latest"],
    }
    cmd = install_cmds[harness]
    cmd_str = " ".join(cmd)

    if not allow_install:
        print(f"[scaffold] `{exe}` not found on PATH. Install it with:\n  {cmd_str}", flush=True)
        return None

    if cmd[0] == "npm" and not shutil.which("npm"):
        print(f"[scaffold] `{exe}` requires Node.js / npm (https://nodejs.org). Install Node.js, then run:\n  {cmd_str}", flush=True)
        return None

    ans = _ask(f"`{exe}` is not installed yet. Install now via `{cmd_str}`? [Y/n]: ", default="y").lower()
    if ans not in ("y", "yes"):
        return None
    print(f"[scaffold] Installing {harness}...", flush=True)
    r = subprocess.run(cmd, check=False)
    if r.returncode != 0:
        print(f"[scaffold] Install command exited with code {r.returncode}.", flush=True)
        return None
    # Refresh PATH with ~/.opencode/bin or npm global bin if needed
    extra_bins = [str(Path.home() / ".opencode" / "bin"), str(Path.home() / ".local" / "bin")]
    os.environ["PATH"] = os.pathsep.join(extra_bins + [os.environ.get("PATH", "")])
    return shutil.which(exe)


def wait_for_server_health(ui_url: str, proc: subprocess.Popen, log_path: Path, timeout_sec: int = 180) -> bool:
    health_url = ui_url.rstrip("/") + "/health"
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_sec:
        if proc.poll() is not None:
            print(f"\n[scaffold] Server exited early (code {proc.returncode}). Tail of {log_path}:", flush=True)
            if log_path.exists():
                print("\n".join(log_path.read_text(errors="replace").splitlines()[-25:]), flush=True)
            return False
        try:
            with urllib.request.urlopen(health_url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.6)
    return False


def main():
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Interactive project & agent harness scaffolder for qwen4_fast")
    ap.add_argument("--models-dir", default=str(repo_root / "models"))
    ap.add_argument("--track", default="auto")
    ap.add_argument("--fp6", action="store_true")
    ap.add_argument("--fp4", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--harness", choices=["auto", "browser", "claude", "codex", "opencode", "pi", "hermes", "cline", "openclaude", "api"], default="auto")
    ap.add_argument("--project", default=None, help="Project folder name to create and open")
    ap.add_argument("--dry-run", action="store_true", help="Scaffold project & configs without launching server/harness")
    args = ap.parse_args()

    ui_url = f"http://{args.host}:{args.port}"
    base_url = f"{ui_url}/v1"
    prec_flag = "--fp4" if args.fp4 else "--fp6"
    ctx_window = 262144 if args.track == "nvfp4" else 65536

    harness = args.harness
    project_name = args.project

    # Non-interactive pipe/CI -> launch serve.py directly (zero hang!)
    if harness == "auto" and not _can_prompt() and not args.dry_run:
        cmd = [
            sys.executable, str(repo_root / "tools" / "serve.py"),
            "--models-dir", args.models_dir,
            "--track", args.track,
            prec_flag,
            "--host", args.host,
            "--port", str(args.port),
            "--open",
        ]
        os.execv(sys.executable, cmd)

    if harness == "auto":
        print("\n=== Start coding with local Qwen4-35B-A3B ===", flush=True)
        print(f"  [1] Browser Chat UI  (built-in, zero installs -> {ui_url})")
        print("  [2] Claude Code      (official `claude` -> native Anthropic /v1/messages)")
        print("  [3] Codex CLI        (official `codex` -> native OpenAI /v1/responses)")
        print("  [4] OpenCode         (terminal agent -> auto-writes opencode.json)")
        print("  [5] Pi               (minimal agent -> updates ~/.pi/agent/models.json)")
        print("  [6] Hermes           (Hermes agent -> updates ~/.hermes/config.yaml)")
        print("  [7] Cline / OpenClaude / API  (VS Code Cline or any OpenAI client -> /v1)")
        choice = _ask("\nChoose client [1-7] (default: 1): ", default="1")
        choice_map = {
            "1": "browser", "2": "claude", "3": "codex", "4": "opencode",
            "5": "pi", "6": "hermes", "7": "cline",
        }
        harness = choice_map.get(choice, "browser")

    if harness in ("browser", "api"):
        if args.dry_run:
            print(f"[dry-run] Would launch serve.py ({harness}) at {ui_url}")
            return
        cmd = [
            sys.executable, str(repo_root / "tools" / "serve.py"),
            "--models-dir", args.models_dir,
            "--track", args.track,
            prec_flag,
            "--host", args.host,
            "--port", str(args.port),
        ]
        if harness == "browser":
            cmd.append("--open")
        os.execv(sys.executable, cmd)

    # Coding agent harness: ask for project folder name and scaffold!
    if project_name is None and _can_prompt():
        project_name = _ask("New project folder name (leave blank to use current dir): ", default="")

    project_dir = resolve_project_dir(project_name or "", repo_root)
    created = scaffold_project_files(project_dir, harness, base_url, ctx_window)
    print(f"\n  Project ready : {project_dir}", flush=True)
    if created:
        print(f"  Scaffolded    : {', '.join(created)}", flush=True)

    if args.dry_run:
        print(f"  [dry-run] Harness={harness}, baseURL={base_url}, model={MODEL_ID}")
        return

    harness_bin = ensure_harness_binary(harness, allow_install=_can_prompt())

    # Start qwen4_fast OpenAI server in the background and wait for /health
    log_path = repo_root / ".qwen4_fast_server.log"
    serve_cmd = [
        sys.executable, str(repo_root / "tools" / "serve.py"),
        "--models-dir", args.models_dir,
        "--track", args.track,
        prec_flag,
        "--host", args.host,
        "--port", str(args.port),
    ]
    print(f"  Starting local Qwen4-35B-A3B server at {base_url} (logs: {log_path.name})...", flush=True)
    log_f = open(log_path, "w", encoding="utf-8")
    srv_proc = subprocess.Popen(serve_cmd, stdout=log_f, stderr=subprocess.STDOUT)

    def cleanup_server():
        if srv_proc.poll() is None:
            srv_proc.terminate()
            try:
                srv_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv_proc.kill()
        log_f.close()

    if not wait_for_server_health(ui_url, srv_proc, log_path):
        cleanup_server()
        sys.exit("ERROR: Local qwen4_fast server failed to become ready.")

    print(f"  Server live   : {base_url} (Chat UI also at {ui_url})\n", flush=True)

    if not harness_bin:
        print(f"  Keeping local server running at {base_url}. Press Ctrl+C to stop.", flush=True)
        try:
            srv_proc.wait()
        except KeyboardInterrupt:
            pass
        finally:
            cleanup_server()
        return

    env = os.environ.copy()
    launch_cmd = [harness_bin]
    if harness == "claude":
        env["ANTHROPIC_BASE_URL"] = ui_url
        env["ANTHROPIC_AUTH_TOKEN"] = "local"
        env["ANTHROPIC_MODEL"] = MODEL_ID
        launch_cmd = [harness_bin, "--model", MODEL_ID]
    elif harness == "codex":
        env["OPENAI_API_KEY"] = "local"
        launch_cmd = [harness_bin, "-c", 'model_provider="qwen4_fast"', "-m", MODEL_ID]
    elif harness == "hermes":
        env["OPENAI_BASE_URL"] = base_url
        env["OPENAI_API_KEY"] = "local"
    elif harness == "openclaude":
        env["CLAUDE_CODE_USE_OPENAI"] = "1"
        env["OPENAI_BASE_URL"] = base_url
        env["OPENAI_API_KEY"] = "local"
        env["OPENAI_MODEL"] = MODEL_ID
    elif harness == "pi":
        launch_cmd = [harness_bin, "--provider", "qwen4_fast", "--model", MODEL_ID]

    print(f"  Launching {harness} in {project_dir} ...\n", flush=True)
    try:
        subprocess.run(launch_cmd, cwd=str(project_dir), env=env, check=False)
    except KeyboardInterrupt:
        pass
    finally:
        print("\n[scaffold] Stopping local qwen4_fast server...", flush=True)
        cleanup_server()


if __name__ == "__main__":
    main()
