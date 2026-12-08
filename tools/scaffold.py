#!/usr/bin/env python3
"""
Interactive CLI harness launcher, Day-2 daemon manager (`qwen4`), phone QR helper,
and project scaffolder for qwen4_fast.

Supports:
  [1] Browser Chat UI   (built-in dark web + mobile PWA at http://127.0.0.1:8080)
  [2] Claude Code       (official `claude` via /v1/messages + .claude/settings.local.json)
  [3] Codex CLI         (official `codex` via /v1/responses + non-clobbering profile)
  [4] OpenCode          (`opencode` + deep-merged opencode.json)
  [5] Pi                (`pi` + schema-valid ~/.pi/agent/models.json)
  [6] Hermes            (`hermes` + Telegram/Discord gateway safe YAML merge)
  [7] OpenClaude        (`openclaude` CLI wrapper)
  [8] Cline / Cursor / API Server Only (/v1 + /v1/messages + /v1/responses)

Also supports:
  --collect-choices <file> : Ask all user choices UP FRONT (8s) + optionally install CLI tool
                             BEFORE downloading 25-42 GiB weights.
  --apply-choices <file>   : Boot/reuse warm server daemon, scaffold project, and launch harness.
  --phone / --lan          : Bind LAN/Tailscale with persistent Bearer token + terminal QR code.
  --status / --stop        : Check or stop the warm background qwen4_fast daemon.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


MODEL_ID = "qwen4-35b-a3b"
STATE_DIR = Path.home() / ".qwen4_fast"
STATE_FILE = STATE_DIR / "state.json"
SERVER_FILE = STATE_DIR / "server.json"
SERVER_LOG = STATE_DIR / "server.log"

HARNESS_CHOICES = [
    ("1", "opencode", "OpenCode (Recommended)", "terminal coding agent + new project folder",   "opencode"),
    ("2", "browser",  "Browser Chat UI",        "built-in dark web + mobile PWA, zero installs", None),
    ("3", "api",      "Local API Server Only",  "OpenAI /v1 + Anthropic /v1/messages",           None),
]
VALID_HARNESSES = {"auto", "opencode", "browser", "api"}


# ============================================================================
# Terminal I/O that works even when installer is piped (`curl | bash` / `irm | iex`)
# ============================================================================
_TTY_IN = None


def _open_tty_in():
    global _TTY_IN
    if _TTY_IN is not None:
        return _TTY_IN
    if sys.stdin.isatty():
        _TTY_IN = sys.stdin
        return _TTY_IN
    tty_path = "CONIN$" if os.name == "nt" else "/dev/tty"
    try:
        _TTY_IN = open(tty_path, "r", encoding="utf-8", errors="replace")
        return _TTY_IN
    except OSError:
        return None


def _can_prompt() -> bool:
    if os.environ.get("QWEN4_NONINTERACTIVE") == "1" or os.environ.get("CI") == "true":
        return False
    return _open_tty_in() is not None and sys.stdout.isatty()


def _ask(prompt: str, default: str = "") -> str:
    tty = _open_tty_in()
    if tty is None:
        return default
    try:
        sys.stdout.write(prompt)
        sys.stdout.flush()
        line = tty.readline()
        if not line:
            return default
        val = line.strip()
        return val if val else default
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit(130)


# ============================================================================
# Persistent state & PATH helpers (Windows + POSIX safe)
# ============================================================================
def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _refresh_tool_path() -> None:
    """Include common user CLI bin locations (npm, local, claude, opencode, cargo)."""
    extra: List[Path] = [
        Path.home() / ".local" / "bin",
        Path.home() / ".opencode" / "bin",
        Path.home() / ".claude" / "bin",
        Path.home() / ".qwen4_fast" / "bin",
    ]
    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        localapp = os.environ.get("LOCALAPPDATA")
        if appdata:
            extra.append(Path(appdata) / "npm")
        if localapp:
            extra.append(Path(localapp) / "Programs" / "opencode")
    else:
        npm_bin = shutil.which("npm")
        if npm_bin:
            try:
                pref = subprocess.check_output([npm_bin, "prefix", "-g"], text=True, stderr=subprocess.DEVNULL, timeout=4).strip()
                if pref:
                    extra.append(Path(pref) / "bin")
            except Exception:
                pass
    cur = os.environ.get("PATH", "")
    parts = [p for p in cur.split(os.pathsep) if p]
    add = [str(p) for p in extra if p.exists() and str(p) not in parts]
    if add:
        os.environ["PATH"] = os.pathsep.join(add + parts)


def _find_bin(name: str) -> Optional[str]:
    _refresh_tool_path()
    return shutil.which(name)


def _ensure_api_token() -> str:
    st = _load_json(STATE_FILE)
    tok = st.get("phone_api_key")
    if isinstance(tok, str) and len(tok) >= 16:
        return tok
    tok = "sk-qwen4-" + secrets.token_hex(12)
    st["phone_api_key"] = tok
    _save_json(STATE_FILE, st)
    return tok


# ============================================================================
# Phone / LAN / Tailscale IP detection + minimal pure-Python terminal QR code
# ============================================================================
def detect_phone_ip() -> Tuple[str, str]:
    """Return (ip, network_label) preferring Tailscale (100.x.y.z) -> Wi-Fi LAN IP."""
    ts_bin = shutil.which("tailscale")
    if ts_bin:
        try:
            ip = subprocess.check_output([ts_bin, "ip", "-4"], text=True, stderr=subprocess.DEVNULL, timeout=3).strip().splitlines()[0]
            if re.match(r"^\d+\.\d+\.\d+\.\d+$", ip):
                return ip, "Tailscale (works anywhere over 5G/Wi-Fi)"
        except Exception:
            pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            return ip, "Local Wi-Fi / LAN"
    except Exception:
        pass
    return "127.0.0.1", "Loopback"


def _render_qr_unicode(text: str) -> Optional[str]:
    """Render a compact terminal QR code if `qrcode` or `qrencode` is available."""
    qre = shutil.which("qrencode")
    if qre:
        try:
            return subprocess.check_output([qre, "-t", "UTF8", "-m", "1", text], text=True, stderr=subprocess.DEVNULL, timeout=3)
        except Exception:
            pass
    try:
        import qrcode  # type: ignore
        import io
        qr = qrcode.QRCode(border=1)
        qr.add_data(text)
        qr.make(fit=True)
        buf = io.StringIO()
        qr.print_ascii(out=buf, invert=True)
        return buf.getvalue()
    except Exception:
        return None


def print_phone_access_info(port: int, api_key: str) -> None:
    ip, net_label = detect_phone_ip()
    chat_url = f"http://{ip}:{port}/#token={api_key}"
    v1_url = f"http://{ip}:{port}/v1"
    print(f"\n  Phone / Mobile Access ({net_label}):")
    print(f"    Mobile Web / PWA : {chat_url}")
    print(f"    iOS/Android API  : {v1_url}")
    print(f"    API Key (Bearer) : {api_key}  (required off-localhost; 127.0.0.1 needs no key)")
    print(f"    Model ID         : {MODEL_ID}")
    qr = _render_qr_unicode(chat_url)
    if qr:
        print("    Scan on your phone (or Add to Home Screen):")
        for ln in qr.splitlines():
            print("    " + ln)
    print(
        "    Tip: Works with Safari/Chrome PWA, Enchanted/Pal Chat/ChatBox, Happy Coder (`happy`), "
        "or Hermes Telegram bot (`hermes gateway`)."
    )


# ============================================================================
# Safe Non-Clobbering Project & Harness Scaffolding
# ============================================================================
def resolve_project_dir(raw_name: str, repo_root: Path) -> Path:
    """Create new project sibling to qwen4_fast/ — NEVER scaffold inside the engine repo itself!"""
    cwd = Path.cwd().resolve()
    rr = repo_root.resolve()
    if not raw_name:
        target = (rr.parent / "my-qwen4-app").resolve() if (cwd == rr or rr in cwd.parents) else cwd
        target.mkdir(parents=True, exist_ok=True)
        return target
    expanded = Path(os.path.expanduser(raw_name))
    if expanded.is_absolute():
        target = expanded
    else:
        base = rr.parent if (cwd == rr or rr in cwd.parents) else cwd
        target = (base / expanded).resolve()
    target.mkdir(parents=True, exist_ok=True)
    return target


def _safe_load_json_with_backup(path: Path) -> Dict[str, Any]:
    """Load JSON safely; if user's file is invalid JSON, back up to .bak before returning {}."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as e:
        bak = path.with_name(path.name + ".bak")
        shutil.copy2(path, bak)
        print(f"  WARNING: {path} had invalid JSON ({e}); backed up to {bak} before updating.", flush=True)
        return {}


def _upsert_toml_section(text: str, section_hdr: str, body_lines: List[str]) -> str:
    """Replace an existing [section] block or append cleanly without touching other TOML sections."""
    pattern = re.compile(
        r"(?ms)^" + re.escape(section_hdr) + r"\s*\n.*?(?=^\[|\Z)"
    )
    new_block = section_hdr + "\n" + "\n".join(body_lines) + "\n"
    if pattern.search(text):
        return pattern.sub(new_block + "\n", text, count=1)
    sep = "\n\n" if text.strip() else ""
    return text.rstrip() + sep + "# Managed by qwen4_fast\n" + new_block


def scaffold_project_files(project_dir: Path, harness: str, base_url: str, ctx_window: int) -> List[str]:
    """Initialize git + starter docs + safe, non-clobbering harness config files."""
    created: List[str] = []
    root_url = base_url[:-3] if base_url.endswith("/v1") else base_url
    max_out = min(16384, max(4096, ctx_window // 2))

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
            f"- Local inference server: `{base_url}` (`{MODEL_ID}`, `{ctx_window:,}` ctx).\n",
            encoding="utf-8",
        )
        created.append("AGENTS.md")

    if harness == "opencode":
        oc_path = project_dir / "opencode.json"
        oc_cfg = _safe_load_json_with_backup(oc_path)
        oc_cfg.setdefault("$schema", "https://opencode.ai/config.json")
        oc_cfg["model"] = f"qwen4_fast/{MODEL_ID}"
        provs = oc_cfg.setdefault("provider", {})
        if not isinstance(provs, dict):
            provs = {}
            oc_cfg["provider"] = provs
        provs["qwen4_fast"] = {
            "npm": "@ai-sdk/openai-compatible",
            "name": "qwen4_fast (Local Qwen4-35B-A3B)",
            "options": {
                "baseURL": base_url,
                "apiKey": "local",
            },
            "models": {
                MODEL_ID: {
                    "name": "Qwen4-35B-A3B (qwen4_fast)",
                    "reasoning": True,
                    "tool_call": True,
                    "limit": {
                        "context": ctx_window,
                        "output": max_out,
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
        existing = _safe_load_json_with_backup(models_path)
        existing.setdefault("$schema", "https://pi.dev/schemas/models.schema.json")
        providers = existing.setdefault("providers", {})
        if not isinstance(providers, dict):
            providers = {}
            existing["providers"] = providers
        providers["qwen4_fast"] = {
            "name": "qwen4_fast (Local Qwen4-35B-A3B)",
            "api": "openai-completions",
            "baseUrl": base_url,
            "apiKey": "local",
            "models": [
                {
                    "id": MODEL_ID,
                    "name": "Qwen4-35B-A3B (qwen4_fast)",
                    "reasoning": True,
                    "input": ["text"],
                    "contextWindow": ctx_window,
                    "maxTokens": max_out,
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                }
            ],
        }
        models_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        created.append(str(models_path))

    elif harness in ("claude", "happy"):
        # Project-local .claude/settings.local.json -> native Day-2 `claude` works with ZERO wrapper!
        claude_dir = project_dir / ".claude"
        claude_dir.mkdir(parents=True, exist_ok=True)
        settings_p = claude_dir / "settings.local.json"
        cfg = _safe_load_json_with_backup(settings_p)
        env_blk = cfg.setdefault("env", {})
        if not isinstance(env_blk, dict):
            env_blk = {}
            cfg["env"] = env_blk
        env_blk.update({
            "ANTHROPIC_BASE_URL": root_url,
            "ANTHROPIC_AUTH_TOKEN": "local",
            "ANTHROPIC_MODEL": MODEL_ID,
            "ANTHROPIC_SMALL_FAST_MODEL": MODEL_ID,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL_ID,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": MODEL_ID,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "API_TIMEOUT_MS": "600000",
        })
        settings_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        created.append(".claude/settings.local.json")

        # Seed hasCompletedOnboarding=true in ~/.claude.json only if missing (avoids cloud OAuth wall)
        user_claude = Path.home() / ".claude.json"
        if not user_claude.exists():
            user_claude.write_text(json.dumps({"hasCompletedOnboarding": True}, indent=2) + "\n", encoding="utf-8")
            created.append(str(user_claude))
        else:
            uc = _safe_load_json_with_backup(user_claude)
            if uc and not uc.get("hasCompletedOnboarding"):
                uc["hasCompletedOnboarding"] = True
                user_claude.write_text(json.dumps(uc, indent=2) + "\n", encoding="utf-8")

    elif harness == "codex":
        # Non-clobbering: add [model_providers.qwen4_fast] + [profiles.qwen4_fast] in ~/.codex/config.toml
        # WITHOUT hijacking global root model_provider, and set project-local .codex/config.toml!
        codex_dir = Path.home() / ".codex"
        codex_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = codex_dir / "config.toml"
        txt = cfg_path.read_text(encoding="utf-8") if cfg_path.exists() else ""
        txt = _upsert_toml_section(txt, "[model_providers.qwen4_fast]", [
            'name = "qwen4_fast (Local Qwen4-35B-A3B)"',
            f'base_url = "{base_url}"',
            'wire_api = "responses"',
        ])
        txt = _upsert_toml_section(txt, "[profiles.qwen4_fast]", [
            f'model = "{MODEL_ID}"',
            'model_provider = "qwen4_fast"',
        ])
        cfg_path.write_text(txt, encoding="utf-8")
        created.append(str(cfg_path))

        proj_codex = project_dir / ".codex"
        proj_codex.mkdir(parents=True, exist_ok=True)
        proj_cfg = proj_codex / "config.toml"
        proj_txt = proj_cfg.read_text(encoding="utf-8") if proj_cfg.exists() else ""
        if "profile =" not in proj_txt:
            proj_cfg.write_text('profile = "qwen4_fast"\n' + proj_txt, encoding="utf-8")
            created.append(".codex/config.toml")

    elif harness == "hermes":
        hermes_dir = Path.home() / ".hermes"
        hermes_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = hermes_dir / "config.yaml"
        if not cfg_path.exists():
            cfg_path.write_text(
                "# Generated by qwen4_fast\n"
                "model:\n"
                f"  default: {MODEL_ID}\n"
                "  provider: custom\n"
                f"  base_url: {base_url}\n"
                "  api_key: local\n",
                encoding="utf-8",
            )
            created.append(str(cfg_path))
        else:
            # Safe backup + update only the top-level `model:` block while preserving gateway/telegram keys!
            bak = cfg_path.with_name("config.yaml.bak")
            shutil.copy2(cfg_path, bak)
            raw = cfg_path.read_text(encoding="utf-8")
            model_block = (
                "model:\n"
                f"  default: {MODEL_ID}\n"
                "  provider: custom\n"
                f"  base_url: {base_url}\n"
                "  api_key: local\n"
            )
            if re.search(r"(?m)^model:\s*$", raw):
                updated = re.sub(r"(?ms)^model:\s*\n(?:[ \t]+.*\n)*", model_block, raw, count=1)
            else:
                updated = raw.rstrip() + "\n\n" + model_block
            cfg_path.write_text(updated, encoding="utf-8")
            created.append(f"{cfg_path} (backup -> {bak.name})")

    elif harness == "openclaude":
        env_path = project_dir / ".env.qwen4_fast"
        env_path.write_text(
            f"OPENAI_BASE_URL={base_url}\n"
            "OPENAI_API_KEY=local\n"
            f"OPENAI_MODEL={MODEL_ID}\n"
            f"ANTHROPIC_BASE_URL={root_url}\n"
            "ANTHROPIC_AUTH_TOKEN=local\n",
            encoding="utf-8",
        )
        created.append(".env.qwen4_fast")

    elif harness in ("cline", "api"):
        guide = project_dir / "CLIENT_SETUP.txt"
        guide.write_text(
            "=== qwen4_fast Local Endpoints ===\n"
            f"OpenAI / Cline / Cursor Base URL : {base_url}\n"
            f"Anthropic (/v1/messages) Base URL: {root_url}\n"
            "API Key                          : local\n"
            f"Model ID                         : {MODEL_ID}\n"
            f"Context Window                   : {ctx_window:,} tokens\n\n"
            "VS Code Cline:\n"
            "  API Provider -> OpenAI Compatible\n"
            f"  Base URL     -> {base_url}\n"
            "  API Key      -> local\n"
            f"  Model ID     -> {MODEL_ID}\n",
            encoding="utf-8",
        )
        created.append("CLIENT_SETUP.txt")

    return created


# ============================================================================
# CLI Tool Installation (Windows npm.cmd safe + zero-Node fallbacks)
# ============================================================================
def _install_spec(harness: str) -> Optional[Tuple[str, str, str]]:
    """Return (bin_name, human_label, manual_hint)."""
    specs = {
        "claude":     ("claude",     "Claude Code",   "curl -fsSL https://claude.ai/install.sh | bash  (or npm i -g @anthropic-ai/claude-code)"),
        "codex":      ("codex",      "Codex CLI",     "npm install -g @openai/codex"),
        "opencode":   ("opencode",   "OpenCode",      "curl -fsSL https://opencode.ai/install | bash  (or npm i -g opencode-ai)"),
        "pi":         ("pi",         "Pi",            "npm install -g @earendil-works/pi-coding-agent"),
        "hermes":     ("hermes",     "Hermes Agent",  "curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh | bash"),
        "openclaude": ("openclaude", "OpenClaude",    "npm install -g @gitlawb/openclaude"),
        "happy":      ("happy",      "Happy Coder",   "npm install -g happy-coder"),
    }
    return specs.get(harness)


def ensure_harness_installed(harness: str, auto_install: Optional[bool] = None) -> Optional[str]:
    """Return resolved executable path for harness, optionally auto-installing it cleanly."""
    spec = _install_spec(harness)
    if not spec:
        return None
    bin_name, label, manual_hint = spec
    found = _find_bin(bin_name)
    if found:
        return found

    if auto_install is False:
        return None
    if auto_install is None:
        if not _can_prompt():
            return None
        ans = _ask(f"  `{bin_name}` ({label}) is not installed yet. Install now? [Y/n]: ", "y").lower()
        if ans not in ("y", "yes"):
            print(f"  Skipped install. You can install anytime with: {manual_hint}")
            return None

    npm_bin = _find_bin("npm")
    curl_bin = _find_bin("curl")
    bash_bin = _find_bin("bash")
    cmd: Optional[List[str]] = None
    use_shell = False

    if harness == "claude":
        if os.name != "nt" and curl_bin and bash_bin:
            cmd = [bash_bin, "-c", "curl -fsSL https://claude.ai/install.sh | bash"]
        elif npm_bin:
            cmd = [npm_bin, "install", "-g", "@anthropic-ai/claude-code"]
    elif harness == "opencode":
        if os.name != "nt" and curl_bin and bash_bin:
            cmd = [bash_bin, "-c", "curl -fsSL https://opencode.ai/install | bash"]
        elif npm_bin:
            cmd = [npm_bin, "install", "-g", "opencode-ai"]
    elif harness == "codex" and npm_bin:
        cmd = [npm_bin, "install", "-g", "@openai/codex"]
    elif harness == "pi" and npm_bin:
        cmd = [npm_bin, "install", "-g", "@earendil-works/pi-coding-agent"]
    elif harness == "openclaude" and npm_bin:
        cmd = [npm_bin, "install", "-g", "@gitlawb/openclaude"]
    elif harness == "happy" and npm_bin:
        cmd = [npm_bin, "install", "-g", "happy-coder"]
    elif harness == "hermes" and os.name != "nt" and curl_bin and bash_bin:
        cmd = [bash_bin, "-c", "curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh | bash"]

    if not cmd:
        print(f"  Cannot auto-install `{bin_name}` (missing Node.js/npm). Install manually:\n    {manual_hint}", flush=True)
        return None

    print(f"  Installing {label}...", flush=True)
    res = subprocess.run(cmd, shell=use_shell, check=False)
    if res.returncode != 0:
        print(f"  WARNING: Installer returned exit code {res.returncode}. Manual command:\n    {manual_hint}", flush=True)
        return None
    return _find_bin(bin_name)


# ============================================================================
# Warm Detached Server Daemon Management (Ctrl+C safe!)
# ============================================================================
def probe_qwen4_health(host: str, port: int, timeout: float = 1.5) -> Tuple[str, Dict[str, Any]]:
    """
    Probe http://<host>:<port>/health.
    Returns ('qwen4_fast', data), ('other', {}), or ('free', {}).
    """
    check_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{check_host}:{port}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status == 200:
                try:
                    data = json.loads(resp.read().decode("utf-8"))
                    if isinstance(data, dict) and data.get("service") == "qwen4_fast":
                        return "qwen4_fast", data
                except Exception:
                    pass
                return "other", {}
            return "other", {}
    except urllib.error.HTTPError:
        return "other", {}
    except Exception:
        # Also verify TCP connect in case another non-HTTP service owns the port
        try:
            with socket.create_connection((check_host, port), timeout=0.4):
                return "other", {}
        except OSError:
            return "free", {}


def find_free_port(host: str, start_port: int) -> int:
    for p in range(start_port, start_port + 20):
        st, _ = probe_qwen4_health(host, p, timeout=0.6)
        if st == "free":
            return p
    return start_port


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def stop_daemon() -> None:
    info = _load_json(SERVER_FILE)
    pid = int(info.get("pid") or 0)
    port = int(info.get("port") or 8080)
    if not pid:
        st, data = probe_qwen4_health("127.0.0.1", port)
        if st == "qwen4_fast" and data.get("pid"):
            pid = int(data["pid"])
    if not pid or not _is_pid_alive(pid):
        SERVER_FILE.unlink(missing_ok=True)
        print("No running qwen4_fast server daemon found.")
        return
    print(f"Stopping qwen4_fast server daemon (PID {pid}, port {port})...")
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.killpg(pid, signal.SIGTERM)
            for _ in range(30):
                if not _is_pid_alive(pid):
                    break
                time.sleep(0.2)
            if _is_pid_alive(pid):
                os.killpg(pid, signal.SIGKILL)
    except Exception as e:
        print(f"Warning while stopping PID {pid}: {e}")
    SERVER_FILE.unlink(missing_ok=True)
    print("✓ Stopped and freed GPU memory.")


def show_daemon_status() -> None:
    info = _load_json(SERVER_FILE)
    port = int(info.get("port") or 8080)
    st, data = probe_qwen4_health("127.0.0.1", port)
    if st == "qwen4_fast":
        print(
            f"✓ qwen4_fast daemon is RUNNING\n"
            f"  URL      : http://127.0.0.1:{port} (API: /v1, /v1/messages, /v1/responses)\n"
            f"  Backend  : {data.get('backend', 'unknown')}\n"
            f"  Context  : {data.get('max_seq', '?')} tokens\n"
            f"  PID      : {data.get('pid', info.get('pid', '?'))}\n"
            f"  Log      : {SERVER_LOG}"
        )
    else:
        print("qwen4_fast server daemon is NOT running. Start anytime with: qwen4")


def start_or_reuse_daemon(
    serve_script: Path,
    models_dir: str,
    track: str,
    prec_flag: str,
    host: str,
    port: int,
    api_key: str,
) -> Tuple[int, Dict[str, Any], bool]:
    """
    Reuse an already-warm qwen4_fast server if present; otherwise spawn a detached daemon
    (start_new_session=True / CREATE_NEW_PROCESS_GROUP so Ctrl+C in harnesses NEVER kills it!)
    and stream live loading progress until /health returns 200.
    Returns (active_port, health_data, started_new).
    """
    st, data = probe_qwen4_health(host, port)
    if st == "qwen4_fast":
        print(f"  ✓ Reusing warm qwen4_fast server on http://127.0.0.1:{port} ({data.get('backend', 'ready')})", flush=True)
        return port, data, False

    if st == "other":
        new_port = find_free_port(host, port + 1)
        print(f"  Port {port} is busy (another process) — switching cleanly to port {new_port}.", flush=True)
        port = new_port

    serve_cmd = [
        sys.executable,
        str(serve_script),
        "--models-dir", models_dir,
        "--track", track,
        "--host", host,
        "--port", str(port),
    ]
    if prec_flag in ("--fp4", "--fp6"):
        serve_cmd.append(prec_flag)
    if api_key:
        serve_cmd.extend(["--api-key", api_key])

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    log_f = open(SERVER_LOG, "w", encoding="utf-8")
    popen_kw: Dict[str, Any] = {
        "stdout": log_f,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        popen_kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "DETACHED_PROCESS", 0)
    else:
        popen_kw["start_new_session"] = True

    print(f"  Starting local Qwen4-35B-A3B engine on http://127.0.0.1:{port} (streaming boot log)...", flush=True)
    proc = subprocess.Popen(serve_cmd, **popen_kw)

    # Stream live loading lines from SERVER_LOG while waiting for /health
    t0 = time.monotonic()
    last_pos = 0
    while time.monotonic() - t0 < 240.0:
        # Print any new log lines so the user never stares at a frozen screen!
        try:
            with open(SERVER_LOG, "r", encoding="utf-8", errors="replace") as rf:
                rf.seek(last_pos)
                chunk = rf.read()
                if chunk:
                    last_pos = rf.tell()
                    for ln in chunk.splitlines():
                        s = ln.strip()
                        if s and not s.startswith("[http]"):
                            print(f"    {s}", flush=True)
        except Exception:
            pass

        if proc.poll() is not None:
            log_f.close()
            tail = "\n".join(SERVER_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
            sys.exit(f"\nERROR: qwen4_fast server exited during boot (code {proc.returncode}). Log ({SERVER_LOG}):\n{tail}")

        cur_st, cur_data = probe_qwen4_health(host, port, timeout=1.0)
        if cur_st == "qwen4_fast":
            log_f.close()
            _save_json(SERVER_FILE, {
                "pid": int(cur_data.get("pid") or proc.pid),
                "port": port,
                "host": host,
                "track": cur_data.get("track", track),
                "max_seq": int(cur_data.get("max_seq") or 65536),
                "models_dir": models_dir,
                "api_key": api_key,
            })
            return port, cur_data, True
        time.sleep(0.4)

    log_f.close()
    tail = "\n".join(SERVER_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
    sys.exit(f"\nERROR: Timed out after 240s waiting for server on port {port}. Last log lines ({SERVER_LOG}):\n{tail}")


# ============================================================================
# Interactive Up-Front Choice Collector (8 seconds, zero later prompts!)
# ============================================================================
def collect_choices_interactive(
    default_harness: str = "auto",
    default_project: str = "",
    default_phone: bool = False,
    allow_install_now: bool = True,
) -> Dict[str, Any]:
    prev = _load_json(STATE_FILE)
    prev_h = prev.get("harness", "opencode")
    if prev_h not in ("opencode", "browser", "api"):
        prev_h = "opencode"
    prev_proj = prev.get("project_dir", "")

    harness = default_harness
    project_raw = default_project
    phone = default_phone
    install_cli = True

    if harness == "auto":
        if not _can_prompt():
            harness = "browser"
        else:
            print("\nHow would you like to start with local Qwen4-35B-A3B?", flush=True)
            default_num = "1"
            for num, key, label, desc, bname in HARNESS_CHOICES:
                if key == prev_h:
                    default_num = num
                tag = ""
                if bname:
                    tag = "  [installed ✓]" if _find_bin(bname) else ""
                print(f"  [{num}] {label:<24s} ({desc}){tag}", flush=True)
            choice = _ask(f"\nChoose [1-3] (default {default_num}): ", default_num).lower()
            by_num = {num: key for num, key, _, _, _ in HARNESS_CHOICES}
            harness = by_num.get(choice, choice if choice in VALID_HARNESSES else by_num[default_num])

    if harness == "opencode":
        if not project_raw and _can_prompt():
            default_hint = prev_proj if prev_proj else "my-qwen4-app"
            project_raw = _ask(f"Project folder name or path (default: {default_hint}): ", default_hint)

    # Install OpenCode RIGHT NOW (before downloading 25-42 GiB weights!) if interactive
    if allow_install_now and harness == "opencode":
        if not _find_bin("opencode"):
            if _can_prompt():
                ans = _ask("`opencode` isn't installed yet. Auto-install OpenCode now? [Y/n]: ", "y").lower()
                install_cli = ans in ("y", "yes")
            if install_cli:
                ensure_harness_installed("opencode", auto_install=True)

    if not phone and _can_prompt():
        p_ans = _ask("Also enable Phone / LAN / Tailscale QR access? [y/N]: ", "n").lower()
        phone = p_ans in ("y", "yes")

    return {
        "harness": harness,
        "project": project_raw,
        "phone": phone,
        "install_cli": install_cli,
    }


def launch_harness_session(
    harness: str,
    project_dir: Path,
    port: int,
    health_data: Dict[str, Any],
    phone: bool,
    api_key: str,
) -> None:
    base_url = f"http://127.0.0.1:{port}/v1"
    root_url = f"http://127.0.0.1:{port}"
    ctx_window = int(health_data.get("max_seq") or 65536)

    if harness == "browser":
        print(f"\n=== qwen4_fast Browser Chat ready at {root_url} ===", flush=True)
        if phone and api_key:
            print_phone_access_info(port, api_key)
        elif os.environ.get("SSH_CONNECTION"):
            print(f"  SSH tunnel from your laptop: ssh -NL {port}:127.0.0.1:{port} <user>@<host>", flush=True)
        can_open = (sys.platform in ("darwin", "win32")) or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        if can_open:
            import webbrowser
            webbrowser.open(root_url)
        print(f"  Daemon stays warm in background (stop anytime with: qwen4 stop · logs: {SERVER_LOG})", flush=True)
        return

    created = scaffold_project_files(project_dir, harness, base_url, ctx_window)
    print(f"\n=== Project ready: {project_dir} ===", flush=True)
    if created:
        print(f"  Configured: {', '.join(created)}", flush=True)
    print(f"  Local API : {base_url} (context={ctx_window:,} tok)", flush=True)
    if phone and api_key:
        print_phone_access_info(port, api_key)

    if harness in ("api", "cline"):
        print(
            f"\n  Server is warm at {root_url} (OpenAI /v1 · Anthropic /v1/messages · OpenAI /v1/responses).\n"
            f"  Use `qwen4 status` to inspect or `qwen4 stop` to free GPU memory.",
            flush=True,
        )
        return

    bin_path = ensure_harness_installed(harness, auto_install=None)
    if not bin_path:
        print(
            f"\n  Server is running at {base_url}. Install `{harness}` and run it inside {project_dir} anytime!",
            flush=True,
        )
        return

    env = os.environ.copy()
    if harness in ("claude", "happy"):
        env.pop("ANTHROPIC_API_KEY", None)
        env["ANTHROPIC_BASE_URL"] = root_url
        env["ANTHROPIC_AUTH_TOKEN"] = "local"
        env["ANTHROPIC_MODEL"] = MODEL_ID
        env["ANTHROPIC_SMALL_FAST_MODEL"] = MODEL_ID
        env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = MODEL_ID
        env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = MODEL_ID
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        env["API_TIMEOUT_MS"] = "600000"
        launch_cmd = [bin_path] if harness == "happy" else [bin_path, "--model", MODEL_ID]
    elif harness == "codex":
        launch_cmd = [bin_path, "-p", "qwen4_fast"]
    elif harness == "opencode":
        launch_cmd = [bin_path]
    elif harness == "pi":
        launch_cmd = [bin_path, "--provider", "qwen4_fast", "--model", MODEL_ID]
    elif harness == "hermes":
        launch_cmd = [bin_path, "-m", MODEL_ID]
    elif harness == "openclaude":
        env["OPENAI_BASE_URL"] = base_url
        env["OPENAI_API_KEY"] = "local"
        env["OPENAI_MODEL"] = MODEL_ID
        launch_cmd = [bin_path]
    else:
        return

    print(f"\n  Launching {harness} in {project_dir} (Ctrl+C inside {harness} will NOT stop the server)...\n", flush=True)
    try:
        subprocess.run(launch_cmd, cwd=str(project_dir), env=env, check=False)
    except KeyboardInterrupt:
        pass
    print(
        f"\n  Exited {harness}. Local Qwen4 server is still warm on http://127.0.0.1:{port}!\n"
        f"  Re-enter instantly: `qwen4` (or `cd {project_dir} && {Path(bin_path).name}`)\n"
        f"  Free GPU memory   : `qwen4 stop`",
        flush=True,
    )


def install_qwen4_cli_shim(repo_root: Path, py_bin: str) -> Optional[Path]:
    """Install a lightweight Day-2 `qwen4` command into ~/.local/bin (or ~/.qwen4_fast/bin on Windows)."""
    if os.name == "nt":
        bin_dir = STATE_DIR / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        shim = bin_dir / "qwen4.cmd"
        shim.write_text(f'@echo off\r\n"{py_bin}" "{repo_root / "tools" / "scaffold.py"}" %*\r\n', encoding="utf-8")
        return shim
    bin_dir = Path.home() / ".local" / "bin"
    try:
        bin_dir.mkdir(parents=True, exist_ok=True)
        shim = bin_dir / "qwen4"
        shim.write_text(
            "#!/usr/bin/env bash\n"
            f'exec "{py_bin}" "{repo_root / "tools" / "scaffold.py"}" "$@"\n',
            encoding="utf-8",
        )
        shim.chmod(0o755)
        return shim
    except OSError:
        return None


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent

    # Support friendly Day-2 subcommands: `qwen4 stop`, `qwen4 status`, `qwen4 claude`, `qwen4 chat`, etc.
    argv = list(sys.argv[1:])
    if argv and not argv[0].startswith("-"):
        sub = argv[0].lower()
        rest = argv[1:]
        if sub == "stop":
            stop_daemon()
            return
        if sub == "status":
            show_daemon_status()
            return
        if sub in ("chat", "ui", "browser"):
            argv = ["--harness", "browser"] + rest
        elif sub in VALID_HARNESSES:
            argv = ["--harness", sub] + rest

    ap = argparse.ArgumentParser(description="qwen4_fast interactive harness launcher & project scaffolder")
    ap.add_argument("--models-dir", default=None, help="Path to models directory (auto-detects ~/.qwen4_fast/models or ./models)")
    ap.add_argument("--track", choices=["auto", "nvfp4", "iq3_xxs", "metal"], default="auto")
    ap.add_argument("--fp6", action="store_true")
    ap.add_argument("--fp4", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--harness", choices=sorted(VALID_HARNESSES), default="auto")
    ap.add_argument("--project", default="", help="Project folder name or path")
    ap.add_argument("--phone", "--lan", dest="phone", action="store_true", help="Expose on Tailscale/LAN with Bearer token + QR code")
    ap.add_argument("--collect-choices", default="", help="Collect interactive choices up front and write JSON to this path")
    ap.add_argument("--apply-choices", default="", help="Load choices from JSON written by --collect-choices")
    ap.add_argument("--install-shim", action="store_true", help="Install Day-2 `qwen4` CLI shim and exit")
    ap.add_argument("--status", action="store_true", help="Show warm server daemon status")
    ap.add_argument("--stop", action="store_true", help="Stop warm server daemon and free GPU memory")
    ap.add_argument("--dry-run", action="store_true", help="Scaffold files without booting the GPU server")
    args = ap.parse_args(argv)

    if args.stop:
        stop_daemon()
        return
    if args.status:
        show_daemon_status()
        return
    if args.install_shim:
        p = install_qwen4_cli_shim(repo_root, sys.executable)
        if p:
            print(f"  ✓ Installed Day-2 command: {p}", flush=True)
        return

    if args.collect_choices:
        choices = collect_choices_interactive(
            default_harness=args.harness,
            default_project=args.project,
            default_phone=args.phone,
            allow_install_now=not args.dry_run,
        )
        _save_json(Path(args.collect_choices), choices)
        return

    prev = _load_json(STATE_FILE)
    if args.apply_choices and Path(args.apply_choices).exists():
        choices = _load_json(Path(args.apply_choices))
        harness = choices.get("harness", args.harness)
        project_raw = choices.get("project", args.project)
        phone = bool(choices.get("phone", args.phone))
    else:
        choices = collect_choices_interactive(
            default_harness=args.harness,
            default_project=args.project,
            default_phone=args.phone,
            allow_install_now=not args.dry_run,
        )
        harness = choices["harness"]
        project_raw = choices["project"]
        phone = bool(choices["phone"])

    # Resolve models_dir cleanly without ever duplicating weights
    models_dir = args.models_dir or prev.get("models_dir")
    if not models_dir:
        try:
            sys.path.insert(0, str(repo_root / "tools"))
            import download_weights as dw
            t = "iq3_xxs" if args.track in ("metal", "iq3_xxs", "auto") else "nvfp4"
            p, _ = dw.resolve_models_dir(None, t, repo_root)
            models_dir = str(p)
        except Exception:
            models_dir = str(repo_root / "models")

    track = args.track if args.track != "auto" else prev.get("track", "auto")
    prec_flag = "--fp4" if args.fp4 else ("--fp6" if args.fp6 else prev.get("prec_flag", "--fp6"))
    project_dir = resolve_project_dir(project_raw, repo_root)

    # Save choices for instant Day-2 relaunch!
    st = _load_json(STATE_FILE)
    st.update({
        "harness": harness,
        "project_dir": str(project_dir),
        "models_dir": str(models_dir),
        "track": track,
        "prec_flag": prec_flag,
        "port": args.port,
        "phone": phone,
    })
    _save_json(STATE_FILE, st)
    install_qwen4_cli_shim(repo_root, sys.executable)

    if args.dry_run:
        ctx_win = 262144 if track == "nvfp4" else (16384 if track == "metal" else 65536)
        base_url = f"http://127.0.0.1:{args.port}/v1"
        created = scaffold_project_files(project_dir, harness, base_url, ctx_win)
        print(f"[dry-run] harness={harness} project={project_dir} ctx={ctx_win} created={created}")
        return

    bind_host = "0.0.0.0" if phone else args.host
    api_key = _ensure_api_token() if (phone or bind_host not in ("127.0.0.1", "localhost")) else ""

    serve_script = repo_root / "tools" / "serve.py"
    active_port, health_data, _ = start_or_reuse_daemon(
        serve_script=serve_script,
        models_dir=str(models_dir),
        track=track,
        prec_flag=prec_flag,
        host=bind_host,
        port=args.port,
        api_key=api_key,
    )
    launch_harness_session(
        harness=harness,
        project_dir=project_dir,
        port=active_port,
        health_data=health_data,
        phone=phone,
        api_key=api_key,
    )


if __name__ == "__main__":
    main()
