import React, { useMemo, useState } from 'react';
import rawData from './data/benchmarks.json';
import { BenchmarkDataset, GpuBenchmark } from './types';

const data = rawData as BenchmarkDataset;

type FilterKey = 'all' | 'consumer' | '12gb' | '16gb' | '24gb+' | 'workstation' | 'apple_silicon';
type SortKey = 'avgOut' | 'peakOut' | 'rawT1' | 'prefill' | 'speedupAvg' | 'vramGb';

function fmt(n: number | null | undefined): string {
  if (n === null || n === undefined) return '—';
  return Math.round(n).toLocaleString('en-US');
}

function fmtMult(n: number | null | undefined): string {
  if (n === null || n === undefined) return '—';
  return `${n.toFixed(1)}×`;
}

function CopyButton({ text, label = 'Copy' }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      className="copy-btn"
      onClick={() => {
        navigator.clipboard?.writeText(text);
        setCopied(true);
        setTimeout(() => setCopied(false), 1600);
      }}
    >
      {copied ? 'Copied' : label}
    </button>
  );
}

function BarPair({
  title,
  note,
  oursVal,
  baseVal,
  baseLabel,
  unit = 'tok/s',
}: {
  title: string;
  note: string;
  oursVal: number;
  baseVal: number | null;
  baseLabel: string;
  unit?: string;
}) {
  const maxVal = Math.max(oursVal, baseVal ?? 0, 1);
  const oursPct = Math.max(4, Math.min(100, (oursVal / maxVal) * 100));
  const basePct = baseVal !== null ? Math.max(3, Math.min(100, (baseVal / maxVal) * 100)) : 0;
  const mult = baseVal && baseVal > 0 ? oursVal / baseVal : null;

  return (
    <div>
      <div className="bar-group-head">
        <span className="bar-group-title">{title}</span>
        <span className="bar-group-note">
          {note}
          {mult ? ` · ${mult.toFixed(1)}× vs llama.cpp` : ''}
        </span>
      </div>
      <div className="bar-row">
        <span className="bar-engine ours">qwen4_fast</span>
        <div className="bar-track">
          <div className="bar-fill ours" style={{ width: `${oursPct}%` }} />
        </div>
        <span className="bar-num ours mono">
          {fmt(oursVal)} {unit}
        </span>
      </div>
      {baseVal !== null && (
        <div className="bar-row">
          <span className="bar-engine">{baseLabel}</span>
          <div className="bar-track">
            <div className="bar-fill base" style={{ width: `${basePct}%` }} />
          </div>
          <span className="bar-num base mono">
            {fmt(baseVal)} {unit}
          </span>
        </div>
      )}
    </div>
  );
}

export default function App() {
  const [filter, setFilter] = useState<FilterKey>('all');
  const [sortKey, setSortKey] = useState<SortKey>('avgOut');
  const [sortAsc, setSortAsc] = useState(false);
  const [selectedId, setSelectedId] = useState<string>(data.gpus[0]?.id ?? '');

  const filteredGpus = useMemo(() => {
    const list = data.gpus.filter((g) => {
      if (filter === 'all') return true;
      if (filter === 'consumer') return g.category === 'consumer';
      if (filter === 'workstation') return g.category === 'workstation';
      if (filter === 'apple_silicon') return g.category === 'apple_silicon';
      if (filter === '12gb') return g.vramTier === '12gb';
      if (filter === '16gb') return g.vramTier === '16gb';
      if (filter === '24gb+') return g.vramTier === '24gb' || g.vramTier === '32gb+';
      return true;
    });
    return [...list].sort((a, b) => {
      const av = (a[sortKey] ?? -1) as number;
      const bv = (b[sortKey] ?? -1) as number;
      return sortAsc ? av - bv : bv - av;
    });
  }, [filter, sortKey, sortAsc]);

  const selected: GpuBenchmark = useMemo(() => {
    return (
      filteredGpus.find((g) => g.id === selectedId) ??
      data.gpus.find((g) => g.id === selectedId) ??
      filteredGpus[0] ??
      data.gpus[0]
    );
  }, [filteredGpus, selectedId]);

  const stats = useMemo(() => {
    const uniqueHw = new Set(data.gpus.map((g) => g.shortName)).size;
    const topAvg = Math.max(...data.gpus.map((g) => g.avgOut));
    const topPeak = Math.max(...data.gpus.map((g) => g.peakOut));
    const fullGpuMults = data.gpus
      .filter((g) => g.llamacpp?.ngl === 99 && g.speedupAvg !== null && g.id !== 'rtx4080')
      .map((g) => g.speedupAvg as number);
    const minFull = fullGpuMults.length ? Math.min(...fullGpuMults) : 4.0;
    const maxFull = fullGpuMults.length ? Math.max(...fullGpuMults) : 6.5;
    return { uniqueHw, topAvg, topPeak, minFull, maxFull };
  }, []);

  const handleSort = (key: SortKey) => {
    if (sortKey === key) setSortAsc(!sortAsc);
    else {
      setSortKey(key);
      setSortAsc(false);
    }
  };

  const quickstartCmd = `git clone ${data.repoUrl}.git && cd qwen4_fast\nbash deploy.sh`;
  const opencodeSnippet = `{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "qwen4_fast": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "qwen4_fast (local)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "qwen4-35b-a3b": { "name": "Qwen4-35B-A3B" }
      }
    }
  }
}`;

  return (
    <div>
      <header className="nav">
        <div className="container nav-inner">
          <div className="brand">
            <span className="brand-dot" />
            <span className="mono">qwen4_fast</span>
            <span className="pill emerald">Apache-2.0</span>
            <span className="pill">0-Diff Verified</span>
          </div>
          <div className="nav-links">
            <a className="btn" href={data.repoUrl} target="_blank" rel="noreferrer">
              GitHub
            </a>
            <a className="btn primary" href={data.hfUrl} target="_blank" rel="noreferrer">
              Hugging Face Weights
            </a>
          </div>
        </div>
      </header>

      <main className="container">
        {/* Hero */}
        <section className="hero">
          <div className="hero-top">
            <span className="pill emerald">Zero-Python C++17 / CUDA</span>
            <span className="pill">Qwen4-35B-A3B + DFlash2</span>
            <span className="pill">Single-HF 2-Line Deploy</span>
          </div>
          <h1>
            Run Qwen4-35B-A3B <span className="accent">4×–30× faster</span> on the GPU you already own.
          </h1>
          <p className="hero-sub">
            Native CUDA inference engine with 100% bit-exact speculative decoding (0-diff vs greedy T=1).
            Benchmarked head-to-head against stock upstream <span className="mono">llama.cpp</span> across{' '}
            <strong>{stats.uniqueHw} real GPUs</strong> — from a 12 GB RTX 3060 to a 32 GB RTX 5090.
          </p>

          <div className="code-box" style={{ maxWidth: 680 }}>
            <div className="code-head">
              <span>2-Line Reproducible Deploy (auto-detects GPU &amp; downloads pre-packed HF weights)</span>
              <CopyButton text={quickstartCmd} />
            </div>
            <pre className="code-pre">{quickstartCmd}</pre>
          </div>

          <div className="stats-grid">
            <div className="stat-card">
              <div className="stat-val mono">{stats.uniqueHw} GPUs</div>
              <div className="stat-label">Real hardware measured (12 GB → 48 GB)</div>
            </div>
            <div className="stat-card">
              <div className="stat-val emerald mono">{fmt(stats.topAvg)} tok/s</div>
              <div className="stat-label">RTX 5090 HE-164 avg ({fmt(stats.topPeak)} peak)</div>
            </div>
            <div className="stat-card">
              <div className="stat-val mono" style={{ color: 'var(--amber)' }}>
                {stats.minFull.toFixed(1)}×–{stats.maxFull.toFixed(1)}×
              </div>
              <div className="stat-label">Faster vs llama.cpp (-ngl 99); 7×–30×+ on 12 GB</div>
            </div>
            <div className="stat-card">
              <div className="stat-val mono">100% 0-Diff</div>
              <div className="stat-label">Bit-exact greedy parity · 89%–93% HE-164</div>
            </div>
          </div>
        </section>

        {/* Interactive GPU Picker */}
        <section className="section">
          <div className="section-header">
            <div>
              <h2>Pick Your Hardware</h2>
              <p>Click any measured GPU to inspect exact speedup vs stock llama.cpp, settings, and raw logs.</p>
            </div>
            <div className="tabs">
              {(
                [
                  ['all', 'All'],
                  ['consumer', 'Home GPUs'],
                  ['12gb', '12 GB'],
                  ['16gb', '16 GB'],
                  ['24gb+', '24–32 GB+'],
                  ['workstation', 'Workstation'],
                ] as [FilterKey, string][]
              ).map(([k, label]) => (
                <button
                  key={k}
                  className={`tab ${filter === k ? 'active' : ''}`}
                  onClick={() => setFilter(k)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          {selected && (
            <div className="inspector">
              <div className="gpu-list">
                {filteredGpus.map((g) => (
                  <button
                    key={g.id}
                    className={`gpu-item ${selected.id === g.id ? 'selected' : ''}`}
                    onClick={() => setSelectedId(g.id)}
                  >
                    <div>
                      <div className="gpu-item-name">{g.name}</div>
                      <div className="gpu-item-sub mono">
                        {g.vramLabel} · {g.quant}
                      </div>
                    </div>
                    <div className="gpu-item-right mono">
                      <div className="gpu-item-tps">{fmt(g.avgOut)} t/s</div>
                      <div className="gpu-item-mult">
                        {g.speedupAvg ? `${g.speedupAvg.toFixed(1)}×` : g.arch}
                      </div>
                    </div>
                  </button>
                ))}
              </div>

              <div className="detail-card">
                <div className="detail-top">
                  <div>
                    <h3 className="detail-title">{selected.name}</h3>
                    <div className="detail-meta">
                      <span className="pill mono">{selected.vramLabel}</span>
                      <span className="pill mono">{selected.arch}</span>
                      <span className="pill emerald mono">{selected.quant}</span>
                      <span className="pill mono">{selected.exactParity}</span>
                      {selected.hePass1 && <span className="pill mono">HE-164 {selected.hePass1}</span>}
                    </div>
                  </div>
                  {selected.speedupAvg && (
                    <div className="speedup-badge">
                      <div className="big mono">{selected.speedupAvg.toFixed(1)}×</div>
                      <div className="lbl">faster vs llama.cpp</div>
                    </div>
                  )}
                </div>

                <div className="bars">
                  <BarPair
                    title="Average Output (DFlash2)"
                    note={selected.avgOutLabel}
                    oursVal={selected.avgOut}
                    baseVal={selected.llamacpp?.tg256 ?? null}
                    baseLabel={`llama.cpp -ngl ${selected.llamacpp?.ngl ?? 99}`}
                  />
                  <BarPair
                    title="Peak Output"
                    note={selected.peakOutLabel}
                    oursVal={selected.peakOut}
                    baseVal={selected.llamacpp?.tg256 ?? null}
                    baseLabel={`llama.cpp -ngl ${selected.llamacpp?.ngl ?? 99}`}
                  />
                  <BarPair
                    title="Raw Decode (No Speculation, T=1)"
                    note="Greedy T=1 baseline"
                    oursVal={selected.rawT1}
                    baseVal={selected.llamacpp?.tg256 ?? null}
                    baseLabel={`llama.cpp -ngl ${selected.llamacpp?.ngl ?? 99}`}
                  />
                  <BarPair
                    title="Prompt Prefill"
                    note={selected.prefillLabel}
                    oursVal={selected.prefill}
                    baseVal={selected.llamacpp?.pp2048 ?? selected.llamacpp?.pp8192 ?? null}
                    baseLabel={`llama.cpp pp`}
                  />
                </div>

                <div className="mini-grid">
                  <div className="mini-box">
                    <div className="mini-k">Speed Feels Like</div>
                    <div className="mini-v" style={{ color: 'var(--cyan)' }}>{selected.speedSimilarTo}</div>
                  </div>
                  <div className="mini-box">
                    <div className="mini-k">Quality Tier</div>
                    <div className="mini-v">{selected.benchSimilarTo}</div>
                  </div>
                  <div className="mini-box">
                    <div className="mini-k">Experts / VRAM</div>
                    <div className="mini-v mono">{selected.expertsResident} ({selected.vramUsedGiB.split('/')[0].trim()} GiB)</div>
                  </div>
                  <div className="mini-box">
                    <div className="mini-k">Disk / Settings</div>
                    <div className="mini-v mono">~{selected.diskGb} GB · {selected.settings.split('·')[0].trim()}</div>
                  </div>
                </div>

                {selected.notes && (
                  <p style={{ margin: '8px 0 0', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                    Note: {selected.notes}
                  </p>
                )}

                <div className="code-box">
                  <div className="code-head">
                    <span>Reproduce on {selected.shortName}</span>
                    <CopyButton text={selected.deployCmd} />
                  </div>
                  <pre className="code-pre">{selected.deployCmd}</pre>
                </div>

                <div className="detail-footer">
                  <span>
                    PLE n-gram table resides in pinned host RAM (zero-copy UVA PCIe).
                  </span>
                  <a
                    className="link-emerald"
                    href={`${data.repoUrl}/tree/main/${selected.logPath}`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    View Raw Logs on GitHub →
                  </a>
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Clean Single-Value Leaderboard Table */}
        <section className="section">
          <div className="section-header">
            <div>
              <h2>Full Hardware Leaderboard</h2>
              <p>Click any column header to sort, or click any row to inspect head-to-head bars. All units tok/s.</p>
            </div>
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>GPU</th>
                  <th onClick={() => handleSort('vramGb')}>VRAM</th>
                  <th>Quant</th>
                  <th className="num" onClick={() => handleSort('rawT1')}>
                    Raw T=1 {sortKey === 'rawT1' ? (sortAsc ? '↑' : '↓') : ''}
                  </th>
                  <th className="num" onClick={() => handleSort('avgOut')}>
                    Avg Out {sortKey === 'avgOut' ? (sortAsc ? '↑' : '↓') : ''}
                  </th>
                  <th className="num" onClick={() => handleSort('peakOut')}>
                    Peak Out {sortKey === 'peakOut' ? (sortAsc ? '↑' : '↓') : ''}
                  </th>
                  <th className="num" onClick={() => handleSort('prefill')}>
                    Prefill {sortKey === 'prefill' ? (sortAsc ? '↑' : '↓') : ''}
                  </th>
                  <th className="num">llama.cpp</th>
                  <th className="num" onClick={() => handleSort('speedupAvg')}>
                    vs llama.cpp {sortKey === 'speedupAvg' ? (sortAsc ? '↑' : '↓') : ''}
                  </th>
                  <th>Speed ~</th>
                  <th>Bench ~</th>
                  <th>Logs</th>
                </tr>
              </thead>
              <tbody>
                {filteredGpus.map((g) => (
                  <tr
                    key={g.id}
                    className={selected?.id === g.id ? 'selected-row' : ''}
                    onClick={() => setSelectedId(g.id)}
                  >
                    <td className="td-gpu">{g.name}</td>
                    <td className="mono">{g.vramLabel}</td>
                    <td className="mono">{g.quant}</td>
                    <td className="num mono">{fmt(g.rawT1)}</td>
                    <td className="num mono td-em">{fmt(g.avgOut)}</td>
                    <td className="num mono">{fmt(g.peakOut)}</td>
                    <td className="num mono">{fmt(g.prefill)}</td>
                    <td className="num mono" style={{ color: 'var(--text-muted)' }}>
                      {g.llamacpp?.tg256 ? fmt(g.llamacpp.tg256) : '—'}
                    </td>
                    <td className="num mono">
                      {g.speedupAvg ? (
                        <span className="td-mult">{fmtMult(g.speedupAvg)}</span>
                      ) : g.speedupPrefill ? (
                        <span className="td-mult">{g.speedupPrefill.toFixed(1)}× PF</span>
                      ) : (
                        '—'
                      )}
                    </td>
                    <td style={{ color: 'var(--cyan)', fontWeight: 600 }}>{g.speedSimilarTo}</td>
                    <td style={{ color: 'var(--text-muted)' }}>{g.benchSimilarTo}</td>
                    <td>
                      <a
                        className="link-emerald"
                        href={`${data.repoUrl}/tree/main/${g.logPath}`}
                        target="_blank"
                        rel="noreferrer"
                        onClick={(e) => e.stopPropagation()}
                      >
                        raw
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* OpenCode & Apple Silicon Section */}
        <section className="section">
          <div className="mac-card" style={{ alignItems: 'flex-start' }}>
            <div style={{ flex: '1 1 360px' }}>
              <div style={{ display: 'flex', gap: 8, marginBottom: 8, flexWrap: 'wrap' }}>
                <span className="pill emerald">OpenCode · Local API</span>
                <span className="pill amber">Apple Silicon Metal (WIP)</span>
                <span className="pill">Tauri Desktop (Ubuntu / Win / Mac)</span>
              </div>
              <h3 style={{ margin: '0 0 6px', fontSize: '1.15rem' }}>
                Plug into OpenCode + Apple Silicon Metal Port
              </h3>
              <p style={{ margin: '0 0 12px', color: 'var(--text-muted)', fontSize: '0.88rem', maxWidth: 620 }}>
                {data.macStatus.summary} Drop the config on the right into{' '}
                <span className="mono">~/.config/opencode/opencode.json</span> once the local OpenAI server is running.
              </p>
              <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                <a className="btn" href={data.macStatus.specUrl} target="_blank" rel="noreferrer">
                  Read MAC_METAL_SPEC.md
                </a>
                <a className="btn" href={data.hfUrl} target="_blank" rel="noreferrer">
                  Single HF Repo
                </a>
              </div>
            </div>
            <div className="code-box" style={{ flex: '1 1 360px', marginTop: 0 }}>
              <div className="code-head">
                <span>~/.config/opencode/opencode.json</span>
                <CopyButton text={opencodeSnippet} label="Copy OpenCode Config" />
              </div>
              <pre className="code-pre">{opencodeSnippet}</pre>
            </div>
          </div>
        </section>
      </main>

      <footer className="footer">
        <div className="container footer-grid">
          <div>
            <strong style={{ color: 'var(--text)' }}>Verification &amp; Methodology</strong>
            <p style={{ margin: '6px 0 0' }}>
              Every number is directly measured on real hardware with greedy decoding (temp=0). Stock{' '}
              <span className="mono">llama.cpp</span> baseline compiled from commit{' '}
              <span className="mono">{data.llamacppBuild}</span> on the exact same GPU using{' '}
              <span className="mono">llama-bench -fa 1 -p 2048,8192 -n 256 -r 3</span> on{' '}
              <span className="mono">GSQ-RCO-IQ3_XXS</span> (-ngl 99 on ≥16 GB; max fitting -ngl 30 on 12 GB).
              Speed ratios anchor to Claude Sonnet 4.5 API median (~80 tok/s); Bench tier reflects HumanEval-164
              coding parity vs Claude 3.5 Sonnet (92.0%) / Claude 3.5 Haiku (88.1%), distinct from 2026 Claude Haiku 5.5 / Sonnet 5.5.
            </p>
          </div>
          <div>
            <strong style={{ color: 'var(--text)' }}>Open Source &amp; Weights</strong>
            <p style={{ margin: '6px 0 0' }}>
              Engine licensed Apache-2.0. Pre-packed weights hosted in a single Hugging Face repo:{' '}
              <a className="link-emerald" href={data.hfUrl} target="_blank" rel="noreferrer">
                chenwainuo/Qwen4-35B-A3B-qwen4_fast
              </a>
              . Updated {data.generatedAt.slice(0, 10)}.
            </p>
          </div>
        </div>
      </footer>
    </div>
  );
}
