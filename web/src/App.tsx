import { Fragment, MouseEvent, ReactNode, useEffect, useMemo, useRef, useState } from 'react';
import rawData from './data/benchmarks.json';
import { BenchmarkDataset, GpuBenchmark } from './types';

const data = rawData as BenchmarkDataset;

type CategoryKey = GpuBenchmark['category'];

interface GpuGroup {
  shortName: string;
  category: CategoryKey;
  vramLabel: string;
  variants: GpuBenchmark[];
  best: GpuBenchmark;
}

const CATEGORY_LABELS: Record<CategoryKey, string> = {
  consumer: 'Home',
  workstation: 'Workstation',
  apple_silicon: 'Apple Silicon',
};

const CATEGORY_ORDER: CategoryKey[] = ['consumer', 'workstation', 'apple_silicon'];

const KLD_RECEIPT = 'benchmarks/quality/kld_vs_bf16.json';
const VERIFY_ASOF = data.generatedAt.slice(0, 10);

type KldRow = {
  q: string;
  mean: string;
  median?: string;
  ppl: string;
  dppl?: string;
  top1: string;
  top5: string;
};

const KLD_WIKI: KldRow[] = [
  { q: 'Unsloth UD-Q4_K_M', mean: '0.0612', ppl: '9.1113', dppl: '+0.0186', top1: '88.8%', top5: '99.6%' },
  { q: 'NVFP4+MXFP6 (--fp6)', mean: '0.0957', ppl: '9.1217', dppl: '+0.0290', top1: '86.3%', top5: '99.2%' },
  { q: 'GSQ-RCO IQ3_XXS', mean: '0.1835', ppl: '9.3750', dppl: '+0.2823', top1: '82.8%', top5: '98.0%' },
];

const KLD_CHAT: KldRow[] = [
  { q: 'Unsloth UD-Q4_K_M', mean: '0.0214', median: '0.00020', ppl: '1.9747', top1: '97.5%', top5: '99.95%' },
  { q: 'NVFP4+MXFP6 (--fp6)', mean: '0.0319', median: '0.00034', ppl: '1.9651', top1: '96.3%', top5: '99.89%' },
  { q: 'GSQ-RCO IQ3_XXS', mean: '0.0543', median: '0.00050', ppl: '1.9698', top1: '94.8%', top5: '99.84%' },
];

const METAL_W13_DATA = {
  prefill: '214.4 tok/s',
  editAccept: '14.07×',
  editDelta: '+47% vs Wave 12',
  draft: '5.65 ms',
  draftNote: '1.50× faster via --df-vocab 98304',
  rawT1: '19.4 tok/s',
  ceiling: '9.76 GiB',
  ceilingNote: '16 GB Mac · wired MTLBuffer',
  parity: '10/10',
  parityNote: '0-DIFF',
} as const;

const METAL_W13 = [
  { label: 'Prefill (pp8192)', val: METAL_W13_DATA.prefill, meta: '' },
  { label: 'SamLookup T=64 edit accept', val: METAL_W13_DATA.editAccept, meta: METAL_W13_DATA.editDelta },
  { label: 'DFlash2 draft', val: METAL_W13_DATA.draft, meta: METAL_W13_DATA.draftNote },
  { label: 'Raw decode (T=1)', val: METAL_W13_DATA.rawT1, meta: '' },
  { label: 'Safe desktop ceiling', val: METAL_W13_DATA.ceiling, meta: METAL_W13_DATA.ceilingNote },
  { label: 'Speculative parity', val: METAL_W13_DATA.parity, meta: METAL_W13_DATA.parityNote },
] as const;

const METAL_W12_DATA = {
  avg: '56.6 tok/s',
  peak: '69.8',
  he: '91.5%',
  parity: '34/34 0-DIFF',
} as const;

const METAL_W12 = `${METAL_W12_DATA.avg} HE-164 avg · ${METAL_W12_DATA.peak} peak · ${METAL_W12_DATA.he} HE · ${METAL_W12_DATA.parity}`;

const METAL_LINE = [
  `Wave 13: ${METAL_W13_DATA.prefill} pp8192 prefill, ${METAL_W13_DATA.rawT1} raw T=1, ${METAL_W13_DATA.editAccept} SamLookup T=64 edit accept (${METAL_W13_DATA.editDelta}), ${METAL_W13_DATA.draft} DFlash2 draft, ${METAL_W13_DATA.parity} ${METAL_W13_DATA.parityNote}.`,
  `Wave 12 overnight HE-164: ${METAL_W12_DATA.avg} avg / ${METAL_W12_DATA.peak} peak, ${METAL_W12_DATA.he} HE, ${METAL_W12_DATA.parity}.`,
].join(' ');

const DAY2: [string, string][] = [
  ['qwen4', 'Launch your configured local setup (<1s if daemon is warm)'],
  ['qwen4 connect <tool>', 'Preview, write, or smoke-check harness configs (OpenCode, Claude Code, Codex, Hermes, Pi)'],
  ['qwen4 doctor', 'Run GPU, binary, weights, harness & live server diagnostics'],
  ['qwen4 update', 'Check for or install latest prebuilt qwen4_fast release binaries'],
];

const rtx5090Fp6 = data.gpus.find((g) => g.id === 'rtx5090_fp6');
const canonicalFp6He = rtx5090Fp6?.hePass1?.match(/\(([^)]+)\)/)?.[1] ?? rtx5090Fp6?.hePass1 ?? '—';

const minWikiKld = Math.min(...KLD_WIKI.map((r) => Number(r.mean)).filter(Number.isFinite));
const minChatKld = Math.min(...KLD_CHAT.map((r) => Number(r.mean)).filter(Number.isFinite));

function fmtTps(n: number | null | undefined): string {
  if (n === null || n === undefined) return '—';
  if (n < 5) return n.toFixed(2);
  if (n < 10) return n.toFixed(1);
  return Math.round(n).toLocaleString('en-US');
}

function fmtMult(n: number | null | undefined): string {
  if (n === null || n === undefined) return '—';
  return `${n.toFixed(1)}×`;
}

function fmtExperts(raw: string): string {
  if (raw === '100% VRAM') return '100% experts in VRAM';
  if (raw.includes('VRAM') && !raw.toLowerCase().includes('expert')) {
    return raw.replace('VRAM', 'experts in VRAM');
  }
  return raw;
}

function fmtSpeedRef(raw: string): string {
  return raw.includes('Claude') ? raw : raw.replace('Sonnet', 'Claude Sonnet');
}

function fmtQuantShort(raw: string): string {
  return raw.split(' ')[0];
}

function fmtMaxCtxShort(gpu: GpuBenchmark): string {
  if (gpu.category === 'apple_silicon') return gpu.vramGb >= 24 ? 'Up to 64K ctx' : '16K ctx (64K on 24 GB+)';
  return gpu.vramGb >= 24 ? 'Up to 1M ctx' : 'Up to 256K ctx';
}

function fmtMaxCtxDetail(gpu: GpuBenchmark): string {
  if (gpu.category === 'apple_silicon') return '16K–64K (INT8 KV)';
  if (gpu.track === 'nvfp4') return '1M (64K BF16 · 512K FP8 · 1M INT4)';
  if (gpu.vramGb >= 24) return '1M (64K BF16 · 1M INT4)';
  return 'Up to 256K';
}

function NA() {
  return (
    <span title="Not measured">
      <span aria-hidden="true">—</span>
      <span className="sr-only">Not measured</span>
    </span>
  );
}

function HeroHorizon() {
  return (
    <svg
      className="hero-horizon"
      viewBox="0 0 880 420"
      preserveAspectRatio="xMaxYMax slice"
      aria-hidden="true"
      focusable="false"
    >
      <g fill="none" strokeWidth={1}>
        <circle cx="742" cy="128" r="112" stroke="#ece5d8" strokeOpacity="0.045" />
        <circle cx="742" cy="128" r="96" stroke="#ece5d8" strokeOpacity="0.09" />
        <circle cx="754" cy="120" r="96" stroke="#ece5d8" strokeOpacity="0.05" />
        <path d="M 658.86 176 A 96 96 0 0 0 790 211.14" stroke="#d49b4b" strokeOpacity="0.32" />
        <path d="M0 356 C150 330 270 318 400 330 S640 368 880 322" stroke="#ece5d8" strokeOpacity="0.10" />
        <path d="M0 380 C130 368 280 354 440 364 S720 392 880 356" stroke="#ece5d8" strokeOpacity="0.07" />
        <path d="M0 402 C170 396 320 388 480 396 S760 410 880 392" stroke="#ece5d8" strokeOpacity="0.05" />
      </g>
    </svg>
  );
}

function TableWrap({ label, children }: { label: string; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [fade, setFade] = useState<'none' | 'left' | 'right' | 'both'>('none');

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () => {
      const max = el.scrollWidth - el.clientWidth;
      if (max <= 1) {
        setFade('none');
        return;
      }
      const l = el.scrollLeft > 1;
      const r = el.scrollLeft < max - 1;
      setFade(l && r ? 'both' : r ? 'right' : l ? 'left' : 'none');
    };
    update();
    el.addEventListener('scroll', update, { passive: true });
    const ro = new ResizeObserver(update);
    ro.observe(el);
    if (el.firstElementChild) ro.observe(el.firstElementChild);
    return () => {
      el.removeEventListener('scroll', update);
      ro.disconnect();
    };
  }, []);

  return (
    <div className="bench-table-wrap" data-fade={fade}>
      <div
        className="bench-scroll"
        ref={ref}
        role="region"
        aria-label={label}
        tabIndex={fade === 'none' ? undefined : 0}
      >
        {children}
      </div>
    </div>
  );
}

function CopyButton({ text }: { text: string }) {
  const [status, setStatus] = useState<'idle' | 'copied' | 'failed'>('idle');

  const handleCopy = async () => {
    let ok = false;
    try {
      if (window.isSecureContext && navigator.clipboard) {
        await navigator.clipboard.writeText(text);
        ok = true;
      }
    } catch {
      ok = false;
    }
    if (!ok) {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.className = 'sr-only';
      document.body.appendChild(ta);
      ta.select();
      try {
        ok = document.execCommand('copy');
      } catch {
        ok = false;
      }
      ta.remove();
    }
    setStatus(ok ? 'copied' : 'failed');
    setTimeout(() => setStatus('idle'), 1600);
  };

  return (
    <button
      type="button"
      className={`copy-btn ${status === 'copied' ? 'copied' : ''}`}
      onClick={handleCopy}
    >
      {status === 'copied' ? 'Copied' : status === 'failed' ? 'Copy failed' : 'Copy'}
    </button>
  );
}

export default function App() {
  const spotlightRef = useRef<HTMLElement>(null);

  const { groupsByCategory, availableCategories, uniqueGpuCount, maxAvgOut } = useMemo(() => {
    const byCat: Record<CategoryKey, GpuGroup[]> = {
      consumer: [],
      workstation: [],
      apple_silicon: [],
    };

    for (const cat of CATEGORY_ORDER) {
      const catItems = data.gpus.filter((g) => g.category === cat);
      const map = new Map<string, GpuBenchmark[]>();
      for (const item of catItems) {
        const list = map.get(item.shortName) ?? [];
        list.push(item);
        map.set(item.shortName, list);
      }

      const groups: GpuGroup[] = Array.from(map.entries()).map(([shortName, variants]) => {
        const sorted = [...variants].sort((a, b) => b.avgOut - a.avgOut);
        return {
          shortName,
          category: cat,
          vramLabel: sorted[0].vramLabel,
          variants: sorted,
          best: sorted[0],
        };
      });

      groups.sort((a, b) => b.best.avgOut - a.best.avgOut);
      byCat[cat] = groups;
    }

    const categories = CATEGORY_ORDER.filter((cat) => byCat[cat].length > 0);
    const totalUnique = categories.reduce((sum, cat) => sum + byCat[cat].length, 0);
    const topAvg = Math.max(...data.gpus.map((g) => g.avgOut), 1);

    return {
      groupsByCategory: byCat,
      availableCategories: categories,
      uniqueGpuCount: totalUnique,
      maxAvgOut: topAvg,
    };
  }, []);

  const [pageTab, setPageTab] = useState<'overview' | 'benchmarks'>(() =>
    typeof window !== 'undefined' && window.location.hash === '#benchmarks' ? 'benchmarks' : 'overview',
  );
  const [category, setCategory] = useState<CategoryKey>(availableCategories[0] ?? 'consumer');
  const [demoTab, setDemoTab] = useState<'twoline' | 'fp6' | 'iq3' | 'ui'>('twoline');
  const [osTab, setOsTab] = useState<'linux' | 'windows'>(() =>
    typeof navigator !== 'undefined' && /Win/i.test(navigator.userAgent) ? 'windows' : 'linux',
  );
  const prefersReducedMotion =
    typeof window !== 'undefined' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const switchPageTab = (next: 'overview' | 'benchmarks') => {
    setPageTab(next);
    if (typeof window !== 'undefined') {
      const targetHash = next === 'benchmarks' ? '#benchmarks' : '';
      window.history.replaceState(null, '', window.location.pathname + targetHash);
      const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      window.scrollTo({ top: 0, behavior: reduce ? 'auto' : 'smooth' });
    }
  };

  const jumpToMetal = (e: MouseEvent<HTMLAnchorElement>) => {
    e.preventDefault();
    const go = () => {
      const el = document.getElementById('metal-w13');
      if (!el) return;
      const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      el.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' });
      el.focus({ preventScroll: true });
    };
    if (pageTab !== 'benchmarks') {
      setPageTab('benchmarks');
      if (typeof window !== 'undefined') {
        window.history.replaceState(null, '', `${window.location.pathname}#benchmarks`);
      }
      requestAnimationFrame(() => requestAnimationFrame(go));
    } else {
      go();
    }
  };

  const [selectedId, setSelectedId] = useState<string>(
    groupsByCategory[availableCategories[0] ?? 'consumer']?.[0]?.best.id ?? data.gpus[0]?.id ?? '',
  );

  const activeGroups = groupsByCategory[category] ?? [];

  const selectedGroup: GpuGroup | undefined = useMemo(() => {
    return (
      activeGroups.find((grp) => grp.variants.some((v) => v.id === selectedId)) ?? activeGroups[0]
    );
  }, [activeGroups, selectedId]);

  const selected: GpuBenchmark | undefined = useMemo(() => {
    if (!selectedGroup) return data.gpus[0];
    return selectedGroup.variants.find((v) => v.id === selectedId) ?? selectedGroup.best;
  }, [selectedGroup, selectedId]);

  const handleCategoryChange = (next: CategoryKey) => {
    setCategory(next);
    const first = groupsByCategory[next]?.[0]?.best;
    if (first) setSelectedId(first.id);
  };

  const handleSelectGroup = (group: GpuGroup) => {
    if (!group.variants.some((v) => v.id === selected?.id)) {
      setSelectedId(group.best.id);
    }
    const el = spotlightRef.current;
    if (el) {
      const rect = el.getBoundingClientRect();
      if (rect.top < 16) {
        const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        el.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' });
      }
    }
  };

  const linuxInstallCmd = `curl -fsSL https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/install.sh | bash`;
  const winInstallCmd = `irm https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/deploy.ps1 | iex`;
  const installCmd = osTab === 'windows' ? winInstallCmd : linuxInstallCmd;

  const opencodeSnippet = `{
  "$schema": "https://opencode.ai/config.json",
  "model": "qwen4_fast/qwen4-35b-a3b",
  "provider": {
    "qwen4_fast": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "qwen4_fast (Local Qwen4-35B-A3B)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4-35B-A3B (qwen4_fast)",
          "reasoning": true,
          "tool_call": true,
          "limit": { "context": 65536, "output": 16384 }
        }
      }
    }
  }
}`;

  const h2hMax = selected
    ? Math.max(selected.avgOut, selected.llamacpp?.tg256 ?? 0, 1)
    : 1;

  return (
    <div>
      <header className="topbar">
        <div className="container topbar-inner">
          <a
            href="#"
            className="brand"
            onClick={(e) => {
              e.preventDefault();
              switchPageTab('overview');
            }}
          >
            qwen4_fast
          </a>
          <nav className="topnav" aria-label="Primary">
            <button
              type="button"
              className={`nav-tab ${pageTab === 'overview' ? 'active' : ''}`}
              aria-current={pageTab === 'overview' ? 'page' : undefined}
              onClick={() => switchPageTab('overview')}
            >
              Overview
            </button>
            <button
              type="button"
              className={`nav-tab ${pageTab === 'benchmarks' ? 'active' : ''}`}
              aria-current={pageTab === 'benchmarks' ? 'page' : undefined}
              onClick={() => switchPageTab('benchmarks')}
            >
              Benchmarks
            </button>
            <a href={data.repoUrl} target="_blank" rel="noreferrer">
              GitHub
            </a>
            <a href={data.hfUrl} target="_blank" rel="noreferrer">
              Weights
            </a>
          </nav>
        </div>
      </header>

      <main className="container">
        {pageTab === 'benchmarks' ? (
          <div className="bench-page">
            <div className="bench-head">
              <h1>Quality &amp; Speed Benchmarks</h1>
              <p>
                Directly measured on real hardware (greedy <span className="mono">temp=0</span>,
                100% <span className="mono">0</span>-diff speculative parity). Includes non-saturated
                reasoning, unseen competitive coding, and real tool-calling benchmarks alongside
                head-to-head hardware speed receipts.
              </p>
            </div>

            <div className="bench-cards">
              <div className="bench-card">
                <div className="bench-card-label">GPQA Diamond (198 Qs · 8K cap)</div>
                <div className="bench-card-val">
                  <span className="accent">79.8%</span>
                  <span className="bench-card-tag">UD-Q4_K_M</span>
                </div>
                <div className="bench-card-meta">
                  <span className="mono">158/198</span> @ 345 tok/s · <span className="mono">--fp6</span>: 75.3% (<span className="mono">142/152 = 93.4%</span> non-truncated) @ 584 tok/s · Qwen BF16 ref: 86.9% (32K–64K avg@4)
                </div>
              </div>
              <div className="bench-card">
                <div className="bench-card-label">LiveCodeBench v6 (175 unseen 2025)</div>
                <div className="bench-card-val">
                  <span className="accent">48.0%</span>
                  <span className="bench-card-tag">--fp6</span>
                </div>
                <div className="bench-card-meta">
                  Easy <span className="mono">43/43 (100%)</span> · Medium <span className="mono">31/52 (59.6%)</span> · Hard <span className="mono">10/80</span> (8K cap) @ 598 tok/s
                </div>
              </div>
              <div className="bench-card">
                <div className="bench-card-label">BFCL v3 Tool Calling (1,240 prompts)</div>
                <div className="bench-card-val">
                  <span className="accent">85.4%</span>
                  <span className="bench-card-tag">--fp6</span>
                </div>
                <div className="bench-card-meta">
                  Simple <span className="mono">91.8%</span> · Multiple <span className="mono">90.5%</span> · Parallel <span className="mono">85.5%</span> · Multi-Par <span className="mono">81.5%</span> @ 569 tok/s
                </div>
              </div>
            </div>

            <section className="bench-block">
              <p className="eyebrow" aria-hidden="true">
                <span className="mono">01</span>Quality
              </p>
              <h2>Non-Saturated Quality Matrix (1× RTX 5090 · Greedy 8K Cap)</h2>
              <p className="bench-sub">
                Evaluated end-to-end through <span className="mono">tools/serve.py</span> with{' '}
                <span className="mono">tools/eval_quality_suite.py</span> (<span className="mono">reasoning=high</span> on GPQA/LCB,{' '}
                <span className="mono">low</span> on BFCL).{' '}
                <a
                  className="inline-link"
                  href={`${data.repoUrl}/blob/main/benchmarks/quality/rtx5090_fp6_quality.json`}
                  target="_blank"
                  rel="noreferrer"
                >
                  Raw JSON receipts ↗
                </a>
                <span
                  className="chip"
                  title="Qwen4-official 64K-token avg@4 GPQA run in progress on RTX 5090. Results publish only from saved logs."
                >
                  64K avg@4 · verifying · <time dateTime={VERIFY_ASOF}>{VERIFY_ASOF}</time>
                </span>
              </p>
              <TableWrap label="Non-Saturated Quality Matrix">
                <table className="bench-table">
                  <thead>
                    <tr>
                      <th>Quant / Ref</th>
                      <th className="num" title="GPQA Diamond (198 questions)">GPQA (198)</th>
                      <th className="num" title="LiveCodeBench v6 (175 unseen 2025 problems)">LCB v6 (175)</th>
                      <th className="num" title="BFCL v3 Tool Calling (1,240 prompts)">BFCL v3</th>
                      <th className="num" title="HumanEval-164 pass@1">HE-164</th>
                      <th className="num" title="GSM8K-200">GSM8K</th>
                      <th className="num">1M Needle</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td className="dev mono">Qwen4-35B-A3B BF16 (Official ref)</td>
                      <td className="num mono">86.9%*</td>
                      <td className="num mono muted"><NA /></td>
                      <td className="num mono muted"><NA /></td>
                      <td className="num mono" aria-describedby="fn-he">
                        92.7%<sup className="dagger">†</sup>
                      </td>
                      <td className="num mono">99.0%</td>
                      <td className="num mono">PASS</td>
                    </tr>
                    <tr>
                      <td className="dev mono">NVFP4+MXFP6 (--fp6 · 32 GB)</td>
                      <td className="num mono">
                        <span className="v">75.3%</span>
                        <span className="u">584 t/s</span>
                      </td>
                      <td className="num mono hi">
                        <span className="v">48.0%</span>
                        <span className="u">598 t/s</span>
                      </td>
                      <td className="num mono hi">
                        <span className="v">85.4%</span>
                        <span className="u">569 t/s</span>
                      </td>
                      <td className="num mono hi" aria-describedby="fn-he">
                        {canonicalFp6He}
                        <sup className="dagger">†</sup>
                      </td>
                      <td className="num mono hi">98.5%</td>
                      <td className="num mono hi" title="Verified 2K–1M tokens">PASS</td>
                    </tr>
                    <tr>
                      <td className="dev mono">Unsloth UD-Q4_K_M (qwen4_fast_iq)</td>
                      <td className="num mono hi">
                        <span className="v">79.8%</span>
                        <span className="u">345 t/s</span>
                      </td>
                      <td className="num mono muted"><NA /></td>
                      <td className="num mono muted"><NA /></td>
                      <td className="num mono muted"><NA /></td>
                      <td className="num mono muted"><NA /></td>
                      <td className="num mono hi">PASS</td>
                    </tr>
                    <tr>
                      <td className="dev mono">GSQ-RCO-IQ3_XXS (12–48 GB / Mac)</td>
                      <td className="num mono muted"><NA /></td>
                      <td className="num mono muted"><NA /></td>
                      <td className="num mono muted"><NA /></td>
                      <td className="num mono">89.0–92.7%</td>
                      <td className="num mono">98.0%</td>
                      <td className="num mono hi" title="Verified 2K–1M tokens">PASS</td>
                    </tr>
                  </tbody>
                </table>
              </TableWrap>
              <p className="bench-foot">
                *Qwen official GPQA 86.9% uses 32K–64K max tokens (sampled avg@4). Under our strict 8,192-token greedy cap, 46/198 questions on <span className="mono">--fp6</span> hit the 8K thinking limit; accuracy on the 152 completed answers is 142/152 (93.4%). 1M Needle PASS spans 2K–1M context. — = not measured.
              </p>
              <p id="fn-he" className="bench-foot">
                † HumanEval-164 pass@1 from the canonical Dec 8 tokenizer-compat multi-GPU run (<span className="mono">benchmarks/multi_gpu/rtx5090</span>): <span className="mono">--fp6</span> 90.9% (149/164) @ 1,371 tok/s · <span className="mono">--fp4</span> 90.2% (148/164) @ 1,480 tok/s. BF16 92.7% is from the Wave 21 harness; no BF16 run exists on the canonical harness. That Wave 21 pre-<span className="mono">09e4962</span> ablation (<span className="mono">benchmarks/r4_final_acc_humaneval164.txt</span>) measured 94.5% (155/164) <span className="mono">--fp6</span> and 91.5% (150/164) <span className="mono">--fp4</span> against 92.7% (152/164) BF16. All headline tables use the canonical run, matching README.md and docs/BENCHMARKS.md.
              </p>
            </section>

            <section className="bench-block">
              <p className="eyebrow" aria-hidden="true">
                <span className="mono">02</span>Fidelity
              </p>
              <h2>Dual-Track KL Divergence vs Uncompressed BF16</h2>
              <p className="bench-sub">
                Reference: <span className="mono">Qwen/Qwen4-35B-A3B</span> BF16 logits. Lower KLD and higher Top-k agreement mean closer to BF16.{' '}
                <a
                  className="inline-link"
                  href={`${data.repoUrl}/blob/main/${KLD_RECEIPT}`}
                  target="_blank"
                  rel="noreferrer"
                >
                  Raw JSON receipt ↗
                </a>
              </p>

              <p className="bench-sub-track-first mono">
                WikiText-2 raw · 4,088 tok · BF16 PPL 9.0927
              </p>
              <TableWrap label="WikiText-2 raw KL Divergence vs BF16">
                <table className="bench-table">
                  <thead>
                    <tr>
                      <th>Quant</th>
                      <th className="num">Mean KLD</th>
                      <th className="num">PPL</th>
                      <th className="num">ΔPPL</th>
                      <th className="num">Top-1</th>
                      <th className="num">Top-5</th>
                    </tr>
                  </thead>
                  <tbody>
                    {KLD_WIKI.map((row) => (
                      <tr key={row.q}>
                        <td className="mono">{row.q}</td>
                        <td className={`num mono${Number(row.mean) === minWikiKld ? ' hi' : ''}`}>
                          {row.mean}
                        </td>
                        <td className="num mono">{row.ppl}</td>
                        <td className="num mono">{row.dppl}</td>
                        <td className="num mono">{row.top1}</td>
                        <td className="num mono">{row.top5}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </TableWrap>

              <p className="bench-sub-track mono">
                Assistant chat / coding / tool-use (assistant-masked) · 1,873 tok · BF16 PPL 1.9962
              </p>
              <TableWrap label="Assistant chat KL Divergence vs BF16">
                <table className="bench-table">
                  <thead>
                    <tr>
                      <th>Quant</th>
                      <th className="num">Mean KLD</th>
                      <th className="num">Median KLD</th>
                      <th className="num">PPL</th>
                      <th className="num">Top-1</th>
                      <th className="num">Top-5</th>
                    </tr>
                  </thead>
                  <tbody>
                    {KLD_CHAT.map((row) => (
                      <tr key={row.q}>
                        <td className="mono">{row.q}</td>
                        <td className={`num mono${Number(row.mean) === minChatKld ? ' hi' : ''}`}>
                          {row.mean}
                        </td>
                        <td className="num mono">{row.median}</td>
                        <td className="num mono">{row.ppl}</td>
                        <td className="num mono">{row.top1}</td>
                        <td className="num mono">{row.top5}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </TableWrap>
              <p className="bench-foot">
                On the chat track all three quants score a PPL below the BF16 reference (1.9962). This isn&apos;t a quality gain over BF16; KLD and Top-k agreement are the fidelity metrics.
              </p>
            </section>

            <section className="bench-block">
              <p className="eyebrow" aria-hidden="true">
                <span className="mono">03</span>Throughput
              </p>
              <h2>Hardware Decode &amp; Prefill Speeds ({uniqueGpuCount} Real Devices vs llama.cpp)</h2>
              <p className="bench-sub">
                Every number measured directly on physical hardware (single-stream greedy <span className="mono">temp=0</span>, 100% <span className="mono">0</span>-diff parity). Click any device&apos;s log link for raw receipts.
              </p>
              <TableWrap label="Hardware Decode and Prefill Speeds">
                <table className="bench-table">
                  <thead>
                    <tr>
                      <th>Device</th>
                      <th>Quant</th>
                      <th className="num">Raw T=1</th>
                      <th className="num">Avg Out</th>
                      <th className="num">Peak</th>
                      <th className="num">Prefill</th>
                      <th className="num">llama.cpp</th>
                      <th className="num">Speedup</th>
                      <th className="num">Logs</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.gpus.map((g) => (
                      <tr key={g.id}>
                        <td className="dev">
                          {g.shortName} <span className="muted mono">{g.vramLabel}</span>
                          {g.category === 'apple_silicon' && (
                            <a className="dev-jump" href="#metal-w13" onClick={jumpToMetal}>
                              Wave 13 ↓
                            </a>
                          )}
                        </td>
                        <td className="mono">{fmtQuantShort(g.quant)}</td>
                        <td className="num mono">{fmtTps(g.rawT1)}</td>
                        <td className="num mono hi">{fmtTps(g.avgOut)}</td>
                        <td className="num mono">{fmtTps(g.peakOut)}</td>
                        <td className="num mono">{fmtTps(g.prefill)}</td>
                        <td className="num mono muted">
                          {g.llamacpp?.tg256 ? fmtTps(g.llamacpp.tg256) : <NA />}
                        </td>
                        <td className={`num mono${g.speedupAvg ? '' : ' muted'}`}>
                          {g.speedupAvg ? fmtMult(g.speedupAvg) : <NA />}
                        </td>
                        <td className="num">
                          <a
                            className="log-link"
                            href={`${data.repoUrl}/tree/main/${g.logPath}`}
                            target="_blank"
                            rel="noreferrer"
                            aria-label={`${g.name} raw logs`}
                            title="Raw logs"
                          >
                            ↗
                          </a>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </TableWrap>
            </section>

            <section className="bench-block" id="metal-w13" tabIndex={-1}>
              <p className="eyebrow" aria-hidden="true">
                <span className="mono">04</span>Apple Silicon
              </p>
              <h2>Apple Silicon Metal 3.1 · Wave 13 (16 GB M2 Pro)</h2>
              <p className="bench-sub">
                <span className="mono">qwen4_fast_metal</span>, single arm64 binary.
              </p>
              <div className="bench-cards bench-cards-metal">
                {METAL_W13.map((item) => (
                  <div className="bench-card" key={item.label}>
                    <div className="bench-card-label">{item.label}</div>
                    <div className="bench-card-val">
                      {item.val.endsWith('×') ? (
                        <>
                          {item.val.slice(0, -1)}
                          <span className="unit-x">×</span>
                        </>
                      ) : (
                        item.val
                      )}
                    </div>
                    {item.meta && <div className="bench-card-meta mono">{item.meta}</div>}
                  </div>
                ))}
              </div>
              <p className="bench-foot">
                Wave 12 overnight baseline: <span className="mono">{METAL_W12}</span> ·{' '}
                <a className="inline-link" href={data.macStatus.specUrl} target="_blank" rel="noreferrer">
                  MAC_METAL_SPEC.md ↗
                </a>{' '}
                ·{' '}
                <a
                  className="inline-link"
                  href={`${data.repoUrl}/tree/main/benchmarks/apple_silicon/m2pro_16gb`}
                  target="_blank"
                  rel="noreferrer"
                >
                  Raw logs ↗
                </a>
              </p>
            </section>
          </div>
        ) : (
        <>
        <section className="hero">
          <HeroHorizon />
          <h1>Fast local Qwen4-35B-A3B on the hardware you already own.</h1>
          <p className="hero-lead">
            One-line install. Native binaries for NVIDIA &amp; Apple Silicon, tuned for balanced speed and model fidelity — ready to code with OpenCode in minutes.
          </p>

          <p className="eyebrow" aria-hidden="true">
            <span className="mono">01</span>Deploy
          </p>
          <div className="os-switch" role="group" aria-label="Operating system">
            <button
              type="button"
              aria-pressed={osTab === 'linux'}
              className={`cat-tab ${osTab === 'linux' ? 'active' : ''}`}
              onClick={() => setOsTab('linux')}
            >
              Linux / macOS
            </button>
            <button
              type="button"
              aria-pressed={osTab === 'windows'}
              className={`cat-tab ${osTab === 'windows' ? 'active' : ''}`}
              onClick={() => setOsTab('windows')}
            >
              Windows (PowerShell)
            </button>
          </div>
          <div className="cmd-block">
            <pre className="cmd-pre">{installCmd}</pre>
            <CopyButton text={installCmd} />
          </div>
          <p className="cmd-caption">
            {osTab === 'windows'
              ? 'Detects your NVIDIA GPU, fetches the prebuilt Windows engine + shared Apache-2.0 weights (with ETA & resume), and launches OpenCode or Browser Chat on http://127.0.0.1:8080.'
              : 'Auto-detects GPU/Mac memory, fetches the prebuilt binary + shared Apache-2.0 weights (with ETA & resume), and scaffolds a new OpenCode project or Browser Chat on http://127.0.0.1:8080.'}
          </p>
          <p className="day2-strip mono">
            <span>After install:</span>{' '}
            {DAY2.map(([cmd, what], i) => (
              <Fragment key={cmd}>
                {i > 0 && <span> · </span>}
                <span className="day2-cmd" title={what}>
                  {cmd}
                </span>
              </Fragment>
            ))}
          </p>
        </section>

        <section className="demo-section ruled" aria-labelledby="demo-heading">
          <p className="eyebrow" aria-hidden="true">
            <span className="mono">02</span>Demo
          </p>
          <div className="section-bar">
            <h2 id="demo-heading" className="section-title">
              See it run
            </h2>
            <div className="cat-switch" role="group" aria-label="Live demos">
              <button
                type="button"
                aria-pressed={demoTab === 'twoline'}
                className={`cat-tab ${demoTab === 'twoline' ? 'active' : ''}`}
                onClick={() => setDemoTab('twoline')}
              >
                2-Line Deploy (RTX 3090)
              </button>
              <button
                type="button"
                aria-pressed={demoTab === 'fp6'}
                className={`cat-tab ${demoTab === 'fp6' ? 'active' : ''}`}
                onClick={() => setDemoTab('fp6')}
              >
                RTX 5090 (1.0×)
              </button>
              <button
                type="button"
                aria-pressed={demoTab === 'iq3'}
                className={`cat-tab ${demoTab === 'iq3' ? 'active' : ''}`}
                onClick={() => setDemoTab('iq3')}
              >
                RTX 3090 (1.0×)
              </button>
              <button
                type="button"
                aria-pressed={demoTab === 'ui'}
                className={`cat-tab ${demoTab === 'ui' ? 'active' : ''}`}
                onClick={() => setDemoTab('ui')}
              >
                Local Chat UI
              </button>
            </div>
          </div>

          <div className="demo-mount ticked">
            <div className="demo-frame">
              {demoTab === 'twoline' && (
                <video
                  src="/demos/qwen4_fast_3090_twoline_demo.mp4"
                  autoPlay={!prefersReducedMotion}
                  muted
                  loop={!prefersReducedMotion}
                  playsInline
                  controls
                />
              )}
              {demoTab === 'fp6' && (
                <img
                  src="/demos/pelican_bike_fp6_think_demo.gif"
                  alt="RTX 5090 --fp6 Thinking-ON 1.0x real-time SVG generation at 768 tok/s"
                  loading="lazy"
                />
              )}
              {demoTab === 'iq3' && (
                <img
                  src="/demos/pelican_beach_animated_rtx3090.gif"
                  alt="RTX 3090 GSQ-RCO-IQ3_XXS Thinking-ON 1.0x real-time animated SVG generation at 244 tok/s"
                  loading="lazy"
                />
              )}
              {demoTab === 'ui' && (
                <img
                  src="/demos/local_chat_ui.png"
                  alt="Built-in offline browser chat UI served at http://127.0.0.1:8080"
                  loading="lazy"
                />
              )}
            </div>
          </div>

          <p className="cmd-caption">
            {demoTab === 'twoline' &&
              'Real end-to-end capture on 1× RTX 3090 running those exact two lines (download & compile sped up with live badges), cutting straight into 1.0× real-time browser chat streaming 2,743 tokens at 279 tok/s (Thinking ON).'}
            {demoTab === 'fp6' &&
              'Unedited 1.0× real-time capture on 1× RTX 5090 (--fp6, exact BF16 lm_head, lossless BF16 KV): 9,379 tokens in 12.2 s at 768 tok/s.'}
            {demoTab === 'iq3' &&
              'Unedited 1.0× real-time capture on 1× RTX 3090 (GSQ-RCO-IQ3_XXS, 15.95 GiB VRAM, Thinking ON): 7,214 tokens outputting an 11 KB animated SVG with 14 animations at 244 tok/s.'}
            {demoTab === 'ui' &&
              'Zero-dependency browser chat UI + mobile PWA included out of the box at http://127.0.0.1:8080 when running deploy.sh --serve or deploy.ps1 (alongside 1-click OpenCode scaffolding and OpenAI/Anthropic APIs).'}
          </p>
        </section>

        <section className="gpu-section ruled" aria-labelledby="gpu-heading">
          <p className="eyebrow" aria-hidden="true">
            <span className="mono">03</span>Hardware
          </p>
          <div className="section-bar">
            <h2 id="gpu-heading" className="section-title">
              Your GPU
            </h2>
            {availableCategories.length > 1 && (
              <div className="cat-switch" role="group" aria-label="GPU category">
                {availableCategories.map((cat) => (
                  <button
                    key={cat}
                    type="button"
                    aria-pressed={category === cat}
                    className={`cat-tab ${category === cat ? 'active' : ''}`}
                    onClick={() => handleCategoryChange(cat)}
                  >
                    {CATEGORY_LABELS[cat]}
                    <span className="cat-count mono">{groupsByCategory[cat].length}</span>
                  </button>
                ))}
              </div>
            )}
          </div>

          {selected && selectedGroup && (
            <section ref={spotlightRef} className="spotlight ticked" aria-label="Selected hardware details">
              <div className="spotlight-head">
                <h3 className="spotlight-name">{selected.shortName}</h3>
                {selectedGroup.variants.length > 1 && (
                  <div className="variant-switch" role="group" aria-label="Precision mode">
                    {selectedGroup.variants.map((v) => (
                      <button
                        key={v.id}
                        type="button"
                        className={`variant-btn mono ${selected.id === v.id ? 'active' : ''}`}
                        aria-pressed={selected.id === v.id}
                        onClick={() => setSelectedId(v.id)}
                      >
                        {fmtQuantShort(v.quant)}
                      </button>
                    ))}
                  </div>
                )}
              </div>

              <div className="spotlight-metric">
                <span className="spotlight-tps">{fmtTps(selected.avgOut)}</span>
                <span className="spotlight-unit mono">tok/s</span>
              </div>

              <p className="spotlight-sub">
                {selected.speedupAvg !== null ? (
                  <>
                    <strong>{fmtMult(selected.speedupAvg)} faster</strong> than llama.cpp
                    {' · '}
                  </>
                ) : selected.llamacpp && selected.speedupPrefill !== null ? (
                  <>
                    <strong>{fmtMult(selected.speedupPrefill)} faster prefill</strong> than
                    llama.cpp{' · '}
                  </>
                ) : null}
                {fmtSpeedRef(selected.speedSimilarTo)}
              </p>

              <div className="h2h">
                <div className="h2h-row">
                  <span className="h2h-label ours mono">qwen4_fast</span>
                  <div className="h2h-track">
                    <div
                      className="h2h-fill ours"
                      style={{ width: `${(selected.avgOut / h2hMax) * 100}%` }}
                    />
                  </div>
                  <span className="h2h-val ours mono">{fmtTps(selected.avgOut)} tok/s</span>
                </div>

                {selected.llamacpp ? (
                  <div className="h2h-row">
                    <span className="h2h-label mono">
                      llama.cpp{selected.llamacpp.ngl < 99 ? ` -ngl ${selected.llamacpp.ngl}` : ''}
                    </span>
                    <div className="h2h-track">
                      {selected.llamacpp.tg256 !== null && (
                        <div
                          className="h2h-fill base"
                          style={{ width: `${(selected.llamacpp.tg256 / h2hMax) * 100}%` }}
                        />
                      )}
                    </div>
                    <span
                      className={`h2h-val mono ${selected.llamacpp.tg256 === null ? 'muted' : ''}`}
                    >
                      {selected.llamacpp.tg256 !== null
                        ? `${fmtTps(selected.llamacpp.tg256)} tok/s`
                        : '— (see note)'}
                    </span>
                  </div>
                ) : (
                  <p className="h2h-missing">No llama.cpp baseline recorded for this card.</p>
                )}
              </div>

              <p className="spotlight-context">
                {selected.vramLabel} · {fmtQuantShort(selected.quant)} · {fmtMaxCtxShort(selected)}{' '}
                · {selected.benchSimilarTo} · {fmtExperts(selected.expertsResident)} ·{' '}
                <a
                  className="inline-link"
                  href={`${data.repoUrl}/tree/main/${selected.logPath}`}
                  target="_blank"
                  rel="noreferrer"
                >
                  Raw logs ↗
                </a>
              </p>

              {selected.notes && <p className="spotlight-note">{selected.notes}</p>}

              <details className="specs-details">
                <summary className="specs-summary">Technical specs</summary>
                <dl className="specs-grid">
                  <div className="spec-row">
                    <dt>Raw decode (T=1)</dt>
                    <dd className="mono">{fmtTps(selected.rawT1)} tok/s</dd>
                  </div>
                  <div className="spec-row">
                    <dt>Peak output</dt>
                    <dd className="mono">{fmtTps(selected.peakOut)} tok/s</dd>
                  </div>
                  <div className="spec-row">
                    <dt>Prompt prefill</dt>
                    <dd className="mono">{fmtTps(selected.prefill)} tok/s</dd>
                  </div>
                  <div className="spec-row wide">
                    <dt>Max context</dt>
                    <dd className="mono">{fmtMaxCtxDetail(selected)}</dd>
                  </div>
                  <div className="spec-row">
                    <dt>VRAM used</dt>
                    <dd className="mono">{selected.vramUsedGiB}</dd>
                  </div>
                  <div className="spec-row">
                    <dt>Disk footprint</dt>
                    <dd className="mono">~{selected.diskGb} GB</dd>
                  </div>
                  <div className="spec-row">
                    <dt>Parity</dt>
                    <dd className="mono">
                      {selected.exactParity}
                      {selected.hePass1 ? ` · HE ${selected.hePass1}` : ''}
                    </dd>
                  </div>
                  <div className="spec-row">
                    <dt>Architecture</dt>
                    <dd className="mono">
                      {selected.arch}
                      {selected.powerW ? ` · ${selected.powerW}W` : ''}
                    </dd>
                  </div>
                  <div className="spec-row">
                    <dt>Settings</dt>
                    <dd className="mono">{selected.settings}</dd>
                  </div>
                  {selected.llamacpp && (
                    <div className="spec-row">
                      <dt>llama.cpp (-ngl {selected.llamacpp.ngl})</dt>
                      <dd className="mono">
                        {selected.llamacpp.tg256 !== null
                          ? `${fmtTps(selected.llamacpp.tg256)} tg`
                          : 'tg N/A'}
                        {selected.llamacpp.pp2048 !== null
                          ? ` · ${fmtTps(selected.llamacpp.pp2048)} pp2K`
                          : ''}
                      </dd>
                    </div>
                  )}
                </dl>
              </details>
            </section>
          )}

          <div className="gpu-list-wrap">
            <div className="gpu-list-head" aria-hidden="true">
              <span>GPU</span>
              <span />
              <span className="num">Avg output</span>
              <span className="num">vs llama.cpp</span>
            </div>
            <div className="gpu-list">
              {activeGroups.map((group) => {
                const isSelected = group.shortName === selectedGroup?.shortName;
                const rowItem = isSelected && selected ? selected : group.best;
                const pct = Math.max(2, (rowItem.avgOut / maxAvgOut) * 100);

                return (
                  <button
                    key={group.shortName}
                    type="button"
                    className={`gpu-row ${isSelected ? 'active' : ''}`}
                    aria-pressed={isSelected}
                    onClick={() => handleSelectGroup(group)}
                  >
                    <span className="gpu-row-id">
                      <span className="gpu-row-name">{group.shortName}</span>
                      <span className="gpu-row-vram mono">{group.vramLabel}</span>
                    </span>

                    <span className="gpu-row-bar" aria-hidden="true">
                      <span className="gpu-row-fill" style={{ width: `${pct}%` }} />
                    </span>

                    <span className="gpu-row-tps mono">
                      {fmtTps(rowItem.avgOut)} <span className="gpu-row-tps-unit">tok/s</span>
                      {rowItem.speedupAvg !== null && (
                        <span className="mobile-mult">{fmtMult(rowItem.speedupAvg)}</span>
                      )}
                    </span>

                    <span className="gpu-row-mult mono">
                      {rowItem.speedupAvg !== null ? fmtMult(rowItem.speedupAvg) : <NA />}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </section>
        </>
        )}
      </main>

      <footer className="footer ruled">
        <div className="container">
          <div className="footer-faq">
            <p className="footer-note">
              <strong>Why NVFP4 / IQ3_XXS?</strong> On 32 GB Blackwell, default{' '}
              <span className="mono">--fp6</span> keeps MXFP6 attention, MXFP8 shared weights, and
              exact BF16 <span className="mono">lm_head</span> (GSM8K-200: 98.5% vs 99.0% BF16 ref;
              Mean KLD vs BF16: 0.0957 on WikiText-2).
            </p>
            <p className="footer-note">
              <strong>Why does HumanEval show 90.9% when an earlier run hit 94.5%?</strong> The
              headline numbers come from the canonical Dec 8 tokenizer-compat multi-GPU harness:
              149/164 on <span className="mono">--fp6</span> and 148/164 on{' '}
              <span className="mono">--fp4</span>. The 94.5% (155/164) came from a Wave 21 pre-
              <span className="mono">09e4962</span> ablation on a different harness, where BF16
              scored 152/164. Both logs are in <span className="mono">benchmarks/</span>.
            </p>
            <p className="footer-note">
              <span className="mono">GSQ-RCO-IQ3_XXS</span> is mixed-precision (
              <span className="mono">Q6_K</span> <span className="mono">lm_head</span>, 89.0–92.7%
              HE / 98.0% GSM8K, Mean KLD 0.1835) so all 10,240 experts fit in 16 GB VRAM and stay
              apples-to-apples across 12–48 GB GPUs. <span className="mono">qwen4_fast_iq</span>{' '}
              also natively supports <span className="mono">IQ4_XS</span>,{' '}
              <span className="mono">Q4_K</span>, <span className="mono">Q6_K</span>, and{' '}
              <span className="mono">Q8_0</span> GGUFs via{' '}
              <span className="mono">tools/pack_gguf_iq.py</span> on 24–48 GB GPUs; Unsloth
              UD-Q4_K_M has the lowest measured KLD (0.0612).
            </p>
          </div>

          <p className="footer-apple">
            <strong>Apple Silicon:</strong> {METAL_LINE}{' '}
            <a className="inline-link mono" href="#metal-w13" onClick={jumpToMetal}>
              Wave 13 ↓
            </a>{' '}
            ·{' '}
            <a
              className="inline-link"
              href={data.macStatus.specUrl}
              target="_blank"
              rel="noreferrer"
            >
              MAC_METAL_SPEC.md ↗
            </a>
          </p>

          <details className="opencode-details">
            <summary className="specs-summary">OpenCode config snippet</summary>
            <div className="opencode-body">
              <p className="opencode-note">
                Run <span className="mono">bash deploy.sh --serve</span> (or{' '}
                <span className="mono">python3 tools/serve.py</span>), then drop this into{' '}
                <span className="mono">~/.config/opencode/opencode.json</span>:
              </p>
              <div className="cmd-block">
                <pre className="cmd-pre">{opencodeSnippet}</pre>
                <CopyButton text={opencodeSnippet} />
              </div>
            </div>
          </details>

          <p className="footer-method">
            Every number is measured directly on real hardware (greedy temp=0, 0-diff parity)
            against upstream <span className="mono">llama.cpp</span> (
            <span className="mono">{data.llamacppBuild}</span>,{' '}
            <span className="mono">GSQ-RCO-IQ3_XXS</span>,{' '}
            <span className="mono">-ngl 99</span> on ≥16 GB / <span className="mono">-ngl 30</span>{' '}
            on 12 GB). Speed ratios reference Sonnet 4.5 API median (~80 tok/s); quality tier
            references Artificial Analysis v5 (Qwen4-35B-A3B = 25 vs Haiku 4.5 = 7–11, below
            Haiku 5.5 = 36–37) plus each card&apos;s measured HumanEval-164 pass@1.
          </p>

          <div className="footer-links">
            <span>Apache-2.0</span>
            <a href={data.repoUrl} target="_blank" rel="noreferrer">
              GitHub
            </a>
            <a href={data.hfUrl} target="_blank" rel="noreferrer">
              Hugging Face Weights
            </a>
            <a href={data.macStatus.specUrl} target="_blank" rel="noreferrer">
              Mac Spec
            </a>
            <span className="mono">Updated {VERIFY_ASOF}</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
