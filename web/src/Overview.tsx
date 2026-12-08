import { Fragment, ReactNode, useMemo, useRef, useState } from 'react';
import { GpuBenchmark } from './types';
import {
  CategoryKey,
  CopyButton,
  ExtLink,
  LINUX_INSTALL,
  NA,
  RELEASES_URL,
  Segmented,
  WIN_INSTALL,
  data,
  fmtExperts,
  fmtMaxCtxDetail,
  fmtMaxCtxShort,
  fmtMult,
  fmtQuantShort,
  fmtSpeedRef,
  fmtTps,
  prefersReducedMotion,
} from './shared';

/* ------------------------------------------------------------------ */
/* Static content                                                      */
/* ------------------------------------------------------------------ */

const DAY2: [string, string][] = [
  ['qwen4', 'Launch your configured local setup (<1s if daemon is warm)'],
  ['qwen4 connect', 'Preview, write, or smoke-check harness configs (OpenCode, Claude Code, Codex, Hermes, Pi)'],
  ['qwen4 doctor', 'Run GPU, binary, weights, harness & live server diagnostics'],
  ['qwen4 update', 'Check for or install latest prebuilt qwen4_fast release binaries'],
];

type DemoKey = 'chat' | 'opencode' | 'fp6' | 'iq3';
type ChatViewKey = 'video' | 'artifacts' | 'workspace' | 'light';

const DEMO_TABS: { value: DemoKey; label: ReactNode }[] = [
  {
    value: 'chat',
    label: (
      <>
        Local Chat UI <span className="seg-meta">1.0×</span>
      </>
    ),
  },
  {
    value: 'opencode',
    label: (
      <>
        1-Line → OpenCode <span className="seg-meta">RTX 3090</span>
      </>
    ),
  },
  {
    value: 'fp6',
    label: (
      <>
        RTX 5090 1.0× <span className="seg-meta">--fp6</span>
      </>
    ),
  },
  {
    value: 'iq3',
    label: (
      <>
        RTX 3090 1.0× <span className="seg-meta">IQ3_XXS</span>
      </>
    ),
  },
];

const SHOTS: Record<Exclude<ChatViewKey, 'video'>, { src: string; alt: string; title: string }> = {
  artifacts: {
    src: '/demos/chat_ui_artifact_split.png',
    alt: 'qwen4_fast local chat UI in dark mode with web search citations and a live HTML artifact split pane',
    title: 'Build an animated status card',
  },
  workspace: {
    src: '/demos/chat_ui_workspace_dark.png',
    alt: 'qwen4_fast local chat UI workspace home with projects sidebar and starter prompts',
    title: 'New chat',
  },
  light: {
    src: '/demos/chat_ui_light.png',
    alt: 'qwen4_fast local chat UI in light mode with C++ syntax highlighting and message branching',
    title: 'CUDA kernels / Build an animated status card',
  },
};

const DEMO_CAPTIONS: Record<DemoKey, ReactNode> = {
  chat: (
    <>
      Unedited 1.0× real-time capture of the built-in browser workspace served by{' '}
      <span className="mono">tools/serve.py</span> on <span className="mono">127.0.0.1:8080</span> (1× RTX 3090, Qwen4
      sampling <span className="mono">temp=1.0 / top_p=0.95 / top_k=20</span>): <span className="mono">3,232</span>{' '}
      tokens at <span className="mono">275.3 tok/s</span> (<span className="mono">3.77×</span> accept,{' '}
      <span className="mono">225 ms</span> TTFT) — switch views to preview the upgraded Artifacts, Workspace, and Light
      modes.
    </>
  ),
  opencode: (
    <>
      Real end-to-end capture on 1× RTX 3090: the one-line installer, then OpenCode building a Pelican Boardwalk Ride
      app — <span className="mono">5,155</span> tokens at <span className="mono">274.4 tok/s</span> (
      <span className="mono">4.04×</span> accept).
    </>
  ),
  fp6: (
    <>
      Unedited 1.0× real-time capture on 1× RTX 5090 (<span className="mono">--fp6</span>, exact BF16{' '}
      <span className="mono">lm_head</span>, lossless BF16 KV, Thinking ON): <span className="mono">9,379</span> tokens in{' '}
      <span className="mono">12.2 s</span> at <span className="mono">768 tok/s</span>.
    </>
  ),
  iq3: (
    <>
      Unedited 1.0× real-time capture on 1× RTX 3090 (<span className="mono">GSQ-RCO-IQ3_XXS</span>, 15.95 GiB VRAM,
      Thinking ON): <span className="mono">7,214</span> tokens outputting an 11 KB animated SVG with 14 animations at{' '}
      <span className="mono">244 tok/s</span>.
    </>
  ),
};

/* Inline 16px stroke icons — no icon library dependency. */
const Icon = {
  artifact: (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <rect x="2.5" y="3.5" width="15" height="13" rx="2" />
      <path d="M10 3.5v13M5.5 7.5h2M5.5 10h2" />
    </svg>
  ),
  agent: (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <path d="M3.5 5.5l4 4.5-4 4.5M10 14.5h6.5" />
    </svg>
  ),
  parity: (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <path d="M3.5 7.5h13M3.5 12.5h13" />
      <circle cx="16.5" cy="7.5" r="0.4" />
    </svg>
  ),
  chip: (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <rect x="5" y="5" width="10" height="10" rx="1.5" />
      <path d="M8 2.5v2.5M12 2.5v2.5M8 15v2.5M12 15v2.5M2.5 8H5M2.5 12H5M15 8h2.5M15 12h2.5" />
    </svg>
  ),
};

const CAPABILITIES: { icon: ReactNode; title: string; body: ReactNode }[] = [
  {
    icon: Icon.artifact,
    title: 'Live artifacts & branching',
    body: 'HTML / SVG / Mermaid split preview, plus message edit branches.',
  },
  {
    icon: Icon.agent,
    title: 'Agents & chat apps ready',
    body: (
      <>
        OpenCode, Claude Code, Codex via <span className="mono">qwen4 connect</span>, plus Cherry Studio &amp; Open WebUI via <span className="mono">/v1</span>.
      </>
    ),
  },
  {
    icon: Icon.parity,
    title: '0-diff speculative engine',
    body: 'DFlash2 + Hybrid verified bit-identical to nospec at temp=0.',
  },
  {
    icon: Icon.chip,
    title: 'Open weights, native speed',
    body: (
      <>
        <span className="mono">12.2 MiB</span> CUDA / <span className="mono">138 KiB</span> Metal · zero PyTorch ·
        Apache-2.0.
      </>
    ),
  },
];

/* 12–16 GB GeForce speed range, computed straight from benchmarks.json. */
const midTier = data.gpus.filter((g) => g.category === 'consumer' && g.vramGb >= 12 && g.vramGb <= 16);
const midMin = Math.min(...midTier.map((g) => g.avgOut));
const midMax = Math.max(...midTier.map((g) => g.avgOut));
const rtx5090Fp6 = data.gpus.find((g) => g.id === 'rtx5090_fp6');

type Tier = {
  key: string;
  range: string;
  title: string;
  devices: string;
  quants: string[];
  facts: ReactNode[];
  muted?: boolean;
  badge?: string;
};

const TIERS: Tier[] = [
  {
    key: '32',
    range: '32 GB+',
    title: 'Blackwell',
    devices: 'RTX 5090 · RTX PRO 4500',
    quants: ['NVFP4 + MXFP6 (--fp6)', 'UD-Q4_K_M'],
    badge: 'Max quality',
    facts: [
      <>
        Up to <b className="mono">{fmtTps(rtx5090Fp6?.avgOut)} tok/s</b> avg on <span className="mono">--fp6</span>{' '}
        (HE-164)
      </>,
      <>
        <b className="mono">84.3%</b> GPQA Diamond (32K sampled)
      </>,
      <>
        <b className="mono">0.0319</b> chat KLD (<span className="mono">0.0214</span> on UD-Q4_K_M)
      </>,
      <>Exact BF16 lm_head · up to 1M context</>,
    ],
  },
  {
    key: '24',
    range: '24–48 GB',
    title: 'NVIDIA & 24 GB+ Mac',
    devices: 'RTX 3090 · 4090 · L40S · A6000',
    quants: ['Unsloth UD-IQ4_XS', 'IQ3_XXS'],
    badge: '4-bit default',
    facts: [
      <>
        <b className="mono">95.1%</b> HE-164 (<span className="mono">156/164</span>) at{' '}
        <b className="mono">560 tok/s</b> avg on RTX 3090
      </>,
      <>
        <b className="mono">10,240 / 10,240</b> experts in 24 GB VRAM (<span className="mono">22.0 / 23.6 GiB</span>, 64K INT8 KV)
      </>,
      <>
        <b className="mono">164/164</b> 0-diff parity · <span className="mono">667 tok/s</span> Hybrid code edit
      </>,
      <>Unsloth&apos;s Apache-2.0 4-bit weights on native qwen4_fast_iq kernels — zero Unsloth runtime</>,
    ],
  },
  {
    key: '16',
    range: '12–16 GB',
    title: 'NVIDIA & 16 GB Mac',
    devices: 'RTX 4070 · 5070 · 4080 · 5080 · M2 Pro',
    quants: ['GSQ-RCO-IQ3_XXS'],
    badge: '3-bit fit',
    facts: [
      <>3-bit mixed precision with Q6_K lm_head, sized to fit 12–16 GB</>,
      <>
        <b className="mono">0.0543</b> chat KLD · <span className="mono">0.1835</span> WikiText-2
      </>,
      <>
        <b className="mono">89.0–92.7%</b> HE-164 · <b className="mono">98.0%</b> GSM8K
      </>,
      <>
        <b className="mono">
          {fmtTps(midMin)}–{fmtTps(midMax)} tok/s
        </b>{' '}
        avg across {midTier.length} GeForce cards
      </>,
    ],
  },
  {
    key: '8',
    range: '8 GB',
    title: 'GPUs — honest note',
    devices: 'Not a fast tier',
    quants: [],
    muted: true,
    facts: [
      <>Qwen4-35B-A3B packs 14–19 GiB of MoE weights plus a 10.73 GiB PLE n-gram table.</>,
      <>On 8 GB VRAM over half the experts must stream over PCIe from CPU RAM, cutting speed sharply.</>,
      <>
        We recommend <b>12 GB+ NVIDIA</b> (+ 32 GB system RAM) or <b>16 GB+ Apple Silicon</b> for fast local decode.
      </>,
    ],
  },
];

const CATEGORY_LABELS: Record<CategoryKey, string> = {
  consumer: 'Home',
  workstation: 'Workstation',
  apple_silicon: 'Apple Silicon',
};

const CATEGORY_ORDER: CategoryKey[] = ['consumer', 'workstation', 'apple_silicon'];

interface GpuGroup {
  shortName: string;
  category: CategoryKey;
  vramLabel: string;
  variants: GpuBenchmark[];
  best: GpuBenchmark;
}

/* ------------------------------------------------------------------ */
/* Hero                                                                */
/* ------------------------------------------------------------------ */

function Hero() {
  const [osTab, setOsTab] = useState<'linux' | 'windows'>(() =>
    typeof navigator !== 'undefined' && /Win/i.test(navigator.userAgent) ? 'windows' : 'linux',
  );
  const cmd = osTab === 'windows' ? WIN_INSTALL : LINUX_INSTALL;

  return (
    <section className="hero" id="install">
      <div className="hero-grid" aria-hidden="true" />
      <div className="hero-inner">
        <a className="eyebrow mono" href={RELEASES_URL} target="_blank" rel="noreferrer">
          <span className="eyebrow-dot" aria-hidden="true" />
          v0.3.0 <span className="eyebrow-sep">·</span> Apache-2.0 <span className="eyebrow-sep">·</span> CUDA &amp;
          Apple Silicon
          <span className="eyebrow-arrow" aria-hidden="true">
            →
          </span>
        </a>

        <h1 className="hero-title">
          <span className="nowrap">Qwen4-35B-A3B,</span> compiled for your machine.
        </h1>
        <p className="hero-lead">
          One line installs a native build for your NVIDIA GPU or Mac, tuned to balance speed with quality.
        </p>

        <div className="install">
          <Segmented
            label="Operating system"
            size="sm"
            className="install-os"
            value={osTab}
            onChange={setOsTab}
            options={[
              { value: 'linux', label: 'Linux / macOS' },
              { value: 'windows', label: 'Windows PowerShell' },
            ]}
          />
          <div className="install-bar">
            <span className="install-prompt mono" aria-hidden="true">
              {osTab === 'windows' ? 'PS>' : '$'}
            </span>
            <code className="install-cmd mono">
              {cmd.split('/').map((part, i, arr) => (
                <Fragment key={i}>
                  {part}
                  {i < arr.length - 1 && (
                    <>
                      /<wbr />
                    </>
                  )}
                </Fragment>
              ))}
            </code>
            <CopyButton text={cmd} />
          </div>
          <p className="install-caption">
            <span className="mono">12.2 MiB</span> Linux / <span className="mono">138 KiB</span> Mac native engine ·
            zero PyTorch · <span className="mono">hf_xet</span> resumable download · OpenCode + local chat on{' '}
            <span className="mono">127.0.0.1:8080</span>
          </p>
          <div className="day2" aria-label="Commands available after install">
            <span className="day2-label">After install</span>
            {DAY2.map(([c, what]) => (
              <span className="day2-chip mono" key={c} tabIndex={0} aria-label={`${c}: ${what}`}>
                {c}
                <span className="day2-tip" role="tooltip">
                  {what}
                </span>
              </span>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Product showcase                                                    */
/* ------------------------------------------------------------------ */

function WindowChrome({ title, light, url = true }: { title: string; light?: boolean; url?: boolean }) {
  return (
    <div className={`win-bar ${light ? 'light' : ''}`}>
      <span className="win-dots" aria-hidden="true">
        <i />
        <i />
        <i />
      </span>
      {url && (
      <span className="win-url mono">
        <svg viewBox="0 0 16 16" width="11" height="11" aria-hidden="true">
          <rect x="3.5" y="7" width="9" height="6.5" rx="1.3" fill="none" stroke="currentColor" strokeWidth="1.3" />
          <path d="M5.5 7V5.2a2.5 2.5 0 0 1 5 0V7" fill="none" stroke="currentColor" strokeWidth="1.3" />
        </svg>
        127.0.0.1:8080
      </span>
      )}
      <span className="win-title">{title}</span>
    </div>
  );
}

function Showcase() {
  const [demo, setDemo] = useState<DemoKey>('chat');
  const [chatView, setChatView] = useState<ChatViewKey>('video');
  const reduce = prefersReducedMotion();
  const s = chatView === 'video' ? null : SHOTS[chatView];

  return (
    <section className="showcase" aria-labelledby="showcase-heading">
      <h2 id="showcase-heading" className="sr-only">
        Product showcase
      </h2>
      <Segmented label="Showcase view" className="showcase-tabs" value={demo} onChange={setDemo} options={DEMO_TABS} />

      <div className={`stage stage-${demo}`}>
        <div className="stage-glow" aria-hidden="true" />
        {demo === 'chat' && (
          <figure className="win">
            <WindowChrome
              title={s ? s.title : 'Local Chat UI · RTX 3090 · 1.0× real-time (275.3 tok/s)'}
              light={chatView === 'light'}
            />
            {chatView === 'video' ? (
              <video
                key="chat-video"
                className="win-media"
                src="/demos/qwen4_fast_chat_ui_demo.mp4"
                poster="/demos/local_chat_ui.png"
                autoPlay={!reduce}
                muted
                loop={!reduce}
                playsInline
                controls
                width={1280}
                height={720}
              />
            ) : (
              s && (
                <img
                  className="win-img"
                  src={s.src}
                  alt={s.alt}
                  width={1440}
                  height={900}
                  decoding="async"
                />
              )
            )}
          </figure>
        )}
        {demo === 'opencode' && (
          <figure className="win">
            <WindowChrome title="1-line install → OpenCode · RTX 3090" url={false} />
            <video
              key="opencode"
              className="win-media"
              src="/demos/qwen4_fast_opencode_demo.mp4"
              poster="/demos/opencode_pelican_poster.png"
              autoPlay={!reduce}
              muted
              loop={!reduce}
              playsInline
              controls
              width={1280}
              height={720}
            />
          </figure>
        )}
        {demo === 'fp6' && (
          <figure className="win">
            <WindowChrome title="RTX 5090 · --fp6 · Thinking ON · 1.0×" url={false} />
            <div className="win-gif">
              <img
                src="/demos/pelican_bike_fp6_think_demo.gif"
                alt="RTX 5090 --fp6 Thinking-ON 1.0x real-time SVG generation at 768 tok/s"
                width={1000}
                height={530}
              />
            </div>
          </figure>
        )}
        {demo === 'iq3' && (
          <figure className="win">
            <WindowChrome title="RTX 3090 · GSQ-RCO-IQ3_XXS · Thinking ON · 1.0×" url={false} />
            <div className="win-gif">
              <img
                src="/demos/pelican_beach_animated_rtx3090.gif"
                alt="RTX 3090 GSQ-RCO-IQ3_XXS Thinking-ON 1.0x real-time animated SVG generation at 244 tok/s"
                width={1000}
                height={530}
              />
            </div>
          </figure>
        )}
      </div>

      <div className="stage-caption">
        {demo === 'chat' && (
          <Segmented
            label="Local Chat UI view"
            size="sm"
            className="shot-switch"
            value={chatView}
            onChange={setChatView}
            options={[
              { value: 'video', label: '1.0× Video' },
              { value: 'artifacts', label: 'Artifacts' },
              { value: 'workspace', label: 'Workspace' },
              { value: 'light', label: 'Light' },
            ]}
          />
        )}
        <p>{DEMO_CAPTIONS[demo]}</p>
      </div>

      <ul className="caps">
        {CAPABILITIES.map((c) => (
          <li className="cap" key={c.title}>
            <span className="cap-icon">{c.icon}</span>
            <span className="cap-text">
              <span className="cap-title">{c.title}</span>
              <span className="cap-body">{c.body}</span>
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Hardware tiers                                                      */
/* ------------------------------------------------------------------ */

function Tiers() {
  return (
    <section className="section" aria-labelledby="tiers-heading">
      <div className="section-head">
        <p className="eyebrow-text mono">Hardware</p>
        <h2 id="tiers-heading">Which quant runs on my machine?</h2>
        <p className="section-lead">
          The installer reads your VRAM and picks the build for you. Here is exactly what each tier gets — including
          where 3-bit trades fidelity for fit, and where we don&apos;t recommend running at all.
        </p>
      </div>

      <div className="tiers">
        {TIERS.map((t) => (
          <article className={`tier ${t.muted ? 'tier-muted' : ''}`} key={t.key}>
            <header className="tier-head">
              <div className="tier-range">{t.range}</div>
              {t.badge && <span className="tier-badge mono">{t.badge}</span>}
            </header>
            <div className="tier-title">{t.title}</div>
            <div className="tier-devices mono">{t.devices}</div>
            {t.quants.length > 0 && (
              <div className="tier-quants">
                {t.quants.map((q, i) => (
                  <span className={`quant mono ${i === 0 ? 'primary' : ''}`} key={q}>
                    {q}
                  </span>
                ))}
              </div>
            )}
            <ul className="tier-facts">
              {t.facts.map((f, i) => (
                <li key={i}>{f}</li>
              ))}
            </ul>
          </article>
        ))}
      </div>

      <p className="tiers-note">
        Our engine runs open Apache-2.0 weights (including Unsloth dynamic GGUFs packed losslessly into{' '}
        <span className="mono">.q4iq</span>) — zero third-party runtime dependencies, 100% native CUDA &amp; Metal
        kernels.
      </p>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* GPU explorer                                                        */
/* ------------------------------------------------------------------ */

function Explorer() {
  const spotlightRef = useRef<HTMLDivElement>(null);

  const { groupsByCategory, availableCategories, maxAvgOut } = useMemo(() => {
    const byCat: Record<CategoryKey, GpuGroup[]> = { consumer: [], workstation: [], apple_silicon: [] };
    for (const cat of CATEGORY_ORDER) {
      const map = new Map<string, GpuBenchmark[]>();
      for (const item of data.gpus.filter((g) => g.category === cat)) {
        const list = map.get(item.shortName) ?? [];
        list.push(item);
        map.set(item.shortName, list);
      }
      const groups: GpuGroup[] = Array.from(map.entries()).map(([shortName, variants]) => {
        const sorted = [...variants].sort((a, b) => b.avgOut - a.avgOut);
        return { shortName, category: cat, vramLabel: sorted[0].vramLabel, variants: sorted, best: sorted[0] };
      });
      groups.sort((a, b) => b.best.avgOut - a.best.avgOut);
      byCat[cat] = groups;
    }
    return {
      groupsByCategory: byCat,
      availableCategories: CATEGORY_ORDER.filter((cat) => byCat[cat].length > 0),
      maxAvgOut: Math.max(...data.gpus.map((g) => g.avgOut), 1),
    };
  }, []);

  const [category, setCategory] = useState<CategoryKey>(availableCategories[0] ?? 'consumer');
  const [selectedId, setSelectedId] = useState<string>(
    groupsByCategory[availableCategories[0] ?? 'consumer']?.[0]?.best.id ?? data.gpus[0]?.id ?? '',
  );

  const activeGroups = groupsByCategory[category] ?? [];
  const selectedGroup =
    activeGroups.find((grp) => grp.variants.some((v) => v.id === selectedId)) ?? activeGroups[0];
  const selected = selectedGroup
    ? selectedGroup.variants.find((v) => v.id === selectedId) ?? selectedGroup.best
    : data.gpus[0];

  const handleCategoryChange = (next: CategoryKey) => {
    setCategory(next);
    const first = groupsByCategory[next]?.[0]?.best;
    if (first) setSelectedId(first.id);
  };

  const handleSelectGroup = (group: GpuGroup) => {
    if (!group.variants.some((v) => v.id === selected?.id)) setSelectedId(group.best.id);
    const el = spotlightRef.current;
    if (el && el.getBoundingClientRect().top < 64) {
      el.scrollIntoView({ behavior: prefersReducedMotion() ? 'auto' : 'smooth', block: 'start' });
    }
  };

  const h2hMax = selected ? Math.max(selected.avgOut, selected.llamacpp?.tg256 ?? 0, 1) : 1;

  return (
    <section className="section" aria-labelledby="gpu-heading">
      <div className="section-head section-head-row">
        <div>
          <p className="eyebrow-text mono">Measured speed</p>
          <h2 id="gpu-heading">Your GPU</h2>
        </div>
        {availableCategories.length > 1 && (
          <Segmented
            label="GPU category"
            value={category}
            onChange={handleCategoryChange}
            options={availableCategories.map((cat) => ({
              value: cat,
              label: (
                <>
                  {CATEGORY_LABELS[cat]} <span className="seg-count mono">{groupsByCategory[cat].length}</span>
                </>
              ),
            }))}
          />
        )}
      </div>

      <div className="explorer">
        {selected && selectedGroup && (
          <div ref={spotlightRef} className="spotlight" aria-label="Selected hardware details" role="region">
            <div className="spotlight-head">
              <div>
                <h3 className="spotlight-name">{selected.shortName}</h3>
                <div className="spotlight-meta mono">
                  {selected.vramLabel} · {selected.arch}
                  {selected.powerW ? ` · ${selected.powerW}W` : ''}
                </div>
              </div>
              {selectedGroup.variants.length > 1 && (
                <Segmented
                  label="Precision mode"
                  size="sm"
                  value={selected.id}
                  onChange={setSelectedId}
                  options={selectedGroup.variants.map((v) => ({
                    value: v.id,
                    label: <span className="mono">{fmtQuantShort(v.quant)}</span>,
                  }))}
                />
              )}
            </div>

            <div className="spotlight-metric">
              <span className="spotlight-tps mono">{fmtTps(selected.avgOut)}</span>
              <span className="spotlight-unit mono">tok/s</span>
            </div>
            <div className="spotlight-label mono">{selected.avgOutLabel}</div>

            <p className="spotlight-sub">
              {selected.speedupAvg !== null ? (
                <>
                  <strong>{fmtMult(selected.speedupAvg)} faster</strong> than llama.cpp{' · '}
                </>
              ) : selected.llamacpp && selected.speedupPrefill !== null ? (
                <>
                  <strong>{fmtMult(selected.speedupPrefill)} faster prefill</strong> than llama.cpp{' · '}
                </>
              ) : null}
              {fmtSpeedRef(selected.speedSimilarTo)}
            </p>

            <div className="h2h">
              <div className="h2h-row">
                <span className="h2h-label ours mono">qwen4_fast</span>
                <div className="h2h-track">
                  <div className="h2h-fill ours" style={{ width: `${(selected.avgOut / h2hMax) * 100}%` }} />
                </div>
                <span className="h2h-val ours mono">{fmtTps(selected.avgOut)}</span>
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
                  <span className={`h2h-val mono ${selected.llamacpp.tg256 === null ? 'muted' : ''}`}>
                    {selected.llamacpp.tg256 !== null ? fmtTps(selected.llamacpp.tg256) : '— (see note)'}
                  </span>
                </div>
              ) : (
                <p className="h2h-missing">No llama.cpp baseline recorded for this card.</p>
              )}
            </div>

            <div className="spotlight-tags">
              <span className="tag mono">{fmtQuantShort(selected.quant)}</span>
              <span className="tag mono">{fmtMaxCtxShort(selected)}</span>
              <span className="tag mono">{fmtExperts(selected.expertsResident)}</span>
              <span className="tag mono">{selected.benchSimilarTo}</span>
            </div>

            {selected.notes && <p className="spotlight-note">{selected.notes}</p>}

            <details className="specs">
              <summary>Technical specs</summary>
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
                <div className="spec-row">
                  <dt>VRAM used</dt>
                  <dd className="mono">{selected.vramUsedGiB}</dd>
                </div>
                <div className="spec-row wide">
                  <dt>Max context</dt>
                  <dd className="mono">{fmtMaxCtxDetail(selected)}</dd>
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
                <div className="spec-row wide">
                  <dt>Settings</dt>
                  <dd className="mono">{selected.settings}</dd>
                </div>
                {selected.llamacpp && (
                  <div className="spec-row wide">
                    <dt>llama.cpp (-ngl {selected.llamacpp.ngl})</dt>
                    <dd className="mono">
                      {selected.llamacpp.tg256 !== null ? `${fmtTps(selected.llamacpp.tg256)} tg` : 'tg N/A'}
                      {selected.llamacpp.pp2048 !== null ? ` · ${fmtTps(selected.llamacpp.pp2048)} pp2K` : ''}
                    </dd>
                  </div>
                )}
              </dl>
            </details>

            <ExtLink className="spotlight-logs mono" href={`${data.repoUrl}/tree/main/${selected.logPath}`}>
              Raw logs ↗
            </ExtLink>
          </div>
        )}

        <div className="board">
          <div className="board-head mono" aria-hidden="true">
            <span>GPU</span>
            <span />
            <span className="num">tok/s</span>
            <span className="num" title="Average output speedup vs llama.cpp">Speedup</span>
          </div>
          <div className="board-list">
            {activeGroups.map((group) => {
              const isSelected = group.shortName === selectedGroup?.shortName;
              const rowItem = isSelected && selected ? selected : group.best;
              const pct = Math.max(2, (rowItem.avgOut / maxAvgOut) * 100);
              return (
                <button
                  key={group.shortName}
                  type="button"
                  className={`board-row ${isSelected ? 'active' : ''}`}
                  aria-pressed={isSelected}
                  onClick={() => handleSelectGroup(group)}
                >
                  <span className="board-id">
                    <span className="board-name">{group.shortName}</span>
                    <span className="board-vram mono">{group.vramLabel}</span>
                  </span>
                  <span className="board-bar" aria-hidden="true">
                    <span className="board-fill" style={{ width: `${pct}%` }} />
                  </span>
                  <span className="board-tps mono">{fmtTps(rowItem.avgOut)}</span>
                  <span className="board-mult mono">
                    {rowItem.speedupAvg !== null ? fmtMult(rowItem.speedupAvg) : <NA />}
                  </span>
                </button>
              );
            })}
          </div>
          <p className="board-foot">
            Average output per card, single stream. Bars scale to the fastest measured card.
          </p>
        </div>
      </div>
    </section>
  );
}

export default function Overview() {
  return (
    <>
      <Hero />
      <Showcase />
      <Tiers />
      <Explorer />
    </>
  );
}
