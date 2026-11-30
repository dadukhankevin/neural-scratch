import type { BlockViz } from "./schema.js";

interface ActiveViz {
  canvas: HTMLCanvasElement;
  viz: BlockViz;
  state: any;
  muted: boolean;
  lastStepAt: number;
}

const activeInstances = new Set<ActiveViz>();
let rafId: number | null = null;
let globalPaused = false;

export function isAnimationsPaused(): boolean {
  return globalPaused;
}

export function setAnimationsPaused(paused: boolean): void {
  globalPaused = paused;
  if (!paused && activeInstances.size > 0 && rafId === null) {
    rafId = window.requestAnimationFrame(loop);
  }
}

export function clearAllVisualizations(): void {
  activeInstances.clear();
  if (rafId !== null) {
    window.cancelAnimationFrame(rafId);
    rafId = null;
  }
}

function isDarkTheme(): boolean {
  const attr = document.documentElement.getAttribute("data-theme");
  if (attr === "dark") return true;
  if (attr === "light") return false;
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? false;
}

function createInitialState(viz: BlockViz): any {
  const n = viz.nItems ?? 5;
  if (viz.kind === "pacemaker") {
    const speedFactor =
      viz.speed === "slow" ? 0.28 : viz.speed === "medium" ? 0.62 : 1.15;
    const drips = Array.from({ length: n }, (_, i) => {
      const frac = n <= 1 ? 0.5 : i / (n - 1);
      return (0.045 + frac * 0.085) * speedFactor;
    });
    return {
      tick: 0,
      charges: Array.from({ length: n }, (_, i) => (i / Math.max(1, n)) * 0.72),
      autoPart: Array.from({ length: n }, (_, i) => (i / Math.max(1, n)) * 0.55),
      extPart: Array.from({ length: n }, () => 0),
      drips,
      flash: Array.from({ length: n }, () => 0),
      // Ring buffer of spike columns: each entry is boolean[]
      raster: Array.from({ length: 34 }, () => Array.from({ length: n }, () => false)),
    };
  }
  if (viz.kind === "topk_spikes") {
    const count = viz.nItems ?? 24;
    return {
      tick: 0,
      charges: Array.from({ length: count }, (_, i) => ((i * 37) % 100) / 140),
      winners: new Set<number>(),
    };
  }
  if (viz.kind === "masked_learning") {
    const count = viz.nItems ?? 30;
    return {
      tick: 0,
      weights: Array.from({ length: count }, (_, i) => 0.25 + ((i * 53) % 100) / 170),
      active: new Set<number>([2, 7, 13, 19, 25]),
      pulse: 1.0,
    };
  }
  if (viz.kind === "vector_bars") {
    const count = viz.nItems ?? 18;
    return {
      tick: 0,
      charIdx: 0,
      chars: ["h", "e", "l", "l", "o", " ", "w", "o", "r", "l", "d"],
      values: Array.from({ length: count }, (_, i) => Math.sin(i * 0.9) * 0.75),
      target: Array.from({ length: count }, (_, i) => Math.sin(i * 0.9) * 0.75),
    };
  }
  if (viz.kind === "attention_matrix") {
    return {
      tick: 0,
      tokens: ["The", "cat", "sat", "on", "the", "mat"],
      activeRow: 2,
      head: 0,
    };
  }
  // score_bars
  return {
    tick: 0,
    letters: ["e", "o", "a", "l", "t", "n", "r", "s", "i", " "],
    scores: [0.62, 0.14, 0.08, 0.05, 0.04, 0.02, 0.02, 0.01, 0.01, 0.01],
    target: [0.62, 0.14, 0.08, 0.05, 0.04, 0.02, 0.02, 0.01, 0.01, 0.01],
  };
}

function stepViz(inst: ActiveViz, now: number): void {
  const { viz, state } = inst;

  if (viz.kind === "pacemaker") {
    const stepMs = 110;
    if (now - inst.lastStepAt < stepMs) return;
    inst.lastStepAt = now;
    state.tick += 1;
    const n = state.charges.length;
    const tickEvery = viz.tickEvery ?? 1;
    const col: boolean[] = [];

    for (let i = 0; i < n; i++) {
      state.flash[i] = Math.max(0, state.flash[i] - 0.28);
      const addAuto = state.tick % tickEvery === 0 ? state.drips[i] * tickEvery : 0;

      let ext = 0;
      if (!inst.muted) {
        const wave = Math.sin(state.tick * 0.45 + i * 1.7);
        ext = wave * 0.042;
        if (viz.hasOtherInput && (state.tick + i * 3) % 11 === 0) {
          ext += 0.16; // pulse from slower bank
        }
      }

      const nextAuto = Math.min(1.1, state.autoPart[i] + addAuto);
      const nextTotal = Math.max(0, state.charges[i] + addAuto + ext);

      if (nextTotal >= 1.0) {
        state.charges[i] = Math.max(0, nextTotal - 1.0);
        state.autoPart[i] = state.charges[i];
        state.extPart[i] = 0;
        state.flash[i] = 1.0;
        col.push(true);
      } else {
        state.charges[i] = nextTotal;
        state.autoPart[i] = Math.min(nextTotal, nextAuto);
        state.extPart[i] = Math.max(0, nextTotal - state.autoPart[i]);
        col.push(false);
      }
    }
    state.raster.shift();
    state.raster.push(col);
    return;
  }

  if (viz.kind === "topk_spikes") {
    if (now - inst.lastStepAt < 420) return;
    inst.lastStepAt = now;
    state.tick += 1;
    const n = state.charges.length;
    const k = Math.min(viz.topK ?? 4, n);
    for (let i = 0; i < n; i++) {
      const match = Math.max(0, Math.sin(state.tick * 0.7 + i * 1.37) * 0.35 + Math.cos(state.tick * 0.31 - i * 0.8) * 0.28 + 0.16);
      const drain = state.winners.has(i) ? 0.38 : 0;
      state.charges[i] = Math.max(0, Math.min(1.0, state.charges[i] * 0.85 + match - drain));
    }
    const ranked = state.charges
      .map((v: number, idx: number) => ({ v, idx }))
      .sort((a: { v: number }, b: { v: number }) => b.v - a.v)
      .slice(0, k);
    state.winners = new Set(ranked.map((r: { idx: number }) => r.idx));
    return;
  }

  if (viz.kind === "masked_learning") {
    state.pulse = Math.max(0, state.pulse - 0.04);
    if (now - inst.lastStepAt < 720) return;
    inst.lastStepAt = now;
    state.tick += 1;
    const n = state.weights.length;
    const k = Math.min(viz.topK ?? 5, n);
    const nextActive = new Set<number>();
    for (let j = 0; j < k; j++) {
      const idx = (state.tick * 7 + j * 5 + (state.tick % 3)) % n;
      nextActive.add(idx);
      const delta = Math.sin(state.tick + idx) * 0.16;
      state.weights[idx] = Math.max(0.12, Math.min(0.95, state.weights[idx] * 0.96 + delta));
    }
    state.active = nextActive;
    state.pulse = 1.0;
    return;
  }

  if (viz.kind === "vector_bars") {
    for (let i = 0; i < state.values.length; i++) {
      state.values[i] += (state.target[i] - state.values[i]) * 0.18;
    }
    if (now - inst.lastStepAt < 900) return;
    inst.lastStepAt = now;
    state.charIdx = (state.charIdx + 1) % state.chars.length;
    const code = state.chars[state.charIdx].charCodeAt(0);
    for (let i = 0; i < state.target.length; i++) {
      state.target[i] = Math.sin(code * 0.37 + i * 1.15) * 0.85;
    }
    return;
  }

  if (viz.kind === "attention_matrix") {
    if (now - inst.lastStepAt < 620) return;
    inst.lastStepAt = now;
    state.tick += 1;
    state.activeRow = state.tick % state.tokens.length;
    if (state.activeRow === 0) state.head = (state.head + 1) % 8;
    return;
  }

  // score_bars
  for (let i = 0; i < state.scores.length; i++) {
    state.scores[i] += (state.target[i] - state.scores[i]) * 0.16;
  }
  if (now - inst.lastStepAt < 950) return;
  inst.lastStepAt = now;
  state.tick += 1;
  const winner = (state.tick * 3) % state.letters.length;
  for (let i = 0; i < state.target.length; i++) {
    state.target[i] = i === winner ? 0.78 : 0.05 + ((i * 19 + state.tick * 11) % 25) / 100;
  }
}

function drawViz(inst: ActiveViz): void {
  const { canvas, viz, state } = inst;
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round(rect.width);
  const h = Math.round(rect.height);
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.save();
  ctx.scale(dpr, dpr);

  const dark = isDarkTheme();
  const bg = dark ? "#141822" : "#f8fafc";
  const track = dark ? "#242c3d" : "#e2e8f0";
  const grid = dark ? "rgba(255,255,255,0.12)" : "rgba(15,23,42,0.12)";
  const text = dark ? "#cbd5e1" : "#334155";
  const muted = dark ? "#64748b" : "#94a3b8";

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  if (viz.kind === "pacemaker") {
    const n = state.charges.length;
    const splitX = Math.floor(w * 0.56);
    const padX = 8;
    const padY = 6;
    const rowH = (h - padY * 2) / n;
    const barMaxW = splitX - padX - 10;

    // Firing threshold line
    ctx.strokeStyle = "#f59e0b";
    ctx.setLineDash([3, 2]);
    ctx.beginPath();
    ctx.moveTo(padX + barMaxW, padY - 2);
    ctx.lineTo(padX + barMaxW, h - padY + 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Divider before spike raster
    ctx.strokeStyle = grid;
    ctx.beginPath();
    ctx.moveTo(splitX + 2, 4);
    ctx.lineTo(splitX + 2, h - 4);
    ctx.stroke();

    for (let i = 0; i < n; i++) {
      const y = padY + i * rowH + 2;
      const bh = Math.max(5, rowH - 5);

      // Bar background
      ctx.fillStyle = track;
      ctx.fillRect(padX, y, barMaxW, bh);

      // Green preset auto-drip portion
      const autoW = Math.min(1, state.autoPart[i]) * barMaxW;
      ctx.fillStyle = state.flash[i] > 0.25 ? "#fbbf24" : "#10b981";
      ctx.fillRect(padX, y, autoW, bh);

      // Blue/Purple external nudge portion
      if (state.extPart[i] > 0.005) {
        const extW = Math.min(barMaxW - autoW, state.extPart[i] * barMaxW);
        ctx.fillStyle = viz.hasOtherInput ? "#a855f7" : "#38bdf8";
        ctx.fillRect(padX + autoW, y, extW, bh);
      }

      // Flash outline when fired
      if (state.flash[i] > 0.1) {
        ctx.strokeStyle = `rgba(251, 191, 36, ${state.flash[i].toFixed(2)})`;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(padX - 0.5, y - 0.5, barMaxW + 1, bh + 1);
      }
    }

    // Spike raster on right
    const rx0 = splitX + 8;
    const rw = w - rx0 - 6;
    const cols = state.raster.length;
    const colW = rw / cols;
    for (let c = 0; c < cols; c++) {
      const x = rx0 + c * colW;
      const col = state.raster[c];
      for (let i = 0; i < n; i++) {
        if (col[i]) {
          const y = padY + i * rowH + 2;
          const bh = Math.max(5, rowH - 5);
          ctx.fillStyle = "#f59e0b";
          ctx.fillRect(x, y, Math.max(2, colW - 1), bh);
        }
      }
    }
    ctx.restore();
    return;
  }

  if (viz.kind === "topk_spikes") {
    const n = state.charges.length;
    const padX = 8;
    const padY = 8;
    const usableW = w - padX * 2;
    const usableH = h - padY * 2;
    const step = usableW / n;
    const bw = Math.max(3, step - 2.5);

    // Threshold line
    const threshY = padY + usableH * 0.42;
    ctx.strokeStyle = grid;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(padX, threshY);
    ctx.lineTo(w - padX, threshY);
    ctx.stroke();
    ctx.setLineDash([]);

    for (let i = 0; i < n; i++) {
      const val = state.charges[i];
      const isWin = state.winners.has(i);
      const bh = Math.max(2, val * usableH);
      const x = padX + i * step;
      const y = h - padY - bh;
      ctx.fillStyle = isWin ? "#8b5cf6" : track;
      ctx.fillRect(x, y, bw, bh);
      if (isWin) {
        ctx.fillStyle = "#fbbf24";
        ctx.beginPath();
        ctx.arc(x + bw / 2, Math.max(4, y - 3), 2.3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
    return;
  }

  if (viz.kind === "masked_learning") {
    const cols = 10;
    const rows = 3;
    const padX = 8;
    const padY = 7;
    const gap = 4;
    const cellW = (w - padX * 2 - gap * (cols - 1)) / cols;
    const cellH = (h - padY * 2 - gap * (rows - 1)) / rows;

    for (let idx = 0; idx < rows * cols; idx++) {
      const r = Math.floor(idx / cols);
      const c = idx % cols;
      const x = padX + c * (cellW + gap);
      const y = padY + r * (cellH + gap);
      const wt = state.weights[idx] ?? 0.4;
      const isAct = state.active.has(idx);

      if (isAct) {
        ctx.fillStyle = `rgba(244, 63, 94, ${(0.35 + state.pulse * 0.55).toFixed(2)})`;
        ctx.fillRect(x, y, cellW, cellH);
        ctx.strokeStyle = "#f43f5e";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x + 0.5, y + 0.5, cellW - 1, cellH - 1);
      } else {
        const shade = dark
          ? Math.round(28 + wt * 38)
          : Math.round(232 - wt * 45);
        ctx.fillStyle = `rgb(${shade}, ${shade + 4}, ${shade + 10})`;
        ctx.fillRect(x, y, cellW, cellH);
      }
    }
    ctx.restore();
    return;
  }

  if (viz.kind === "vector_bars") {
    const ch = state.chars[state.charIdx] === " " ? "␣" : state.chars[state.charIdx];
    // Letter box
    ctx.fillStyle = track;
    ctx.fillRect(8, 10, 32, h - 20);
    ctx.fillStyle = text;
    ctx.font = "700 16px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(ch, 24, h / 2);

    // Arrow
    ctx.fillStyle = muted;
    ctx.font = "600 12px system-ui, sans-serif";
    ctx.fillText("→", 50, h / 2);

    // Bars around 0 line
    const x0 = 62;
    const usableW = w - x0 - 10;
    const midY = h / 2;
    ctx.strokeStyle = grid;
    ctx.beginPath();
    ctx.moveTo(x0, midY);
    ctx.lineTo(w - 10, midY);
    ctx.stroke();

    const n = state.values.length;
    const step = usableW / n;
    const bw = Math.max(3, step - 2.5);
    const maxH = h / 2 - 7;
    for (let i = 0; i < n; i++) {
      const v = state.values[i];
      const bh = Math.abs(v) * maxH;
      ctx.fillStyle = v >= 0 ? "#0d9488" : "#f43f5e";
      ctx.fillRect(x0 + i * step, v >= 0 ? midY - bh : midY, bw, bh);
    }
    ctx.restore();
    return;
  }

  if (viz.kind === "attention_matrix") {
    const tokens: string[] = state.tokens;
    const n = tokens.length;
    const activeRow: number = state.activeRow;
    const head: number = state.head;

    const leftPad = 36;
    const topPad = 5;
    const gridH = h - topPad * 2;
    const cellH = gridH / n;
    const gridW = Math.min(w * 0.42, gridH * 1.65);
    const cellW = gridW / n;

    ctx.font = "600 9px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textBaseline = "middle";

    for (let r = 0; r < n; r++) {
      const y = topPad + r * cellH;
      ctx.textAlign = "right";
      ctx.fillStyle = r === activeRow ? "#38bdf8" : muted;
      ctx.fillText(tokens[r], leftPad - 5, y + cellH / 2);

      for (let c = 0; c < n; c++) {
        const x = leftPad + c * cellW;
        if (c > r) {
          ctx.fillStyle = dark ? "rgba(255,255,255,0.03)" : "rgba(15,23,42,0.04)";
          ctx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);
        } else {
          const raw =
            c === r
              ? 0.45
              : (Math.sin((r + 1) * 2.1 + (c + 1) * 1.7 + head * 1.3) * 0.5 + 0.5) * 0.85;
          const boost = r === activeRow ? 0.25 : 0;
          const alpha = Math.min(0.95, 0.14 + raw * 0.68 + boost);
          ctx.fillStyle =
            r === activeRow
              ? `rgba(56, 189, 248, ${alpha.toFixed(2)})`
              : `rgba(99, 102, 241, ${(alpha * 0.72).toFixed(2)})`;
          ctx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);
        }
      }
    }

    const arcX0 = leftPad + gridW + 18;
    const arcW = w - arcX0 - 12;
    if (arcW > 70) {
      const baseY = h - 16;
      const stepX = arcW / Math.max(1, n - 1);
      const fromX = arcX0 + activeRow * stepX;

      for (let c = 0; c < activeRow; c++) {
        const toX = arcX0 + c * stepX;
        const wt =
          Math.sin((activeRow + 1) * 2.1 + (c + 1) * 1.7 + head * 1.3) * 0.45 + 0.5;
        const midX = (fromX + toX) / 2;
        const arcH = Math.min(baseY - 12, 12 + (activeRow - c) * 9);
        ctx.beginPath();
        ctx.moveTo(fromX, baseY - 5);
        ctx.quadraticCurveTo(midX, baseY - 5 - arcH, toX, baseY - 5);
        ctx.strokeStyle = `rgba(56, 189, 248, ${(0.22 + wt * 0.75).toFixed(2)})`;
        ctx.lineWidth = 0.8 + wt * 2.1;
        ctx.stroke();
      }

      ctx.textAlign = "center";
      ctx.font = "700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      for (let i = 0; i < n; i++) {
        const tx = arcX0 + i * stepX;
        ctx.fillStyle = i === activeRow ? "#38bdf8" : i < activeRow ? text : muted;
        ctx.fillText(tokens[i], tx, h - 7);
      }

      ctx.textAlign = "right";
      ctx.fillStyle = muted;
      ctx.font = "600 9px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText(`head ${head + 1}/8`, w - 8, 10);
    }

    ctx.restore();
    return;
  }

  // score_bars
  const n = state.letters.length;
  const padX = 10;
  const usableW = w - padX * 2;
  const step = usableW / n;
  const bw = Math.max(8, step - 6);
  const maxBarH = h - 24;
  let bestIdx = 0;
  for (let i = 1; i < n; i++) {
    if (state.scores[i] > state.scores[bestIdx]) bestIdx = i;
  }

  ctx.font = "700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  for (let i = 0; i < n; i++) {
    const x = padX + i * step + (step - bw) / 2;
    const bh = Math.max(3, state.scores[i] * maxBarH);
    const y = h - 16 - bh;
    ctx.fillStyle = i === bestIdx ? "#6366f1" : track;
    ctx.fillRect(x, y, bw, bh);
    ctx.fillStyle = i === bestIdx ? text : muted;
    const lbl = state.letters[i] === " " ? "␣" : state.letters[i];
    ctx.fillText(lbl, x + bw / 2, h - 5);
  }
  ctx.restore();
}

function loop(now: number): void {
  if (activeInstances.size === 0) {
    rafId = null;
    return;
  }
  for (const inst of activeInstances) {
    if (!inst.canvas.isConnected) {
      activeInstances.delete(inst);
      continue;
    }
    if (!globalPaused) {
      stepViz(inst, now);
    }
    drawViz(inst);
  }
  if (!globalPaused && activeInstances.size > 0) {
    rafId = window.requestAnimationFrame(loop);
  } else {
    rafId = null;
  }
}

export function createVizElement(viz: BlockViz): HTMLElement {
  const box = document.createElement("div");
  box.className = "viz-box";

  const canvas = document.createElement("canvas");
  canvas.className = "viz-canvas";
  box.appendChild(canvas);

  const bar = document.createElement("div");
  bar.className = "viz-bar";

  const caption = document.createElement("span");
  caption.className = "viz-caption";
  caption.textContent = viz.caption || "";
  bar.appendChild(caption);

  const inst: ActiveViz = {
    canvas,
    viz,
    state: createInitialState(viz),
    muted: false,
    lastStepAt: 0,
  };

  if (viz.kind === "pacemaker") {
    const muteBtn = document.createElement("button");
    muteBtn.type = "button";
    muteBtn.className = "viz-toggle";
    muteBtn.textContent = "Mute input";
    muteBtn.title = "Zero out external input to watch preset drips keep firing on their own";
    muteBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      inst.muted = !inst.muted;
      muteBtn.classList.toggle("active", inst.muted);
      muteBtn.textContent = inst.muted ? "Input muted (self-beating)" : "Mute input";
    });
    bar.appendChild(muteBtn);
  }

  box.appendChild(bar);
  activeInstances.add(inst);

  // Draw first frame immediately and kick off animation loop
  window.requestAnimationFrame((t) => {
    drawViz(inst);
    if (!globalPaused && rafId === null) {
      rafId = window.requestAnimationFrame(loop);
    }
  });

  return box;
}
