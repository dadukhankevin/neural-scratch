import type { CircuitGraph, CircuitNode, NodeKind } from "./schema.js";

export type PassMode = "cycle" | "forward" | "backward";

const KIND_COLORS: Record<NodeKind, string> = {
  input: "#0d9488",
  clock: "#d97706",
  spiking: "#059669",
  sparse: "#7c3aed",
  memory: "#0284c7",
  optimizer: "#e11d48",
  readout: "#4f46e5",
  idea: "#ca8a04",
};

interface MeshNeuron {
  x: number;
  y: number;
  r: number;
  charge: number;
  drip: number;
  active: boolean; // fired on forward pass
  flash: number;
  gradHit: number; // hit by backward error pulse
}

interface MeshLayer {
  node: CircuitNode;
  color: string;
  colIdx: number;
  rowIdx: number;
  cx: number;
  cy: number;
  w: number;
  h: number;
  neurons: MeshNeuron[];
  isOptimizer: boolean;
}

interface MeshSynapse {
  fromLayer: number;
  fromIdx: number;
  toLayer: number;
  toIdx: number;
  weight: number; // -1..1
  kind: "forward" | "modulation" | "recurrent" | "learning";
  activeForward: boolean;
  gradFlash: number;
}

interface BridgeInstance {
  canvas: HTMLCanvasElement;
  direction: "vertical" | "horizontal";
  color: string;
  sparse: boolean;
}

// Shared simulation clock so top Neural Mesh & inter-block synaptic bridges pulse in lockstep
let passMode: PassMode = "cycle";
let inputMuted = false;
let simPaused = false;
let phase: "forward" | "backward" = "forward";
let phaseProgress = 0; // 0..1 across current pass
let simTick = 0;

let meshCanvas: HTMLCanvasElement | null = null;
let meshGraph: CircuitGraph | null = null;
let meshLayers: MeshLayer[] = [];
let meshSynapses: MeshSynapse[] = [];
let hoveredLayerNodeId: string | null = null;
let highlightedNodeId: string | null = null;
let onSelectNodeCb: ((nodeId: string) => void) | null = null;

const bridges = new Set<BridgeInstance>();
let rafId: number | null = null;
let lastFrameTime = 0;

const LETTERS = ["h", "e", "l", "l", "o", " ", "w", "o", "r", "l", "d"];

export function getMeshPassMode(): PassMode {
  return passMode;
}
export function setMeshPassMode(mode: PassMode): void {
  passMode = mode;
  if (mode === "forward") phase = "forward";
  if (mode === "backward") phase = "backward";
  phaseProgress = 0;
}

export function isMeshMuted(): boolean {
  return inputMuted;
}
export function setMeshMuted(muted: boolean): void {
  inputMuted = muted;
}

export function isMeshPaused(): boolean {
  return simPaused;
}
export function setMeshPaused(paused: boolean): void {
  simPaused = paused;
  if (!paused && rafId === null && (meshCanvas || bridges.size > 0)) {
    lastFrameTime = performance.now();
    rafId = window.requestAnimationFrame(tickLoop);
  }
}

export function setMeshHighlightedNode(nodeId: string | null): void {
  highlightedNodeId = nodeId;
}

export function stepMeshOnce(): void {
  advanceSimulation(0.28);
  renderAllMesh();
}

export function clearMeshAndBridges(): void {
  bridges.clear();
  meshCanvas = null;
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

function getSectionName(node: CircuitNode): string {
  if (node.section && node.section.trim()) return node.section.trim();
  return node.kind === "optimizer"
    ? "On each learning step"
    : "When a new input arrives";
}

function buildTopology(graph: CircuitGraph, w: number, h: number): void {
  meshLayers = [];
  meshSynapses = [];

  // Separate forward-flow blocks from optimizer blocks
  const forwardNodes = graph.nodes
    .filter((n) => n.kind !== "optimizer")
    .slice()
    .sort((a, b) => (a.order ?? 999) - (b.order ?? 999));

  const optNodes = graph.nodes.filter((n) => n.kind === "optimizer");

  // Group consecutive nodes sharing `group` into the same vertical column
  const columns: CircuitNode[][] = [];
  let i = 0;
  while (i < forwardNodes.length) {
    const curr = forwardNodes[i];
    if (curr.group) {
      const grp = curr.group;
      const col: CircuitNode[] = [];
      while (i < forwardNodes.length && forwardNodes[i].group === grp) {
        col.push(forwardNodes[i]);
        i += 1;
      }
      columns.push(col);
    } else {
      columns.push([curr]);
      i += 1;
    }
  }

  if (columns.length === 0 && optNodes.length > 0) {
    for (const n of optNodes) columns.push([n]);
  }

  const nCols = Math.max(1, columns.length);
  const padX = 48;
  const padTop = 30;
  const padBot = 28;
  const usableW = Math.max(220, w - padX * 2);
  const usableH = Math.max(120, h - padTop - padBot);

  const nodeToLayerIdx = new Map<string, number>();

  for (let c = 0; c < columns.length; c++) {
    const col = columns[c];
    const cx =
      nCols === 1 ? w / 2 : padX + (c / (nCols - 1)) * usableW;
    const nRows = col.length;
    const slotH = usableH / nRows;

    for (let r = 0; r < nRows; r++) {
      const node = col[r];
      const cy = padTop + slotH * r + slotH / 2;
      const color = KIND_COLORS[node.kind] ?? "#6366f1";

      // Number of representative visual neurons per layer
      const count =
        node.kind === "sparse"
          ? 10
          : node.kind === "clock"
            ? 4
            : node.kind === "readout"
              ? 6
              : node.kind === "input"
                ? 5
                : 5;

      const isClock = node.kind === "clock";
      const boxH = Math.min(slotH - 16, Math.max(38, count * (isClock ? 11 : 14)));
      const neurons: MeshNeuron[] = [];

      const speedScale =
        node.viz?.speed === "slow"
          ? 0.22
          : node.viz?.speed === "medium"
            ? 0.55
            : 1.0;

      for (let k = 0; k < count; k++) {
        const frac = count === 1 ? 0.5 : k / (count - 1);
        const ny = cy - boxH / 2 + 8 + frac * Math.max(1, boxH - 16);
        neurons.push({
          x: cx,
          y: ny,
          r: node.kind === "sparse" ? 4.2 : isClock ? 5.2 : 5.5,
          charge: (k / Math.max(1, count)) * 0.8,
          drip: (0.09 + frac * 0.14) * speedScale,
          active: k % 2 === 0,
          flash: 0,
          gradHit: 0,
        });
      }

      const layerIdx = meshLayers.length;
      nodeToLayerIdx.set(node.id, layerIdx);
      meshLayers.push({
        node,
        color,
        colIdx: c,
        rowIdx: r,
        cx,
        cy,
        w: 32,
        h: boxH,
        neurons,
        isOptimizer: false,
      });
    }
  }

  // Wire consecutive columns forward (weighted synaptic mesh!)
  for (let c = 0; c < columns.length - 1; c++) {
    const leftNodes = columns[c];
    const rightNodes = columns[c + 1];
    for (const ln of leftNodes) {
      for (const rn of rightNodes) {
        const fromL = nodeToLayerIdx.get(ln.id);
        const toL = nodeToLayerIdx.get(rn.id);
        if (fromL === undefined || toL === undefined) continue;
        addSynapseBundle(fromL, toL, "forward");
      }
    }
  }

  // Wire explicit edges (e.g. Slow -> Medium -> Fast spikes, Fast -> Readout skip)
  for (const edge of graph.edges) {
    const fromL = nodeToLayerIdx.get(edge.from.nodeId);
    const toL = nodeToLayerIdx.get(edge.to.nodeId);
    if (fromL === undefined || toL === undefined || fromL === toL) continue;
    const exists = meshSynapses.some(
      (s) => s.fromLayer === fromL && s.toLayer === toL,
    );
    if (!exists) {
      addSynapseBundle(fromL, toL, edge.kind);
    }
  }
}

function addSynapseBundle(
  fromL: number,
  toL: number,
  kind: "forward" | "modulation" | "recurrent" | "learning",
): void {
  const src = meshLayers[fromL].neurons;
  const dst = meshLayers[toL].neurons;
  // Connect a rich readable web without becoming solid ink
  const maxPerSrc = dst.length > 7 ? 3 : 3;
  for (let i = 0; i < src.length; i++) {
    for (let j = 0; j < dst.length; j++) {
      // Deterministic sparse mesh selection for clean readability
      const hash = (i * 13 + j * 7 + fromL * 5 + toL * 3) % dst.length;
      if (dst.length <= 4 || hash < maxPerSrc || (i === j && dst.length <= 6)) {
        const wt = Math.sin(i * 2.1 + j * 1.7 + fromL) * 0.9;
        meshSynapses.push({
          fromLayer: fromL,
          fromIdx: i,
          toLayer: toL,
          toIdx: j,
          weight: wt,
          kind,
          activeForward: false,
          gradFlash: 0,
        });
      }
    }
  }
}

function stepForwardSnapshot(): void {
  simTick += 1;

  for (let li = 0; li < meshLayers.length; li++) {
    const layer = meshLayers[li];
    const kind = layer.node.kind;

    if (kind === "input") {
      for (let i = 0; i < layer.neurons.length; i++) {
        const n = layer.neurons[i];
        if (inputMuted) {
          n.active = false;
          n.charge = 0;
        } else {
          const val = Math.sin(simTick * 1.1 + i * 1.7) * 0.5 + 0.5;
          n.charge = val;
          n.active = val > 0.42;
          n.flash = n.active ? 0.9 : 0;
        }
      }
      continue;
    }

    if (kind === "clock") {
      // Real Pacemaker Cardiac Neuron: preset drip always adds + optional external nudge
      for (let i = 0; i < layer.neurons.length; i++) {
        const n = layer.neurons[i];
        let ext = 0;
        if (!inputMuted) {
          ext = Math.sin(simTick * 0.8 + i * 2.3 + li) * 0.08;
        }
        // Extra spikes from slower cardiac bank if wired
        const hasModSpike = meshSynapses.some(
          (s) =>
            s.toLayer === li &&
            s.kind === "modulation" &&
            meshLayers[s.fromLayer]?.neurons[s.fromIdx]?.active,
        );
        if (hasModSpike) ext += 0.14;

        const next = Math.max(0, n.charge + n.drip + ext);
        if (next >= 1.0) {
          n.charge = next - 1.0;
          n.active = true;
          n.flash = 1.0;
        } else {
          n.charge = next;
          n.active = false;
          n.flash = Math.max(0, n.flash - 0.35);
        }
      }
      continue;
    }

    if (kind === "sparse") {
      // Top-K sparse ignition: only top 2 of 10 visual neurons ignite!
      const scores = layer.neurons.map((n, i) => {
        const drive =
          Math.sin(simTick * 0.9 + i * 1.9) * 0.45 +
          Math.cos(simTick * 0.45 - i * 1.1) * 0.35 +
          0.35;
        const nextC = Math.max(0, Math.min(1, n.charge * 0.72 + drive * (inputMuted ? 0.45 : 0.75)));
        return { i, val: nextC };
      });
      const ranked = scores.slice().sort((a, b) => b.val - a.val);
      const winners = new Set(ranked.slice(0, 2).map((r) => r.i));
      for (let i = 0; i < layer.neurons.length; i++) {
        const n = layer.neurons[i];
        n.active = winners.has(i);
        n.charge = n.active ? Math.max(0.15, scores[i].val - 0.35) : scores[i].val * 0.5;
        n.flash = n.active ? 1.0 : 0;
      }
      continue;
    }

    if (kind === "readout") {
      const winner = (simTick * 2) % layer.neurons.length;
      for (let i = 0; i < layer.neurons.length; i++) {
        const n = layer.neurons[i];
        n.active = i === winner;
        n.charge = n.active ? 1.0 : 0.22;
        n.flash = n.active ? 1.0 : 0;
      }
      continue;
    }

    // Default generic block
    for (let i = 0; i < layer.neurons.length; i++) {
      const n = layer.neurons[i];
      n.active = (simTick + i) % 3 === 0;
      n.charge = n.active ? 0.9 : 0.3;
      n.flash = n.active ? 0.85 : 0;
    }
  }

  // Mark which synapses actually carried an active forward spike/signal
  for (const syn of meshSynapses) {
    const srcN = meshLayers[syn.fromLayer]?.neurons[syn.fromIdx];
    const dstN = meshLayers[syn.toLayer]?.neurons[syn.toIdx];
    syn.activeForward = Boolean(srcN?.active);
    // In MaskedAdamW, backward gradient ONLY updates weights whose endpoints participated!
    syn.gradFlash = Boolean(srcN?.active && dstN?.active) ? 1.0 : 0;
  }

  // Mark backward gradient hits on active neurons only
  for (const layer of meshLayers) {
    for (const n of layer.neurons) {
      n.gradHit = n.active ? 1.0 : 0;
    }
  }
}

function advanceSimulation(dtProgress: number): void {
  phaseProgress += dtProgress;
  if (phaseProgress >= 1.0) {
    phaseProgress -= 1.0;
    if (passMode === "cycle") {
      if (phase === "forward") {
        phase = "backward";
      } else {
        phase = "forward";
        stepForwardSnapshot();
      }
    } else if (passMode === "forward") {
      phase = "forward";
      stepForwardSnapshot();
    } else {
      phase = "backward";
      stepForwardSnapshot();
    }
  }
}

function drawMeshCanvas(): void {
  if (!meshCanvas || !meshGraph) return;
  const rect = meshCanvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round(rect.width);
  const h = Math.round(rect.height);

  if (meshCanvas.width !== w * dpr || meshCanvas.height !== h * dpr || meshLayers.length === 0) {
    meshCanvas.width = w * dpr;
    meshCanvas.height = h * dpr;
    buildTopology(meshGraph, w, h);
    stepForwardSnapshot();
  }

  const ctx = meshCanvas.getContext("2d");
  if (!ctx) return;
  ctx.save();
  ctx.scale(dpr, dpr);

  const dark = isDarkTheme();
  const bg = dark ? "#0f131b" : "#f8fafc";
  const subtleStroke = dark ? "rgba(148,163,184,0.14)" : "rgba(15,23,42,0.10)";
  const frozenStroke = dark ? "rgba(100,116,139,0.10)" : "rgba(100,116,139,0.10)";
  const labelColor = dark ? "#cbd5e1" : "#334155";
  const mutedColor = dark ? "#64748b" : "#94a3b8";

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  const maxCol = meshLayers.reduce((m, l) => Math.max(m, l.colIdx), 0);

  // 1. Draw Synaptic Mesh Fibers + Traveling Forward / Backward Pulses
  for (const syn of meshSynapses) {
    const srcL = meshLayers[syn.fromLayer];
    const dstL = meshLayers[syn.toLayer];
    if (!srcL || !dstL) continue;
    const p1 = srcL.neurons[syn.fromIdx];
    const p2 = dstL.neurons[syn.toIdx];
    if (!p1 || !p2) continue;

    const isMod = syn.kind === "modulation";
    const isSameCol = srcL.colIdx === dstL.colIdx;
    const isHl =
      highlightedNodeId === srcL.node.id ||
      highlightedNodeId === dstL.node.id ||
      hoveredLayerNodeId === srcL.node.id ||
      hoveredLayerNodeId === dstL.node.id;

    // Curve control point
    let cpx = (p1.x + p2.x) / 2;
    let cpy = (p1.y + p2.y) / 2;
    if (isSameCol) {
      cpx += 30; // clean outward arc for Slow -> Medium -> Fast spikes
    } else if (Math.abs(dstL.colIdx - srcL.colIdx) > 1) {
      cpy += 26; // skip-connection arc (e.g. Fast -> Readout)
    }

    const activeNow =
      phase === "forward" ? syn.activeForward : syn.gradFlash > 0.5;

    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.quadraticCurveTo(cpx, cpy, p2.x, p2.y);

    if (phase === "backward") {
      if (syn.gradFlash > 0.5) {
        // Active synapse getting masked AdamW update!
        ctx.strokeStyle = "rgba(244, 63, 94, 0.72)";
        ctx.lineWidth = 1.9;
      } else {
        // Silent synapse completely frozen!
        ctx.strokeStyle = frozenStroke;
        ctx.lineWidth = 0.8;
      }
    } else {
      if (syn.activeForward) {
        ctx.strokeStyle = isMod
          ? "rgba(245, 158, 11, 0.65)"
          : isHl
            ? "rgba(129, 140, 248, 0.72)"
            : "rgba(56, 189, 248, 0.42)";
        ctx.lineWidth = isMod ? 1.7 : 1.35;
      } else {
        ctx.strokeStyle = subtleStroke;
        ctx.lineWidth = 0.85;
      }
    }
    ctx.stroke();

    // Traveling signal pulse dot along active synapses
    if (activeNow) {
      // Stagger wave across columns so you watch the wave sweep left->right (forward) or right->left (backward)!
      const span = Math.max(1, maxCol);
      const colStart =
        phase === "forward"
          ? srcL.colIdx / span
          : (span - dstL.colIdx) / span;
      const localT = (phaseProgress * 1.45 - colStart * 0.55) / 0.55;
      if (localT >= 0 && localT <= 1) {
        const t = phase === "forward" ? localT : 1 - localT;
        const omt = 1 - t;
        const px = omt * omt * p1.x + 2 * omt * t * cpx + t * t * p2.x;
        const py = omt * omt * p1.y + 2 * omt * t * cpy + t * t * p2.y;

        ctx.beginPath();
        ctx.arc(px, py, phase === "backward" ? 3.2 : 2.8, 0, Math.PI * 2);
        ctx.fillStyle =
          phase === "backward"
            ? "#f43f5e"
            : isMod
              ? "#fbbf24"
              : "#38bdf8";
        ctx.fill();
      }
    }
  }

  // 2. Draw Neuron Nodes, Pacemaker Charge Rings & Layer Labels
  for (const layer of meshLayers) {
    const isSelected =
      highlightedNodeId === layer.node.id || hoveredLayerNodeId === layer.node.id;

    // Subtle column halo on hover/select
    if (isSelected) {
      ctx.fillStyle = dark ? "rgba(99, 102, 241, 0.14)" : "rgba(99, 102, 241, 0.10)";
      ctx.strokeStyle = "rgba(99, 102, 241, 0.55)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.roundRect(layer.cx - 22, layer.cy - layer.h / 2 - 4, 44, layer.h + 8, 10);
      ctx.fill();
      ctx.stroke();
    }

    for (const n of layer.neurons) {
      // Base neuron circle
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      if (phase === "backward" && n.gradHit > 0.5) {
        ctx.fillStyle = "#f43f5e";
      } else if (n.active) {
        ctx.fillStyle = layer.color;
      } else {
        ctx.fillStyle = dark ? "#1e2534" : "#e2e8f0";
      }
      ctx.fill();

      // Pacemaker charge ring around cardiac neurons (green preset drip filling 0..1!)
      if (layer.node.kind === "clock") {
        ctx.beginPath();
        ctx.arc(
          n.x,
          n.y,
          n.r + 2.4,
          -Math.PI / 2,
          -Math.PI / 2 + Math.PI * 2 * Math.min(1, n.charge),
        );
        ctx.strokeStyle = n.active ? "#fbbf24" : "#10b981";
        ctx.lineWidth = 2.0;
        ctx.stroke();
      } else if (n.active) {
        // Active firing halo
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r + 2.4, 0, Math.PI * 2);
        ctx.strokeStyle =
          phase === "backward" ? "rgba(244,63,94,0.75)" : layer.color;
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }
    }

    // Compact layer label
    ctx.font = "700 10px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.textAlign = "center";
    ctx.fillStyle = isSelected ? layer.color : labelColor;
    const shortTitle =
      layer.node.label.length > 16
        ? layer.node.label.slice(0, 15) + "…"
        : layer.node.label;
    const labelY =
      layer.rowIdx === 0
        ? Math.max(12, layer.cy - layer.h / 2 - 10)
        : Math.min(h - 7, layer.cy + layer.h / 2 + 13);
    ctx.fillText(shortTitle, layer.cx, labelY);
  }

  // 3. Live pass status pill in top-right + current letter in bottom-left
  const ch = LETTERS[simTick % LETTERS.length];
  ctx.font = "700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "left";
  ctx.fillStyle = mutedColor;
  ctx.fillText(
    inputMuted
      ? "input: SILENT (pacemakers self-beating)"
      : `input: "${ch === " " ? "␣" : ch}"`,
    10,
    h - 8,
  );

  ctx.textAlign = "right";
  ctx.fillStyle = phase === "backward" ? "#f43f5e" : "#10b981";
  ctx.fillText(
    phase === "backward"
      ? "◀ BACKWARD PASS: updating active synapses only (silent frozen)"
      : "▶ FORWARD PASS: spikes & activations flowing",
    w - 10,
    h - 8,
  );

  ctx.restore();
}

function drawBridge(b: BridgeInstance): void {
  const { canvas, direction, color, sparse } = b;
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
  ctx.clearRect(0, 0, w, h);

  const dark = isDarkTheme();
  const baseLine = dark ? "rgba(148,163,184,0.22)" : "rgba(15,23,42,0.16)";
  const isBack = phase === "backward";
  const count = direction === "vertical" ? 9 : 4;

  for (let i = 0; i < count; i++) {
    const isActive = !sparse || i % 3 === simTick % 3;
    if (direction === "vertical") {
      const x1 = 22 + (i / (count - 1)) * Math.min(260, w - 44);
      const x2 = x1 + Math.sin(i * 1.9) * 14;
      ctx.beginPath();
      ctx.moveTo(x1, 0);
      ctx.bezierCurveTo(x1, h * 0.5, x2, h * 0.5, x2, h);
      ctx.strokeStyle = isActive
        ? isBack
          ? "rgba(244,63,94,0.65)"
          : color + "88"
        : baseLine;
      ctx.lineWidth = isActive ? 1.6 : 0.9;
      ctx.stroke();

      if (isActive) {
        const t = isBack
          ? 1 - ((phaseProgress + i * 0.13) % 1)
          : (phaseProgress + i * 0.13) % 1;
        const px = x1 + (x2 - x1) * t;
        const py = t * h;
        ctx.beginPath();
        ctx.arc(px, py, 2.6, 0, Math.PI * 2);
        ctx.fillStyle = isBack ? "#f43f5e" : color;
        ctx.fill();
      }
    } else {
      const y1 = 8 + (i / Math.max(1, count - 1)) * (h - 16);
      const y2 = y1 + Math.cos(i * 2.1) * 5;
      ctx.beginPath();
      ctx.moveTo(0, y1);
      ctx.bezierCurveTo(w * 0.5, y1, w * 0.5, y2, w, y2);
      ctx.strokeStyle = isActive
        ? isBack
          ? "rgba(244,63,94,0.65)"
          : color + "aa"
        : baseLine;
      ctx.lineWidth = isActive ? 1.5 : 0.85;
      ctx.stroke();

      if (isActive) {
        const t = isBack
          ? 1 - ((phaseProgress + i * 0.21) % 1)
          : (phaseProgress + i * 0.21) % 1;
        const px = t * w;
        const py = y1 + (y2 - y1) * t;
        ctx.beginPath();
        ctx.arc(px, py, 2.4, 0, Math.PI * 2);
        ctx.fillStyle = isBack ? "#f43f5e" : color;
        ctx.fill();
      }
    }
  }
  ctx.restore();
}

function renderAllMesh(): void {
  drawMeshCanvas();
  for (const b of bridges) {
    if (!b.canvas.isConnected) {
      bridges.delete(b);
      continue;
    }
    drawBridge(b);
  }
}

function tickLoop(now: number): void {
  const dt = Math.min(80, Math.max(0, now - lastFrameTime));
  lastFrameTime = now;

  if (!simPaused) {
    advanceSimulation(dt / 1450);
  }
  renderAllMesh();

  if (!simPaused && (meshCanvas?.isConnected || bridges.size > 0)) {
    rafId = window.requestAnimationFrame(tickLoop);
  } else {
    rafId = null;
  }
}

export function mountNeuralMesh(
  canvas: HTMLCanvasElement,
  graph: CircuitGraph,
  onSelectNode: (nodeId: string) => void,
): void {
  meshCanvas = canvas;
  meshGraph = graph;
  meshLayers = [];
  onSelectNodeCb = onSelectNode;

  canvas.addEventListener("pointermove", (e) => {
    const r = canvas.getBoundingClientRect();
    const x = e.clientX - r.left;
    const y = e.clientY - r.top;
    let found: string | null = null;
    for (const l of meshLayers) {
      if (Math.abs(x - l.cx) <= 26 && Math.abs(y - l.cy) <= l.h / 2 + 12) {
        found = l.node.id;
        break;
      }
    }
    hoveredLayerNodeId = found;
    canvas.style.cursor = found ? "pointer" : "default";
  });

  canvas.addEventListener("pointerleave", () => {
    hoveredLayerNodeId = null;
  });

  canvas.addEventListener("click", () => {
    if (hoveredLayerNodeId && onSelectNodeCb) {
      onSelectNodeCb(hoveredLayerNodeId);
    }
  });

  lastFrameTime = performance.now();
  window.requestAnimationFrame(() => {
    renderAllMesh();
    if (!simPaused && rafId === null) {
      rafId = window.requestAnimationFrame(tickLoop);
    }
  });
}

export function createSynapticBridge(
  direction: "vertical" | "horizontal",
  color: string,
  sparse = false,
): HTMLElement {
  const wrap = document.createElement("div");
  wrap.className =
    direction === "vertical" ? "syn-bridge-v" : "syn-bridge-h";

  const canvas = document.createElement("canvas");
  canvas.className = "syn-bridge-canvas";
  wrap.appendChild(canvas);

  const inst: BridgeInstance = { canvas, direction, color, sparse };
  bridges.add(inst);

  window.requestAnimationFrame(() => {
    drawBridge(inst);
    if (!simPaused && rafId === null) {
      lastFrameTime = performance.now();
      rafId = window.requestAnimationFrame(tickLoop);
    }
  });

  return wrap;
}
