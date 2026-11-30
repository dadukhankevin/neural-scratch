import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from "@modelcontextprotocol/ext-apps";
import { z } from "zod";
import {
  CircuitDocument,
  CircuitEdge,
  CircuitGraph,
  CircuitNode,
  CircuitSemanticDiff,
  computeCircuitDiff,
  createDefaultCircuit,
  createTransformerCircuit,
  EDGE_KINDS,
  EdgeKind,
  NODE_KINDS,
  NodeKind,
  ParamValue,
} from "./schema.js";
import {
  clearAllVisualizations,
  createVizElement,
  isAnimationsPaused,
  setAnimationsPaused,
} from "./viz.js";
import {
  clearMeshAndBridges,
  createSynapticBridge,
  getMeshPassMode,
  isMeshMuted,
  mountNeuralMesh,
  PassMode,
  setMeshHighlightedNode,
  setMeshMuted,
  setMeshPassMode,
  setMeshPaused,
  stepMeshOnce,
} from "./mesh.js";

const KIND_META: Record<NodeKind, { label: string; color: string }> = {
  input: { label: "Input", color: "#0d9488" },
  clock: { label: "Clock", color: "#d97706" },
  spiking: { label: "Signal", color: "#059669" },
  sparse: { label: "Neurons", color: "#7c3aed" },
  memory: { label: "Memory", color: "#0284c7" },
  optimizer: { label: "Learning", color: "#e11d48" },
  readout: { label: "Output", color: "#4f46e5" },
  idea: { label: "Idea", color: "#ca8a04" },
};

const PALETTE_KINDS: NodeKind[] = [
  "input",
  "clock",
  "sparse",
  "memory",
  "optimizer",
  "readout",
  "idea",
];

interface AppPayload {
  document: CircuitDocument;
  diff?: CircuitSemanticDiff;
}

const initialPreset =
  typeof window !== "undefined"
    ? new URLSearchParams(window.location.search).get("preset")
    : null;
const initialTheme =
  typeof window !== "undefined"
    ? new URLSearchParams(window.location.search).get("theme")
    : null;

let doc: CircuitDocument =
  initialPreset === "transformer"
    ? createTransformerCircuit()
    : createDefaultCircuit();
let diff: CircuitSemanticDiff = computeCircuitDiff(doc);
let canMessageHost = Boolean(
  typeof window !== "undefined" &&
    new URLSearchParams(window.location.search).get("demo") === "1",
);
let canCallServerTools = false;

let selectedNodeId: string | null = null;
let clipboardNode: CircuitNode | null = null;
let draggedNodeId: string | null = null;
let showMeshStage = true;

let saveStatus: "idle" | "saving" | "saved" | "error" = "idle";
let saveTimer: number | null = null;
let toastText = "";
let toastTimer: number | null = null;

let editingNodeId: string | null = null;
let editingEdgeId: string | null = null;
let addingLinkTargetId: string | null = null;

const app = new App({ name: "Neural Scratch", version: "0.2.0" }, {});

function getActiveGraph(): CircuitGraph {
  const last = doc.activePath[doc.activePath.length - 1];
  if (last && doc.graphs[last.graphId]) {
    return doc.graphs[last.graphId];
  }
  const root = doc.graphs[doc.rootGraphId];
  if (root) {
    doc.activePath = [{ graphId: doc.rootGraphId, title: root.title }];
    return root;
  }
  const firstId = Object.keys(doc.graphs)[0];
  return doc.graphs[firstId];
}

function getSectionName(node: CircuitNode): string {
  if (node.section && node.section.trim()) return node.section.trim();
  return node.kind === "optimizer"
    ? "On each learning step"
    : "When a new input arrives";
}

function getSectionColor(sectionName: string): string {
  const lower = sectionName.toLowerCase();
  if (lower.includes("learn") || lower.includes("train") || lower.includes("update")) {
    return "#e11d48";
  }
  return "#c27803";
}

function showToast(msg: string, ms = 2400): void {
  toastText = msg;
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  renderToast();
  toastTimer = window.setTimeout(() => {
    toastText = "";
    renderToast();
  }, ms);
}

function parseParamValue(raw: string): ParamValue {
  const trimmed = raw.trim();
  if (trimmed === "true") return true;
  if (trimmed === "false") return false;
  if (trimmed !== "" && !Number.isNaN(Number(trimmed))) {
    return Number(trimmed);
  }
  return raw;
}

function escapeHtml(s: string): string {
  return s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function escapeAttr(s: string): string {
  return escapeHtml(s).replaceAll('"', "&quot;");
}

function getModifiedNodeIds(graphId: string): Set<string> {
  const set = new Set<string>();
  for (const a of diff.addedNodes) {
    if (a.graphId === graphId) set.add(a.node.id);
  }
  for (const e of diff.editedNodes) {
    if (e.graphId === graphId) set.add(e.nodeId);
  }
  return set;
}

function recomputeLocalDiff(): void {
  diff = computeCircuitDiff(doc);
}

function scheduleSaveDraft(): void {
  recomputeLocalDiff();
  renderHeaderAndSubbar();
  if (!canCallServerTools) return;
  saveStatus = "saving";
  renderHeaderAndSubbar();
  if (saveTimer !== null) window.clearTimeout(saveTimer);
  saveTimer = window.setTimeout(async () => {
    try {
      const res = await app.callServerTool({
        name: "app_save_draft",
        arguments: {
          graphs: doc.graphs,
          activePath: doc.activePath,
        },
      });
      const payload = res?.structuredContent as AppPayload | undefined;
      if (payload?.diff) diff = payload.diff;
      saveStatus = "saved";
      renderHeaderAndSubbar();
    } catch {
      saveStatus = "error";
      renderHeaderAndSubbar();
    }
  }, 160);
}

function applyPayload(payload: AppPayload | undefined): void {
  if (!payload?.document) return;
  doc = payload.document;
  diff = payload.diff ?? computeCircuitDiff(doc);
  selectedNodeId = null;
  renderAll();
}

function normalizeSectionOrders(graph: CircuitGraph, section: string): void {
  const inSec = graph.nodes
    .filter((n) => getSectionName(n) === section)
    .sort((a, b) => (a.order ?? 999) - (b.order ?? 999));
  inSec.forEach((n, idx) => {
    n.order = idx;
  });
}

// Actions
function addNode(kind: NodeKind, explicitSection?: string): void {
  const graph = getActiveGraph();
  const meta = KIND_META[kind];
  const existingSections = Array.from(new Set(graph.nodes.map(getSectionName)));
  const defaultSection =
    explicitSection ||
    (kind === "optimizer"
      ? "On each learning step"
      : existingSections[0] || "When a new input arrives");

  const inSec = graph.nodes.filter((n) => getSectionName(n) === defaultSection);
  const nextOrder = inSec.length;

  const newNode: CircuitNode = {
    id: `${kind}_${Date.now().toString(36)}`,
    label: `New ${meta.label.toLowerCase()} step`,
    kind,
    section: defaultSection,
    order: nextOrder,
    x: 0,
    y: 0,
    summary:
      kind === "idea"
        ? "Describe what this step does and how it should work."
        : "Describe how this step transforms its input.",
    params: kind === "clock" ? { cycle: "16–64 steps" } : {},
    ports: { in: ["in"], out: ["out"] },
    expandable: false,
  };

  graph.nodes.push(newNode);
  normalizeSectionOrders(graph, defaultSection);
  selectedNodeId = newNode.id;
  renderWorkspace();
  scheduleSaveDraft();
  showToast(`Added "${newNode.label}"`);
}

function duplicateNode(nodeId: string): void {
  const graph = getActiveGraph();
  const src = graph.nodes.find((n) => n.id === nodeId);
  if (!src) return;
  const sec = getSectionName(src);
  const copy: CircuitNode = JSON.parse(JSON.stringify(src));
  copy.id = `${src.id}_copy_${Date.now().toString(36).slice(-4)}`;
  copy.label = `${src.label} (copy)`;
  copy.section = sec;
  copy.order = (src.order ?? 0) + 0.5;
  copy.duplicatedFrom = src.label;
  delete copy.childGraphId;
  delete copy.codeAnchor;

  graph.nodes.push(copy);
  normalizeSectionOrders(graph, sec);
  selectedNodeId = copy.id;
  renderWorkspace();
  scheduleSaveDraft();
  showToast(`Copied "${src.label}"`);
}

function deleteNode(nodeId: string): void {
  const graph = getActiveGraph();
  const idx = graph.nodes.findIndex((n) => n.id === nodeId);
  if (idx < 0) return;
  const [removed] = graph.nodes.splice(idx, 1);
  graph.edges = graph.edges.filter(
    (e) => e.from.nodeId !== nodeId && e.to.nodeId !== nodeId,
  );
  normalizeSectionOrders(graph, getSectionName(removed));
  if (selectedNodeId === nodeId) selectedNodeId = null;
  renderWorkspace();
  scheduleSaveDraft();
  showToast(`Removed "${removed.label}"`);
}

function moveNodeByDelta(nodeId: string, delta: -1 | 1): void {
  const graph = getActiveGraph();
  const node = graph.nodes.find((n) => n.id === nodeId);
  if (!node) return;
  const sec = getSectionName(node);
  const list = graph.nodes
    .filter((n) => getSectionName(n) === sec)
    .sort((a, b) => (a.order ?? 0) - (b.order ?? 0));
  const pos = list.findIndex((n) => n.id === nodeId);
  const nextPos = pos + delta;
  if (pos < 0 || nextPos < 0 || nextPos >= list.length) return;
  const [item] = list.splice(pos, 1);
  list.splice(nextPos, 0, item);
  list.forEach((n, i) => {
    n.order = i;
  });
  renderWorkspace();
  scheduleSaveDraft();
}

function reorderNodeRelative(
  sourceId: string,
  targetId: string,
  place: "before" | "after",
): void {
  if (sourceId === targetId) return;
  const graph = getActiveGraph();
  const src = graph.nodes.find((n) => n.id === sourceId);
  const tgt = graph.nodes.find((n) => n.id === targetId);
  if (!src || !tgt) return;

  const oldSec = getSectionName(src);
  const newSec = getSectionName(tgt);
  src.section = newSec;
  src.group = tgt.group;

  const list = graph.nodes
    .filter((n) => getSectionName(n) === newSec && n.id !== sourceId)
    .sort((a, b) => (a.order ?? 0) - (b.order ?? 0));
  const tgtIdx = list.findIndex((n) => n.id === targetId);
  const insertAt = place === "before" ? tgtIdx : tgtIdx + 1;
  list.splice(Math.max(0, insertAt), 0, src);
  list.forEach((n, i) => {
    n.order = i;
  });
  if (oldSec !== newSec) normalizeSectionOrders(graph, oldSec);

  renderWorkspace();
  scheduleSaveDraft();
  showToast(`Moved "${src.label}"`);
}

function navigateToBreadcrumb(index: number): void {
  if (index < 0 || index >= doc.activePath.length) return;
  doc.activePath = doc.activePath.slice(0, index + 1);
  selectedNodeId = null;
  renderAll();
  scheduleSaveDraft();
}

async function handleOpenBlock(node: CircuitNode): Promise<void> {
  if (node.childGraphId && doc.graphs[node.childGraphId]) {
    const child = doc.graphs[node.childGraphId];
    doc.activePath = [
      ...doc.activePath,
      { graphId: child.id, title: child.title, parentNodeId: node.id },
    ];
    selectedNodeId = null;
    renderAll();
    scheduleSaveDraft();
    return;
  }

  if (!canMessageHost) {
    showToast("Open Neural Scratch in a conversation side pane to ask AI for inner steps.");
    return;
  }

  const activeGraph = getActiveGraph();
  const anchorStr = node.codeAnchor
    ? `${node.codeAnchor.file}:${node.codeAnchor.startLine}-${node.codeAnchor.endLine}`
    : doc.sourceFile || "(unanchored)";

  const prompt = `[Neural Scratch: Open Block] Inspect block "${node.label}" (node "${node.id}", parentGraphId "${activeGraph.id}", anchor "${anchorStr}") and call \`expand_block_graph\` with 3 to 5 ordered Scratch sub-blocks. Every block description must pass the "What does this actually mean?" test: state literally what numbers/positions/weights change and how, with zero ML jargon and zero unexplained metaphors, then call \`open_circuit({})\`.`;

  try {
    showToast(`Asking AI to open "${node.label}"...`, 3500);
    await app.sendMessage({
      role: "user",
      content: [{ type: "text", text: prompt }],
    });
  } catch (err) {
    showToast(`Could not message AI: ${String(err)}`);
  }
}

async function openAnchorFile(filePath: string): Promise<void> {
  const uri = filePath.startsWith("file://") ? filePath : `file://${filePath}`;
  try {
    const res = await app.request(
      {
        method: "com.google.antigravity/toggle-aux-pane",
        params: { tabType: "fileView", uri },
      },
      z.object({ isError: z.boolean().optional() }).passthrough(),
    );
    if (res?.isError) {
      showToast(`File: ${filePath.split("/").pop()}`);
    }
  } catch {
    showToast(`File: ${filePath.split("/").pop()}`);
  }
}

async function handleResetDraft(): Promise<void> {
  if (!canCallServerTools) {
    doc.graphs = JSON.parse(JSON.stringify(doc.committedGraphs));
    recomputeLocalDiff();
    renderAll();
    showToast("Reverted unsynced edits");
    return;
  }
  try {
    const res = await app.callServerTool({
      name: "app_reset_draft",
      arguments: {},
    });
    const payload = res?.structuredContent as AppPayload | undefined;
    if (payload) {
      applyPayload(payload);
      showToast("Reverted unsynced edits");
    }
  } catch (err) {
    showToast(`Reset failed: ${String(err)}`);
  }
}

async function sendApplyEditsToAI(extraNote: string): Promise<void> {
  if (!canMessageHost) {
    showToast("Open Neural Scratch in a conversation side pane to apply edits.");
    return;
  }
  recomputeLocalDiff();
  const extra = extraNote.trim()
    ? `\n\n### Extra notes\n${extraNote.trim()}`
    : "";
  try {
    showToast("Sending edits to update Python code...", 3500);
    await app.sendMessage({
      role: "user",
      content: [{ type: "text", text: `${diff.markdownPrompt}${extra}` }],
    });
  } catch (err) {
    showToast(`Send failed: ${String(err)}`);
  }
}

// Native <dialog> helpers
function installClosedByFallback(dialog: HTMLDialogElement): void {
  if ("closedBy" in HTMLDialogElement.prototype) return;
  const outside = (e: PointerEvent) => {
    const r = dialog.getBoundingClientRect();
    return (
      e.clientX < r.left ||
      e.clientX > r.right ||
      e.clientY < r.top ||
      e.clientY > r.bottom
    );
  };
  let pressedOutside = false;
  dialog.addEventListener("pointerdown", (e) => {
    pressedOutside = outside(e);
  });
  dialog.addEventListener("pointerup", (e) => {
    if (pressedOutside && outside(e)) dialog.close();
  });
}

function appendParamEditorRow(container: HTMLElement, key: string, val: string): void {
  const row = document.createElement("div");
  row.className = "param-editor-row";
  row.innerHTML = `
    <input type="text" class="pe-key" placeholder="dial name (e.g. cycle)" value="${escapeAttr(key)}" />
    <input type="text" class="pe-val" placeholder="value (e.g. 8–24 steps)" value="${escapeAttr(val)}" />
    <button type="button" class="btn btn-sm btn-danger pe-del" aria-label="Remove dial">×</button>
  `;
  row.querySelector(".pe-del")?.addEventListener("click", () => row.remove());
  container.appendChild(row);
}

function openBlockInspector(nodeId: string): void {
  const graph = getActiveGraph();
  const node = graph.nodes.find((n) => n.id === nodeId);
  const dialog = document.getElementById("ns-block-dialog") as HTMLDialogElement | null;
  if (!node || !dialog) return;

  editingNodeId = node.id;
  (document.getElementById("bi-label") as HTMLInputElement).value = node.label;
  (document.getElementById("bi-kind") as HTMLSelectElement).value = node.kind;
  (document.getElementById("bi-section") as HTMLInputElement).value = getSectionName(node);
  (document.getElementById("bi-group") as HTMLInputElement).value = node.group || "";
  (document.getElementById("bi-summary") as HTMLTextAreaElement).value = node.summary || "";
  (document.getElementById("bi-notes") as HTMLTextAreaElement).value = node.notes || "";

  const codeBtn = document.getElementById("bi-open-code") as HTMLButtonElement | null;
  if (codeBtn) {
    if (node.codeAnchor?.file) {
      const short = `${node.codeAnchor.file.split("/").pop()}:L${node.codeAnchor.startLine}-${node.codeAnchor.endLine}`;
      codeBtn.textContent = `Open code (${short})`;
      codeBtn.style.display = "inline-flex";
      codeBtn.dataset.file = node.codeAnchor.file;
    } else {
      codeBtn.style.display = "none";
      delete codeBtn.dataset.file;
    }
  }

  const list = document.getElementById("bi-params-list")!;
  list.innerHTML = "";
  const entries = Object.entries(node.params ?? {});
  if (entries.length === 0) {
    appendParamEditorRow(list, "", "");
  } else {
    for (const [k, v] of entries) {
      appendParamEditorRow(list, k, String(v));
    }
  }

  dialog.showModal();
}

function saveBlockInspector(): void {
  if (!editingNodeId) return;
  const graph = getActiveGraph();
  const node = graph.nodes.find((n) => n.id === editingNodeId);
  if (!node) return;

  const oldSec = getSectionName(node);
  const label = (document.getElementById("bi-label") as HTMLInputElement).value.trim();
  if (label) node.label = label;
  node.kind = (document.getElementById("bi-kind") as HTMLSelectElement).value as NodeKind;
  const sec = (document.getElementById("bi-section") as HTMLInputElement).value.trim();
  node.section = sec || oldSec;
  const grp = (document.getElementById("bi-group") as HTMLInputElement).value.trim();
  node.group = grp || undefined;
  node.summary = (document.getElementById("bi-summary") as HTMLTextAreaElement).value.trim();
  const notes = (document.getElementById("bi-notes") as HTMLTextAreaElement).value.trim();
  node.notes = notes || undefined;

  const nextParams: Record<string, ParamValue> = {};
  document.querySelectorAll<HTMLElement>("#bi-params-list .param-editor-row").forEach((row) => {
    const k = (row.querySelector(".pe-key") as HTMLInputElement).value.trim();
    const v = (row.querySelector(".pe-val") as HTMLInputElement).value;
    if (k) nextParams[k] = parseParamValue(v);
  });
  node.params = nextParams;

  if (oldSec !== node.section) {
    normalizeSectionOrders(graph, oldSec);
    normalizeSectionOrders(graph, node.section);
  }

  renderWorkspace();
  scheduleSaveDraft();
  showToast(`Saved "${node.label}"`);
}

function openLinkDialog(targetNodeId: string, existingEdgeId?: string): void {
  const graph = getActiveGraph();
  const dialog = document.getElementById("ns-link-dialog") as HTMLDialogElement | null;
  if (!dialog) return;

  addingLinkTargetId = targetNodeId;
  editingEdgeId = existingEdgeId || null;

  const fromSelect = document.getElementById("li-from") as HTMLSelectElement;
  fromSelect.innerHTML = graph.nodes
    .map((n) => `<option value="${escapeAttr(n.id)}">${escapeHtml(n.label)}</option>`)
    .join("");

  const delBtn = document.getElementById("li-delete") as HTMLButtonElement;
  const titleEl = document.getElementById("link-dialog-title")!;

  if (existingEdgeId) {
    const edge = graph.edges.find((e) => e.id === existingEdgeId);
    if (!edge) return;
    titleEl.textContent = "Edit block link";
    fromSelect.value = edge.from.nodeId;
    (document.getElementById("li-kind") as HTMLSelectElement).value = edge.kind;
    (document.getElementById("li-label") as HTMLInputElement).value = edge.label || "";
    delBtn.style.display = "inline-flex";
  } else {
    titleEl.textContent = "Link another block";
    const fallbackFrom = graph.nodes.find((n) => n.id !== targetNodeId) ?? graph.nodes[0];
    if (fallbackFrom) fromSelect.value = fallbackFrom.id;
    (document.getElementById("li-kind") as HTMLSelectElement).value = "modulation";
    (document.getElementById("li-label") as HTMLInputElement).value = "guided by";
    delBtn.style.display = "none";
  }

  dialog.showModal();
}

function openDiffDialog(): void {
  recomputeLocalDiff();
  const dialog = document.getElementById("ns-diff-dialog") as HTMLDialogElement | null;
  if (!dialog) return;
  const pre = document.getElementById("ns-diff-preview");
  if (pre) {
    pre.textContent =
      diff.semanticChangeCount > 0
        ? diff.markdownPrompt
        : "No edits yet. Rewrite a block description, change a dial, reorder steps, or add a block first.";
  }
  (document.getElementById("ns-diff-extra") as HTMLTextAreaElement).value = "";
  const sendBtn = document.getElementById("ns-diff-send") as HTMLButtonElement | null;
  if (sendBtn) {
    sendBtn.disabled = !canMessageHost || diff.semanticChangeCount === 0;
  }
  dialog.showModal();
}

// Shell & Rendering
function mountShell(): void {
  const root = document.getElementById("app")!;
  root.innerHTML = `
    <header class="topbar" id="ns-topbar"></header>
    <div class="subbar" id="ns-subbar"></div>
    <main class="workspace" id="ns-workspace"></main>
    <div id="ns-toast" class="toast" style="display:none"></div>

    <!-- Native Modal Dialog: Block Details -->
    <dialog id="ns-block-dialog" closedby="any" aria-labelledby="block-dialog-title">
      <div class="dialog-head">
        <h1 id="block-dialog-title">Block details</h1>
        <form method="dialog"><button class="btn btn-icon" value="cancel" aria-label="Close">×</button></form>
      </div>
      <div class="dialog-body">
        <div class="field-row">
          <div class="field">
            <label for="bi-label">Block title</label>
            <input id="bi-label" type="text" autofocus />
          </div>
          <div class="field">
            <label for="bi-kind">Color / category</label>
            <select id="bi-kind">
              ${NODE_KINDS.map((k) => `<option value="${k}">${KIND_META[k].label}</option>`).join("")}
            </select>
          </div>
        </div>
        <div class="field-row">
          <div class="field">
            <label for="bi-section">Script section (hat block)</label>
            <input id="bi-section" type="text" placeholder="When a new input arrives" />
          </div>
          <div class="field">
            <label for="bi-group">Side-by-side group (optional)</label>
            <input id="bi-group" type="text" placeholder="Run three clocks side by side" />
          </div>
        </div>
        <div class="field">
          <label for="bi-summary">How this block works (plain English)</label>
          <textarea id="bi-summary" rows="3"></textarea>
        </div>
        <div class="field">
          <label for="bi-notes">Extra note for code edits (optional)</label>
          <textarea id="bi-notes" rows="2" placeholder="e.g. Keep a small decay on unused connections instead of zero"></textarea>
        </div>
        <div class="field">
          <div style="display:flex;align-items:center;justify-content:space-between;">
            <label>Inline Scratch dials (optional)</label>
            <button type="button" id="bi-add-param" class="btn btn-sm">+ Add dial</button>
          </div>
          <div id="bi-params-list" class="param-editor-list"></div>
        </div>
      </div>
      <form method="dialog" class="dialog-foot">
        <button type="button" id="bi-open-code" class="btn" style="margin-right:auto;display:none;">Open code</button>
        <button class="btn" value="cancel">Cancel</button>
        <button class="btn btn-primary" value="save">Save block</button>
      </form>
    </dialog>

    <!-- Native Modal Dialog: Link Reporter Pill -->
    <dialog id="ns-link-dialog" closedby="any" aria-labelledby="link-dialog-title">
      <div class="dialog-head">
        <h1 id="link-dialog-title">Link another block</h1>
        <form method="dialog"><button class="btn btn-icon" value="cancel" aria-label="Close">×</button></form>
      </div>
      <div class="dialog-body">
        <div class="field">
          <label for="li-from">Source block</label>
          <select id="li-from" autofocus></select>
        </div>
        <div class="field-row">
          <div class="field">
            <label for="li-label">Relationship label</label>
            <input id="li-label" type="text" placeholder="guided by" />
          </div>
          <div class="field">
            <label for="li-kind">Link type</label>
            <select id="li-kind">
              ${EDGE_KINDS.map((k) => `<option value="${k}">${k}</option>`).join("")}
            </select>
          </div>
        </div>
      </div>
      <form method="dialog" class="dialog-foot">
        <button id="li-delete" class="btn btn-danger" value="delete" style="margin-right:auto;">Remove link</button>
        <button class="btn" value="cancel">Cancel</button>
        <button class="btn btn-primary" value="save">Save link</button>
      </form>
    </dialog>

    <!-- Native Modal Dialog: Apply Edits Diff Preview -->
    <dialog id="ns-diff-dialog" closedby="any" aria-labelledby="diff-dialog-title">
      <div class="dialog-head">
        <h1 id="diff-dialog-title">Apply edits to Python code</h1>
        <form method="dialog"><button class="btn btn-icon" value="cancel" aria-label="Close">×</button></form>
      </div>
      <div class="dialog-body">
        <pre id="ns-diff-preview" class="diff-preview-box"></pre>
        <div class="field">
          <label for="ns-diff-extra">Extra instructions (optional)</label>
          <textarea id="ns-diff-extra" rows="2" placeholder="e.g. Keep total parameter count under 150k" autofocus></textarea>
        </div>
      </div>
      <form method="dialog" class="dialog-foot">
        <button class="btn" value="cancel">Cancel</button>
        <button id="ns-diff-send" class="btn btn-primary" value="send">Apply edits to code</button>
      </form>
    </dialog>
  `;

  setupDialogHandlers();
  setupKeyboardHandlers();
}

function setupDialogHandlers(): void {
  const blockDialog = document.getElementById("ns-block-dialog") as HTMLDialogElement;
  const linkDialog = document.getElementById("ns-link-dialog") as HTMLDialogElement;
  const diffDialog = document.getElementById("ns-diff-dialog") as HTMLDialogElement;

  for (const d of [blockDialog, linkDialog, diffDialog]) {
    installClosedByFallback(d);
  }

  document.getElementById("bi-add-param")?.addEventListener("click", () => {
    appendParamEditorRow(document.getElementById("bi-params-list")!, "", "");
  });

  document.getElementById("bi-open-code")?.addEventListener("click", (e) => {
    const file = (e.currentTarget as HTMLButtonElement).dataset.file;
    if (file) void openAnchorFile(file);
  });

  blockDialog.addEventListener("close", () => {
    const val = blockDialog.returnValue;
    blockDialog.returnValue = "";
    if (val === "save") saveBlockInspector();
    editingNodeId = null;
  });

  linkDialog.addEventListener("close", () => {
    const val = linkDialog.returnValue;
    linkDialog.returnValue = "";
    const graph = getActiveGraph();

    if (val === "delete" && editingEdgeId) {
      graph.edges = graph.edges.filter((e) => e.id !== editingEdgeId);
      renderWorkspace();
      scheduleSaveDraft();
      showToast("Removed link");
    } else if (val === "save" && addingLinkTargetId) {
      const fromId = (document.getElementById("li-from") as HTMLSelectElement).value;
      const kind = (document.getElementById("li-kind") as HTMLSelectElement).value as EdgeKind;
      const label = (document.getElementById("li-label") as HTMLInputElement).value.trim();

      if (editingEdgeId) {
        const edge = graph.edges.find((e) => e.id === editingEdgeId);
        if (edge) {
          edge.from = { nodeId: fromId, port: "out" };
          edge.kind = kind;
          edge.label = label || undefined;
        }
      } else {
        const edge: CircuitEdge = {
          id: `e_${Date.now().toString(36)}`,
          from: { nodeId: fromId, port: "out" },
          to: { nodeId: addingLinkTargetId, port: "in" },
          kind,
          label: label || undefined,
        };
        graph.edges.push(edge);
      }
      renderWorkspace();
      scheduleSaveDraft();
      showToast("Saved link");
    }

    editingEdgeId = null;
    addingLinkTargetId = null;
  });

  diffDialog.addEventListener("close", () => {
    const val = diffDialog.returnValue;
    diffDialog.returnValue = "";
    if (val === "send") {
      const extra = (document.getElementById("ns-diff-extra") as HTMLTextAreaElement).value;
      void sendApplyEditsToAI(extra);
    }
  });
}

function setupKeyboardHandlers(): void {
  window.addEventListener("keydown", (e) => {
    const active = document.activeElement;
    if (
      active &&
      (active.tagName === "INPUT" ||
        active.tagName === "TEXTAREA" ||
        active.tagName === "SELECT")
    ) {
      return;
    }

    const mod = e.metaKey || e.ctrlKey;
    if (mod && e.key.toLowerCase() === "c" && selectedNodeId) {
      const node = getActiveGraph().nodes.find((n) => n.id === selectedNodeId);
      if (node) {
        clipboardNode = JSON.parse(JSON.stringify(node));
        showToast(`Copied "${node.label}"`);
      }
      return;
    }

    if (mod && e.key.toLowerCase() === "v" && clipboardNode) {
      const graph = getActiveGraph();
      const copy: CircuitNode = JSON.parse(JSON.stringify(clipboardNode));
      const sec = getSectionName(copy);
      copy.id = `${copy.id}_paste_${Date.now().toString(36).slice(-4)}`;
      copy.label = `${copy.label.replace(/ \(copy\)$/i, "")} (copy)`;
      copy.order = (copy.order ?? 0) + 0.5;
      copy.duplicatedFrom = clipboardNode.label;
      delete copy.childGraphId;
      delete copy.codeAnchor;
      graph.nodes.push(copy);
      normalizeSectionOrders(graph, sec);
      selectedNodeId = copy.id;
      renderWorkspace();
      scheduleSaveDraft();
      showToast(`Pasted "${copy.label}"`);
      return;
    }

    if (mod && e.key.toLowerCase() === "d" && selectedNodeId) {
      e.preventDefault();
      duplicateNode(selectedNodeId);
      return;
    }

    if ((e.key === "Backspace" || e.key === "Delete") && !mod && selectedNodeId) {
      e.preventDefault();
      deleteNode(selectedNodeId);
    }
  });
}

function renderToast(): void {
  const el = document.getElementById("ns-toast");
  if (!el) return;
  if (!toastText) {
    el.style.display = "none";
  } else {
    el.textContent = toastText;
    el.style.display = "block";
  }
}

function renderHeaderAndSubbar(): void {
  const topbar = document.getElementById("ns-topbar");
  const subbar = document.getElementById("ns-subbar");
  if (!topbar || !subbar) return;

  const changeCount = diff.semanticChangeCount;
  const verifiedBadge = doc.verified
    ? `<span class="badge ${doc.verified.ok ? "badge-verified" : "badge-warn"}" title="${escapeAttr(doc.verified.summary)}">${doc.verified.ok ? "✓ Verified" : "Needs check"}</span>`
    : "";

  const saveBadge =
    saveStatus === "saving"
      ? `<span class="badge badge-saving">Saving…</span>`
      : saveStatus === "error"
        ? `<span class="badge badge-warn">Save failed</span>`
        : "";

  const applyLabel =
    changeCount > 0
      ? `Apply ${changeCount} ${changeCount === 1 ? "edit" : "edits"} to code`
      : "Apply edits to code";

  topbar.innerHTML = `
    <div class="topbar-left">
      <span class="brand-mark" aria-hidden="true">N</span>
      <div class="title-wrap">
        <div class="title-row">
          <h1 class="app-title">${escapeHtml(doc.title)}</h1>
          ${verifiedBadge}
          ${saveBadge}
        </div>
        ${doc.subtitle ? `<div class="app-subtitle">${escapeHtml(doc.subtitle)}</div>` : ""}
      </div>
    </div>
    <div class="topbar-actions">
      <button id="btn-mesh-toggle" class="btn" title="Show or hide the live neural mesh">${showMeshStage ? "Hide mesh" : "Show mesh"}</button>
      <button id="btn-anim" class="btn" title="Pause or resume live animations">${isAnimationsPaused() ? "▶ Play" : "❚❚ Pause"}</button>
      ${changeCount > 0 ? `<button id="btn-reset" class="btn">Revert</button>` : ""}
      <button id="btn-apply" class="btn ${changeCount > 0 ? "btn-primary" : ""}" ${changeCount === 0 ? "disabled" : ""}>${applyLabel}</button>
    </div>
  `;

  topbar.querySelector("#btn-mesh-toggle")?.addEventListener("click", () => {
    showMeshStage = !showMeshStage;
    renderHeaderAndSubbar();
    renderWorkspace();
  });
  topbar.querySelector("#btn-anim")?.addEventListener("click", () => {
    const nextPaused = !isAnimationsPaused();
    setAnimationsPaused(nextPaused);
    setMeshPaused(nextPaused);
    renderHeaderAndSubbar();
  });
  topbar.querySelector("#btn-apply")?.addEventListener("click", () => openDiffDialog());
  topbar.querySelector("#btn-reset")?.addEventListener("click", () => void handleResetDraft());

  const crumbsHtml = doc.activePath
    .map((step, idx) => {
      const isLast = idx === doc.activePath.length - 1;
      const sep = idx > 0 ? `<span class="crumb-sep">›</span>` : "";
      return `${sep}<button type="button" class="crumb ${isLast ? "active" : ""}" data-crumb="${idx}">${escapeHtml(step.title)}</button>`;
    })
    .join("");

  const paletteHtml = PALETTE_KINDS.map(
    (k) =>
      `<button type="button" class="chip-add" style="background:${KIND_META[k].color}" data-add-kind="${k}">+ ${KIND_META[k].label}</button>`,
  ).join("");

  subbar.innerHTML = `
    <nav class="breadcrumbs" aria-label="Block hierarchy">${crumbsHtml}</nav>
    <div class="palette">
      <span class="palette-label">Add block:</span>
      ${paletteHtml}
    </div>
  `;

  subbar.querySelectorAll<HTMLButtonElement>("[data-crumb]").forEach((btn) => {
    btn.addEventListener("click", () => navigateToBreadcrumb(Number(btn.dataset.crumb)));
  });
  subbar.querySelectorAll<HTMLButtonElement>("[data-add-kind]").forEach((btn) => {
    btn.addEventListener("click", () => addNode(btn.dataset.addKind as NodeKind));
  });
}

function createBlockElement(
  graph: CircuitGraph,
  node: CircuitNode,
  modifiedIds: Set<string>,
  hasBottomTab: boolean,
): HTMLElement {
  const meta = KIND_META[node.kind] ?? KIND_META.idea;
  const wrap = document.createElement("div");
  wrap.className = "sblock-wrap";
  wrap.dataset.nodeId = node.id;

  const block = document.createElement("article");
  block.className = `sblock${hasBottomTab ? " has-tab" : ""}${selectedNodeId === node.id ? " selected" : ""}${modifiedIds.has(node.id) ? " is-modified" : ""}`;
  block.dataset.kind = node.kind;
  block.style.setProperty("--block-color", meta.color);
  block.draggable = true;

  const hasChild = Boolean(node.childGraphId && doc.graphs[node.childGraphId]);
  const openBtnHtml = hasChild
    ? `<button type="button" class="open-inside-btn" data-action="open" title="Show the inner steps of this block">Open inside ›</button>`
    : node.expandable
      ? `<button type="button" class="open-inside-btn lazy" data-action="open" title="Ask AI to break down how this block works">Ask AI to open ›</button>`
      : "";

  const paramsHtml = Object.entries(node.params ?? {})
    .map(
      ([k, v]) => `
        <label class="scratch-slot">
          <span>${escapeHtml(k)}</span>
          <input class="scratch-slot-input" data-param="${escapeAttr(k)}" value="${escapeAttr(String(v))}" />
        </label>`,
    )
    .join("");

  // Incoming links shown as Scratch reporter pills ("guided by (Slow clock)")
  const nodeMap = new Map(graph.nodes.map((n) => [n.id, n]));
  const incomingLinks = graph.edges.filter((e) => e.to.nodeId === node.id);
  const reportersHtml = incomingLinks
    .map((e) => {
      const fromNode = nodeMap.get(e.from.nodeId);
      if (!fromNode) return "";
      const fromMeta = KIND_META[fromNode.kind] ?? KIND_META.idea;
      const rel = e.label || (e.kind === "modulation" ? "guided by" : e.kind === "recurrent" ? "loops from" : "uses");
      return `
        <button type="button" class="reporter-pill" data-edit-edge="${escapeAttr(e.id)}" title="Click to edit or remove this link">
          <span>${escapeHtml(rel)}</span>
          <span class="reporter-target" style="background:${fromMeta.color}">${escapeHtml(fromNode.label)}</span>
        </button>`;
    })
    .join("");

  block.innerHTML = `
    <div class="sblock-head">
      <div class="sblock-head-left">
        <span class="sblock-title">${escapeHtml(node.label)}</span>
        ${paramsHtml}
      </div>
      <div class="sblock-head-right">
        ${openBtnHtml}
        <button type="button" class="mini-act" data-action="up" title="Move up">↑</button>
        <button type="button" class="mini-act" data-action="down" title="Move down">↓</button>
        <button type="button" class="mini-act" data-action="dup" title="Duplicate block (Cmd+D)">⧉</button>
        <button type="button" class="mini-act" data-action="edit" title="Edit details and code link">✎</button>
        <button type="button" class="mini-act" data-action="del" title="Remove block">×</button>
      </div>
    </div>
    <div class="sblock-body">
      <textarea class="sblock-how" rows="2" placeholder="Describe how this block works in plain English...">${escapeHtml(node.summary || "")}</textarea>
      <div class="viz-slot"></div>
      ${node.notes ? `<div class="sblock-note">Note: ${escapeHtml(node.notes)}</div>` : ""}
      <div class="reporter-row">
        ${reportersHtml}
        <button type="button" class="reporter-pill" data-action="add-link" title="Link input or guidance from another block">+ link</button>
      </div>
    </div>
  `;

  if (node.viz) {
    const slot = block.querySelector(".viz-slot");
    if (slot) slot.appendChild(createVizElement(node.viz));
  }

  // Auto-size textarea
  const howBox = block.querySelector<HTMLTextAreaElement>(".sblock-how")!;
  const autoSize = () => {
    howBox.style.height = "auto";
    howBox.style.height = `${Math.max(40, howBox.scrollHeight)}px`;
  };
  window.requestAnimationFrame(autoSize);
  howBox.addEventListener("input", autoSize);
  howBox.addEventListener("change", () => {
    const next = howBox.value.trim();
    if (next !== (node.summary || "")) {
      node.summary = next;
      recomputeLocalDiff();
      block.classList.toggle("is-modified", getModifiedNodeIds(graph.id).has(node.id));
      scheduleSaveDraft();
    }
  });

  // Inline Scratch pill inputs
  block.querySelectorAll<HTMLInputElement>(".scratch-slot-input").forEach((inp) => {
    inp.addEventListener("change", () => {
      const k = inp.dataset.param!;
      node.params[k] = parseParamValue(inp.value);
      recomputeLocalDiff();
      block.classList.toggle("is-modified", getModifiedNodeIds(graph.id).has(node.id));
      scheduleSaveDraft();
    });
  });

  // Selection
  block.addEventListener("click", (e) => {
    const t = e.target as HTMLElement;
    if (t.closest("button") || t.closest("input") || t.closest("textarea")) return;
    selectedNodeId = node.id;
    setMeshHighlightedNode(node.id);
    document.querySelectorAll(".sblock").forEach((el) => el.classList.remove("selected"));
    block.classList.add("selected");
  });

  // Double-click header to open inside
  block.querySelector(".sblock-head")?.addEventListener("dblclick", (e) => {
    const t = e.target as HTMLElement;
    if (t.closest("button") || t.closest("input")) return;
    if (node.childGraphId || node.expandable) {
      void handleOpenBlock(node);
    } else {
      openBlockInspector(node.id);
    }
  });

  // Buttons
  block.querySelector('[data-action="open"]')?.addEventListener("click", () => void handleOpenBlock(node));
  block.querySelector('[data-action="up"]')?.addEventListener("click", () => moveNodeByDelta(node.id, -1));
  block.querySelector('[data-action="down"]')?.addEventListener("click", () => moveNodeByDelta(node.id, 1));
  block.querySelector('[data-action="dup"]')?.addEventListener("click", () => duplicateNode(node.id));
  block.querySelector('[data-action="edit"]')?.addEventListener("click", () => openBlockInspector(node.id));
  block.querySelector('[data-action="del"]')?.addEventListener("click", () => deleteNode(node.id));
  block.querySelector('[data-action="add-link"]')?.addEventListener("click", () => openLinkDialog(node.id));
  block.querySelectorAll<HTMLButtonElement>("[data-edit-edge]").forEach((btn) => {
    btn.addEventListener("click", () => openLinkDialog(node.id, btn.dataset.editEdge!));
  });

  // Drag-and-drop Scratch snapping
  block.addEventListener("dragstart", (e) => {
    const t = e.target as HTMLElement;
    if (t.closest("input") || t.closest("textarea")) {
      e.preventDefault();
      return;
    }
    draggedNodeId = node.id;
    block.classList.add("dragging");
    e.dataTransfer?.setData("text/plain", node.id);
  });

  block.addEventListener("dragend", () => {
    draggedNodeId = null;
    block.classList.remove("dragging");
    document.querySelectorAll(".sblock-wrap").forEach((el) => {
      el.classList.remove("drop-before", "drop-after");
    });
  });

  wrap.addEventListener("dragover", (e) => {
    if (!draggedNodeId || draggedNodeId === node.id) return;
    e.preventDefault();
    const r = wrap.getBoundingClientRect();
    const before = e.clientY < r.top + r.height / 2;
    wrap.classList.toggle("drop-before", before);
    wrap.classList.toggle("drop-after", !before);
  });

  wrap.addEventListener("dragleave", () => {
    wrap.classList.remove("drop-before", "drop-after");
  });

  wrap.addEventListener("drop", (e) => {
    if (!draggedNodeId || draggedNodeId === node.id) return;
    e.preventDefault();
    const place = wrap.classList.contains("drop-before") ? "before" : "after";
    wrap.classList.remove("drop-before", "drop-after");
    reorderNodeRelative(draggedNodeId, node.id, place);
  });

  wrap.appendChild(block);
  return wrap;
}

function renderWorkspace(): void {
  const ws = document.getElementById("ns-workspace");
  if (!ws) return;
  clearAllVisualizations();
  clearMeshAndBridges();
  const graph = getActiveGraph();
  const modifiedIds = getModifiedNodeIds(graph.id);
  ws.innerHTML = "";

  // 1. Live Interactive Neural Mesh Stage (auto-built from current blocks & links!)
  if (showMeshStage && graph.nodes.length > 0) {
    const meshCard = document.createElement("section");
    meshCard.className = "mesh-card";
    const curMode = getMeshPassMode();
    const muted = isMeshMuted();
    meshCard.innerHTML = `
      <div class="mesh-head">
        <div class="mesh-title">
          <span>Live neural mesh</span>
          <span style="font-weight:500;color:var(--text-muted);font-size:11px;">click any neuron column to jump to its block</span>
        </div>
        <div class="mesh-controls">
          <button type="button" class="seg-btn ${curMode === "cycle" ? "active" : ""}" data-pass="cycle">▶◀ Forward + Back</button>
          <button type="button" class="seg-btn ${curMode === "forward" ? "active" : ""}" data-pass="forward">▶ Forward</button>
          <button type="button" class="seg-btn ${curMode === "backward" ? "active" : ""}" data-pass="backward">◀ Backward</button>
          <button type="button" class="seg-btn" id="mesh-step">Step</button>
          <button type="button" class="seg-btn ${muted ? "active-mute" : ""}" id="mesh-mute">${muted ? "Input muted" : "Mute input"}</button>
        </div>
      </div>
      <canvas class="mesh-canvas" id="ns-mesh-canvas"></canvas>
    `;

    meshCard.querySelectorAll<HTMLButtonElement>("[data-pass]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setMeshPassMode(btn.dataset.pass as PassMode);
        meshCard.querySelectorAll<HTMLButtonElement>("[data-pass]").forEach((b) =>
          b.classList.toggle("active", b === btn),
        );
      });
    });

    meshCard.querySelector("#mesh-step")?.addEventListener("click", () => {
      setAnimationsPaused(true);
      setMeshPaused(true);
      stepMeshOnce();
      renderHeaderAndSubbar();
    });

    meshCard.querySelector("#mesh-mute")?.addEventListener("click", (e) => {
      const btn = e.currentTarget as HTMLButtonElement;
      const nextMuted = !isMeshMuted();
      setMeshMuted(nextMuted);
      btn.classList.toggle("active-mute", nextMuted);
      btn.textContent = nextMuted ? "Input muted" : "Mute input";
    });

    ws.appendChild(meshCard);
    const canvas = meshCard.querySelector<HTMLCanvasElement>("#ns-mesh-canvas")!;
    mountNeuralMesh(canvas, graph, (nodeId) => {
      selectedNodeId = nodeId;
      setMeshHighlightedNode(nodeId);
      document.querySelectorAll(".sblock").forEach((el) => el.classList.remove("selected"));
      const targetWrap = document.querySelector<HTMLElement>(
        `.sblock-wrap[data-node-id="${CSS.escape(nodeId)}"]`,
      );
      if (targetWrap) {
        targetWrap.querySelector(".sblock")?.classList.add("selected");
        targetWrap.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
  }

  if (graph.description) {
    const intro = document.createElement("p");
    intro.className = "graph-intro";
    intro.textContent = graph.description;
    ws.appendChild(intro);
  }

  // Group nodes by Hat section preserving first-seen section order
  const sectionOrder: string[] = [];
  const bySection = new Map<string, CircuitNode[]>();
  for (const n of graph.nodes) {
    const sec = getSectionName(n);
    if (!bySection.has(sec)) {
      sectionOrder.push(sec);
      bySection.set(sec, []);
    }
    bySection.get(sec)!.push(n);
  }

  for (const sec of sectionOrder) {
    const nodes = bySection
      .get(sec)!
      .slice()
      .sort((a, b) => (a.order ?? 999) - (b.order ?? 999));

    const stack = document.createElement("section");
    stack.className = "script-stack";

    const hat = document.createElement("div");
    hat.className = "hat-block";
    hat.style.background = getSectionColor(sec);
    hat.textContent = sec;
    stack.appendChild(hat);

    // Render sequential items top-to-bottom with live animated synaptic bridges between blocks!
    let i = 0;
    while (i < nodes.length) {
      const curr = nodes[i];
      if (curr.group) {
        const grpName = curr.group;
        const grouped: CircuitNode[] = [];
        while (i < nodes.length && nodes[i].group === grpName) {
          grouped.push(nodes[i]);
          i += 1;
        }
        const cblock = document.createElement("div");
        cblock.className = "cblock";
        cblock.innerHTML = `
          <div class="cblock-head">
            <span>${escapeHtml(grpName)}</span>
            <span class="cblock-hint">left to right · live spike links</span>
          </div>
          <div class="cblock-row"></div>
          <div class="cblock-foot"></div>
        `;
        const row = cblock.querySelector<HTMLElement>(".cblock-row")!;
        grouped.forEach((gn, gi) => {
          row.appendChild(createBlockElement(graph, gn, modifiedIds, false));
          if (gi < grouped.length - 1) {
            row.appendChild(createSynapticBridge("horizontal", "#f59e0b", false));
          }
        });
        stack.appendChild(cblock);
        if (i < nodes.length) {
          stack.appendChild(createSynapticBridge("vertical", "#d97706", false));
        }
      } else {
        const hasMore = i < nodes.length - 1;
        stack.appendChild(createBlockElement(graph, curr, modifiedIds, false));
        if (hasMore) {
          const bridgeColor = (KIND_META[curr.kind] ?? KIND_META.idea).color;
          stack.appendChild(
            createSynapticBridge("vertical", bridgeColor, curr.kind === "sparse"),
          );
        }
        i += 1;
      }
    }

    const addRow = document.createElement("div");
    addRow.className = "stack-add-row";
    const addBtn = document.createElement("button");
    addBtn.type = "button";
    addBtn.className = "btn btn-sm";
    addBtn.textContent = "+ Add step here";
    addBtn.addEventListener("click", () =>
      addNode(sec.toLowerCase().includes("learn") ? "optimizer" : "idea", sec),
    );
    addRow.appendChild(addBtn);
    stack.appendChild(addRow);

    ws.appendChild(stack);
  }
}

function renderAll(): void {
  renderHeaderAndSubbar();
  renderWorkspace();
  renderToast();
}

// Bootstrap & MCP App Host Handshake
async function bootstrap(): Promise<void> {
  if (initialTheme === "dark" || initialTheme === "light") {
    document.documentElement.setAttribute("data-theme", initialTheme);
  }
  mountShell();
  renderAll();

  app.ontoolinput = () => {
    showToast("Updating blocks...", 1400);
  };

  app.ontoolresult = (result) => {
    const payload = result?.structuredContent as AppPayload | undefined;
    if (payload?.document) applyPayload(payload);
  };

  app.onhostcontextchanged = (ctx) => {
    if (ctx.theme) applyDocumentTheme(ctx.theme);
    if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
  };

  try {
    await app.connect();
    const ctx = app.getHostContext();
    if (ctx?.theme) applyDocumentTheme(ctx.theme);
    if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);

    const caps = app.getHostCapabilities();
    canMessageHost = Boolean(caps?.message);
    canCallServerTools = Boolean(caps?.serverTools);
    renderHeaderAndSubbar();

    if (canCallServerTools) {
      try {
        const res = await app.callServerTool({
          name: "app_get_state",
          arguments: {},
        });
        const payload = res?.structuredContent as AppPayload | undefined;
        if (payload?.document) applyPayload(payload);
      } catch {
        // Keep default circuit rendered
      }
    }
  } catch {
    // Standalone browser preview fallback
  }
}

void bootstrap();
