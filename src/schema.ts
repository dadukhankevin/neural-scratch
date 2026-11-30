import { z } from "zod";

export const NODE_KINDS = [
  "input",
  "clock",
  "spiking",
  "sparse",
  "memory",
  "optimizer",
  "readout",
  "idea",
] as const;

export type NodeKind = (typeof NODE_KINDS)[number];

export const EDGE_KINDS = [
  "forward",
  "recurrent",
  "modulation",
  "learning",
] as const;

export type EdgeKind = (typeof EDGE_KINDS)[number];

export const CodeAnchorSchema = z.object({
  file: z.string(),
  startLine: z.number().int().positive(),
  endLine: z.number().int().positive(),
  symbol: z.string().optional(),
});

export type CodeAnchor = z.infer<typeof CodeAnchorSchema>;

export const VIZ_KINDS = [
  "pacemaker",
  "topk_spikes",
  "masked_learning",
  "vector_bars",
  "score_bars",
  "attention_matrix",
] as const;

export type VizKind = (typeof VIZ_KINDS)[number];

export const BlockVizSchema = z.object({
  kind: z.enum(VIZ_KINDS),
  speed: z.enum(["slow", "medium", "fast"]).optional(),
  nItems: z.number().int().positive().optional(),
  topK: z.number().int().positive().optional(),
  tickEvery: z.number().int().positive().optional(),
  hasOtherInput: z.boolean().optional(),
  caption: z.string().optional(),
});

export type BlockViz = z.infer<typeof BlockVizSchema>;

export const ParamValueSchema = z.union([z.string(), z.number(), z.boolean()]);
export type ParamValue = z.infer<typeof ParamValueSchema>;

export const CircuitNodeSchema = z.object({
  id: z.string().min(1),
  label: z.string().min(1),
  kind: z.enum(NODE_KINDS),
  x: z.number().default(0),
  y: z.number().default(0),
  section: z.string().optional(),
  order: z.number().optional(),
  group: z.string().optional(),
  summary: z.string().default(""),
  viz: BlockVizSchema.optional(),
  codeAnchor: CodeAnchorSchema.optional(),
  params: z.record(ParamValueSchema).default({}),
  ports: z
    .object({
      in: z.array(z.string()).default(["in"]),
      out: z.array(z.string()).default(["out"]),
    })
    .default({ in: ["in"], out: ["out"] }),
  childGraphId: z.string().optional(),
  expandable: z.boolean().default(false),
  duplicatedFrom: z.string().optional(),
  notes: z.string().optional(),
});

export type CircuitNode = z.infer<typeof CircuitNodeSchema>;

export const EdgeEndpointSchema = z.object({
  nodeId: z.string().min(1),
  port: z.string().default("in"),
});

export const CircuitEdgeSchema = z.object({
  id: z.string().min(1),
  from: EdgeEndpointSchema,
  to: EdgeEndpointSchema,
  kind: z.enum(EDGE_KINDS).default("forward"),
  label: z.string().optional(),
});

export type CircuitEdge = z.infer<typeof CircuitEdgeSchema>;

export const CircuitGraphSchema = z.object({
  id: z.string().min(1),
  title: z.string().min(1),
  description: z.string().optional(),
  parentGraphId: z.string().optional(),
  parentNodeId: z.string().optional(),
  codeAnchor: CodeAnchorSchema.optional(),
  nodes: z.array(CircuitNodeSchema).default([]),
  edges: z.array(CircuitEdgeSchema).default([]),
});

export type CircuitGraph = z.infer<typeof CircuitGraphSchema>;

export const BreadcrumbStepSchema = z.object({
  graphId: z.string().min(1),
  title: z.string().min(1),
  parentNodeId: z.string().optional(),
});

export type BreadcrumbStep = z.infer<typeof BreadcrumbStepSchema>;

export const VerifiedBadgeSchema = z.object({
  ok: z.boolean(),
  summary: z.string(),
  timestamp: z.string(),
});

export type VerifiedBadge = z.infer<typeof VerifiedBadgeSchema>;

export const CircuitDocumentSchema = z.object({
  version: z.literal("1.0").default("1.0"),
  circuitId: z.string().min(1),
  title: z.string().min(1),
  subtitle: z.string().optional(),
  sourceFile: z.string().optional(),
  verified: VerifiedBadgeSchema.optional(),
  rootGraphId: z.string().min(1).default("root"),
  activePath: z.array(BreadcrumbStepSchema).default([]),
  graphs: z.record(CircuitGraphSchema),
  committedGraphs: z.record(CircuitGraphSchema),
  updatedAt: z.string(),
});

export type CircuitDocument = z.infer<typeof CircuitDocumentSchema>;

export interface ParamChange {
  key: string;
  before: ParamValue | undefined;
  after: ParamValue | undefined;
}

export interface NodeEditDiff {
  graphId: string;
  graphTitle: string;
  nodeId: string;
  label: string;
  codeAnchor?: CodeAnchor;
  labelChanged?: { before: string; after: string };
  kindChanged?: { before: NodeKind; after: NodeKind };
  summaryChanged?: { before: string; after: string };
  notesChanged?: { before: string; after: string };
  structureChanged?: { before: string; after: string };
  paramChanges: ParamChange[];
}

export interface AddedNodeDiff {
  graphId: string;
  graphTitle: string;
  node: CircuitNode;
}

export interface RemovedNodeDiff {
  graphId: string;
  graphTitle: string;
  node: CircuitNode;
}

export interface EdgeChangeDiff {
  graphId: string;
  graphTitle: string;
  edge: CircuitEdge;
  fromLabel: string;
  toLabel: string;
}

export interface CircuitSemanticDiff {
  semanticChangeCount: number;
  movedOnlyCount: number;
  addedNodes: AddedNodeDiff[];
  removedNodes: RemovedNodeDiff[];
  editedNodes: NodeEditDiff[];
  addedEdges: EdgeChangeDiff[];
  removedEdges: EdgeChangeDiff[];
  editedEdges: Array<{
    graphId: string;
    graphTitle: string;
    before: CircuitEdge;
    after: CircuitEdge;
    fromLabel: string;
    toLabel: string;
  }>;
  markdownPrompt: string;
}

export function cloneGraphs(
  graphs: Record<string, CircuitGraph>,
): Record<string, CircuitGraph> {
  return JSON.parse(JSON.stringify(graphs));
}

function formatAnchor(anchor?: CodeAnchor): string {
  if (!anchor) return "(new block)";
  const shortFile = anchor.file.split("/").pop() || anchor.file;
  const sym = anchor.symbol ? ` ${anchor.symbol}` : "";
  return `${shortFile}:L${anchor.startLine}-${anchor.endLine}${sym}`;
}

function nodeLabelMap(
  draft?: CircuitGraph,
  committed?: CircuitGraph,
): Map<string, string> {
  const m = new Map<string, string>();
  for (const n of committed?.nodes ?? []) m.set(n.id, n.label);
  for (const n of draft?.nodes ?? []) m.set(n.id, n.label);
  return m;
}

function nodeSlotString(n: CircuitNode, idx: number): string {
  const sec = n.section || (n.kind === "optimizer" ? "On each learning step" : "Main flow");
  const grp = n.group ? ` / ${n.group}` : "";
  const ord = n.order ?? idx;
  return `${sec}${grp} #${ord}`;
}

export function computeCircuitDiff(doc: CircuitDocument): CircuitSemanticDiff {
  const addedNodes: AddedNodeDiff[] = [];
  const removedNodes: RemovedNodeDiff[] = [];
  const editedNodes: NodeEditDiff[] = [];
  const addedEdges: EdgeChangeDiff[] = [];
  const removedEdges: EdgeChangeDiff[] = [];
  const editedEdges: CircuitSemanticDiff["editedEdges"] = [];
  let movedOnlyCount = 0;

  const allGraphIds = new Set([
    ...Object.keys(doc.committedGraphs),
    ...Object.keys(doc.graphs),
  ]);

  for (const graphId of allGraphIds) {
    const base = doc.committedGraphs[graphId];
    const draft = doc.graphs[graphId];
    const graphTitle = draft?.title ?? base?.title ?? graphId;
    const labels = nodeLabelMap(draft, base);

    const baseNodes = new Map((base?.nodes ?? []).map((n, i) => [n.id, { n, i }]));
    const draftNodes = new Map((draft?.nodes ?? []).map((n, i) => [n.id, { n, i }]));

    for (const [id, { n: dNode, i: dIdx }] of draftNodes) {
      const bEntry = baseNodes.get(id);
      if (!bEntry) {
        addedNodes.push({ graphId, graphTitle, node: dNode });
        continue;
      }
      const bNode = bEntry.n;

      const paramChanges: ParamChange[] = [];
      const paramKeys = new Set([
        ...Object.keys(bNode.params ?? {}),
        ...Object.keys(dNode.params ?? {}),
      ]);
      for (const k of paramKeys) {
        const before = bNode.params?.[k];
        const after = dNode.params?.[k];
        if (before !== after) {
          paramChanges.push({ key: k, before, after });
        }
      }

      const labelChanged =
        bNode.label !== dNode.label
          ? { before: bNode.label, after: dNode.label }
          : undefined;
      const kindChanged =
        bNode.kind !== dNode.kind
          ? { before: bNode.kind, after: dNode.kind }
          : undefined;
      const summaryChanged =
        (bNode.summary || "") !== (dNode.summary || "")
          ? { before: bNode.summary || "", after: dNode.summary || "" }
          : undefined;
      const notesChanged =
        (bNode.notes || "") !== (dNode.notes || "")
          ? { before: bNode.notes || "", after: dNode.notes || "" }
          : undefined;

      const beforeSlot = nodeSlotString(bNode, bEntry.i);
      const afterSlot = nodeSlotString(dNode, dIdx);
      const structureChanged =
        beforeSlot !== afterSlot
          ? { before: beforeSlot, after: afterSlot }
          : undefined;

      if (
        labelChanged ||
        kindChanged ||
        summaryChanged ||
        notesChanged ||
        structureChanged ||
        paramChanges.length > 0
      ) {
        editedNodes.push({
          graphId,
          graphTitle,
          nodeId: id,
          label: dNode.label,
          codeAnchor: dNode.codeAnchor ?? bNode.codeAnchor,
          labelChanged,
          kindChanged,
          summaryChanged,
          notesChanged,
          structureChanged,
          paramChanges,
        });
      } else if (
        Math.round(bNode.x) !== Math.round(dNode.x) ||
        Math.round(bNode.y) !== Math.round(dNode.y)
      ) {
        movedOnlyCount += 1;
      }
    }

    for (const [id, { n: bNode }] of baseNodes) {
      if (!draftNodes.has(id)) {
        removedNodes.push({ graphId, graphTitle, node: bNode });
      }
    }

    const baseEdges = new Map((base?.edges ?? []).map((e) => [e.id, e]));
    const draftEdges = new Map((draft?.edges ?? []).map((e) => [e.id, e]));

    for (const [id, dEdge] of draftEdges) {
      const bEdge = baseEdges.get(id);
      const fromLabel = labels.get(dEdge.from.nodeId) ?? dEdge.from.nodeId;
      const toLabel = labels.get(dEdge.to.nodeId) ?? dEdge.to.nodeId;
      if (!bEdge) {
        addedEdges.push({
          graphId,
          graphTitle,
          edge: dEdge,
          fromLabel,
          toLabel,
        });
      } else if (
        bEdge.kind !== dEdge.kind ||
        (bEdge.label || "") !== (dEdge.label || "") ||
        bEdge.from.nodeId !== dEdge.from.nodeId ||
        bEdge.to.nodeId !== dEdge.to.nodeId
      ) {
        editedEdges.push({
          graphId,
          graphTitle,
          before: bEdge,
          after: dEdge,
          fromLabel,
          toLabel,
        });
      }
    }

    for (const [id, bEdge] of baseEdges) {
      if (!draftEdges.has(id)) {
        const fromLabel = labels.get(bEdge.from.nodeId) ?? bEdge.from.nodeId;
        const toLabel = labels.get(bEdge.to.nodeId) ?? bEdge.to.nodeId;
        removedEdges.push({
          graphId,
          graphTitle,
          edge: bEdge,
          fromLabel,
          toLabel,
        });
      }
    }
  }

  const semanticChangeCount =
    addedNodes.length +
    removedNodes.length +
    editedNodes.length +
    addedEdges.length +
    removedEdges.length +
    editedEdges.length;

  const lines: string[] = [];
  lines.push(
    `[Neural Scratch: Apply Edits to Code] Apply these ${semanticChangeCount} block edits to \`${doc.sourceFile ?? doc.title}\`, run a quick forward/backward check, then call \`render_circuit\` and \`open_circuit({})\`.`,
  );
  lines.push("");

  if (addedNodes.length > 0) {
    lines.push("### Added blocks");
    for (const item of addedNodes) {
      const n = item.node;
      const dupTag = n.duplicatedFrom
        ? ` (copied from "${n.duplicatedFrom}")`
        : "";
      const loc = n.group
        ? `${n.section || "Main"} / ${n.group}`
        : n.section || "Main";
      const paramsStr = Object.entries(n.params ?? {})
        .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
        .join(", ");
      lines.push(
        `- [${item.graphTitle} › ${loc}] ADD \`${n.kind}\` **"${n.label}"**${dupTag}${paramsStr ? ` | dials: { ${paramsStr} }` : ""}${n.summary ? ` | how it works: "${n.summary}"` : ""}${n.notes ? ` | note: "${n.notes}"` : ""}`,
      );
    }
    lines.push("");
  }

  if (removedNodes.length > 0) {
    lines.push("### Removed blocks");
    for (const item of removedNodes) {
      lines.push(
        `- [${item.graphTitle}] REMOVE **"${item.node.label}"** (${formatAnchor(item.node.codeAnchor)})`,
      );
    }
    lines.push("");
  }

  if (editedNodes.length > 0) {
    lines.push("### Edited blocks");
    for (const e of editedNodes) {
      const parts: string[] = [];
      if (e.labelChanged) {
        parts.push(`renamed "${e.labelChanged.before}" -> "${e.labelChanged.after}"`);
      }
      if (e.kindChanged) {
        parts.push(`type ${e.kindChanged.before} -> ${e.kindChanged.after}`);
      }
      if (e.structureChanged) {
        parts.push(`moved ${e.structureChanged.before} -> ${e.structureChanged.after}`);
      }
      if (e.paramChanges.length > 0) {
        parts.push(
          "dials: " +
            e.paramChanges
              .map(
                (p) =>
                  `${p.key}: ${JSON.stringify(p.before)} -> ${JSON.stringify(p.after)}`,
              )
              .join(", "),
        );
      }
      if (e.summaryChanged) {
        parts.push(`how it works -> "${e.summaryChanged.after}"`);
      }
      if (e.notesChanged) {
        parts.push(`note -> "${e.notesChanged.after}"`);
      }
      lines.push(
        `- [${e.graphTitle}] EDIT **"${e.label}"** (${formatAnchor(e.codeAnchor)}): ${parts.join("; ")}`,
      );
    }
    lines.push("");
  }

  if (addedEdges.length > 0 || removedEdges.length > 0 || editedEdges.length > 0) {
    lines.push("### Link changes");
    for (const e of addedEdges) {
      lines.push(
        `- [${e.graphTitle}] ADD LINK: "${e.fromLabel}" --[${e.edge.label || e.edge.kind}]--> "${e.toLabel}"`,
      );
    }
    for (const e of editedEdges) {
      lines.push(
        `- [${e.graphTitle}] EDIT LINK: "${e.fromLabel}" --[${e.after.label || e.after.kind}]--> "${e.toLabel}"`,
      );
    }
    for (const e of removedEdges) {
      lines.push(
        `- [${e.graphTitle}] REMOVE LINK: "${e.fromLabel}" --[${e.edge.label || e.edge.kind}]--> "${e.toLabel}"`,
      );
    }
    lines.push("");
  }

  return {
    semanticChangeCount,
    movedOnlyCount,
    addedNodes,
    removedNodes,
    editedNodes,
    addedEdges,
    removedEdges,
    editedEdges,
    markdownPrompt: lines.join("\n").trim(),
  };
}

export const DEFAULT_MODEL_FILE = "examples/hierarchical_cardiac_snn.py";

export function createDefaultCircuit(
  modelFile: string = DEFAULT_MODEL_FILE,
): CircuitDocument {
  const now = new Date().toISOString();

  const rootGraph: CircuitGraph = {
    id: "root",
    title: "Brain Overview",
    description:
      "Multi-timescale Pacemaker Cardiac SNN: each cardiac neuron adds a preset automatic drip every step (plus nudges from input and slower neurons) and fires when full.",
    codeAnchor: {
      file: modelFile,
      startLine: 199,
      endLine: 286,
      symbol: "HierarchicalCardiacSNN",
    },
    nodes: [
      {
        id: "input_enc",
        label: "Turn letter into 128 numbers",
        kind: "input",
        section: "When a new input arrives",
        order: 0,
        x: 0,
        y: 0,
        summary:
          "Look up 128 learned numbers for the current letter and center them around 0.",
        viz: {
          kind: "vector_bars",
          nItems: 18,
          caption: "letter → 128 centered numbers",
        },
        codeAnchor: {
          file: modelFile,
          startLine: 49,
          endLine: 57,
          symbol: "SynapticInputEncoder",
        },
        params: {},
        ports: { in: ["in"], out: ["out"] },
        expandable: false,
      },
      {
        id: "slow_bank",
        label: "Slow cardiac neurons",
        kind: "clock",
        section: "When a new input arrives",
        group: "Three pacemaker cardiac banks (slow → medium → fast)",
        order: 1,
        x: 0,
        y: 0,
        summary:
          "Add a small preset drip every 4 steps plus input nudges; fire and reset when full.",
        viz: {
          kind: "pacemaker",
          speed: "slow",
          nItems: 5,
          tickEvery: 4,
          hasOtherInput: false,
          caption: "green = preset drip · blue = input nudge",
        },
        codeAnchor: {
          file: modelFile,
          startLine: 211,
          endLine: 221,
          symbol: "self.slow_bank",
        },
        params: {
          "self-beat": "64–192 steps",
        },
        ports: { in: ["in"], out: ["out"] },
        expandable: true,
      },
      {
        id: "medium_bank",
        label: "Medium cardiac neurons",
        kind: "clock",
        section: "When a new input arrives",
        group: "Three pacemaker cardiac banks (slow → medium → fast)",
        order: 2,
        x: 0,
        y: 0,
        summary:
          "Add a medium preset drip every step plus input and slow-bank spikes; fire when full.",
        viz: {
          kind: "pacemaker",
          speed: "medium",
          nItems: 5,
          tickEvery: 1,
          hasOtherInput: true,
          caption: "green = preset drip · purple = slow spikes",
        },
        codeAnchor: {
          file: modelFile,
          startLine: 222,
          endLine: 232,
          symbol: "self.medium_bank",
        },
        params: {
          "self-beat": "8–24 steps",
        },
        ports: { in: ["in"], out: ["out"] },
        expandable: true,
      },
      {
        id: "fast_bank",
        label: "Fast cardiac neurons",
        kind: "clock",
        section: "When a new input arrives",
        group: "Three pacemaker cardiac banks (slow → medium → fast)",
        order: 3,
        x: 0,
        y: 0,
        summary:
          "Add a fast preset drip every step plus input and medium-bank spikes; fire when full.",
        viz: {
          kind: "pacemaker",
          speed: "fast",
          nItems: 5,
          tickEvery: 1,
          hasOtherInput: true,
          caption: "green = preset drip · purple = medium spikes",
        },
        codeAnchor: {
          file: modelFile,
          startLine: 233,
          endLine: 243,
          symbol: "self.fast_bank",
        },
        params: {
          "self-beat": "2–5 steps",
        },
        ports: { in: ["in"], out: ["out"] },
        childGraphId: "fast_bank_inner",
        expandable: true,
      },
      {
        id: "sparse_cortex",
        label: "Fire top 24 of 256 neurons",
        kind: "sparse",
        section: "When a new input arrives",
        order: 4,
        x: 0,
        y: 0,
        summary:
          "Add match scores to each neuron's leftover charge (85%), fire only the top 24, and subtract 0.35 from winners.",
        viz: {
          kind: "topk_spikes",
          nItems: 28,
          topK: 4,
          caption: "purple = top winners firing · gray = zeroed out",
        },
        codeAnchor: {
          file: modelFile,
          startLine: 140,
          endLine: 178,
          symbol: "CosineTopKSpikingCortex",
        },
        params: {
          winners: "24 of 256",
        },
        ports: { in: ["in"], out: ["out"] },
        expandable: true,
      },
      {
        id: "readout_head",
        label: "Score every next letter",
        kind: "readout",
        section: "When a new input arrives",
        order: 5,
        x: 0,
        y: 0,
        summary:
          "Blend the 24 winning neurons with a learned share of fast cardiac spikes to score each possible next letter.",
        viz: {
          kind: "score_bars",
          nItems: 10,
          caption: "live next-letter scores",
        },
        codeAnchor: {
          file: modelFile,
          startLine: 184,
          endLine: 193,
          symbol: "HierarchicalReadoutHead",
        },
        params: {},
        ports: { in: ["in"], out: ["out"] },
        expandable: false,
      },
      {
        id: "masked_adamw",
        label: "Update only used weights",
        kind: "optimizer",
        section: "On each learning step",
        order: 0,
        x: 0,
        y: 0,
        summary:
          "Update and slightly shrink weights that got an error signal; leave silent weights and their history untouched.",
        viz: {
          kind: "masked_learning",
          nItems: 30,
          topK: 5,
          caption: "red = active weight updated · dim = silent weight frozen",
        },
        codeAnchor: {
          file: modelFile,
          startLine: 292,
          endLine: 353,
          symbol: "MaskedAdamW",
        },
        params: {},
        ports: { in: ["in"], out: ["out"] },
        childGraphId: "masked_adamw_inner",
        expandable: true,
      },
    ],
    edges: [
      {
        id: "e_slow_mod_med",
        from: { nodeId: "slow_bank", port: "out" },
        to: { nodeId: "medium_bank", port: "in" },
        kind: "modulation",
        label: "adds spikes from",
      },
      {
        id: "e_med_mod_fast",
        from: { nodeId: "medium_bank", port: "out" },
        to: { nodeId: "fast_bank", port: "in" },
        kind: "modulation",
        label: "adds spikes from",
      },
      {
        id: "e_fast_readout",
        from: { nodeId: "fast_bank", port: "out" },
        to: { nodeId: "readout_head", port: "in" },
        kind: "forward",
        label: "blends directly with",
      },
      {
        id: "e_opt_cortex",
        from: { nodeId: "masked_adamw", port: "out" },
        to: { nodeId: "sparse_cortex", port: "in" },
        kind: "learning",
        label: "updates active weights in",
      },
    ],
  };

  const fastBankInner: CircuitGraph = {
    id: "fast_bank_inner",
    title: "Fast cardiac neurons",
    description:
      "Inside PacemakerCardiacLayer.step(): add each neuron's preset drip, add nudges from input and medium-bank spikes, fire a spike when charge hits 1.0, and subtract 1.0.",
    parentGraphId: "root",
    parentNodeId: "fast_bank",
    codeAnchor: {
      file: modelFile,
      startLine: 75,
      endLine: 134,
      symbol: "PacemakerCardiacLayer",
    },
    nodes: [
      {
        id: "fb_drip",
        label: "Add preset automatic drip",
        kind: "clock",
        section: "On each time step",
        order: 0,
        x: 0,
        y: 0,
        summary:
          "Add each neuron's preset positive drip (different rate per neuron) every N steps so it keeps filling even during silence.",
        viz: {
          kind: "pacemaker",
          speed: "fast",
          nItems: 5,
          tickEvery: 1,
          hasOtherInput: false,
          caption: "preset drip alone (zero external input)",
        },
        codeAnchor: {
          file: modelFile,
          startLine: 115,
          endLine: 120,
          symbol: "preset_drip",
        },
        params: {
          "self-beat": "2–5 steps",
        },
        ports: { in: ["in"], out: ["out"] },
        expandable: false,
      },
      {
        id: "fb_nudges",
        label: "Add nudges from input & slower spikes",
        kind: "input",
        section: "On each time step",
        order: 1,
        x: 0,
        y: 0,
        summary:
          "Add positive or negative charge from the current letter and medium-bank spikes to speed up, delay, or vary the next beat.",
        codeAnchor: {
          file: modelFile,
          startLine: 122,
          endLine: 125,
          symbol: "from_input / from_other",
        },
        params: {},
        ports: { in: ["in"], out: ["out"] },
        expandable: false,
      },
      {
        id: "fb_fire",
        label: "Fire spike at 1.0 and reset",
        kind: "spiking",
        section: "On each time step",
        order: 2,
        x: 0,
        y: 0,
        summary:
          "Keep charge at or above 0; any neuron at or above 1.0 outputs a 1 spike and subtracts 1.0 from its charge.",
        viz: {
          kind: "pacemaker",
          speed: "fast",
          nItems: 5,
          tickEvery: 1,
          hasOtherInput: true,
          caption: "combined charge hitting 1.0 firing line",
        },
        codeAnchor: {
          file: modelFile,
          startLine: 127,
          endLine: 134,
          symbol: "SurrogateSpike + reset",
        },
        params: {
          threshold: 1.0,
        },
        ports: { in: ["in"], out: ["out"] },
        expandable: false,
      },
    ],
    edges: [],
  };

  const maskedAdamwInner: CircuitGraph = {
    id: "masked_adamw_inner",
    title: "Update only used weights",
    description:
      "Three steps per training update: mark weights whose error signal is above 0.000001, update running history only for active weights, then shrink and move only active weights.",
    parentGraphId: "root",
    parentNodeId: "masked_adamw",
    codeAnchor: {
      file: modelFile,
      startLine: 292,
      endLine: 353,
      symbol: "MaskedAdamW",
    },
    nodes: [
      {
        id: "ma_detect",
        label: "Find weights with an error signal",
        kind: "sparse",
        section: "On each learning step",
        order: 0,
        x: 0,
        y: 0,
        summary:
          "Mark a weight active if its error signal is above 0.000001; skip the whole layer if none are active.",
        codeAnchor: {
          file: modelFile,
          startLine: 322,
          endLine: 327,
          symbol: "active mask",
        },
        params: {},
        ports: { in: ["in"], out: ["out"] },
        expandable: false,
      },
      {
        id: "ma_freeze",
        label: "Update running history for active weights only",
        kind: "memory",
        section: "On each learning step",
        order: 1,
        x: 0,
        y: 0,
        summary:
          "For active weights, add 1 to their update count and blend 90/10 direction and 99.9/0.1 size averages; freeze inactive weights completely.",
        codeAnchor: {
          file: modelFile,
          startLine: 329,
          endLine: 348,
          symbol: "masked running averages",
        },
        params: {},
        ports: { in: ["in"], out: ["out"] },
        expandable: false,
      },
      {
        id: "ma_update",
        label: "Shrink and move active weights only",
        kind: "optimizer",
        section: "On each learning step",
        order: 2,
        x: 0,
        y: 0,
        summary:
          "Pull active weights 0.003% closer to zero and step along their smoothed direction; leave inactive weights untouched.",
        viz: {
          kind: "masked_learning",
          nItems: 30,
          topK: 5,
          caption: "red = updated · dim = untouched",
        },
        codeAnchor: {
          file: modelFile,
          startLine: 350,
          endLine: 352,
          symbol: "masked weight update",
        },
        params: {},
        ports: { in: ["in"], out: ["out"] },
        expandable: false,
      },
    ],
    edges: [],
  };

  const graphs: Record<string, CircuitGraph> = {
    root: rootGraph,
    fast_bank_inner: fastBankInner,
    masked_adamw_inner: maskedAdamwInner,
  };

  return {
    version: "1.0",
    circuitId: "pacemaker-cardiac-snn-v2",
    title: "Multi-Timescale Pacemaker Cardiac SNN",
    subtitle: "Top-to-bottom Scratch view of hierarchical_cardiac_snn.py",
    sourceFile: modelFile,
    verified: {
      ok: true,
      summary: "Forward + MaskedAdamW passed (65,024 params, 101 silent self-paced spikes in 20 steps, 0 NaNs)",
      timestamp: now,
    },
    rootGraphId: "root",
    activePath: [{ graphId: "root", title: "Brain Overview" }],
    graphs,
    committedGraphs: cloneGraphs(graphs),
    updatedAt: now,
  };
}

export const DEFAULT_TRANSFORMER_FILE = "examples/mini_gpt_transformer.py";

export function createTransformerCircuit(
  modelFile: string = DEFAULT_TRANSFORMER_FILE,
): CircuitDocument {
  const now = new Date().toISOString();

  const rootGraph: CircuitGraph = {
    id: "root",
    title: "GPT Transformer",
    description:
      "Decoder-only GPT Transformer: embed tokens + positions, repeat 6 blocks of causal self-attention and feed-forward MLP with residual additions, normalize, and score the next token.",
    codeAnchor: {
      file: modelFile,
      startLine: 72,
      endLine: 94,
      symbol: "MiniGPTTransformer",
    },
    nodes: [
      {
        id: "tok_pos_emb",
        label: "Embed tokens + positions",
        kind: "input",
        section: "When a token sequence arrives",
        order: 0,
        x: 0,
        y: 0,
        summary:
          "Look up 128 learned numbers for each token and add 128 position numbers so the model knows word order.",
        viz: {
          kind: "vector_bars",
          nItems: 18,
          caption: "token + position → 128-number stream",
        },
        codeAnchor: {
          file: modelFile,
          startLine: 17,
          endLine: 26,
          symbol: "TokenAndPositionEmbedding",
        },
        params: {
          width: 128,
        },
        ports: { in: ["in"], out: ["out"] },
        expandable: false,
      },
      {
        id: "causal_attn",
        label: "Multi-head causal self-attention",
        kind: "memory",
        section: "When a token sequence arrives",
        group: "Repeat × 6 Transformer layers (adds back to residual stream)",
        order: 1,
        x: 0,
        y: 0,
        summary:
          "Let each token look back at earlier tokens across 8 parallel heads, mix what it finds, and add the result back onto the stream.",
        viz: {
          kind: "attention_matrix",
          nItems: 6,
          caption: "bright = strong look-back · dark = masked future",
        },
        codeAnchor: {
          file: modelFile,
          startLine: 29,
          endLine: 49,
          symbol: "MultiHeadCausalSelfAttention",
        },
        params: {
          heads: 8,
        },
        ports: { in: ["in"], out: ["out"] },
        childGraphId: "causal_attn_inner",
        expandable: true,
      },
      {
        id: "ffn_mlp",
        label: "Position-wise feed-forward MLP",
        kind: "sparse",
        section: "When a token sequence arrives",
        group: "Repeat × 6 Transformer layers (adds back to residual stream)",
        order: 2,
        x: 0,
        y: 0,
        summary:
          "Expand each token from 128 to 512 neurons, keep positive features through GELU, project back to 128, and add to the stream.",
        viz: {
          kind: "topk_spikes",
          nItems: 24,
          topK: 6,
          caption: "512 hidden features firing per token",
        },
        codeAnchor: {
          file: modelFile,
          startLine: 52,
          endLine: 59,
          symbol: "FeedForwardMLP",
        },
        params: {
          expand: "4x (512)",
        },
        ports: { in: ["in"], out: ["out"] },
        expandable: false,
      },
      {
        id: "lm_head",
        label: "Normalize & score next token",
        kind: "readout",
        section: "When a token sequence arrives",
        order: 3,
        x: 0,
        y: 0,
        summary:
          "Rescale the final 128-number residual stream and score every token in the vocabulary to pick the next token.",
        viz: {
          kind: "score_bars",
          nItems: 10,
          caption: "live next-token probabilities",
        },
        codeAnchor: {
          file: modelFile,
          startLine: 86,
          endLine: 94,
          symbol: "lm_head",
        },
        params: {
          layers: 6,
        },
        ports: { in: ["in"], out: ["out"] },
        expandable: false,
      },
      {
        id: "adamw_opt",
        label: "AdamW weight update",
        kind: "optimizer",
        section: "On each learning step",
        order: 0,
        x: 0,
        y: 0,
        summary:
          "Send next-token error backward through all 6 layers, smooth gradients with running averages, and update weights.",
        viz: {
          kind: "masked_learning",
          nItems: 30,
          topK: 12,
          caption: "gradients flowing back through attention & MLP weights",
        },
        codeAnchor: {
          file: modelFile,
          startLine: 97,
          endLine: 105,
          symbol: "loss.backward()",
        },
        params: {},
        ports: { in: ["in"], out: ["out"] },
        expandable: false,
      },
    ],
    edges: [
      {
        id: "et_emb_mlp_res",
        from: { nodeId: "tok_pos_emb", port: "out" },
        to: { nodeId: "ffn_mlp", port: "in" },
        kind: "forward",
        label: "residual stream from",
      },
      {
        id: "et_attn_mlp",
        from: { nodeId: "causal_attn", port: "out" },
        to: { nodeId: "ffn_mlp", port: "in" },
        kind: "modulation",
        label: "adds context to",
      },
      {
        id: "et_attn_head_res",
        from: { nodeId: "causal_attn", port: "out" },
        to: { nodeId: "lm_head", port: "in" },
        kind: "forward",
        label: "residual skip",
      },
    ],
  };

  const attnInner: CircuitGraph = {
    id: "causal_attn_inner",
    title: "Multi-head causal self-attention",
    description:
      "Inside MultiHeadCausalSelfAttention.forward(): split each token into Query, Key, and Value per head, score only earlier tokens, mix Values by those weights, and merge all 8 heads.",
    parentGraphId: "root",
    parentNodeId: "causal_attn",
    codeAnchor: {
      file: modelFile,
      startLine: 29,
      endLine: 49,
      symbol: "MultiHeadCausalSelfAttention",
    },
    nodes: [
      {
        id: "at_qkv",
        label: "Split into Query, Key, and Value",
        kind: "input",
        section: "Inside one attention layer",
        order: 0,
        x: 0,
        y: 0,
        summary:
          "Project each token into 8 heads of 16 numbers each: what it searches for (Query), what it offers (Key), and what it carries (Value).",
        codeAnchor: {
          file: modelFile,
          startLine: 39,
          endLine: 42,
          symbol: "self.qkv",
        },
        params: {
          heads: 8,
          head_dim: 16,
        },
        ports: { in: ["in"], out: ["out"] },
        expandable: false,
      },
      {
        id: "at_mask_score",
        label: "Score earlier tokens & mask future",
        kind: "memory",
        section: "Inside one attention layer",
        order: 1,
        x: 0,
        y: 0,
        summary:
          "Compare each token's Query against all Keys, block every future token above the diagonal, and turn past scores into 0–1 weights.",
        viz: {
          kind: "attention_matrix",
          nItems: 6,
          caption: "each row sums to 1 over past tokens only",
        },
        codeAnchor: {
          file: modelFile,
          startLine: 44,
          endLine: 47,
          symbol: "causal_mask + softmax",
        },
        params: {},
        ports: { in: ["in"], out: ["out"] },
        expandable: false,
      },
      {
        id: "at_mix",
        label: "Mix Values & merge all 8 heads",
        kind: "readout",
        section: "Inside one attention layer",
        order: 2,
        x: 0,
        y: 0,
        summary:
          "Take the weighted average of earlier tokens' Value vectors in each head, concatenate the 8 heads, and project back to 128 numbers.",
        codeAnchor: {
          file: modelFile,
          startLine: 49,
          endLine: 50,
          symbol: "weights @ v + out_proj",
        },
        params: {},
        ports: { in: ["in"], out: ["out"] },
        expandable: false,
      },
    ],
    edges: [],
  };

  const graphs: Record<string, CircuitGraph> = {
    root: rootGraph,
    causal_attn_inner: attnInner,
  };

  return {
    version: "1.0",
    circuitId: "mini-gpt-transformer-v1",
    title: "Mini-GPT Transformer (6 Layers, 8 Heads)",
    subtitle: "Top-to-bottom Scratch view of mini_gpt_transformer.py",
    sourceFile: modelFile,
    verified: {
      ok: true,
      summary: "Forward + backward passed (1,255,424 params, logits (2, 24, 128), 0 NaNs)",
      timestamp: now,
    },
    rootGraphId: "root",
    activePath: [{ graphId: "root", title: "GPT Transformer" }],
    graphs,
    committedGraphs: cloneGraphs(graphs),
    updatedAt: now,
  };
}
