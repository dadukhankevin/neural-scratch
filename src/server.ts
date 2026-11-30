import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import {
  registerAppResource,
  registerAppTool,
  RESOURCE_MIME_TYPE,
} from "@modelcontextprotocol/ext-apps/server";
import { z } from "zod";
import {
  BreadcrumbStepSchema,
  CircuitDocument,
  CircuitDocumentSchema,
  CircuitGraphSchema,
  cloneGraphs,
  computeCircuitDiff,
  createDefaultCircuit,
  createTransformerCircuit,
  VerifiedBadgeSchema,
} from "./schema.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PLUGIN_ROOT = path.resolve(__dirname, "..");

const APP_URI = "ui://neural-scratch/app.html";

const PANE_META = {
  ui: { resourceUri: APP_URI },
  "com.google.antigravity/ui": {
    entrypoints: [
      { type: "aux_pane", title: "Neural Scratch" },
      { type: "global", title: "Neural Scratch" },
    ],
  },
};

const INLINE_UI_META = {
  ui: { resourceUri: APP_URI },
};

const APP_ONLY_META = {
  ui: { visibility: ["app" as const] },
};

function parseDataDir(): string {
  for (const arg of process.argv.slice(2)) {
    if (arg.startsWith("--data-dir=")) {
      return arg.slice("--data-dir=".length);
    }
    if (arg.startsWith("--data_dir=")) {
      return arg.slice("--data_dir=".length);
    }
  }
  if (process.env.PLUGIN_DATA) return process.env.PLUGIN_DATA;
  return path.join(PLUGIN_ROOT, ".data");
}

const DATA_DIR = parseDataDir();
const STATE_FILE = path.join(DATA_DIR, "circuit.json");
const EXAMPLE_MODEL_PATH = path.join(
  PLUGIN_ROOT,
  "examples/hierarchical_cardiac_snn.py",
);
const EXAMPLE_TRANSFORMER_PATH = path.join(
  PLUGIN_ROOT,
  "examples/mini_gpt_transformer.py",
);

function ensureDataDir(): void {
  fs.mkdirSync(DATA_DIR, { recursive: true });
}

function loadDocument(): CircuitDocument {
  ensureDataDir();
  if (fs.existsSync(STATE_FILE)) {
    try {
      const raw = JSON.parse(fs.readFileSync(STATE_FILE, "utf8"));
      const parsed = CircuitDocumentSchema.safeParse(raw);
      if (parsed.success) {
        return parsed.data;
      }
    } catch {
      // Fall back to default circuit if corrupted
    }
  }
  const fresh = createDefaultCircuit(EXAMPLE_MODEL_PATH);
  saveDocument(fresh);
  return fresh;
}

function saveDocument(doc: CircuitDocument): void {
  ensureDataDir();
  const tmpFile = `${STATE_FILE}.tmp`;
  fs.writeFileSync(tmpFile, JSON.stringify(doc, null, 2), "utf8");
  fs.renameSync(tmpFile, STATE_FILE);
}

function readAppHtml(): string {
  const htmlPath =
    process.env.NEURAL_SCRATCH_APP_HTML || path.join(PLUGIN_ROOT, "dist/app.html");
  if (!fs.existsSync(htmlPath)) {
    return `<!doctype html><html><body style="font-family:system-ui;padding:24px;"><h2>Neural Scratch UI bundle missing</h2><p>Run <code>pnpm build</code> in ${PLUGIN_ROOT}.</p></body></html>`;
  }
  return fs.readFileSync(htmlPath, "utf8");
}

function buildPayload(doc: CircuitDocument) {
  const diff = computeCircuitDiff(doc);
  return {
    document: doc,
    diff,
  };
}

function summarizeDocForModel(doc: CircuitDocument): string {
  const diff = computeCircuitDiff(doc);
  const activeStep = doc.activePath[doc.activePath.length - 1];
  const activeGraph =
    (activeStep && doc.graphs[activeStep.graphId]) || doc.graphs[doc.rootGraphId];
  const nodeCount = activeGraph?.nodes.length ?? 0;
  const edgeCount = activeGraph?.edges.length ?? 0;
  const graphCount = Object.keys(doc.graphs).length;
  const verifiedStr = doc.verified
    ? doc.verified.ok
      ? `Verified (${doc.verified.summary})`
      : `Unverified (${doc.verified.summary})`
    : "Not yet verified";
  return [
    `Neural Scratch loaded: "${doc.title}"`,
    `Active view: ${doc.activePath.map((s) => s.title).join(" > ") || activeGraph?.title || "Root"} (${nodeCount} blocks, ${edgeCount} wires; ${graphCount} cached hierarchy levels)`,
    doc.sourceFile ? `Source: ${doc.sourceFile}` : "",
    `Status: ${verifiedStr}`,
    diff.semanticChangeCount > 0
      ? `Unsynced visual edits: ${diff.semanticChangeCount} semantic change(s) ready to apply.`
      : "No unsynced visual edits.",
  ]
    .filter(Boolean)
    .join("\n");
}

const server = new McpServer(
  {
    name: "neural-scratch",
    version: "0.1.0",
  },
  {
    capabilities: {
      tools: {},
      resources: {},
    },
  },
);

// 1. UI Resource: single self-contained HTML app
registerAppResource(
  server,
  "Neural Scratch App",
  APP_URI,
  {
    description: "Interactive hierarchical Scratch/Circuit editor for neural networks",
    mimeType: RESOURCE_MIME_TYPE,
    _meta: {
      ui: {
        prefersBorder: false,
      },
    },
  },
  async () => ({
    contents: [
      {
        uri: APP_URI,
        mimeType: RESOURCE_MIME_TYPE,
        text: readAppHtml(),
        _meta: {
          ui: {
            prefersBorder: false,
          },
        },
      },
    ],
  }),
);

// 2. Entrypoint tool: open_circuit (ALL args optional so {} works from "+" menu & sidebar)
registerAppTool(
  server,
  "open_circuit",
  {
    title: "Open Neural Scratch",
    description:
      "Opens or focuses the Neural Scratch hierarchical circuit editor in the side pane with the current persisted circuit (or the built-in Multi-Timescale Hierarchical Cardiac SNN demo). All arguments are optional.",
    inputSchema: {
      focusGraphId: z
        .string()
        .optional()
        .describe("Optional hierarchy graphId to focus inside the current circuit."),
      resetToDefault: z
        .boolean()
        .optional()
        .describe("If true, resets the persisted circuit to the built-in default demo."),
      preset: z
        .enum(["cardiac_snn", "gpt_transformer"])
        .optional()
        .describe("Optional built-in example model to load (cardiac_snn or gpt_transformer)."),
    },
    _meta: PANE_META,
  },
  async (args) => {
    let doc =
      args?.preset === "gpt_transformer"
        ? createTransformerCircuit(EXAMPLE_TRANSFORMER_PATH)
        : args?.preset === "cardiac_snn" || args?.resetToDefault
          ? createDefaultCircuit(EXAMPLE_MODEL_PATH)
          : loadDocument();
    if (args?.resetToDefault || args?.preset) {
      saveDocument(doc);
    }
    if (args?.focusGraphId && doc.graphs[args.focusGraphId]) {
      const target = doc.graphs[args.focusGraphId];
      if (args.focusGraphId === doc.rootGraphId) {
        doc.activePath = [{ graphId: doc.rootGraphId, title: target.title }];
      } else {
        const root = doc.graphs[doc.rootGraphId];
        doc.activePath = [
          { graphId: doc.rootGraphId, title: root?.title ?? "Root" },
          {
            graphId: target.id,
            title: target.title,
            parentNodeId: target.parentNodeId,
          },
        ];
      }
      doc.updatedAt = new Date().toISOString();
      saveDocument(doc);
    }
    const payload = buildPayload(doc);
    return {
      content: [{ type: "text", text: summarizeDocForModel(doc) }],
      structuredContent: payload,
    };
  },
);

// 3. Model tool: render_circuit (AI decompiles real code -> commits baseline & updates side pane)
registerAppTool(
  server,
  "render_circuit",
  {
    title: "Render Neural Circuit",
    description:
      "Commits an AI-decompiled hierarchical Scratch circuit representing real Python/PyTorch code and updates the Neural Scratch side pane. Replaces the committed baseline so unsynced visual edit counts reset cleanly.",
    inputSchema: {
      circuitId: z.string().optional(),
      title: z.string().describe("Human-readable title of the neural architecture."),
      subtitle: z.string().optional(),
      sourceFile: z
        .string()
        .optional()
        .describe("Absolute path to the primary Python source file."),
      verified: VerifiedBadgeSchema.optional().describe(
        "Verification badge after running a forward/backward sanity check on the real code.",
      ),
      rootGraphId: z.string().optional().default("root"),
      graphs: z
        .record(CircuitGraphSchema)
        .describe("Map of graphId -> CircuitGraph (at least rootGraphId)."),
      activePath: z.array(BreadcrumbStepSchema).optional(),
    },
    _meta: INLINE_UI_META,
  },
  async (args) => {
    const rootGraphId = args.rootGraphId || "root";
    const rootGraph = args.graphs[rootGraphId];
    if (!rootGraph) {
      throw new Error(`graphs must contain rootGraphId "${rootGraphId}"`);
    }
    const now = new Date().toISOString();
    const doc: CircuitDocument = {
      version: "1.0",
      circuitId: args.circuitId || `circuit-${Date.now()}`,
      title: args.title,
      subtitle: args.subtitle,
      sourceFile: args.sourceFile,
      verified: args.verified,
      rootGraphId,
      activePath:
        args.activePath && args.activePath.length > 0
          ? args.activePath
          : [{ graphId: rootGraphId, title: rootGraph.title }],
      graphs: cloneGraphs(args.graphs),
      committedGraphs: cloneGraphs(args.graphs),
      updatedAt: now,
    };
    saveDocument(doc);
    const payload = buildPayload(doc);
    return {
      content: [{ type: "text", text: summarizeDocForModel(doc) }],
      structuredContent: payload,
    };
  },
);

// 4. Model tool: expand_block_graph (AI lazily inspects one block -> attaches nested sub-graph & zooms in)
registerAppTool(
  server,
  "expand_block_graph",
  {
    title: "Expand Block Sub-Graph",
    description:
      "Attaches a newly AI-decompiled nested internal Scratch sub-graph to an existing block (lazy hierarchical zoom), commits it to the baseline, navigates into it, and updates the side pane.",
    inputSchema: {
      parentGraphId: z.string().describe("Graph ID containing the block being expanded."),
      parentNodeId: z.string().describe("Node ID of the block being expanded."),
      childGraph: CircuitGraphSchema.describe(
        "The nested internal CircuitGraph representing the internals of parentNodeId.",
      ),
    },
    _meta: INLINE_UI_META,
  },
  async (args) => {
    const doc = loadDocument();
    const parentGraph = doc.graphs[args.parentGraphId];
    if (!parentGraph) {
      throw new Error(`Parent graph "${args.parentGraphId}" not found.`);
    }
    const parentNode = parentGraph.nodes.find((n) => n.id === args.parentNodeId);
    if (!parentNode) {
      throw new Error(
        `Parent node "${args.parentNodeId}" not found in graph "${args.parentGraphId}".`,
      );
    }

    const childGraph = {
      ...args.childGraph,
      parentGraphId: args.parentGraphId,
      parentNodeId: args.parentNodeId,
    };

    // Attach to both draft and committed baseline so lazy expansion does not pollute user diffs
    parentNode.childGraphId = childGraph.id;
    parentNode.expandable = true;
    doc.graphs[childGraph.id] = JSON.parse(JSON.stringify(childGraph));

    const committedParent = doc.committedGraphs[args.parentGraphId];
    if (committedParent) {
      const committedNode = committedParent.nodes.find(
        (n) => n.id === args.parentNodeId,
      );
      if (committedNode) {
        committedNode.childGraphId = childGraph.id;
        committedNode.expandable = true;
      }
    }
    doc.committedGraphs[childGraph.id] = JSON.parse(JSON.stringify(childGraph));

    // Update breadcrumbs to zoom straight into the expanded child graph
    const existingIdx = doc.activePath.findIndex(
      (step) => step.graphId === args.parentGraphId,
    );
    const basePath =
      existingIdx >= 0
        ? doc.activePath.slice(0, existingIdx + 1)
        : [
            {
              graphId: doc.rootGraphId,
              title: doc.graphs[doc.rootGraphId]?.title ?? "Root",
            },
          ];
    doc.activePath = [
      ...basePath,
      {
        graphId: childGraph.id,
        title: childGraph.title,
        parentNodeId: args.parentNodeId,
      },
    ];
    doc.updatedAt = new Date().toISOString();
    saveDocument(doc);

    const payload = buildPayload(doc);
    return {
      content: [
        {
          type: "text",
          text: `Expanded "${parentNode.label}" into "${childGraph.title}" (${childGraph.nodes.length} sub-blocks, ${childGraph.edges.length} wires). Side pane updated.`,
        },
      ],
      structuredContent: payload,
    };
  },
);

// 5. Model tool: get_circuit_diff (inspect pending human visual edits at any time)
server.registerTool(
  "get_circuit_diff",
  {
    title: "Get Visual Circuit Diff",
    description:
      "Returns the structured semantic diff of all unsynced visual edits the user has made in Neural Scratch compared to the last committed code baseline.",
    inputSchema: {},
  },
  async () => {
    const doc = loadDocument();
    const diff = computeCircuitDiff(doc);
    const summary =
      diff.semanticChangeCount === 0
        ? `No unsynced semantic visual edits in "${doc.title}" (${diff.movedOnlyCount} layout-only block moves).`
        : diff.markdownPrompt;
    return {
      content: [{ type: "text", text: summary }],
      structuredContent: {
        circuitId: doc.circuitId,
        title: doc.title,
        sourceFile: doc.sourceFile,
        diff,
      },
    };
  },
);

// 6. App-only tool: app_get_state
registerAppTool(
  server,
  "app_get_state",
  {
    title: "Get Neural Scratch State",
    description: "App-only: returns the latest persisted circuit document and semantic diff.",
    inputSchema: {},
    _meta: APP_ONLY_META,
  },
  async () => {
    const doc = loadDocument();
    const payload = buildPayload(doc);
    return {
      content: [{ type: "text", text: "OK" }],
      structuredContent: payload,
    };
  },
);

// 7. App-only tool: app_save_draft (eagerly persists drag/edit/wire/breadcrumb changes)
registerAppTool(
  server,
  "app_save_draft",
  {
    title: "Save Neural Scratch Draft",
    description:
      "App-only: eagerly persists visual edits, node positions, and breadcrumb navigation.",
    inputSchema: {
      graphs: z.record(CircuitGraphSchema),
      activePath: z.array(BreadcrumbStepSchema).optional(),
    },
    _meta: APP_ONLY_META,
  },
  async (args) => {
    const doc = loadDocument();
    doc.graphs = cloneGraphs(args.graphs);
    if (args.activePath && args.activePath.length > 0) {
      doc.activePath = args.activePath;
    }
    doc.updatedAt = new Date().toISOString();
    saveDocument(doc);
    const payload = buildPayload(doc);
    return {
      content: [{ type: "text", text: "Saved" }],
      structuredContent: payload,
    };
  },
);

// 8. App-only tool: app_reset_draft (reverts unsynced draft edits back to committed baseline)
registerAppTool(
  server,
  "app_reset_draft",
  {
    title: "Reset Draft to Committed Code",
    description:
      "App-only: discards unsynced visual edits and restores graphs from the last committed code snapshot.",
    inputSchema: {},
    _meta: APP_ONLY_META,
  },
  async () => {
    const doc = loadDocument();
    doc.graphs = cloneGraphs(doc.committedGraphs);
    const rootGraph = doc.graphs[doc.rootGraphId];
    doc.activePath = [
      { graphId: doc.rootGraphId, title: rootGraph?.title ?? "Root" },
    ];
    doc.updatedAt = new Date().toISOString();
    saveDocument(doc);
    const payload = buildPayload(doc);
    return {
      content: [{ type: "text", text: "Draft reset" }],
      structuredContent: payload,
    };
  },
);

async function main() {
  const transport = new StdioServerTransport();
  await server.connect(transport);
}

main().catch((err) => {
  console.error("neural-scratch MCP server fatal error:", err);
  process.exit(1);
});
