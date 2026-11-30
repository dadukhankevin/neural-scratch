# Neural Scratch

An Antigravity MCP App plugin for viewing and editing PyTorch and spiking neural networks (SNNs) as hierarchical, top-to-bottom Scratch blocks with live forward/backward neural mesh animations.

Python remains the source of truth. An AI agent reads your model code and renders it as plain-English Scratch blocks; you inspect, reorder, duplicate, rewrite, or open blocks to see their inner steps; clicking **Apply edits to code** sends a structured diff back to the agent to update and verify the Python file.

## Features

- **Top-to-bottom, left-to-right Scratch stacks:** Sequential steps snap together under Hat blocks (`When a new input arrives`, `On each learning step`), while parallel modules sit side-by-side inside a Scratch C-block.
- **Live Neural Mesh:** Dynamically generated from your active blocks and links. Watch forward activation pulses, pacemaker neuron charge rings, Top-K sparse firing, and masked backward error updates (`▶◀ Forward + Back`, `▶ Forward`, `◀ Backward`, `Step`, and `Mute input`).
- **Animated synaptic bridges:** Live pulse connectors between stacked blocks and side-by-side banks stay synchronized with the forward and backward passes.
- **Embedded block animations (`viz`):** Built-in `<canvas>` primitives for `pacemaker` (with per-bank **Mute input**), `topk_spikes`, `masked_learning`, `vector_bars`, and `score_bars`.
- **Lazy hierarchical zoom:** Double-click a block (or click **Open inside ›** / **Ask AI to open ›**) to step into a block's inner sub-steps on demand, with breadcrumb navigation at the top.
- **Direct visual editing → real Python edits:** Drag blocks to reorder, duplicate (`Cmd+D` / `Cmd+C` + `Cmd+V`), edit plain-English descriptions and inline Scratch pill dials, add reporter links between blocks, and send the computed semantic diff back to update the `.py` file.

## Install in Antigravity

Clone directly into your Antigravity plugins directory (pre-built bundles are included in `dist/`):

```bash
git clone https://github.com/dadukhankevin/neural-scratch.git \
  ~/.gemini/config/plugins/neural-scratch
```

Antigravity discovers the plugin automatically (requires Node.js 20+). Open **Neural Scratch** from the side pane **`+`** menu or ask your agent:

> "Open Neural Scratch with our model."

## Included Example Model

`examples/hierarchical_cardiac_snn.py` is a runnable PyTorch prototype pre-loaded as the default circuit:

- **Pacemaker Cardiac Neurons (`PacemakerCardiacLayer`):** Three banks (Slow, Medium, Fast) where each neuron adds a preset automatic drip every `N` steps plus nudges from input and slower-bank spikes, firing and resetting at `1.0`—and continuing to self-beat during silence.
- **Cosine Top-K Spiking Cortex (`CosineTopKSpikingCortex`):** Unit-norm cosine similarity with exact Top-K lateral inhibition.
- **MaskedAdamW (`MaskedAdamW`):** Updates and decays only weights that received a non-zero error signal, leaving silent weights and their Adam moment buffers untouched.

Run the standalone sanity check:

```bash
python3 examples/hierarchical_cardiac_snn.py
```

## Development

```bash
pnpm install
pnpm build
```

- `src/schema.ts` — Zod schemas, semantic diff calculator, and default Pacemaker Cardiac SNN circuit.
- `src/server.ts` — MCP stdio server (`open_circuit`, `render_circuit`, `expand_block_graph`, `get_circuit_diff`, and app-only state tools).
- `src/app.ts` & `src/app.css` — Top-to-bottom Scratch block editor using `@modelcontextprotocol/ext-apps`.
- `src/mesh.ts` & `src/viz.ts` — Synchronized live Neural Mesh, inter-block synaptic bridges, and embedded block animations.
- `skills/neural-scratch/SKILL.md` — Agent workflow instructions for reading code into blocks, expanding blocks on demand, and applying visual diffs back to Python.

## License

MIT
