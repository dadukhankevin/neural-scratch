# Neural Scratch

An Antigravity MCP App plugin for viewing and editing PyTorch and spiking neural networks (SNNs) as top-to-bottom Scratch blocks with live forward/backward neural mesh animations.

Python stays the source of truth. An AI agent reads your model file and renders it as plain-English Scratch blocks; you inspect live forward and backward passes, open any block to view its inner steps, reorder or edit blocks directly, and click **Apply edits to code** to send a structured diff back to update and verify the Python file.

---

## Live Demos

### 1. Full GPT Transformer, Live Causal Attention & Hierarchical Zoom
Renders [`examples/mini_gpt_transformer.py`](examples/mini_gpt_transformer.py) (`6` layers, `8` heads, `1.25M` parameters) with a live forward/backward neural mesh, an interactive causal self-attention grid with look-back arcs across tokens, and one-click zoom into **Multi-head causal self-attention** (`Split into Q/K/V` → `Causal mask & softmax` → `Mix Values & merge 8 heads`).

![Mini-GPT Transformer rendered in Neural Scratch with live causal self-attention and hierarchical zoom](assets/demo-transformer.gif)

### 2. Pacemaker Cardiac SNN: Self-Beating Silence & Masked Backward Pass
Renders [`examples/hierarchical_cardiac_snn.py`](examples/hierarchical_cardiac_snn.py) across Slow, Medium, and Fast pacemaker cardiac banks connected by live synaptic bridges. Click **Mute input** to zero out external input and watch the green preset drips keep beating on their own, then switch to **◀ Backward** to see `MaskedAdamW` send red error updates only along synapses connected to neurons that fired while silent synapses remain frozen.

![Pacemaker Cardiac SNN live neural mesh showing Mute input and masked backward pass](assets/demo-cardiac-mesh.gif)

### 3. Edit Scratch Blocks Visually → Apply Structured Diff to Python
Change an inline Scratch pill dial (`heads: 8 → 12`), duplicate a layer block (`⧉`), or rewrite a block's plain-English behavior, then click **Apply edits to code** to preview the structured diff and send it to the AI to update and test the Python file.

![Editing Scratch dials and duplicating blocks to generate a structured diff for Python code](assets/demo-edit-to-code.gif)

---

## Features

- **Top-to-bottom, left-to-right Scratch stacks:** Sequential steps snap together under Hat blocks (`When a new input arrives`, `On each learning step`); parallel layers sit side-by-side inside a Scratch C-block with animated synaptic bridges between them.
- **Live Neural Mesh:** Auto-generated from your active Scratch blocks and links. Supports **`▶◀ Forward + Back`**, **`▶ Forward`**, **`◀ Backward`**, **`Step`**, and **`Mute input`**. Clicking any neuron column jumps to its Scratch block below.
- **Embedded block animations (`viz`):** Built-in `<canvas>` primitives for `attention_matrix`, `pacemaker` (with per-bank **Mute input**), `topk_spikes`, `masked_learning`, `vector_bars`, and `score_bars`.
- **Lazy hierarchical zoom:** Double-click a block (or click **Open inside ›** / **Ask AI to open ›**) to expand a block's inner steps on demand with breadcrumb navigation.
- **Bidirectional code sync:** Drag blocks to reorder, duplicate (`Cmd+D` / `Cmd+C` + `Cmd+V`), edit descriptions and inline pill dials, add reporter links between blocks, and apply the semantic diff back to Python.

## Install in Antigravity

Clone directly into your Antigravity plugins directory (pre-built bundles are included in `dist/`):

```bash
git clone https://github.com/dadukhankevin/neural-scratch.git \
  ~/.gemini/config/plugins/neural-scratch
```

Antigravity discovers the plugin automatically (requires Node.js 20+). Open **Neural Scratch** from the side pane **`+`** menu, or ask your agent:

- *"Open Neural Scratch with the `gpt_transformer` preset."*
- *"Open Neural Scratch with the `cardiac_snn` preset."*
- *"Read `my_model.py` and render it in Neural Scratch."*

## Included Runnable PyTorch Examples

- [`examples/mini_gpt_transformer.py`](examples/mini_gpt_transformer.py) — 6-layer, 8-head causal GPT Transformer (`TokenAndPositionEmbedding`, `MultiHeadCausalSelfAttention`, `FeedForwardMLP`, residual stream, next-token head).
- [`examples/hierarchical_cardiac_snn.py`](examples/hierarchical_cardiac_snn.py) — Multi-timescale Pacemaker Cardiac SNN (`PacemakerCardiacLayer` with preset automatic drips + input/slower-bank nudges, `CosineTopKSpikingCortex`, and `MaskedAdamW`).

Run either standalone sanity check:

```bash
python3 examples/mini_gpt_transformer.py
python3 examples/hierarchical_cardiac_snn.py
```

## Development

```bash
pnpm install
pnpm build
```

- `src/schema.ts` — Zod schemas, semantic diff calculator, and built-in Cardiac SNN & Mini-GPT Transformer circuits.
- `src/server.ts` — MCP stdio server (`open_circuit`, `render_circuit`, `expand_block_graph`, `get_circuit_diff`, and app-only state persistence tools).
- `src/app.ts` & `src/app.css` — Top-to-bottom Scratch block editor built with `@modelcontextprotocol/ext-apps`.
- `src/mesh.ts` & `src/viz.ts` — Synchronized live Neural Mesh, inter-block synaptic bridges, and embedded block animations.
- `skills/neural-scratch/SKILL.md` — Agent instructions for reading code into blocks, expanding blocks on demand, and applying visual diffs back to Python.

## License

MIT
