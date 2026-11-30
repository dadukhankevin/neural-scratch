---
name: neural-scratch
description: AI-mediated hierarchical Scratch block editor for neural networks and PyTorch/SNN code. Use when rendering a model in the Neural Scratch side pane, opening a block to show its inner steps, or applying visual block edits back to Python code.
---

# Neural Scratch Workflow

`neural-scratch` keeps the Python file as the source of truth and shows the model as stacked, top-to-bottom Scratch blocks in the side pane.

## Writing Style & Live Animations (`viz`)
- **Show first, keep text to 1 short literal sentence.** Attach a `viz` animation primitive whenever a block transforms or updates state over time:
  - `pacemaker`: live bars filling from preset auto-drip + input/other nudges, flashing & resetting at `1.0` (with an interactive **Mute input** toggle).
  - `topk_spikes`: row of neurons charging where only the top-k winners flash and drain while others stay `0`.
  - `masked_learning`: grid of weights where active tiles pulse and update while silent tiles stay untouched.
  - `vector_bars`: incoming letter/token turning into normalized bars centered at `0`.
  - `score_bars`: output score bars highlighting the top predicted next letter/action.
- **Pass the "What does this actually mean?" test.** Every text line must state literally what changes, with zero ML jargon and zero unexplained metaphors.
- **Top-to-bottom, left-to-right structure:**
  - Put sequential steps in `order` (`0, 1, 2, ...`) under a `section` hat block (`"When a new input arrives"` or `"On each learning step"`).
  - Put blocks that run side-by-side at the same step in the same `group` string (for example, `"Run three clocks side by side"`). They render left-to-right inside a Scratch C-block.
  - Keep **3 to 6 blocks** per zoom level.
- **Keep dials human-readable:** Put 0 to 2 plain-English dials in `params` (for example, `cycle: "64–192 steps"`, `active: "top 10%"`). Omit low-level numerical constants like `eps` or `dtype` unless the user zooms into a leaf math block.
- **Links instead of wire spaghetti:** Put non-sequential dependencies in `edges` with a short verb label (`"guides"`, `"also uses"`, `"loops back"`). The UI displays them as Scratch reporter pills inside the target block.

## 1. Reading Code into Scratch Blocks (`render_circuit`)
1. Read the `.py` file and group the model into **4 to 6 top-level blocks** ordered top-to-bottom under clear `section` hat titles.
2. Give each block a short `label`, a concrete jargon-free `summary` explaining what it does and how it works, an exact `codeAnchor: { file, startLine, endLine, symbol }`, and `expandable: true` if it has inner steps worth opening.
3. Call `render_circuit`, then call `open_circuit({})` to refresh the side pane.

## 2. Opening a Block's Inner Steps (`expand_block_graph`)
When Neural Scratch sends `[Neural Scratch: Open Block] ...`:
1. Read only the anchored lines (and any helper class they call).
2. Break the block into **3 to 5 ordered sub-blocks** that explain how it works step by step in plain, jargon-free English.
3. Call `expand_block_graph`, then call `open_circuit({})` so the side pane opens the inner stack immediately.

## 3. Applying Visual Block Edits to Code (`render_circuit`)
When Neural Scratch sends `[Neural Scratch: Apply Edits to Code]`:
1. Read every change in the diff: edited descriptions, reordered steps, new or duplicated blocks, parallel group changes, edited dials, or link changes.
2. Update the real `.py` file(s) to implement those changes cleanly in PyTorch.
3. Run a quick forward/backward test to verify shapes and check for NaNs.
4. Re-read the modified `.py` file for updated line numbers, call `render_circuit` with `verified: { ok: true, summary: "..." }`, and call `open_circuit({})` to refresh the side pane.
