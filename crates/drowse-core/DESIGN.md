# drowse-core: design

**Status: accepted (a9, 2026-12-14).** a9 took every recommendation, so each **[rec]** below is now decided; §8 records the answers to the open questions. Citations are `file:line` against drowse, drowse.ai and melatonin as of 2026-12-14 and drift as the stages land. §9 lists what changed after Gemini's second read.

**Progress.** Update this as stages land.

| Stage | State |
|---|---|
| 0 | landed: workspace, maturin build, CI, release matrix, wasm dist pipeline, root `package.json`; drowse.ai takes `@stdlogits/drowse` as a package (pinned to a commit until the next release tags one) |
| 1 | landed: the grammar (lexer, parser, fold, `format_expr`, `term_parts`, `referenced_selectors`), the IR with `Control` as data, layer selectors, unit refs and canonical names, the bare-atom ladder over a `SelectorIndex`, and the merge subset (`bake::merge_terms`) are drowse-core's; Python's `grammar.py`, `model/layers.py`, `naming.py`, `store/selectors.py` and `fit/bake.py` convert its tuples to the existing dataclasses, and the wasm build exports the same surface with a node test over `recipe_chips.json`. Python lost 1.8k lines and gained 0.3k (conversions and `_core.pyi`; the module docs and IR dataclasses stay), net −1.4k; Rust gained 6.0k: drowse-core 4.9k (0.7k grammar tests, a generated 0.16k `str.isprintable` table), the pyo3 binding 0.7k, the wasm binding 0.4k. drowse.ai has not switched yet |
| 2 | landed: the fit and metric math is drowse-core's `fit` module: drowse.ai's kernel carried as `fit::kernel`/`fit::linalg` under the libm discipline (`fit::math`, clippy `disallowed-methods`, no `mul_add`), and Python's whitener, subspace fits, RBF plan and GCV, domains, invert and neutral origin, σ-field and reduced covariances, topology, fold and `project_profile`, Procrustes, transfer and DLS filled in, with the geometry stage as `pipeline::fit_geometry`. f64 compute, f32 storage; the `f32::EPSILON` rank and fp32 poisedness policies kept; ceilings raise typed errors. `drowse._core` exposes it over rust-numpy (`Whitener`, `RbfPlan`, `Manifold` pyclasses and functions); `geometry/*` and `fit/{capture,node_stats,pipeline}` call it through `geometry/coreconv.py`, keeping the torch runtime and the dataclasses. A shadow mode compared old and new across the suite (1,988 calls; against an f64 old path everything agreed) and was deleted; a refit of the 20 bundled manifolds on SmolLM2-360M, Qwen3-0.6B and gemma-3-270m flipped no DLS roster, topology winner or GCV λ, so no policy bump. The wasm build exports the same surface over typed arrays plus fitting-wasm's kernel exports under their names; `fit::fixtures` hashes identically natively (macOS arm64, Linux x86_64) and in node, checked in CI. Python lost 2.9k lines and gained 1.1k (wrappers, `coreconv.py`, `_core.pyi`); Rust gained 15.4k: 7.9k carried from fitting-wasm (kernel, linalg, their golden tests, the wasm adapter), 4.9k new core, the pyo3 binding 1.8k, the wasm binding 0.8k. drowse.ai has not switched yet |
| 3 | landed: composition and lowering are drowse-core's `compose` (layer selection, affine manifold pushes, scope roles, `term_layers`, the per-group synthesis, gains and κ compensation, curved overlap and orthogonalization, unit lowering) ending in one `Program` with `frame` and `static_offsets`, and `reference` is its f64 executor; `tests/compose.rs` pins both §2.3 order tests at 1e-6. Python's `SteeringComposer` builds through `PlanBuilder` over `_core.Composer`; `steering/hooks.py` is the torch executor over the `Program` (`AffineOp`, `CurvedOp`, `UnitOp`, `SparseUnitOp`, the compiled offset path unchanged), and every driver (decode, engine, batch, token and node replay, joint logprobs) calls `begin_forward`/`reset`, replacing `TriggerContext`. A shadow mode ran old beside new over the whole suite (366 frames, 193 plans to 2.2e-6, 17 error messages; one artifact, a counted extra hook call) and was deleted; `tests/steering/test_program_conformance.py` runs torch against the reference on every domain. Overlap and missing-origin errors now raise at compose rather than install. Python lost 2.0k lines and gained 1.1k (the executor's ops built from program writes, `PlanBuilder`, wrappers, `_core.pyi`), net −0.9k, short of the −1.6k estimate because the hooks keep their torch half; tests gained 0.3k net (conformance, `tests/support/program.py`). Rust gained 4.8k: drowse-core 3.9k (0.9k tests), the pyo3 binding 0.9k; compose has no wasm surface yet (dist 1.01 → 1.02 MB). Perf on MPS: steered 99%, ablation 92%, unit ablation 99% of vanilla |
| 4 | landed: the read side is drowse-core's `reads`. `Program` gains `reads` (one `ReadOp` per gated probe, with the channels its gates consume) and `gate_sources` (each gate key's read and typed `Channel`), lowered in `compact`; the composer's gate refs come from them. A `ReadOp` is roster-free: which family serves a probe (geometry, lens, SAE, units) is settled at generation preflight against the attached instruments, and `ReadFamily::produces` rejects a channel the family never emits (`UnsupportedProbeChannelError`, now a core error kind). Gate-key parsing, the geometry probe's attach algebra (whitened factors, Cholesky, affine coordinate maps, bandwidths and the σ-field path, `label_scale`, τ, the log-volume bias, the inspector payload), its f64 host read (fraction, foot solve and cross-layer mean on every domain, membership, residual, nearest, assignment, depth statistics, gate values), the unit taps' reading scales, and the lens family's depth weights and whitener raise are core's; lens and SAE matrices never enter it, and a lens read hands core its rows. The torch read engines stay (the batched flat engine, the stacked curved read, device nearest/assignment for per-token gates); attach builds no device factors, so the Woodbury factors upload at a probe's first read. A shadow ran old beside new over the suite (1,263 calls: 235 attaches, 546 readings, the rest parse, validation, scales and lens weights) and, once it compared periodic coordinates in the embedding and the near-zero affine intercept on the scale of its map, matched except a symmetric off-tube query whose two foot solves tie and a fraction read at the exact neutral origin, then was deleted; `tests/readout/test_core_conformance.py` runs the torch readings and planned gate scalars against core's host read on eight domains plus flat rank 1 and 3 (agreement ~1e-6), and `tests/reads.rs` reads a fitted loop and a flat frame back node by node. Inspector PCA axes are now sign-oriented deterministically (LAPACK's SVD sign before). Python lost 0.8k lines and gained 0.25k, net −0.56k, short of −1.3k because the per-token scoring stays on device; tests gained 0.26k. Rust gained 2.9k: drowse-core 2.3k (0.4k integration tests), the pyo3 binding 0.6k; the wasm binding exposes no read surface yet. Before it, the wasm build dropped the fitting-wasm kernel exports drowse.ai no longer calls (wasm 1.05 → 0.92 MB, JS glue 131 → 60 KB). Perf on MPS: steered 98%, ablation 94%, unit ablation 98%, dashboard 63% of vanilla |
| 5a | landed: drowse-core's `melatonin` module emits a `Program` as melatonin's hook-program wire v1 as data (`Program::to_melatonin_wire(&MelatoninSites, &SparseDownRows) -> MelatoninWire`: the JSON, its `f32` buffers, each action's control and `control_actions`, `mask(frame)`, where each read lands, the state slots), and `curved_wgsl` (Gemini) packs a curved write for `wgsl/curved.wgsl`, one workgroup per row with its foot and warm flag in a state slot, validated by naga in `cargo test`. `ErrorKind::Unexecutable` (`UnexecutableProgramError`, 422) names what melatonin can't run: a sparse write behind a normed MLP output, a query-neuron tap, a curved write past the kernel's limits. `drowse/generation/melatonin.py` is the reference host loop over melatonin-py (frame → active mask → `forward_prepared` or `sample_next` → readback → the next forward's gate scores; a generation start resets the session and recreates the zeroed state slots), importing melatonin lazily. `tests/melatonin/` (marker `melatonin`, skipped without `melatonin_native`, deselected in CI) runs torch on CPU fp32 against melatonin-py on Metal over tiny qwen3 (`d = 32`), gemma3_text (the sandwich-norm head tap) and qwen3_moe checkpoints: recipe-shaped pushes, ablations, projections and windows, dense, sparse-unit and expert ablations and gated terms agree to ≤ 2e-6 relative in every layer's `resid_post` and the logits, with 32 greedy tokens exact teacher-forced and free-running, frames identical and gate scores within 1e-6; curved writes on an open curve match the f64 reference layer by layer to 4e-7 and torch end to end to 2e-4 (torch's fp32 curved op sits ~3e-5 off the reference per row; a periodic loop on a random model's residuals sits near its cut locus, where both executors leave f64 by ~1e-3 and the layers compound it, so it is not a parity case); a shut gated sparse write leaves a 512-token MoE prefill's pool peak where an unsteered prefill's is (5.54 MiB; forced active, 13.79 MiB: the dense `mlp.act` is 8 MiB). melatonin's asks 1–5 landed in its v0.2.0 (`Session::reset` drops state slots, so the host recreates them). Rust gained 1.6k (the emitter 0.7k and its tests 0.6k, the pyo3 binding 0.2k) beside the kernel's 0.7k Rust and 1.4k WGSL; Python gained 0.4k, tests 1.7k with the kernel's. The wasm binding has no program surface yet, so the wire's wasm export waits for 5b. Perf on MPS: steered 99%, ablation 93%, unit ablation 99%, dashboard 63% of vanilla (the torch hot path is untouched) |
| 5b.0 | landed: the wasm build carries the runtime surface drowse.ai will drive melatonin with, mirroring `drowse._core` in camelCase. `Composer(nLayers, means, whitener?)` takes `addPush` / `addAblate` / `addVector` / `addAblation` / `addManifold` / `addUnit` (required arguments positional, the rest an options object `{control, layers, onto, term}` that refuses unknown keys) and `finish`es into a `Program` (`controls`, `gateKeys`, `reads()`, `gateSources()`, `stateLens`, `layers()`, `frame(prefill, thinking, genStep, scores) → Uint8Array` over aligned or keyed scores, `melatoninDownNeeded`, `toMelatoninWire(sites, sparseDown?)`, `packCurved`); `MelatoninWire` gives `json`, `buffers` (`Float32Array[]`), `mask(frame)`, `reads()` and `state`; `GeometryProbe(name, manifold, whitener, topN?)` scores a gate from the host's `resid_post` rows, `UnitGate` from a unit tap's; `selectTermLayers`, `termLayers`, `resolveScopeRole`, `affineManifoldPush`, `triggerFires`, gate-key parsing, reading scales and the lens weights come along, and `Manifold.fromParts` builds a stored manifold. Whitener and manifold handles stay in wasm memory and can be passed any number of times (a hidden `__share` hands Rust a second handle on the same `Arc`, since wasm-bindgen moves a handle it takes by value). Unit-gate scoring moved into core (`reads::unit_gate`, bound as `_core.UnitGate`; the host loop's numpy scoring is gone). `tests/fixtures/melatonin_wire.json` pins the bindings to each other over nine programs (affine, ablation, dense and sparse units, gated, curved, gated curved, reads, empty) and eight refusals: the wasm build reproduces the Python binding's wire JSON and buffers byte for byte, the curved kernels, every frame and mask over 7 trigger states × 7 score sets (missing and NaN scores included), 12 probe-state gate-value rows, 9 unit-gate scores and the compose functions. Rust gained 1.8k (the wasm binding 1.6k, core 0.26k, pyo3 0.12k), Python lost 0.03k, tests gained 1.3k (plus the 8k-line fixture). The wasm grew 0.92 → 1.44 MB raw (349 → 508 KB gzipped; JS glue 60 → 95 KB): over the 450 KB the stage allowed, see §3's wasm size note. On melatonin v0.3 the wire declares its state slots (`state_slots`, so the host loop's reset no longer creates them), the curved action carries its tile count as a uniform (`curved.wgsl` takes v0.3's `HookContext` and loops `ceil(R/4)` tiles, not 32), the kernel warms only when `HOOK_FLAG_COLD` is clear, and the parity harness reads a curved layer's input as `resid_post` with `before_writes` rather than summing `resid_mid` and `mlp.out` (layer-local agreement with the f64 reference 3.6e-7; the live suite 38 of 38). The unit taps' read order is unchanged: torch's dense tap reads after its own ablation and its sparse tap before, and which melatonin should match is open |
| 5b, prompt | landed (decision 10): drowse-core's `prompt` renders a scene through a chat family's `TurnGrammar` into segments each runtime tokenizes (§3, Prompt rendering). Python's stitcher (`render_scene`, `render_scene_raw`, the `TurnGrammar` dataclasses, `validate_role`, `render_role_label`, `seat_stop_strings`) is gone; template autopsy and validation stay in Python and now build the core grammar, with its special tokens. Built-in grammars for gemma2, gemma3, qwen3, qwen3.5 and SmolLM2 serve drowse.ai (`builtinGrammar`, `renderPrompt`, `renderMarkers`). 186 golden prompts over ten tokenizers, generated from the Python renderer before the port, reproduce id for id; the 119 the core renders also tokenize segment by segment to the same ids, and autopsy derives each built-in. wasm 1.44 → 1.49 MB raw (+52 KB; 508 → 530 KB gzipped) |
| 5b, prompt shapes | landed: the shapes left on `apply_chat_template` render through the core too. A grammar now carries a later system turn's shape and the closed-render rewrite as data (`mid_system`, `closed_assistant_extra`, `closed_assistant_every_turn`), which autopsy recovers and proves against probe renders and validation byte-compares; `chat_grammar` resolves a tokenizer's grammar once for the session's renderer, fit capture and choice scoring, which take it (`decode.render_scene`). Goldens went to format 2 before the switch, generated from the template paths: 321 prompt cases, 81 capture rows and 45 scoring contexts over the ten tokenizers. 424 of 447 reproduce id for id; 23 change on purpose, each in the fixture's commit: refusals of a later system turn by Gemma's alternation check and of a scene with no user turn by Qwen 3.5 now render, as do a generation into the user seat after a system turn and Gemma 3's capture row and scoring context with a second system message (folded into it); a history turn's thinking beside a later system turn is refused on families without a think pair, as in any other scene, where the template dropped it; Qwen 3's continuation after a later system turn loses the empty think block the template put on the history's last assistant turn, as every other open render already did; a response containing `</think>` stays content rather than the template's parse of it. On the five built-in families every render is the core's except the flat path (197 of 202 prompt cases, 35 of 35 capture rows, 21 of 21 scoring contexts), each tokenizing segment by segment to the same ids. A Qwen3-0.6B capture and choice score on MPS are bitwise unchanged. Rust +0.35k, Python +0.24k. wasm 1,490,704 → 1,494,539 bytes raw (+3.8 KB; 530.8 → 532.1 KB gzipped) |
| 5b, contracts | landed: what drowse.ai's move onto melatonin needs from drowse. The hosted runtime contract (`webui/src/lib/runtime/contracts.ts`) describes melatonin: `RuntimeIdentity` is `{model, engine}`, the model part naming the weight format (`safetensors-f16` or `mlc-q4f32_1`, decision 7), a digest of the configuration, weight manifest and weights, the tokenizer, tokenizer config and chat template, and the hook-program wire; the engine part melatonin and drowse-core by version and wasm sha256. Packs, context profiles and saved sessions bind to `modelIdentitySha256`, so an engine release leaves them valid; the catalog carries one engine. The MLC library, hook and runtime ABIs and the capacity profile are gone, and `modelFiles.ts` gives each weight format's file layout (`tokenizer_config.json` required, since melatonin merges its added tokens). A `Program` serializes as versioned JSON (§2.1, As bytes). The unit anatomy reads GPT-2 (`Conv1D` projections through `proj_weight`); the live suite runs GPT-2 unit ablations and gates against melatonin at 7e-7. `gen_step` is documented as the index of the token a forward produces, which every driver already passed |
| 5b, capture identity | landed: a fit's capture identity is drowse-core's `capture` (`capture_render_sha256`, `capture_sha256`, `baseline_prompts_sha256`, `CAPTURE_VERSION` 4), bound for Python and as `captureRenderSha256`/`captureSha256`/`baselinePromptsSha256`/`captureVersion()` for the browser. Before it the two sides hashed the same inputs (each row's ids and last-content pool index, the node partition) differently: Python a JSON header naming the loaded model (id, torch class, config path, commit, fingerprint) followed by the node sizes and each row's `repr`; drowse.ai `JSON.stringify` of `{captureRenderSha256, captureVersion: 3, contextBindingSha256, runtimeIdentitySha256}` over its own JSON render, both under `capture_version` 3. Now the render digest is length-prefixed little-endian `u32`s and the capture digest binds it to the sidecar's `model_fingerprint` alone, so two runtimes agree on a capture exactly when they agree on the model and the rows; the torch class and path, which no other runtime could reproduce, and the browser's context binding, which its sidecar and pack bindings already carry, are out. `baseline_prompts_sha256` keeps Python's sorted-key ASCII JSON (unchanged; the browser's insertion-ordered UTF-8 `JSON.stringify` differed on template contexts). Version-3 fits Python wrote stay current: the registry, `FitInputs.accepts` and the preflight verify them in their old form, checked against 6.1.4's code on three tiny chat families. `tests/fixtures/capture_identity.json` pins both bindings (synthetic renders, every prompt-golden capture row per tokenizer, fingerprints, prompt lists, refusals), and the Python test recomputes each digest from the documented bytes with `hashlib`. Rust +0.5k (core 0.35k with tests, the bindings 0.16k), Python +0.1k, tests +0.5k. The `sha2` crate is the one new dependency. wasm 1,682,051 → 1,710,535 bytes raw (+28 KB; 596 → 607 KB gzipped); sha2's compact backend would save 7 KB of that |
| 5b, replay reducers | landed (decision 11): on-device WebGPU/WGSL replay reducers live in `drowse_core::replay` (`wgsl/replay_neuron.wgsl`, `wgsl/replay_head.wgsl`, `wgsl/replay_head_gram.wgsl`), exposed through `drowse._core` and `@stdlogits/drowse/core` (`packHeadGram`, `buildActivityWire`, `Program.toActivityWire`, `HeadGramKernel`, `ActivityWire`; JS API stable, §2.5 Replay reducers). Activity reductions run in-situ as melatonin `CustomWgsl` hooks (`Explicit` and `PerRow` dispatch) writing into one shared `"drowse.activity"` `StateBank` slot (zero `[T, d_ff]` readback; one host readback of ~1.5–2.5 MB on gemma3-1b); head write Grams (`MᵀM`) build once per layer via standalone `runCustomWgsl`. All 3 WGSL modules (5 entry points) pass `naga` validation with uniformity checks. `tests/fixtures/replay_reducers.json` pins PyO3 and WASM byte for byte across 5 wire plans, 4 head-gram configs, decoded results and 6 refusals. Live parity against native torch (`tests/melatonin/test_replay_reducers.py`) reproduces exact top-32 neuron and head identities and peak rows on `EleutherAI/pythia-70m` (values ≤ 2.5e-4 rel), `openai-community/gpt2` (≤ 4.8e-6), `google/gemma-3-270m` (≤ 6.1e-6), and `stdlogits/drowse-web-gemma3-1b` (`q4f32_1` vs `mlc_q4_torch`, ≤ 1.3e-5), plus exact top-16 steered/windowed/probe-gated replays against `DrowseSession.unit_activity` on `qwen3`, `gemma3_text` and steered `gpt2` (≤ 2e-5). wasm 1,682,051 → 1,753,846 bytes raw (+71.8 KB; 596.3 → 618.9 KB gzipped, +22.7 KB) |
| 5b, geometry read | landed: the wasm `GeometryProbe` `read`s a state whole, as `_core.GeometryProbe.read` does: `read(hidden, options?, warm?)` takes `{foot, distances, traces, subspace, nLayers}` (Python's keyword defaults, every flag but `subspace` on; an unknown key refused) and a previous read's `feet` to warm-start a curved foot solve, and returns the Python binding's keys (fraction, coords, residual, membership, distances, probabilities, `nearest` and `assignment` as `[label, value]` pairs, the per-layer maps keyed by layer, depth statistics, feet). drowse.ai builds its geometry measurement envelopes from it; before, the wasm probe only scored gates (`gateValue`). `tests/fixtures/melatonin_wire.json` gains `probe_reads`, each probe state read cold with the depth axis and subspace, warm-started from the previous state's feet, and bare; the wasm build reproduces the Python binding's readings exactly. Off the curve the foot solve is ill-conditioned: on gemma3-1b's months ring at relative residual ~0.96, core's cold solve and native's warm-started torch `Monitor` land up to ~2.8 months apart with residuals within 0.019, core's cold solve the lower on 13 of 24 tokens to the Monitor's 6, so the two live readers agree on fraction, distances and assignment but not on coordinates there (open: one solver). wasm 1,782,262 → 1,807,564 bytes raw (+25 KB; 631.1 → 636.5 KB gzipped) |
| 5b | in progress: drowse.ai's runtime on melatonin, on drowse.ai branch `melatonin-runtime` (draft PR stdlogits/drowse.ai#7), merged as one hard switch at release (decision 8) |

## 0. In one paragraph

drowse-core is a pure Rust crate in the drowse repo. It owns the steering grammar and IR, resolution, composition, lowering to one backend-neutral `Program`, per-forward control evaluation, the read-side host algebra, and all fit and metric math. It depends on no pyo3, wasm-bindgen, wgpu or melatonin. Two thin crates bind it: `drowse._core` in the PyPI wheel, and a committed wasm `dist/` that drowse.ai takes as the git-tag package `https://codeload.github.com/stdlogits/drowse/tar.gz/refs/tags/vX.Y.Z` (how it takes Ledger), never a submodule. Python executes a `Program` with torch hooks. The browser executes it on melatonin, addressed only through melatonin's hook-program wire format and the WGSL drowse-core ships. Per-token device math exists twice, as torch and WGSL, and a Rust f64 reference checks both.

## 1. Scope

### 1.1 What moves into Rust

| Python today | lines | moves | stays |
|---|---|---|---|
| `steering/grammar.py` | 1863 | lexer, parser, fold, `format_expr`, `term_parts`, `referenced_selectors`, the tree `fit/bake.py` walks | ~200-line conversion to the frozen dataclasses |
| `steering/terms.py`, `triggers.py` | 394 | IR; `Trigger.active` becomes `Program::frame` | the public dataclasses |
| `model/layers.py`, `naming.py` | 386 | layer selectors, unit refs, canonical names | re-exports |
| `store/selectors.py` | ~200 of 501 | the bare-atom ladder over a passed `SelectorIndex` | the folder walk |
| `steering/composer.py` | ~550 of 1118 | `compose`, `select_term_layers`, `affine_manifold_push`, `resolve_scope_role`, `term_layers` | scopes, stack, locks, events, plan cache, loading |
| `steering/hooks.py` | ~600 of 1342 | gains, shares, `_orthogonalize_affine_against` (:167), `_lower_affine_subspaces` (:239), `SteeringPlan.lower` (:939), `static_offsets` (:1027), unit lowering | the executor (§2.4) |
| `geometry/inject.py` | ~500 of 927 | `_ortho_frame` (:36), `synthesize_subspace` (:228) | torch `subspace_inject` (:700) |
| `geometry/` fit and metric modules | 5452 | all fit and metric math, domain specs | ~900 lines of torch runtime (`eval_rbf*`, `_gn_step`, domain methods, `sigma_at`) |
| `fit/pipeline.py` | ~700 of 1648 | the geometry stage (:397–740, :1272–1648) | capture, identity, publish, corpus |
| `compute_dls_axes`, `fit/node_stats.py` | ~250 | DLS, streamed reduced covariance | capture forwards |
| `monitor_attach.py`, host half of `monitor.py` | ~1300 of 2490 | attach algebra, bandwidths, `label_scale`, τ, log-volume bias, nearest, assignment, gate scoring | torch read engines |

About 10.7k Python lines move; ~1.5k lines of shims and the rewritten executor replace them.

### 1.2 What stays in Python

- **torch execution** (hooks, decode loop, sampler, compile routing). Hooks may not sync the host, so per-token math runs where the residual lives.
- **Model loading, HF I/O, tokenizers, chat-template autopsy, the thinking state machine.** Host- and library-bound. Prompt stitching moved to core (decision 10, §3).
- **Store file I/O.** Schema validation is a later candidate, since drowse.ai mirrors it (`drowseArchive.ts`).
- **Lens, SAE and unit instruments.** Their compute is torch; core receives typed rows (§3).

### 1.3 What it replaces in drowse.ai

| drowse.ai file | lines | stage |
|---|---|---|
| `runtime/steeringExpression.ts` | 1496 | 1 (a ~150-line wasm wrapper) |
| `browser-runtime/fitting-wasm` | 7632 | 2; the code moves into core, the crate is deleted |
| fitting coordinator geometry stage, `mahalanobis.ts`, `neutralWhitener.ts`, `monopolar.ts`, kernel adapter | ~2000 | 2 |
| `browserCorePack.ts` compiler and math | ~3500 of 4651 | 5b |
| `structuredHookProgram.ts`, `structuredHookProfile.ts` | 4838 | 5b |
| geometry host half | ~1000 | 5b |

With melatonin, 5b also retires the forks (~31k lines), `HOOK_ABI.md` and `webLlm*.ts` (6208 lines).

### 1.4 Layout [rec]

```
drowse/
  Cargo.toml                 [workspace]; publish = false
  rust-toolchain.toml        1.95.0
  package.json               @stdlogits/drowse, git-tag npm package (§6)
  crates/drowse-core/        grammar ir resolve compose lower program controls reads
                             fit/ metric domain reference melatonin_wire; wgsl/curved.wgsl
  crates/drowse-core-py/     pyo3 + numpy -> drowse/_core.abi3.so
  crates/drowse-core-wasm/   wasm-bindgen; dist/ committed
  drowse/  webui/            as today; drowse/_core.pyi stub
```

## 2. The program

### 2.1 Types

A `Program` is fully lowered: arrays and indices, no artifact references, no model weights. Gains, κ compensation, orthogonalization and shares are folded in.

```rust
pub struct Program {
    pub format: u32,                       // executors refuse other formats
    pub shape: ModelShape,                 // n_layers, d_model, unit widths
    pub controls: Vec<Control>,            // ControlId(0) = Always
    pub gate_keys: Vec<String>,            // GateId -> scalar key
    pub layers: BTreeMap<u32, LayerOps>,   // { residual: Vec<ResidualWrite>, units: Vec<UnitWrite> }
    pub state: Vec<StateDecl>,
    pub reads: Vec<ReadOp>,                // stage 4: { probe, channels }, one per gated probe
    pub gate_sources: Vec<GateSource>,     // stage 4: { read, channel }, parallel to gate_keys
}
pub struct WriteRows(Mat);  pub struct ReadRows(Mat);   // typed: never write along a read row
pub struct Frame { mean: Vec<f32>, basis: WriteRows, read: ReadRows }   // read·basisᵀ = I

pub enum ResidualWrite {                  // resid_post
    Curved { control, frame: Frame, surface: Surface, domain: Domain, target, origin,
             along: f32, onto: f32, norm_cap: f32 /*3*/, damping: f32,
             foot: StateId, cold_steps: u8 /*4*/, warm_steps: u8 /*1*/ },
    Affine { control, push: Option<Vec<f32>>,                    // c = eff_along·target@B
             ablate: Option<Ablate { read: ReadRows, write: WriteRows,
                                     scale: Vec<f32> /*eff_along·κ*/, mean_proj: Vec<f32> }> },
}
pub enum UnitWrite {                       // mlp.act or attn.z
    Dense  { control, site: UnitSite, units: Vec<u32>, keep: Vec<f32>,
             shift: Mat /*[n, unit_width]*/, from_position: u32 /*1*/ },
    Sparse { control, neurons: Vec<(u32, f32 /*keep*/, f32 /*bias coef*/)>,
             experts: Vec<(u32, f32 /*keep*/, Vec<f32> /*bias [D]*/)>, from_position: u32 },
}
pub struct Control { prompt, generated, thinking, response: bool,
                     first_n, after_n: Option<u32>, gate: Option<(GateId, Cmp, f32)> }
pub struct StateDecl { id: StateId, len: usize, init: ColdFromOrigin,
                       reset: PerGeneration, carry: LastRow }
```

**Surface** holds `node_params`, `rbf_weights`, `poly_coeffs`, `coord_offset`, `coord_scale` and an optional σ pair, at dynamic sizes (no 671-float record). **Domain** is box/custom (periodic axes), sphere, Klein or projective. **Reads** (stage 4) cover scalar probes, geometry probes, unit taps and last-row residual capture by purpose (lens, SAE, S-lens). Each `GateSource` says how its scalar comes out of the readback. As landed, a `ReadOp` names the probe and the channels its gates consume; the family that serves it is bound at generation preflight, since a program is composed without the instrument rosters.

**Unit writes.** Dense groups apply in registration order and see each other's edits. A sparse unit's write acts where the model computes it [changed, 2026-12-14]: a neuron's `keep` scales its activation inside its expert, an expert's `keep` scales the output its neurons (as written) make, and each unit's bias, its mean contribution, adds to the MLP's output. An expert ablated with one of its own neurons therefore scales the neuron's edit too (`keep_e·(keep_n − 1)·a_n`), and a layer's groups under different controls compose the same way when both fire: keeps multiply, biases add. melatonin runs exactly this (its `mlp.act` keeps sync into the expert slots before `mlp.expert_norm` rescales them, and the biases are one `add` on `mlp.out`); torch used to add each group's correction from the unablated activations, which took a neuron's activation out again from an expert already scaled down (0.38 relative in the residual on the parity MoE), and now does the same (`SparseUnitOp`, `SparseUnitOp.merged`). The bias stays outside the expert: an unrouted expert has no slot for melatonin to write, so nesting it would need a write melatonin can't make. The cost is that fully ablating an expert and one of its neurons adds the neuron's mean contribution beside the expert's mean, which already holds it.

**Sparse carries no write rows [rec, changed].** `SparseUnitOp` reads `mlp.down` itself (hooks.py:544), so the program needs only `(index, keep, bias coef)` per neuron. The bias part is a constant per group, `Σᵢ biasᵢ·downᵢ + Σₑ biasₑ`. `to_melatonin_wire` takes the down columns as an argument (the browser has `neuron_weights`) and emits it as one `[D]` vector.

**As bytes [landed, 5b].** `Program::to_json` writes a program as one compact JSON object and `Program::from_json` reads it back to an equal program (`program_json`; `Program.to_json`/`Program.from_json` in Python, `toJson`/`Program.fromJson` in the browser). drowse.ai's parity harness records the program it ran this way rather than replaying the composer's calls. The text is versioned (`"program_json": 1` beside `"format"`, refused otherwise) and byte-stable: fixed key order, layers ascending, every `f32` array a base64 string of its little-endian bytes, every scalar the exact `f64` it widens to (serde_json's `float_roundtrip` reads it back exactly), the domain as `manifold.json`'s union. The reader refuses unknown and missing keys and checks what composition guarantees (every control, state slot, read and layer index in range; every array the width its model, frame and domain give it), so a decoded program executes as safely as a composed one. `tests/fixtures/program_json.json` pins the text of `melatonin_wire.json`'s nine programs and thirteen refusals for both bindings, and a decoded program emits the pinned wire.

### 2.2 Controls, gates and state

- **[rec] One host evaluation per forward:** `Program::frame(&TriggerState{prefill, thinking, gen_step, gates: &[f32]}) -> ControlFrame`. NaN means a missing score, so the gate is inactive (all comparisons false, as `score is None` today). This writes `Trigger.active` (triggers.py:117) and `evaluateStructuredHookControls` (structuredHookProgram.ts:619) once, including phase windows, `first:N`/`after:N`, the one-forward lag, "no gate fires in prefill" (triggers.py:132–139) and `steering_active_in_prefill` (composer.py:808).
- **[rec] Gates stay on the host.** Both runtimes sync once per token to sample, so a host frame costs nothing, and every Python driver already scores after a forward for the next (decode.py:945, replay.py:298). melatonin's planned `ProbeToState`/`GatedAdd` (DESIGN.md §2.6) become unnecessary; a per-action mask replaces them. Gemini agreed.
- **State.** Only curved feet persist: one `StateDecl` per curved op, `n + 1` floats (foot, warm flag). From hooks.py:1122–1145: a forward with more than one row is cold, every row seeding from `origin` for 4 GN steps (a second prefill chunk too); a one-row warm forward takes 1 step from the carried foot; the last row's foot carries; feet reset each generation. KV state belongs to the executor.
- **Position spans** (browser only) are not in the program. A replay driver that needs a span boundary splits the forward there.

### 2.3 Order: curved, then affine, then reads [rec]

Python lowers and runs curved groups before affine ones (hooks.py:939–1021, :1102–1120). drowse.ai runs affine first (structuredHookProgram.ts:742). Python is right.

**Where the orders differ.** `_orthogonalize_affine_against` (hooks.py:194–197) sets `B_a = B − (B·P_cᵀ)·B_c` and `P_a = P − (B·P_cᵀ)·P_c`, with `P_c·B_cᵀ = I`. Then `P_c·B_aᵀ = 0` always: the curved read never sees the affine write. But `P_a·B_cᵀ = P·B_cᵀ − B·P_cᵀ`, which is zero only when both frames share one symmetric whitener. A manifold baked under another neutral baseline, or a Euclidean frame in tests, breaks it, and the affine read then sees the curved write. So the orders differ whenever the curved soft cap `h' = (h + δB)·min(1, 3‖h‖/‖h + δB‖)` binds (inject.py:916–917, full-width), and whenever the whiteners differ.

**Why curved-first:**

1. **The cap's purpose.** It guards the curved term's own RBF extrapolation. Curved-first measures it against the model's residual and leaves the push unshrunk; `AffineOp` is uncapped by design (hooks.py:301).
2. **`!` stays exact, unconditionally.** The ablation reads `(h − μ)·P_a` after every residual write, so an ablated axis lands at `μP_aᵀ` under a binding cap (affine-first gives `cap·μP_aᵀ`) and under mismatched whiteners (it also removes the curved write's leak). `!` means "this direction ends at the neutral mean", whatever wrote into it.

Under a shared whitener and an unbound cap the orders agree, which is why parity never caught it. A unit read comes before the writes on its site and a residual read after them (§2.4, §2.5; §8 decision 12). Stage 3 pins two tests, a binding cap with a co-layer push and curved and affine under different whiteners, both asserting the `!` axis lands at `μP_aᵀ` to 1e-6.

### 2.4 Torch executor

`hooks.py` keeps `AffineOp`, `UnitOp`, `SparseUnitOp`, the hook classes, `SteeringManager` and the compiled offset hooks (~700 lines), built from a `Program`. Ops come from program rows through `torch.from_numpy` and one upload. Hooks read `frame[cid]`, a list index; no Rust call runs inside a hook. `ControlId(0)` keeps the static path and `program.static_offsets()` the compiled `add_` path. Curved ops run the existing torch kernel with feet indexed by `StateId`. `sink_column` stays executor state; it is how `from_position: 1` is honored.

**Read order [landed, decision 12].** A unit tap reads its site before that forward's writes there: a gate describes the model's state, not the echo of our own intervention, and reading after the writes, with the one-forward lag, let a gate on a unit its own term ablates switch itself off. The coordinate and head reads (`units/capture.py`) are forward pre-hooks registered with `prepend=True`, so they copy the projection's input before a `UnitHook` rewrites it in place; a sparse unit is recomputed from the experts' input, before the correction. Writes at earlier sites reach a read: an expert's read applies the keeps its neurons' active ablations give them this forward (`SteeringManager.expert_neuron_keep`), since its output is computed from them, and a head's sandwich-norm scale is the norm of the output row the projection makes from the written input. The node replay's unit activity reads the same way, so a trace matches the live reading. The residual capture (`readout/capture_buffer.py`) reads `resid_post` after the layer's writes, for the reason in §2.5.

**[rec, changed] One frame-sync point.** Three places write `TriggerContext` fields today: decode.py (:884–893, :945, :1257), replay.py's `drive_segments` (:272–276, reset at :300), which node_replay.py also uses, and joint_logprobs.py (:422, :443, :474). Unsegmented forwards (replay.py:257–261) run on the rest state. Once the frame is computed rather than read live, a driver that sets a field and doesn't recompute gets a stale frame silently. So the manager makes the context private and exposes:

- `begin_forward(prefill, thinking, gen_step, sink_column, scores)`: computes and stores the frame and `sink_column`. Every driver calls it before every steered forward.
- `reset()`: restores the rest state (`sink_column = 0`, no scores), recomputes the rest frame, zeroes the feet. It runs at generation start, after every driver loop, and on program install.

### 2.5 melatonin executor

Sites: `blocks.{L}.resid_post`, `mlp.act`, `attn.z`, `mlp.{out,expert_norm}`, and `attn.proj` for reads. melatonin runs actions in registration order, which gives §2.3.

| Program op | melatonin |
|---|---|
| affine push | `Add{c}` |
| affine ablation | `ProjectOut{read=diag(s)·P, write=B}` **then** `Add{c + (s⊙mean_proj)·B}`; ProjectOut reads the pre-push residual |
| curved | `curved.wgsl` via `CustomWgsl`: packed params, `state_slot` as the foot |
| dense unit blend | `ScaleShiftUnits{keep, shift}` on `mlp.act`/`attn.z`, `FromAbsolute(1)` |
| sparse unit or expert | `ScaleShiftUnits{keep}` on `mlp.act`/`mlp.expert_norm`, plus `Add{Σ biasₙ·downₙ + Σ biasₑ}` on `mlp.out`, all `FromAbsolute(1)`; the down columns come from the host |
| unit taps | `ReadUnits` at `Last` with `before_writes` (melatonin's pre-write pass at the site; the action id still follows the writes, so the mask's ids don't shift); head norm `sqrt(zᵀG_h z)·r_ao` on the host, which on sandwich-norm models needs `attn.proj` at `Last` (decoder.rs:582–589, HOOK_ABI.md:238–240), read after the writes on `attn.z` as torch's output norm is |
| residual capture, geometry read | `Read`/`CacheToGpu` at `Last`, after the writes; lens/SAE through melatonin; **[rec]** geometry on the host in core from the `[L, d]` readback (≤ ~0.8 MB/token), WGSL later if a profile asks |
| controls | the per-forward active mask (`set_active(wire.mask(frame))`) |

**curved.wgsl**, one workgroup per row: cooperative reductions for `q = h·Pᵀ − mp`, `‖h‖²`, `h·Bᵀ` over `ceil(R/4)` tiles (the action's uniform `u0`, so the barriers stay in uniform control flow); one thread solves the foot (GN/LM, cold 4 steps when `seq_len > 1`, the warm flag is clear or melatonin's `HOOK_FLAG_COLD` says the forward starts a sequence, else warm 1; intrinsic Householder tangent frame and exp-map retraction on `Sⁿ`; domain translate; RBF jets; principal-angle transport, closed form for n ≤ 2, Jacobi SVD for n = 3–4; σ onto; the cap via a precomputed `B Bᵀ`); a cooperative write; the last row stores its foot. Klein and projective domains are handled in the same kernel.

**[changed] Dispatch must be per row.** With `workgroups: None`, melatonin dispatches `dispatch_2d(numel, 256)` (hook_ops.rs:1367): fewer groups than rows whenever `d < 256` (d = 64, 16 rows: 4 groups), so rows drop silently, and the grid goes 2D past 65535. My draft said extra groups exit; that was wrong. Ask 4 fixes it; until then `curved.wgsl` grid-strides over rows from a flattened group id.

**melatonin asks** (1–5 landed in melatonin v0.2.0; stage 5a uses them):

1. **Blocking: a per-forward active mask** on `PreparedHookProgram` (`set_active(mask)`, no re-prepare; params freeze at hook_ops.rs:145–302). It must also gate `has_site`/`has_write` (hook_ops.rs:398–408). `has_site` ignores phase today, and decoder.rs:1162–1195 materializes the dense MoE `mlp.act` `[B, T, E·I + I_sh]` whenever the site is hooked. For 128 experts of width 768 that is 384 KiB per token, 192 MiB at T = 512, past WebGPU's 128 MiB binding limit. An inactive gated term must not pay it.
2. **Blocking (or a 10-line fallback): sparse `ScaleShiftUnits{indices, scale, shift, unit_width}`**, shaped like `SetUnits`. A full-width version would carry the same MoE width.
3. **Blocking: a versioned wire format in melatonin-core.** The JSON-plus-`buf_idx` schema lives only in melatonin-wasm (lib.rs:206–330); melatonin-py has its own builder.
4. **Blocking for curved: `Workgroups::PerRow`** for `CustomWgsl`, flattened over a 2D grid when needed.
5. **`Session::reset` clears the StateBank** (cache.rs:179–187 leaves it); until then the host zeroes feet. In-place `zero_state` would help, since `set_f32` reallocates. (v0.3 goes further: the wire declares `state_slots`, which melatonin allocates zeroed and zeroes in place on reset, so the host keeps no state; v0.3 also gives `custom_wgsl` uniforms, the cold hint and `before_writes` reads, all used from 5b.0.)
6. Nice to have: resolved position lists for custom kernels (`Indices` collapse to a range, hook_ops.rs:1312–1317).

**Read order and sparse nesting [landed, decision 12].** The two places 5a found the executors apart now agree. Every unit tap reads before the writes on its site in both (§2.4): a gate on a unit its own term ablates reads the unit as the model made it, dense or sparse. An expert's read follows its neurons' writes in both, since `mlp.act` is an earlier site than `mlp.expert_norm` (5a's 0.0972 against 0.0919 was this: torch's expert tap ignored the neuron's ablation, not a before/after question at the expert's own site). And an expert ablated with its own neuron compounds in both (§2.1). The parity suite runs each: self-gated dense ablations on qwen3 and gemma3 (a sandwich-norm head), a gate on an expert its layer ablates beside one of its neurons, and an expert with its own neuron under one control and under two.

Residual reads stay after the writes on `resid_post`, in both executors. On torch one capture serves a residual probe's gates, its displayed readings (the gate callback reads the step sink's row), aggregates, persisted rows, replays and `return_hidden`. Moving the gates alone would score a forward twice and show readings their gates disagree with; moving the capture would change what the monitor shows at a steered layer (a one-layer push read at its own layer would show nothing on that token) and what `return_hidden` returns. Neither is decision 12's. And the rule cures less there: a multi-layer term's earlier layers reach the probe through the stream, which the rule counts as legitimate, so most of the echo stays. Moving them is `prepend=True` on the capture hooks (transient, batch, persistent, the token replay's) plus `before_writes` on the wire's `resid_post` reads.

**[rec] drowse-core never links melatonin.** It emits the wire format as data: `program.to_melatonin_wire(&MelatoninSites, &SparseDownRows) -> (json, Vec<Vec<f32>>)`, plus action ids per `ControlId`. melatonin is MIT now, so licensing no longer argues either way. What remains: the PyPI wheel never compiles wgpu; drowse is public and melatonin private, so drowse's CI couldn't build a linked dist; melatonin fixes reach drowse.ai without a drowse release; and the parity harness drives melatonin-py with the same output. The cost is a versioned contract and ~300 lines of TS host loop: `frame` → `set_active`, `forward_prepared_with_session`, readback → `core.score`, `sample_next`.

#### Replay reducers [landed, decision 11; JS API stable]

Replay activity (`session.unit_activity`: per-layer neuron and head peaks/rows/ranks, requested per-token traces, optional population snapshot) runs on-device through melatonin's WebGPU executor without reading `[T, d_ff]` back to the host (~1.5 GB on gemma3-1b at `T = 2048`). The reducer contracts below are **stable** for `drowse.ai`'s `melatonin-runtime` integration.

**Why `CustomWgsl` hooks + `StateBank` for activity, standalone `runCustomWgsl` for head Grams, and built-in reads for anatomy and patterns:**

1. **Activity uses `CustomWgsl` hook actions + one `"drowse.activity"` `StateBank` slot.** Melatonin's standalone `runCustomWgsl` operates on host `&[f32]` slices (uploading and reading back per call), so running activity reduction through it would still require reading `[T, d_ff]` to CPU. Emitting `CustomWgsl` actions in the hook-program wire v1 runs directly on the GPU site buffers (`blocks.{L}.mlp.act`, `blocks.{L}.attn.z`, and `blocks.{L}.attn.proj` on sandwich-norm layers) as each layer executes, accumulating into one persistent `StateBank` slot `"drowse.activity"` across arbitrarily many chunks or steered segments. Replay ends with one `session.getState("drowse.activity")` readback (~1.5–2.5 MB on gemma3-1b).
2. **Pre-write read order (decision 12).** Replay reducer actions are emitted *before* steering actions in the wire (and never write `site_data`), so at `mlp.act` and `attn.z` they read the pre-write activations while steering writes (`ScaleShiftUnits`, `Add`, `ProjectOut`, `Curved`) apply immediately after. On sandwich-norm layers (Gemma 2 / Gemma 3), `head_norms` reads pre-write `attn.z`, then `head_sandwich_scale` runs on `attn.proj` (the post-`o_proj` output computed from the written `attn.z`), matching torch's `node_replay.py` and `units/capture.py` exactly.
3. **Head write Grams use standalone `runCustomWgsl` (`packHeadGram`).** `model.headWeights(L, 0..H).o` is already on the host (`[H·hd, D]`, ~8 MB per layer on gemma3-1b), and computing `G_h = M_hᵀ M_h` once per layer when a model loads is a tiled `[16, 16, 1]` GPU matmul instead of seconds of single-threaded WASM.
4. **Anatomy and attention patterns need no custom kernels.**
   - *Anatomy* (up to 8 sites × `L` at one absolute position `p`): melatonin's built-in `Read` with `positions: { kind: "absolute", indices: [p] }` reads ~1.5 MB total on gemma3-1b. (Note: `pythia-70m` / GPT-NeoX uses parallel residuals and has no `blocks.{L}.resid_mid` site; check `model.info().sites`.)
   - *Attention patterns* (`attnRows` at position `p`): do **not** call `model.read_attn_rows` on long prompts — it materializes `[1, H, T_q, T_k]` (~512 MB at `T_q = 2048, H = 32`, past WebGPU buffer limits) and runs unsteered. Instead, prefill `[0..p]` without hooking `attn.pattern`, then run a 1-token forward `[p]` with `Read` on `blocks.{L}.attn.pattern` for only the requested layers (`[1, H, 1, p + 1]`, a few KB per layer, and works identically for steered replays).

**Fixed `@group(0)` CustomHook ABI** (all three WGSL modules, five entry points; validated by `naga` with `ValidationFlags::all()`):
- `@binding(0) var<storage, read_write> site_data: array<f32>` (read-only by convention in all replay kernels; never modified)
- `@binding(1) var<uniform> ctx: HookContext` (melatonin v0.3+ header + `u0..u7: u32`)
- `@binding(2) var<storage, read> params: array<f32>`
- `@binding(3) var<storage, read_write> state: array<f32>`
- `@binding(4) var<storage, read> positions: array<u32>`

**Shaders, dispatch, uniforms and parameter layouts:**

| Module & entry | Site / runner | Dispatch & wg | Uniforms (`u0..u7`) | `params` (`f32[]`) |
|---|---|---|---|---|
| `replay_head_gram.wgsl::main` | standalone `runCustomWgsl`; `site_data = o [H·hd, D]`, `state = G [H, hd, hd]` | `Explicit([ceil(hd/16), ceil(hd/16), H])`, `[16,16,1]` | `u0=H`, `u1=hd`, `u2=D`, `u3=flags` (`bit0=has_gamma`, `bit1=centred`), `u4=ceil(D/16)` | `gamma[D]` if `has_gamma` else `[0.0]` |
| `replay_neuron.wgsl::main` | hook `blocks.{L}.mlp.act` | `Explicit([ceil(d_ff/256), 1, 1])`, `[256,1,1]` | `u0=d_ff`, `u1=rowCount`, `u2=peak_off`, `u3=traces_off`, `u4=pop_off` (`0xFFFFFFFF` none), `u5=pop_row`, `u6=n_spans`, `u7=n_layer_traces` | `spans[3·S]`, `layer_traces[2·K]`, `scale_plus[d_ff]`, `scale_minus[d_ff]` |
| `replay_head.wgsl::head_norms` | hook `blocks.{L}.attn.z` | `PerRow`, `[128,1,1]` | `u0=H`, `u1=hd` (`≤ 512`), `u2=scratch_off`, `u3=n_spans`, `u4=apply_scale` (`1` non-sandwich, `0` sandwich) | `spans[3·S]`, `head_scale[H]`, `head_grams[H·hd·hd]` |
| `replay_head.wgsl::head_sandwich_scale` | hook `blocks.{L}.attn.proj` (sandwich only) | `PerRow`, `[128,1,1]` | `u0=H`, `u1=scratch_off`, `u2=n_spans` | `eps`, `spans[3·S]`, `head_scale[H]` |
| `replay_head.wgsl::head_peak_reduce` | hook `attn.z` (non-sandwich) or `attn.proj` (sandwich) | `Explicit([ceil(H/64), 1, 1])`, `[64,1,1]` | `u0=H`, `u1=rowCount`, `u2=peak_off`, `u3=traces_off`, `u4=pop_off`, `u5=pop_row`, `u6=scratch_off`, `u7=(n_spans & 0xFFFF) \| (n_layer_traces << 16)` | `spans[3·S]`, `layer_traces[2·K]` |

**Semantics & state-slot layout (`"drowse.activity"`, `f32[stateLen]`):**
- Spans are triples `(firstRow, rows, firstPosition)` mapping node rows `[firstRow, firstRow + rows)` to absolute forward positions `[firstPosition, firstPosition + rows)`. Any absolute position `< 1` (attention sink `0` or unproduced `-1`) is skipped by the kernels, leaving traces zero and excluding sink-only units from `top`. Reading scales are clamped to `≥ UNIT_SCALE_FLOOR` (`1e-6`) at pack time; `head_dim > REPLAY_MAX_HEAD_DIM` (`512`) is refused with `UnexecutableProgramError`.
- Peaks store `(peak_val, peak_row_p1)` per unit where `peak_row_p1 = 0.0` means never seen (so melatonin's zero-initialized `StateBank` is the exact empty state, and a legitimate `0.0` peak still records `peak_row_p1 = row + 1 ≥ 1.0` and ranks). Updates use strict `>` (`abs(val) > best_rk`) while walking forward positions in ascending order so the first winning row wins deterministically within and across chunks/segments.
- Contiguous regions inside `"drowse.activity"`:
  1. Per-layer neuron peaks: for each layer `L`, `peak_val[d_ff]` followed by `peak_row_p1[d_ff]`.
  2. Per-layer head peaks: for each layer `L`, `peak_val[H]` followed by `peak_row_p1[H]`.
  3. Traces table: `[n_traces, rowCount]` row-major.
  4. Optional population snapshot (when `populationRow != null`): for each requested layer in `populationLayers` (all layers when omitted), `neurons[d_ff]` then `heads[H]`.
  5. Shared head scratch: `[rowCount, max_H]`, reused sequentially across layers (32 KB on gemma3-1b at `rowCount = 2048`).

**JS/WASM (`@stdlogits/drowse/core`) and Python (`drowse._core`) API:**

- `packHeadGram(nHeads, headDim, dModel, { gamma?, centred? }?) -> HeadGramKernel` (`pack_head_gram` in Python): returns `{ source, entryPoint, params, uniforms, workgroups, stateLen }`. Pass `centred: model.normWeights("blocks.0.ln1").kind === "layer_norm"` (true on GPT-2 and Pythia; false on RMSNorm models like Gemma 3 / Qwen 3) and `gamma: model.normWeights(\`blocks.${L}.post_attn_norm\`).weight` when sandwich-normed. Call melatonin's `runCustomWgsl` with `siteData = model.headWeights(L, [0..H]).o`, `params = kernel.params`, `state = new Float32Array(kernel.stateLen)`, `uniforms = kernel.uniforms`, `workgroups = kernel.workgroups` once per layer per loaded model.
- `buildActivityWire(plan: ActivityPlan) -> ActivityWire` (`build_activity_wire` in Python): unsteered replay wire. `ActivityPlan` takes `{ layers: ActivityLayer[], rowCount, spans: ActivitySpan[], traces?, populationRow?, populationLayers? }`; each `ActivityLayer` takes `{ dFf, nHeads, headDim, attnOutNormEps?, neuronScalePlus, neuronScaleMinus, headScale, headGrams }`.
- `program.toActivityWire(plan, sites, sparseDown?) -> ActivityWire` (`program.to_activity_wire(...)` in Python): composes replay reducers (pre-write) with a steering `Program`'s writes and gate reads into one wire and one `state_slots` declaration.
- `ActivityWire`: `{ json, buffers, stateSlot ("drowse.activity"), stateLen, replayActions, numActions, controlActions, reads(), state }`, plus:
  - `mask(frame?) -> Uint8Array` (`list[bool]` in Python): replay reducer actions (`[0..replayActions)`) and gate reads stay `1` unconditionally; steering write actions follow `frame` (pass `new Uint8Array(program.controls.length)` for an out-of-span silent frame).
  - `decode(state, top = 32) -> ActivityResult`: returns `{ top: ActivityPeak[], traces: Float32Array[], population: { raw_index, layers: { layer, neurons, heads }[] } | null }`. `top` contains up to `top` neurons followed by up to `top` heads sorted by `(-rank, layer, index)`, matching `drowse.loom.node_replay.unit_activity`.
- Constants exported on `constants()`: `ACTIVITY_STATE_SLOT = "drowse.activity"`, `REPLAY_MAX_HEAD_DIM = 512`.
- **Browser `Session` lifetime rule:** melatonin's `StateBank::ensure_declared` checks exact `state_len` equality on `"drowse.activity"`. When reusing a `Session` across replays whose `stateLen` differs (different `rowCount`, traces, or population), either create a fresh `Session` per replay or call `session.clearState()` before running the new `PreparedHookProgram`; reusing the same wire only needs `session.reset()`.

**Verified parity and tolerances (`tests/melatonin/test_replay_reducers.py`):**

| Model / case | Head Grams max rel | Traces max rel | Population max rel | Top-K exact (id + row) | Peak values max rel |
|---|---|---|---|---|---|
| `EleutherAI/pythia-70m` (LayerNorm, parallel resid, 2-chunk) | `7.47e-8` | `2.45e-4` | `1.28e-4` | 32/32 neurons, 32/32 heads | `1.40e-4` |
| `openai-community/gpt2` (Conv1D, LayerNorm, 2-chunk) | `1.55e-7` | `4.82e-6` | `3.88e-6` | 32/32 neurons, 32/32 heads | `3.67e-6` |
| `google/gemma-3-270m` (RMSNorm, sandwich norm, 2-chunk) | `0.00e+0` | `2.67e-6` | `6.05e-6` | 32/32 neurons, 32/32 heads | `5.54e-6` |
| `stdlogits/drowse-web-gemma3-1b` (`q4f32_1` vs `mlc_q4_torch`, 2-chunk) | `0.00e+0` | `1.26e-5` | `7.81e-6` | 32/32 neurons, 32/32 heads | `5.23e-6` |
| Steered/windowed/gated `qwen3`, `gemma3_text`, `gpt2` (tiny rigs) | `≤ 1e-6` | `≤ 2e-5` | `≤ 2e-5` (`≤ 2e-3` after f16 encode) | 16/16 neurons, 16/16 heads | `≤ 2e-5` |

Recommended parity tolerances for downstream browser tests: `≤ 1e-6` relative for head Grams; `≤ 5e-4` relative for float32 replay traces, population, and peak values on full checkpoints (`≤ 2e-5` on RMSNorm / GPT-2; `pythia-70m`'s `2.45e-4` reflects fp32 accumulation variance in its parallel-residual LayerNorm attention path); `≤ 2e-3` when comparing against native's float16-encoded population payload; exact top-K unit IDs and winning `raw_index` wherever torch has no near-ties.

## 3. Seams

**Inputs, host to core, CPU f32:** `ModelShape` (anatomy / melatonin `info()`); neutral means `{L: [D]}`; whitener `Z [N, D]` per layer (N ≈ 96) and λ policy; vectors as `WriteRows`; read atoms as `ReadRows` (J-lens `W_U[v]·J_l`, S-lens footprints, SAE encoder columns, raised as `Σu` in core); manifold frame and surface arrays with domain JSON, labels, roles, shares, origins; unit stats (means, `act_top` poles); a `SelectorIndex` of installed manifolds. Lens and SAE matrices and model weights never enter core; sparse down columns enter only `to_melatonin_wire`.

**Outputs:** the `Program`, term parts, `term_layers`, fit results (tensors plus sidecar JSON), scores and measurement rows from a readback, typed errors.

**Crossing pyo3 [rec, changed]: rust-numpy, with `numpy` a declared core dependency.** Nothing crossing is a device tensor, so DLPack buys nothing. numpy is undeclared today (only the `research` extra lists it, pyproject.toml:75), yet `loom/node_replay.py` already imports it and transformers requires it. Declaring `numpy>=1.26` closes that latent gap at no install cost. Over the buffer protocol, rust-numpy gives dtype- and shape-checked borrows (`PyReadonlyArray2<f32>`) and zero-copy owned returns (`PyArray::from_vec`) without hand-written glue. One gate: melatonin-py uses numpy 0.30 without abi3, so stage 0 must confirm rust-numpy builds under `abi3-py311`. If not, the buffer protocol (limited API from 3.11) goes behind the same `_core` signatures.

**Manifold and Whitener [rec, changed].** Rust pyclasses own the canonical CPU arrays (fit output, store bytes, composition input). Through stages 2–4 torch still needs device-resident manifolds for `_CurvedStack`, `subspace_inject` and `pack_to_device` (geometry/packing.py), which walks dataclass fields and rebinds them to views of one device buffer per dtype. So the Python dataclasses stay as the device form: a loader builds one from the pyclass's numpy views and caches it in the session's manifold cache, keyed to the pyclass. The pyclass never holds device tensors, and the dataclass is never the source of truth. The device form shrinks as lowering moves its fields into `Program` and `ReadOp` rows.

**Crossing wasm:** typed arrays, one memcpy in per artifact; whitener and manifold handles stay in wasm memory; per-token traffic is a mask out and a readback in.

**wasm size [open, 5b.0].** The runtime surface took the build from 0.92 to 1.44 MB raw (349 → 508 KB gzipped). By twiggy, of the 1.43 MB before the v0.3 changes: core's `fit` 331 KB, `core::slice::sort` 221 KB over 150 instantiations (almost all from `collect::<BTreeMap<_, _>>()`, which stable-sorts its input once per key/value type), `.rodata` 128 KB (the 47 KB `curved.wgsl` source among it), core's `compose` 123 KB, the binding's `fit` 73 KB and `compose` 46 KB, `reads` 56 KB. Measured levers, none taken yet: `opt-level = "z"` for the wasm build alone (a `[profile.wasm-release]` the build script names) gives 1.11 MB raw and 353 KB gzipped, about the old gzipped size; `"s"` gives 1.22 MB and 400 KB. Filling maps by insertion instead of `collect` would shed part of the sort code under any opt level. A split (a `fit` cargo feature, default on, gating `WhitenerFit`, `FitInputs`, `fitGeometry`, the σ fit and `kernel.rs`, so drowse.ai's generation page loads a runtime-only build) is unmeasured; by the breakdown it would save less than `"z"`, since the runtime still needs the manifold and subspace math, and a page that fits and steers would load both builds. Program JSON (5b) took the build from 1.49 to 1.68 MB raw (531 → 595 KB gzipped): by elimination, the writer's serde derives about a third, parsing into `serde_json::Value` and `float_roundtrip` a third, the hand-walked reader and its checks the rest. A first cut with derived readers cost 1.81 MB (639 KB), since a `kind`-tagged union deserializes through serde's `Content` buffer; a codec written by hand (a small writer, a JSON reader into a `Vec`-keyed tree, numbers through `str::parse`) is the lever left, unmeasured.

**Prompt rendering [decision 10].** `prompt` holds a chat family's `TurnGrammar` as data: the prelude, each seat's header around its label site and its close, a real system turn or Gemma's fold, a later system turn's shape (`mid_system`), what the generation prompt adds (`gen_extra`, and its thinking-on variant), what a render whose turns end on an assistant turn adds to those turns (`closed_assistant_extra`, Qwen's empty think block, on the final assistant turn after the last user turn or, on Qwen 3.5, every one; closed, or with an assistant generation prompt after, as the template renders it from the messages alone [changed, 2026-12-15, a9: a continuation after an assistant turn matches the template, the model's training format]), the trims, the think pair with its history policy, and `specials`, the family's added tokens that occur in that text. `render` stitches a `Scene` (turns in any seat order, cast labels, the seat to generate) through it, `render_markers` writes a template-less base model's `Label: text`. Tokenization stays per runtime. A `Prompt` is segments that concatenate to the text, split only at the specials and the think pair, never inside content; a special segment is one token by vocabulary lookup, and every segment carries the thinking state after it, so drowse.ai splits prefill at `<think>`/`</think>` and knows the state decode starts in. Python autopsies the live Jinja template into a grammar, validates it byte for byte against the template, and tokenizes `prompt.text` whole: a Hugging Face tokenizer splits added tokens out first, so whole and segment by segment agree, which `tests/generation/test_prompt_goldens.py` checks. drowse.ai has no template engine, so it takes a built-in grammar (`gemma2`, `gemma3`, `qwen3`, `qwen3_5`, `smollm2`; the test asserts autopsy derives each) or one Python exports with `to_json()`. A family with neither has no browser renderer; in Python it keeps the template paths. With a grammar, every shape renders through `render`: generation prompts on either seat, closed renders on either seat (a closed render ending on a rewritten assistant turn takes the rewrite and renders no thinking, as the template, which never sees a turn's thinking, does), later system turns, fit capture's rows and choice scoring's contexts. `apply_chat_template` serves only what the grammar has no part for, the stitcher's `SceneRenderError`s when the assistant seat generates: a seat other than user, assistant and system (`tool`), a system prompt on Gemma 2 and a later system turn on Qwen 3.5 (both templates refuse them, so fit capture on Gemma 2 still fails), and on a grammar autopsy recovered only in part, the thinking appendix or the closed-render rewrite. The `raw` flat path is `encode(flat_text + input)`. `tests/fixtures/prompt_goldens.json` pins the ids, `tests/fixtures/prompt_render.json` the two bindings to each other.

**Errors.** `CoreError{kind, message, col}`, mapped by pyo3 to the existing `drowse.errors` classes, so HTTP codes and the wire `code` stay the same. Messages are ported verbatim where tests assert them. The frozen Python dataclasses stay as the IR view, converted at the seam.

## 4. Fit math

**[decided]** CPU only.

**[rec] Compute in f64, store f32.** `kernel.rs` is already f64. It holds ~40 `fp32(...)`/`coerce_fp32(...)` calls tracking Python's fp32 ties (my grep: 42 with definitions; Gemini: ~30). With one implementation the intermediate truncations go, which also removes ~1e-3 fp32 Woodbury drift before `dual_read` (subspace.py:495–503). Two fp32 policies stay explicit: the `f32::EPSILON` rank tolerance in `matrix_rank` (linalg.rs:458, matching rbf.py:55), which keeps near-collinear nodes from destabilizing the RBF solve, and fp32 affine poisedness.

**[rec] Bit-identical across wheel and wasm, enforced:**

- Scalar loops and the hand-rolled `linalg.rs`: no SIMD dispatch, no threads, no faer or LAPACK. The matrices are small (K ≤ 128, N ≈ 96).
- Every transcendental through `libm` with `default-features = false` (no arch paths): `exp`, `ln`, `atan2`, `sin`, `cos`, `powf`, `hypot`. Today linalg.rs:194–196 calls `tau.hypot(1.0)` and `kernel.rs` calls std transcendentals. `sqrt` stays std, since IEEE requires it correctly rounded on both targets.
- No `mul_add`. rustc doesn't contract `a*b + c` itself, and an explicit fma rounds differently where hardware and wasm emulation disagree.
- A clippy `disallowed_methods` lint on those std methods. `#![no_std]` is crate-wide, and a separate math crate isn't worth the seam.
- A CI test: a fixture set (whitener, affine fit, topology choice, RBF GCV, invert) hashes its results natively and under wasm32 in node (`wasm-bindgen-test`); the hashes must match.

So a browser fit and a Python fit of the same captures agree to the bit. Captures themselves differ slightly between WebGPU and torch.

**Ceilings.** linalg.rs:3–5 caps buffers at 16M elements, work at 32M, and cubic dimension at 512. Stage 2 checks them against Python's largest inputs (Woodbury at D = 8192, behavior fits at large vocab, neutral corpora). A binding cap either lifts or becomes a typed error, never a silent truncation.

**Base and fill.** `kernel.rs` already has the whitener, the affine Fisher fit, PCA/kNN/Laplacian/spectral coordinates, H1 persistence and `select_topology`, `RbfFitPlan` with the 40-point GCV grid, the σ-field, `invert_rbf_origin`, the reduced-covariance accumulator and template-score normalization. From Python: sphere, Klein and projective domains; warm and stacked invert, `neutral_origin`; `rbf_cardinal_weights`; fold, `project_profile`, LEACE; Procrustes and transfer; DLS; monopolar fold; and the pipeline geometry stage as `fit_geometry(FitRequest) -> FitResult`. A template fit is the discover fit over its contexts.

**[rec] No `MANIFOLD_FIT_POLICY_VERSION` bump** (manifold.py:34) unless the stage-2 refit of bundled manifolds shows a decision flip. This holds only because the two fp32 policies stay.

## 5. Parity

- **The Python suite is the conformance suite [decided].** Python switches onto `_core` module by module, and `pytest -q -m "not gpu"` (~5500 cases) stays green. Tests that reach into internals are rewritten against the core API. `parse(format(x)) == x` becomes a proptest.
- **[rec] Shadow mode.** `DROWSE_CORE_SHADOW=1` runs the old path beside core across the suite during a switch, deleted when the stage lands.
- **`recipe_chips.json`** stays the shared accept/reject contract, run by Python and drowse.ai against one parser.
- **Fit bit-identity** (§4) in drowse's CI.
- **Executor conformance, every PR.** Torch against `_core.reference` on random frames: every domain, `along = 0` is identity, transport preserves norm, and both §2.3 order tests. naga validates `curved.wgsl`.
- **Browser parity: live, no goldens [decided]**, in drowse.ai [rec], since it pins both repos. Scripted tiny random checkpoints across the family intersection, including a `d < 256` model and an MoE. The same expressions (recipe_chips, curved `months`/`emotions`, dense and MoE ablations, gated terms, a sandwich-norm head tap) run through torch on CPU fp32 and melatonin-py with `to_melatonin_wire()`. Compared: per-layer `resid_post`, logits, 32 greedy tokens, gate firings, probe and geometry readbacks; tolerance ~1e-5 relative affine, 1e-4 curved, exact tokens. Then headless Chromium checks wasm against native melatonin. CI may run native melatonin under lavapipe (unverified with wgpu); real GPUs are the Mac and jobe.

## 6. Packaging and release

- **maturin, mixed layout [rec]:** `module-name = "drowse._core"`, pyo3 `abi3-py311`, one wheel per platform. `setup.py` goes; `drowse/web/dist` and `drowse/data` must still ship (pyproject.toml:168–174).
- **JS stays out of PyPI.** `[tool.maturin] exclude` drops `package.json`, `webui/**` and `crates/drowse-core-wasm/dist/**` from the sdist; wheels hold only `drowse/`. Stage 0 lists both archives and fails on any of them.
- **Version [rec, a9's call].** setuptools' `attr:` (pyproject.toml:163) has no maturin equivalent, so `[project] version` becomes the one version, `__version__` reads `importlib.metadata`, and `release.yml` reads pyproject. The version check also asserts the root `package.json` matches.
- **Wheels [rec]:** macOS arm64, manylinux_2_28 x86_64 and aarch64, Windows x86_64, sdist (needs Rust).
- **Dev:** `uv pip install -e ".[dev]"` works; `maturin develop --uv -r` for fast Rust iteration.
- **CI:** fmt, `clippy -D warnings` with the math lint, `cargo test` (naga, proptests, fit hashes), a wasm-dist drift check (melatonin's `check_wasm_dist.sh`; wasm-bindgen `=0.2.130`), rust-cache in Python shards, `_core.pyi` for pyright.
- **`release.yml`:** version check, maturin-action matrix, then tag `v$VERSION`, trusted publishing, GitHub release. One push. The tag is also the npm version.
- **drowse.ai takes git-tag packages, never a submodule [decided, landed in stage 0].** drowse's root `package.json` is `@stdlogits/drowse`, `private: true`, its version equal to pyproject's, with no install scripts. Its `exports` name `"./core"` (the wasm dist), `"./webui/*"` (`webui/src/*`), the dashboard's Vite and Svelte configs, `"./data/*"` (`drowse/data/*`) and `"./package.json"`. drowse.ai pins `https://codeload.github.com/stdlogits/drowse/tar.gz/refs/tags/vX.Y.Z`, as it takes Ledger, or a commit until the next release tags one. The tarball is the whole repository (about 8 MB), so drowse.ai's Python tooling reads drowse's sources from the installed package too, and its CI builds drowse's wheel (Rust) from there. `.gitignore` keeps `crates/drowse-core-wasm/dist/` despite the generic `dist/` rule. From 5b drowse.ai pins melatonin the same way. A cross-repo change needs a drowse commit pushed first and a pin bump in drowse.ai; Dependabot can't bump codeload pins.

## 7. Staged migration

Each stage is a drowse release with the suite green.

| # | Lands | Deleted | Proof | Size |
|---|---|---|---|---|
| 0 | workspace, maturin, empty `_core`, `numpy` dependency, CI, release matrix, wasm dist pipeline, root `package.json`, dist un-ignored and kept out of PyPI; drowse.ai imports webui from a drowse tag | `setup.py` | clean-venv installs on 4 targets; rust-numpy under abi3; archives hold no JS; drowse.ai builds from the tag | ~500 lines config |
| 1 | grammar, IR, selectors, unit refs, names, atom ladder, `Control`, bake tree | Py −2.4k; `steeringExpression.ts` −1.35k | `tests/steering`, recipe_chips native and wasm, proptest | +2.5k Rust |
| 2 | fit and metric math from `kernel.rs` with the libm discipline; pyclasses and device dataclasses | Py −5.4k; fitting-wasm −7.6k, ~−2k TS | `tests/geometry`, `tests/fit`, shadow, fit hashes, ceilings, scratch refit of bundled manifolds | +7.5k Rust (4.8k carried) |
| 3 | `compose`, lowering, `Program`, `frame`, f64 reference; executor over `Program`; `begin_forward`/`reset` in all drivers | Py −1.6k | `tests/steering`, `units`, `session`, `loom`, conformance with both order tests, perf on the Mac (steered ≥ 85%, ablation ≥ 80%, under 15 min) | +3k Rust |
| 4 | read lowering, gate sources and scoring, probe and lens/SAE lowering, tap scales | Py −1.3k | `tests/readout`, gate tests, shadow | +2k Rust |
| 5a | `curved.wgsl`, `to_melatonin_wire`, host-loop contract; melatonin asks 1–5 | — | live parity via melatonin-py, incl. `d < 256` and MoE prefill at T = 512 | +1.5k Rust, ~0.8k WGSL |
| 5b | drowse.ai on melatonin plus core (host loop, replay, anatomy, static reads, OPFS weights; prompt renderer in core; MLC q4 reader in melatonin), one hard switch at release (decision 8) | `structuredHook*`, `browserCorePack` compiler, host half, forks, `webLlm*`, `HOOK_ABI.md`, the submodule and `.gitmodules` | headless-Chromium parity, browser smoke | ~0.3k TS loop plus the port |

Stages 1–2 pay off in drowse.ai at once, on its current runtime. 5a is a drowse-and-melatonin deliverable with no UI risk; 5b is the runtime migration and can take as long as it needs.

## 8. Risks and open questions

**Risks:**

- **Rust becomes a dev dependency** for every contributor, CI shard and sdist install.
- **Error parity.** Tests assert classes, `col` and message text; Rust messages are ported verbatim.
- **Three curved implementations** (torch, WGSL, reference) can drift; conformance binds them on every PR.
- **The hot path.** A Rust call inside a hook would quietly cost throughput; the stage-3 perf gate checks it.
- **Stale frames.** A driver that bypasses `begin_forward` runs a wrong frame silently. The private context guards it; a debug assertion that the frame belongs to the current forward would make it loud.
- **melatonin asks 1–5 block 5a.** Ask 1's `has_site` gating is a browser memory limit for MoE, not only speed.
- **Basin sensitivity.** A foot near a tie can land in another basin across executors; fixed seeds, and a flip is a finding.
- **Capabilities rule.** Steering and interpretability semantics plus CPU fit math; nothing makes frontier training or serving faster. Public repo is fine.

**Decided by a9 (2026-12-14):**

1. **melatonin goes public when 5b lands**, the point at which it carries drowse.ai (its rule from the start: internal until then). *Superseded 2026-12-14 (decision 6).*
2. **No fit-policy bump for the f64 fits**, unless the stage-2 refit of the bundled manifolds flips a near-tie (a DLS sign, a GCV winner).
3. **The version lives in `pyproject.toml`**, and Windows x64 wheels ship.
4. **drowse.ai keeps its TS lowering until 5b**; no throwaway adapter onto the v5 ABI.
5. **Wire-as-data:** drowse-core emits melatonin's hook-program format and never links melatonin.

**Decided by a9 for 5b (2026-12-14), from the 5b plan:**

6. **melatonin is public from v0.3** (made public 2026-12-14). It goes to 1.0.0 once its API is stable.
7. **Weights:** the three `q0f32` models move to f16 safetensors, which halves their downloads. For the six `q4f32_1` models, melatonin reads MLC's published shards as they are. That keeps every hosted byte, every OPFS cache entry and every pack's fit basis.
8. **Hard switch at release:** no MLC/melatonin coexistence in production and no comparison flag. drowse.ai develops the melatonin runtime on a branch, and the release that ships it deletes the MLC path. It has to stand on its own merits.
9. **No perf barrier** for the switch. Measurements inform; they don't gate.
10. **Prompt rendering lives in drowse-core**, shared by Python and wasm, not ported to TS. Landed (§3, Prompt rendering).
11. **Replay reductions** are drowse-owned WGSL run through melatonin's standalone kernel runner. **Sampling** is drowse's host sampler over a top-1024 readback.
12. **Gates read a unit before the forward's writes, in every executor.** A gate describes the model's state, not our intervention's echo. Torch's dense tap changes to match its sparse tap, and the wire sets `before_writes` on unit taps.
13. **The sphere moves to an intrinsic orthonormal tangent frame** (with a matching retraction) in all three executors, replacing the polar-angle Jacobian, which is ill-conditioned near the poles in fp32. *Landed:* `SphereDomain` / `Domain::Sphere` / `curved.wgsl` build the orthonormal basis of `T_e Sⁿ = e^⊥` via the Householder reflector from `k = argmax |eᵢ|` (`u = e + sign(eₖ) bₖ`, dropping column `k`) and retract via `sphere_clamp(sphere_unembed(sphere_exp(e, F·step)))`, keeping the `[θ…, φ]` coordinate representation and retiring `curved.wgsl`'s `|sin θ| < 1e-6` pole snap.

## 9. Review

Gemini read the draft against the code. I checked each claim at the cited lines before adopting it.

- **§2.3:** whitener mismatch added. `P_a·B_cᵀ` vanishes only under a shared whitener, so the case for curved-first rests on `!` being exact unconditionally. A mismatched-whitener test joins the cap test.
- **§2.4:** one sync point, `begin_forward`/`reset`. Correction to the review: node_replay.py writes no context itself; it goes through `drive_segments`.
- **§2.1:** sparse writes carry no write rows; the summed bias is built at wire emission.
- **§2.5:**
  - My dispatch claim was wrong; ask 4 fixes it.
  - Ask 1 gates `has_site`/`has_write`.
  - Ask 2 is sparse.
  - The `attn.proj` read is added.
  - The StateBank reset is ask 5.
  - The license reason is gone.
- **§3:** `numpy` declared, rust-numpy chosen over the buffer protocol with abi3 as the gate, and the pyclass/`pack_to_device` split spelled out. Not adopted: the "clean installs break" framing. transformers already pulls numpy in, so the gap is latent.
- **§4:** explicit `libm` including `hypot`, no `mul_add`, a clippy lint rather than `no_std`, `sqrt` kept std, the `f32::EPSILON` policy kept, native-vs-wasm hashes, ceilings checked, ~40 coercions, not 3.
- **§6–7:** git-tag packages and a root `package.json` in stage 0, the submodule removed in 5b, stage 5 split.
- **§8:** the public/private dependency is the new first question.
