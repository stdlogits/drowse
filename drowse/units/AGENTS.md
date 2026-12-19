# drowse/units

A model's units (MLP neurons, attention heads, OV neurons, QK
neurons, experts) as objects drowse reads, gates on and steers: the fourth read
family (`units`), its neutral statistics, its probe tap, and the runtime that
resolves a unit reference against the loaded model. Unit directions
(`neuron_write`, `neuron_read`, `head_write_matrix`, `attn_neuron_write`,
`attn_neuron_rows`, `query_neuron_rows`) are pure functions of a layer's
`LayerAnatomy` in `model/units.py` (`head_read_rows` of a dense `BlockSpec`);
the anatomy is `model/anatomy.py`, which describes every family neuron-lens
catalogs. Unit ablation's hooks (`UnitOp`, `SparseUnitOp`) live in
`steering/hooks.py`.

| Module | Owns |
|---|---|
| `stats.py` | `UnitStats` / `LayerUnitStats`, `UnitStatsAccumulator` (the neutral-pass hook pair), `top_median`, `soft_scale`, `UnitScales`, the stored tensor names |
| `runtime.py` | `UnitsRuntime` (the anatomy once, `check`, `count`, `site`, `write_profile`, `stats`, `scales`; the dense `spec`/`block` for head reads), `UnitSite`, `UnitsUnavailableError` (422), `unit_ref` |
| `capture.py` | `UnitTap` (one forward hook per touched module, a device ring, post-forward values), `TapUnit`, `SCALE_FLOOR` |
| `instrument.py` | `UnitsInstrument` (`session.units`), `UnitsRun` |
| `reads.py` | `UnitReader` (static reads, `top`, `find`, `stats`), the result types (`MlpNeuronRead`, `HeadRead`, `OvNeuronRead`, `QkNeuronRead`, `ExpertRead`, `Firing`, `TopResult`, `FindResult`, ...), `ContrastCache`/`ContrastStats`, `own_token_z`, `copy_score`, `token_logits` |
| `catalog.py` | the neuron-lens catalog: `fetch_catalog`, `catalog_status`, `list_catalogs`, `remove_catalog`, `UnitCatalog`, `CatalogBinding` (the session's view), `unit_url`, `LABEL_CREDIT` |

Layer 7, beside `lens` and `sae`: imports `model`, `store`, `readout`, `lens` and
below, never `steering.composer`, `generation` or the session. The composer
reaches it through its `UnitSource` protocol; the session wires the reader to the
lens instrument, the catalog binding and the weights fingerprint.
drowse.ai's offline unit packs call `UnitReader.population_artifacts`,
`null_basis` and `head_kept_ids`.

## The units

A unit reference is a `naming` ref: `MlpNeuronRef` (`L8/mlp344`), `HeadRef`
(`L20/Q17`, or `L21/V19` with `deltanet` set), `OvNeuronRef` (`L3/ov165`),
`QkNeuronRef` (`L7/qk440`), `ExpertRef` (`L5/MLP12`); `parse_unit_ref`, and
`str` of a ref is its canonical name. The name is neuron-lens.com's address
for the unit: units in lower case (`mlp`, `ov`, `qk` neurons), blocks in
capitals named by the weights they own (an attention layer's Q head, a Gated
DeltaNet's V head, an expert's `MLP`), so `catalog.unit_url` is the site, a
slash and the name. A head's letter says its layer's mixer, which only the
model knows: `UnitsRuntime.ref` names a head by its layer, and `check` refuses
the wrong letter and names the right one. Definitions follow neuron-lens (`design.md` "The units",
`ov_neurons.py`, `qk_neurons.py`, `experts.py`):

- neuron `n` of block `L` is coordinate `n` of the down projection's input,
  `act = act(gate(x^)) * up(x^)`; it takes both signs, so it has two poles (an
  ungated MLP's, GPT-NeoX's and GPT-2's, `act(a . x^)`: neuron-lens catalogs one
  pole).
  A sparse layer's neurons are its experts' side by side, then its shared
  expert's: `n = e * I + i`; a routed neuron's activation is `rho * act(g) * u`
  where its expert is chosen (0 elsewhere), a shared one's `sigma(s) * act(g) * u`;
- head `h` of block `L` is its `head_dim` slice `z_h` of the mixer's output
  projection's input (a Gated DeltaNet layer's heads are its value heads, so a
  hybrid's head counts are ragged); its write is `W_O^h z_h` (with a norm on the
  mixer's output: its gain, the per-position scale held constant, the LN rule);
- OV neuron `n = h * hd + c` of a gated layer (Qwen3.5's gated attention,
  every DeltaNet) is one coordinate of that input, the gate applied; two poles;
- QK neuron `n = h * d_k + c` of a DeltaNet layer is channel `c` of key head
  `h`: its key writes its slot of the memory, its query reads it back. Its
  activation lives inside the recurrence (read from weights and the catalog);
- expert `e` of a sparse layer: its activation is the norm of its weighted
  output `rho_e W_down^e (act(g) (.) u)`.

`UnitsRuntime.check` answers an unknown unit with `UnitIndexError` (400) naming
the valid range, or why the layer has none of the kind. A model whose anatomy
`model_anatomy` refuses raises `UnsupportedBlockError` (422) on every unit
call; the anatomy is discovered once (inside the exclusive section) and kept,
so later checks touch no model.

## Neutral statistics (`stats.py`)

Measured on the neutral pass (`fit/neutral.py`), stored in the neutral cache
shards beside each layer's activations (`store/neutral.py`), loaded by
`session/neutral.py::NeutralBaseline`.

| Tensor | Shape | Definition |
|---|---|---|
| `neuron_mean` | `[d_ff]` | mean `act` over every real position `>= 1` |
| `neuron_scale` | `[2, d_ff]` | neuron-lens `act_top` per pole: per document the largest `+act` (row 0) / `-act` (row 1) over positions `>= 1`; the median of the `UNIT_TOP_DOCS = 24` largest document maxima, clamped at 0 |
| `head_mean` | `[n_heads, head_dim]` | mean `z_h` over positions `>= 1` |
| `head_scale` | `[n_heads]` | `act_top` of the write norm `||W_O^h z_h||` (sandwich scale included) over positions `>= HEAD_SCALE_FROM = 16` |
| `attn_scale` | `[2, n_heads*hd]` (`[2, 0]` ungated) | `act_top` per pole of each output-projection coordinate; its mean is `head_mean` flattened |
| `expert_mean` | `[n_experts, d]` (`[0, d]` dense) | mean weighted expert output over positions `>= 1` (0 where not chosen) |
| `expert_scale` | `[n_experts]` | `act_top` of the expert's output norm |

A routed unit's per-document peak runs over the positions routed to its expert:
a document never routed there holds `-inf` and `top_median` skips it, as
neuron-lens's firing lists skip unrouted documents. The sparse hook recomputes
each expert's activations at its routed rows from the experts' input and the
model's own routing (`model.anatomy.experts_call`), a host sync per expert (the
neutral pass, not decode).

Position 0 is the attention sink (massive activations) and never counts; a head's
scale starts later because a head with few keys attends sharply. With fewer than
24 documents the median runs over those seen (`top_median`). Everything streams:
per chunk the accumulator keeps sums and per-document maxima on device in fp32,
merges them into running top-k buffers on `commit_chunk`, and drops them on
`discard_chunk` (the capture's out-of-memory retry re-runs those rows). One
down-projection pre-hook and one output-projection forward hook per block, on the
same forward the neutral activations come from (a sparse layer's experts take a
forward hook instead of the down pre-hook).

Units never fail the neutral pass. A model `model_anatomy` refuses, a hook that
raises anything but out-of-memory, or an out-of-memory that persists at capture
batch size 1 (the capture `abandon`s the accumulator and re-runs without its
hooks) publishes a complete cache whose `units` block reads `{"available":
false, "reason": ...}`, and reading units raises `UnitsUnavailableError` (422)
with the reason. Only the refusal is sticky: a later load of a cache unavailable
for a model `model_anatomy` describes recomputes it, and a cache without the
current tensor names (`UNIT_TENSOR_NAMES`) recomputes too.

### Reading scale

A reading (`activation_over_scale`) divides by one source's `act_top`
(`stats.UnitScales`, `UnitsRuntime.scales()`):

- `"catalog"`: with a neuron-lens catalog bound (`unit fetch`), its `act_top` per
  MLP and OV neuron pole and `out_top` per head and expert (the same
  statistic over 15.4M positions;
  `UnitCatalog.reading_scales`, checked against the model's shape). 1.0 is the
  pole's typical high firing in text.
- `"neutral"`: otherwise the neutral statistics. 96 statements are too few for a
  top-24-of-documents statistic (on Qwen3-8B the catalog's `act_top` is a median
  12x the neutral one, 8.5x at L0 up to 22.9x at L35), so neutral readings are
  relative to the neutral text, and every view names the source.

Either way the scale is soft (drowse-core's `reads::scales`, which
`stats.soft_scale` and `reading_scales` call): `sqrt(s^2 + (c * m)^2)` with
`c = SCALE_FLOOR_SHARE = 0.25` and `m` a typical scale (over the catalog, the
median positive scale of the layer's neurons or heads; over neutral statistics,
the larger of the layer's and the model's, so it cannot collapse with a quiet
layer). Neutral text leaves some poles at `act_top` 0 (Qwen3-8B L2: 4,856 of
24,576), and without the floor such a pole read 849 and topped the Strongest list.
At `c = 0.25` a unit at its layer's median reads 3% lower and one at half the
median 11% lower, while the tail is held (SmolLM2-360M: 0.24% of neuron poles and
1.25% of heads sit below a quarter of their layer's median). It is a floor, not a
cut: every unit reads and ranks.

Probes, gates, the units token readout, unit activity and the anatomy's unit rows
all divide by it, so one unit shows one number everywhere, and each names the
source (`meta.scale`, unit activity's `scale`, the anatomy's `units_scale`,
`Firing.scale`). The tap takes its scales when a run binds, so a catalog bound
mid-generation reaches the next one. `capture.SCALE_FLOOR = 1e-6` is only the
numeric guard for a layer whose units never fired.

## The read family (`instrument.py`, `capture.py`)

A unit probe is one `ScalarReading` in `activation_over_scale` at one layer
(`per_layer = {L: value}`, depth basis `single_layer`, center `L/(n_layers-1)`),
with the raw firing in `meta` (`activation` for an MLP or OV neuron,
`write_norm` for a head, `output_norm` for an expert), `meta.unit` the
canonical reference and `meta.scale` the scale's source:

- MLP neuron, OV neuron: `act / scale[pole]`, the pole the sign of `act`
  picks, so 1.0 is the pole's typical high firing on either side (`< 0` on the
  `-` pole);
- expert: its output norm over its `out_top`, never negative;
- head: `||W_O^h z_h|| / scale`, never negative. The write norm is Euclidean in
  the residual, one of the deliberate exceptions to Mahalanobis-only
  (`drowse/geometry/AGENTS.md`): a scalar firing read against the head's own
  scale, not a geometric comparison.

One channel (`<name>`, `<name>[0]`); `validate_gate` refuses geometry channels as
the lens and SAE do.

**The tap.** A bound run owns a `UnitTap` only while something reads it: the
attached probes when a per-token consumer (`ReadRequest.live`) or the final
aggregate reads them, plus every unit a gate names. A gate needs no attached
probe: `@when:L8/mlp344 > 2` reads the unit for the gate alone, and an
unknown unit there is a 400 at generation preflight (`ReadPlane.resolve_gates`).
A gate reads the model's state, not our intervention's echo, so the tap
reads each unit before the forward's writes at its site (`drowse-core/DESIGN.md`
§8, decision 12; melatonin's `before_writes`). It installs one forward
pre-hook per touched module, registered with `prepend=True` so it runs ahead
of a `UnitHook` that rewrites the projection's input in place: an
`index_select` of its units' coordinates at the last position into a
preallocated ring row (`out=`). A head under a mixer output norm also takes a
forward hook writing `vector_norm(..., out=)` of the output row, made from the
written input (an earlier site's write, as melatonin's `attn.proj` read is).
A sparse layer's experts take one forward hook that recomputes its tapped
neurons and experts at the last row from the experts' input and routing (a
few matrix-vector products), before an ablation's correction; an expert's
output is recomputed with the keeps its own neurons' active ablations give
them (`neuron_keep`, from `SteeringManager.expert_neuron_keep`), since the
neurons come first. No host sync; the hook that runs last in a forward (the
latest module's, the norm or sparse hook of its module) advances the count. The ring is `AGG_TAIL_DEPTH` forwards deep, and the hooks come off with
the residual capture when decode ends (`ReadPlane.end`). `values_at(fwd)`
computes one fp32 vector after the forward (heads in one batched `z^T G z` per
`head_dim`, since a model may mix sizes: Gemma 4's sliding and global layers);
the run moves it to host once per step, stashed by `step_id` so the gate callback
and token tap share it, and once for the aggregate.

**Reads.** `UnitsRun.gate_scalars` (gate callback), `step_readings` (token tap),
`aggregate_at(fwd)` (finalize: the residual pooled slice carries no unit
activation, so `observe_aggregate(pooled)` reads the latest forward instead). The
units plan declares no residual layers, so the family is invisible to
`plan_capture`. `UnitsInstrument.hooks_attached` (via `ReadPlane.transient_hooks`)
routes a compiled session to its eager module.

A QK neuron is not tapped: attaching or gating on one is a
`UnitsUnavailableError` (422) naming why.

**Other surfaces.** `attach(selector, as_name=)` (the roster routes every unit
namespace), `try_detach`, `specs`, `names`, `probe_hash` (the unit plus its scale
and source; re-taken when a run's tap binds to other scales),
`live_state`/`set_live`, `token_readout` (replays the producing forward with a
depth-1 tap; `top_k` and `layers` are 400). `generate_batch` runs serially when
unit probes are attached and readings are wanted (the tap reads one row). Over
HTTP the probe routes attach, list (`UnitsProbeInfo`: `family: "units"`, `unit`,
`kind`, `layer`, `index`) and detach units, and `x-drowse-probe-readings` carries
their aggregates.

## Over a whole node (`loom/node_replay.py`)

`session.unit_activity(node_id, ...)` replays a loom node once and reads every
neuron and head (of a model whose layers are softmax attention and a dense MLP,
GPT-2 and GPT-NeoX included) at every token in `activation_over_scale`, reduced on device: the
top neurons and top heads by peak `|value|` (ranked separately, since their values
are different quantities), peak tokens, per-token traces of named units, and one
token's whole population as float16 base64. It uses the reading scales directly
(no tap), skips the sink (position 0, value 0) and ranks over the soft scale.
`session.token_anatomy` instead ranks units by direct contribution to one token
through the R lens. Details: `drowse/loom/AGENTS.md`.

## Steering

- **Push.** `alpha L8/mlp344` and `alpha L3/ov165` resolve through the
  registry's unit resolver to `register_direction`: the `+`
  pole's write (`neuron_write`, `attn_neuron_write`) at layer `L`, registered as
  profile `L8/mlp344`, then folded, normalized and pushed like a one-layer
  `jlens/` atom at the layer's output (the one kernel, the affine fast path). A
  negative alpha pushes along the `-` pole's write. Heads, experts and QK
  neurons have no single write direction, so they have no push (the grammar
  says so).
- **Ablation.** `alpha !L8/mlp344`, `!L20/Q17` (`!L21/V19`), `!L3/ov165`, `!L24/MLP17`
  (`UnitAblationTerm`) compose via `UnitsRuntime.site` into
  `SteeringPlan.add_unit_ablation`. A dense site lowers to one `UnitOp` per
  (module, trigger): `x <- x (.) keep + bias` on the projection's input,
  `keep = 1 - alpha`, `bias = alpha * mean` on the unit's coordinates (alpha = 1
  is exact mean-ablation; other finite alpha blends, overshoots or amplifies).
  A sparse layer's neurons and experts lower to one `SparseUnitOp` per (experts
  module, trigger), a forward hook adding `((keep - 1) a + bias)` times each
  unit's write to the experts' output, `a` recomputed from the model's routing
  (an expert's whole weighted output). An expert ablated with one of its own
  neurons scales the neuron's edit by its keep (the neuron acts inside the
  expert), and triggers that fire together compose the same way.
  `!L7/qk440` is a 422: its activation is
  inside the recurrence. Position 0 is skipped, since the unit means count
  from position 1 and substituting there would put an out-of-distribution value
  at the sink; every other position is ablated, prefill included. The driver
  names the sink column (`SteeringManager.begin_forward(sink_column=…)`: 0 at
  rest and on a prefill, `None` on an incremental step); a left-padded batch puts it in a different
  column per row, so a batch with a unit ablation runs serially. Routing:
  `drowse/steering/AGENTS.md`.

## Static reads (`reads.py`)

What a unit is about, from its weights, by the four-lens rule
(`drowse/lens/read.py`): site from where the vector sits, kind from the depth, so
every place returns an S half and an R half with the depth rule's weights
(`session.lens.band`); the light half is returned for the UI to fade. Direction
reads are uncentred (only residual reads centre on the neutral mean).
`session.units.read(unit, k=8, hide_hubs=False)`:

- **neuron**, per pole: `writes` reads `+-w` (`neuron_write`, Gemma's
  post-feedforward gain and layer scalar included) at `out` of its layer;
  `fires_on` reads `a^ +- b^` at `mid`; both through `LensInstrument.read`. The
  last block's `out` is the final residual, where the R read is exactly the logit
  lens (`J = I`), labelled `logit` (`lens/read.py::output_transport`, shared with
  `_r_matrix`, the `R-logit` population statistics). Scalars as neuron-lens:
  `w_norm`, `cos_ab`, `null_share` (squared-norm share in the bottom 1% of
  right-singular directions of `W_U diag(gamma_final)`, basis built once per
  session), per pole the logit-lens skew (negated for `-`) and kurtosis over the
  token mask, the neutral mean act.
- **head**: `copies` / `suppresses` (at `mid`) are the top and bottom of each
  token's own-column z in the OV map `M[u, v] = A_u . B_v`, `B_v = W_V^h X_v` with
  `X_v = K^{out}_{L-1} e~_v` (the embedding at L0), `A_u` the R
  (`(gamma_f (.) W_U[u]) J^{mid}_L W_O^h`) or S (`e~_u K^{mid T}_L W_O^h`) read of
  `u`; `copy_score` is `sum(lambda)/sum|lambda|` of `B^T A` per family. The map is
  never built (the mean and covariance of `A`'s rows suffice). `inputs` (at `L-1`
  out) ranks, per projection (query, key, value), tokens by the share of their
  unit direction the projection keeps, `||W^h x^_v||`, as a z over the mask
  (`energy_z`). Without an S lens the OV read is absent. A block with head norms
  (q/k norms; Gemma 4's weightless value norm) reads each projection through its
  norm's true derivative averaged over the residuals entering the block, as
  neuron-lens does (`norm_derivative`, positions weighted by the input norm's
  `1/rho`). Those residuals are the neutral ones at `L-1` out (the whitener's
  rows; at L0 the kept tokens' embeddings); without them the read is a
  `WhitenerError`. Products take the `[d, hd]` factors first and stream the
  vocabulary in chunks, so no `[V, d]` tensor is held.
- **head of a model whose blocks are not dense** (hybrids, gated attention,
  sparse MLPs): firing and label, its OV and inputs absent with why (a DeltaNet
  value head's write is filled from its memory, so it has no OV map; the
  softmax heads of such models wait on an anatomy-based OV read).
- **attn** (`OvNeuronRead`): per pole the write `+-W_O[:, n]` at `mid` and the
  value row (its KV head's `W_V` row; a DeltaNet's own, the convolution's taps
  summed) at `L-1` out, and the gate row (`q_proj`'s gate half; a DeltaNet's
  `z`) with the head's shared gate direction projected out (`gate_shared` the
  full row's cosine with it; neuron-lens projects in its metric, drowse in the
  plain one). At L0 the input reads rank tokens by `r^ . e~_v` (S) and the R
  half is absent.
- **query** (`QkNeuronRead`): per pole the key and query rows (each times its
  convolution's taps summed and the input norm's gain) at `L-1` out; firing
  from the catalog (`k_*`/`q_*` columns), no neutral statistics.
- **expert** (`ExpertRead`): its neurons' range, firing (neutral `out_top`,
  the catalog's acts) and label; no lens read.
- **hidden hubs** (`hide_hubs=True`): each half ranks by neuron-lens's
  layer-contrastive `_z`, the token's score z-scored across the layer's
  population. Neurons: R over the lens logits of the `+` writes (the `-` pole is
  minus it) and of each pole's read directions separately; S over raw scores of
  unit covectors (`u^ . e~_v`) of the `+` writes and of both poles' reads
  together. Heads: each token's OV z across the layer's heads (unbiased std). A
  head's inputs never contrast: heads of one KV group share key and value rows, so
  a contrast saturates and a few KV heads are too small a population.

`ContrastCache` keeps the per-layer statistics (per-token mean and std, plus each
row's `logsumexp` for R, which `top` needs for probabilities) under
`models/<id>/units/contrast/<family>-<lens identity>.../L<layer>.safetensors`: a
derived cache whose shard is recomputed when its record (format, lens, place,
token-mask digest, weights fingerprint) differs. The first hidden-hub read or
`top` of a layer pays its population pass (all the layer's units through both
lenses).

`top(token, by="writes"|"fires", layers=None, k=20)` scores every pole of each
layer by the token's layer-contrastive z through each present family,
`sum(w_f z_f) / sum(w_f)` with the depth weights, and lists the best `k` with each
half's z, raw read (R probability, S footprint z) and the catalog label. Neurons
only. `find(selector | vector, layer=, k=16, layers=)` is `lens.decompose(...,
dictionary="neurons")` (`NeuronWrites`: each layer's signed writes in the whitened
metric) with each neuron's pole and label. `stats(unit)` is the firing block
alone.

`population_artifacts(layer)` returns what a reader without a vocabulary pass needs
at one layer, as host fp32 tensors keyed by name (a key absent where its lens half
is): per neuron population the R `rho`, `lse` (`lse_neg` for writes) and contrast
`mean`/`std`, the S `norm`, `footprint_std` and contrast; the heads' `ov` contrast
per family over `head_kept_ids()`; head-norm mean derivatives; the whitened write
norms `find` divides by. `null_basis()` is public beside it.

Neuron reads, `top`, `find` and `population_artifacts`' neuron halves run on
every family (the anatomy); head OV and input reads need a dense model.

**Firing.** `Firing.scale` is `{"source": "catalog" | "neutral", "detail", "top",
"value"}` (`top` the source's `act_top`, `value` the soft scale over it).
`Firing.neutral` is drowse's own statistics (a pole's `act_top`, the mean, the
document count; a head's write `act_top` and mean `||z_h||`). The neutral cache
has no firing rate, so `rate` ("fires on X% of tokens": the catalog's share of
tokens with `|act| > act_top/4` over its activation corpora) comes only from a
bound catalog, else is absent with the reason.

## The catalog (`catalog.py`)

neuron-lens catalogs every model it releases (`CATALOG_MODELS`, built from
`base.neuron_lens.RELEASED`: Qwen3, Qwen3.5, Gemma 4, OLMo 3, OLMo Hybrid,
Olmicro and Pythia, base and post-trained checkpoints alike), one dataset per
family, `stdlogits/neuron-lens-<family>` (the 2.x `stdlogits/neuron-lens` holds
only a card). `unit fetch` binds a model at its family's `CATALOG_REVISIONS`
commit, copying each kind's `labels` whole and its `acts` projected to scalar
columns (`KINDS`: `mlp_neurons/`, `ov_neurons/`, `qk_neurons/` per layer,
`L<LL>.parquet`, `+` poles then `−`; `heads/`, `experts/` one keyed table)
over HTTP ranges, so bulk columns never download, plus `token_counts.pt`'s
total counts (loaded `weights_only`, stored as `token_counts.safetensors`: the
S read's token mask, `drowse/lens/AGENTS.md`). `reads`, `drivers`, `edges`,
`firings`, media and the causal sample are not fetched. Labels cover the
post-trained models and carry `labelled_on` (a base takes its sibling's); the
sparse models and Pythia are unlabelled, experts everywhere. A hybrid model's
head table is ragged (a DeltaNet layer's value heads beside an attention
layer's query heads), so keyed tables are read through their `(layer, unit)`
keys, never a stride. The binding is staged and promoted to
`models/<id>/units/catalog/` with `catalog.json` (`CATALOG_FORMAT` 4); one of
another format, repository or commit is not read (fetch again with `-f`).
`UnitCatalog.label(ref, pole)` and `acts(ref, pole)` answer every kind;
`pole_tops(kind, layer, column)` and `expert_tops()` give the per-kind
`act_top`/`out_top` a reading scale divides by. Every label carries
`LABEL_CREDIT` ("Labels by Claude Haiku 5.5") and the unit's page,
`https://neuron-lens.com/<slug>/<unit>` (`unit_url`): a unit's drowse name is
its address on the site, so `L8/mlp344` is `…/qwen3-8b/L8/mlp344`, and a
DeltaNet layer's head, which the runtime names `L21/V19`, lands on its V head's
page. An uncatalogued model is `NoUnitCatalogError` (404); reading
or fetching needs pyarrow (`drowse.ai[hf]`), else `UnitCatalogDependencyError`
(503).
`CatalogBinding` opens lazily and checks `catalog.json`'s on-disk identity (inode,
mtime, size; one `stat`) on every `get`, so a fetch or removal from another
process (`drowse unit fetch` beside a running server) reaches the session at
once, a cached "no catalog" included. A unit view takes `bound`, `url` and
`reason` from one `view()`, so an unbound block says why.

## Tests

`tests/units/` (CPU; helpers in `tests/support/units.py`; tiny models of every
catalogued family in `tests/support/anatomy.py`, whose `lay(block)` gives a dense
block's anatomy). `test_unit_families.py` checks each kind's tap, statistics and
sparse ablation against independent definitions (a unit's activation is the
coefficient of its write).
`tests/gpu/test_smoke.py::TestAblationPerformance::test_throughput_with_unit_ablation`
requires 8 neurons and 2 heads ablated at >= 80% of vanilla tok/s.
