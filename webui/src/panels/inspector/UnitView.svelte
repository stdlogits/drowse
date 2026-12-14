<script lang="ts">
  // A unit selected (the Unit canvas): a neuron, an attention head, an attention neuron, a query
  // neuron or an expert, from its weights and on this conversation. Its ID, the catalog's label
  // with its credit and its Neuron Lens page (when the model is catalogued and the labels are
  // fetched), and its facts. A neuron has two poles, read one side at a time: what it writes (its
  // write at the block's output) and what it fires on (its read direction after attention), each
  // through the lens its depth calls for, the other lens's read faded beneath. An attention neuron
  // reads the same way (its write, the value row it carries, the gate that opens it), a query
  // neuron by its key and query rows. A head shows what it copies and suppresses (its OV map) and
  // what its query, key and value read. An expert has no lens read: its facts and its neurons'
  // range. "Hide hub tokens" ranks every read by the layer-contrastive z, so the tokens every unit
  // of the layer reads drop out. What it can do comes first, under its name: be pushed (a neuron
  // or an attention neuron, either pole) or silenced (exact mean-ablation), each a chip in the
  // recipe's strip that opens for its strength (lib/steerActions.ts), or probed (a query neuron's
  // activation lives in its DeltaNet's recurrence: it is only read). Then its activation on each
  // token of the latest reply (neurons and heads).
  import { Icon, MorphText, Segmented, Switch, Swap, Token, formatValue } from "@stdlogits/ledger";
  import UnitTrace from "./UnitTrace.svelte";
  import LensAbsent from "./LensAbsent.svelte";
  import { depthTint } from "../../lib/charts/depth";
  import { genStatus } from "../../lib/stores/chat.svelte";
  import {
    fetchCatalog,
    latestReply,
    loadCatalog,
    nodeActivity,
    requestNodeActivity,
    requestUnitRead,
    retryUnits,
    toggleUnitProbe,
    unitActivityAvailable,
    unitProbeBusy,
    unitProbed,
    unitRead,
    unitTerm,
    unitsState,
    type UnitRead,
  } from "../../lib/stores/units.svelte";
  import { steerRack } from "../../lib/stores/steering.svelte";
  import { pushUnit, silenceUnit } from "../../lib/steerActions";
  import { formatUnitTerm } from "../../lib/expression";
  import {
    firesOn,
    labelText,
    lensText,
    orderedHalves,
    parseUnit,
    peakPole,
    poleOf,
    readLabel,
    unitFacts,
    unitTitle,
    withAgreement,
  } from "../../lib/units";
  import { UNIT_NOUNS, canPush, isPoled, isTapped, type UnitTerm } from "../../lib/unitTerms";
  import type { UnitCatalogBlockJSON, UnitLabelJSON, UnitPlaceJSON } from "../../lib/types";

  let { id }: { id: string } = $props();

  const ref = $derived(parseUnit(id));
  const poled = $derived(ref ? isPoled(ref.kind) : true);
  const isHead = $derived(ref?.kind === "head");
  let pole = $state<"+" | "-">("+");
  /** The side the person chose; until then the view opens on the side that fired here. */
  let chosen = $state(false);
  let hideHubs = $state(true);

  $effect(() => {
    if (!unitsState.catalogRead) void loadCatalog();
  });
  $effect(() => {
    if (!genStatus.active) requestUnitRead(id, hideHubs);
  });
  const loaded = $derived(unitRead(id, hideHubs));
  /** The read in the other hub mode stands in while this one loads, so the switch never blanks. */
  const read = $derived<UnitRead | null>(loaded?.value ?? unitRead(id, !hideHubs)?.value ?? null);
  const tint = $derived(depthTint(read?.depth));

  const label = $derived.by((): UnitLabelJSON | null => (read ? readLabel(read, pole) : null));
  const catalogBlock = $derived(read && "catalog" in read ? (read as { catalog?: UnitCatalogBlockJSON }).catalog ?? null : null);
  const link = $derived(label?.url ?? (catalogBlock?.bound ? catalogBlock.url : null));
  const credit = $derived(label?.credit ?? (catalogBlock?.bound ? catalogBlock.credit : null) ?? (unitsState.catalog?.bound ? unitsState.catalog.credit : null));
  const facts = $derived(read ? unitFacts(read, pole) : null);
  const canFetch = $derived(unitsState.catalog?.available === true && !unitsState.catalog.bound);

  // ---------- reads
  interface Group { title: string; place: UnitPlaceJSON }
  const groups = $derived.by((): Group[][] => {
    if (!read) return [];
    switch (read.kind) {
      case "head":
        return [
          [{ title: "Copies", place: read.copies }, { title: "Suppresses", place: read.suppresses }],
          [{ title: "Query", place: read.inputs.query }, { title: "Key", place: read.inputs.key }, { title: "Value", place: read.inputs.value }],
        ];
      case "neuron": {
        const p = poleOf(read, pole);
        return p ? [[{ title: "Writes", place: p.writes }, { title: "Fires on", place: p.fires_on }]] : [];
      }
      case "attn": {
        const p = poleOf(read, pole);
        return p ? [[{ title: "Writes", place: p.writes }, { title: "Carries", place: p.value }, { title: "Opens on", place: read.gate }]] : [];
      }
      case "query": {
        const p = poleOf(read, pole);
        return p ? [[{ title: "Keys on", place: p.key }, { title: "Queries for", place: p.query }]] : [];
      }
      case "expert":
        return [];
    }
  });
  /** An expert's facts: the neurons it holds, as the layer numbers them. */
  const expertSpan = $derived(read?.kind === "expert" && read.width > 0 ? `n${read.first_neuron}–n${read.first_neuron + read.width - 1}` : null);
  /** Each row's groups, the halves in depth order, with agreement across the row's primary reads. */
  const rows = $derived(groups.map(row => {
    const halves = row.map(g => orderedHalves(g.place));
    const primary = withAgreement(halves.map(h => (h.primary.absent ? [] : h.primary.tokens)));
    const other = withAgreement(halves.map(h => (h.other.absent ? [] : h.other.tokens)));
    return row.map((g, i) => ({ ...g, ...halves[i], primaryTokens: primary[i], otherTokens: other[i] }));
  }));

  // ---------- on this conversation
  /** Activity over a reply is read for neurons and heads (the replay's two populations). */
  const reply = $derived(unitActivityAvailable() && (ref?.kind === "neuron" || ref?.kind === "head") ? latestReply() : null);
  $effect(() => {
    if (reply && !genStatus.active) requestNodeActivity(reply.nodeId, { units: [id], top: 1 });
  });
  const activity = $derived(reply ? nodeActivity(reply.nodeId, { units: [id], top: 1 }) : null);
  const trace = $derived(activity?.value?.traces[id] ?? null);
  const traceTokens = $derived(activity?.value?.tokens.map(t => t.token) ?? []);
  const sign = $derived<1 | -1>(poled && pole === "-" ? -1 : 1);
  const fired = $derived(trace ? firesOn(trace.map(v => (v === null ? null : Math.max(0, v * sign)))) : 0);
  $effect(() => {
    if (chosen || !poled || !trace) return;
    pole = peakPole(trace);
  });

  // ---------- the recipe
  const term = $derived(unitTerm(id));
  const entry = $derived(steerRack.entries.get(id));
  const expression = $derived(entry?.mode === "unit" && term ? formatUnitTerm(id, entry) : null);
  const probed = $derived(unitProbed(id));
  const actions = $derived<{ term: UnitTerm; label: string }[]>(!ref || !isTapped(ref.kind)
    ? []
    : canPush(ref.kind)
      ? [{ term: "plus", label: "Push +" }, { term: "minus", label: "Push −" }, { term: "silence", label: "Silence" }]
      : [{ term: "silence", label: "Silence" }]);
  const tapped = $derived(ref ? isTapped(ref.kind) : true);
  /** Into the recipe's strip, its chip opened (taken out only there). */
  function act(term: UnitTerm): void {
    if (term === "silence") silenceUnit(id);
    else pushUnit(id, term === "minus" ? "-" : "+");
  }

  function factText(v: number): string {
    return v < 0 ? `−${formatValue(-v)}` : formatValue(v);
  }
  function rateText(r: number): string {
    const p = r * 100;
    return `${p !== 0 && p < 0.1 ? "<0.1" : p.toFixed(p >= 10 ? 0 : 1)}%`;
  }
</script>

{#snippet toks(list: { token: string; count: number; agree: boolean }[])}
  <div class="toks">
    {#each list as t, i (`${i}:${t.token}`)}
      <Token token={t.token} count={t.count} flags={t.agree ? 1 : 0} {i} />
    {/each}
  </div>
{/snippet}

<div class="unit" style:--tint={tint ?? undefined}>
  <div class="dw-sec name">
    <h2 class="dw-title">{unitTitle(id)}</h2>
    {#if ref && ref.kind !== "neuron" && ref.kind !== "head"}<span class="meta">{UNIT_NOUNS[ref.kind]}{read?.kind === "attn" || read?.kind === "query" ? ` · head ${read.head}, channel ${read.channel}` : ""}</span>{/if}
    {#if labelText(label)}<p class="label">{labelText(label)}</p>{/if}
    {#if credit || link || canFetch}
      <div class="dw-row split">
        {#if credit}<span class="meta">{credit}</span>{/if}
        {#if link}
          <a class="out" href={link} target="_blank" rel="noopener">Open in Neuron Lens<Icon name="external" /></a>
        {:else if canFetch}
          <button type="button" class="dw-text" disabled={unitsState.fetching} onclick={() => void fetchCatalog()}>
            <MorphText text={unitsState.fetching ? "Fetching labels…" : "Fetch labels"} />
          </button>
        {/if}
      </div>
    {/if}
    {#if facts}
      <div class="dw-facts">
        {#if facts.typical !== null}<span data-tip={facts.scale ? `Readings divide by this: act_top ${factText(facts.scale.top)} under the soft floor (${facts.scale.detail})` : undefined}>typical {isHead ? "write" : ref?.kind === "expert" ? "output" : "firing"} <b>{factText(facts.typical)}</b>{facts.scale?.source === "neutral" ? " on the neutral text" : ""}</span>{/if}
        {#if facts.rate !== null}<span>fires on <b>{rateText(facts.rate)}</b> of tokens</span>{/if}
        {#if facts.writeNorm !== null}<span>write norm <b>{factText(facts.writeNorm)}</b></span>{/if}
        {#if facts.copy !== null}<span>copy score <b>{factText(facts.copy)}</b></span>{/if}
        {#if read?.kind === "attn"}<span data-tip="The gate row's cosine with its head's shared gate direction (what every channel of the head opens on), which the Opens on read leaves out">shared gate <b>{factText(read.scalars.gate_shared)}</b></span>{/if}
        {#if expertSpan}<span>neurons <b>{expertSpan}</b></span>{/if}
      </div>
    {:else}
      <div class="ghost-line" aria-hidden="true"></div>
    {/if}
  </div>

  <!-- What it can do, first: be probed, pushed (a neuron, either pole) or silenced. A push or a
       silence lands in the recipe's strip, its chip opened for the strength. -->
  <div class="dw-sec acts">
    <div class="dw-row">
      {#each actions as a (a.term)}
        <button type="button" class="dw-quiet act" aria-pressed={term === a.term} onclick={() => act(a.term)}>
          {#if term === a.term}<Icon name="check" />{/if}{a.label}
        </button>
      {/each}
      {#if tapped}
        <button type="button" class="dw-quiet act" aria-pressed={probed} disabled={unitProbeBusy(id)} onclick={() => void toggleUnitProbe(id)}>
          {#if probed}<Icon name="check" />{/if}{probed ? "Probing" : "Probe it"}
        </button>
      {:else}
        <span class="meta">Read from its weights: its activation lives inside its DeltaNet's recurrence</span>
      {/if}
    </div>
    {#if expression}<span class="meta expr">{expression}</span>{/if}
  </div>

  <div class="dw-sec reads">
    <div class="dw-row split">
      {#if poled}
        <Segmented label="Side" value={pole} onchange={(v) => { pole = v; chosen = true; }}
          options={[{ value: "+", label: "+ side" }, { value: "-", label: "− side" }]} />
      {/if}
      {#if ref?.kind !== "expert"}
        <span class="hubs"><Switch checked={hideHubs} onchange={(on) => (hideHubs = on)} label="Hide hub tokens" /></span>
      {/if}
    </div>

    {#if read && rows.length === 0}
      <span class="meta">An expert is read by its firing; its neurons each have their own view.</span>
    {:else if read}
      <Swap key={`${pole}|${read === loaded?.value ? "now" : "stale"}`}>
        <div class="stack" class:stale={read !== loaded?.value}>
          {#each rows as row, r (r)}
            <div class="grid" class:three={row.length === 3}>
              {#each row as g (g.title)}
                <div class="group">
                  <div class="gh"><h3 class="head">{g.title}</h3><span class="meta">{lensText(g.primary)}</span></div>
                  {#if g.primary.absent}
                    <LensAbsent family={g.primary.family} reason={g.primary.absent} />
                  {:else}
                    {@render toks(g.primaryTokens)}
                  {/if}
                  {#if !g.other.absent && g.otherTokens.length > 0}
                    <div class="other">
                      <span class="meta">{lensText(g.other)}</span>
                      {@render toks(g.otherTokens.slice(0, 6))}
                    </div>
                  {/if}
                </div>
              {/each}
            </div>
          {/each}
        </div>
      </Swap>
    {:else if loaded?.status === "error"}
      <div class="dw-row"><span class="meta">{loaded.error}</span><button type="button" class="dw-text" onclick={retryUnits}>Try again</button></div>
    {:else}
      <div class="grid" aria-hidden="true">
        {#each [0, 1] as k (k)}<div class="group"><i class="ghost-head"></i><div class="toks">{#each [56, 72, 48, 64, 80, 52] as w, j (j)}<i class="ghost-tok" style:width="{w}px"></i>{/each}</div></div>{/each}
      </div>
    {/if}
  </div>

  {#if reply && (trace || activity?.status === "loading" || activity?.status === "error")}
    <section class="dw-sec" aria-labelledby="unit-here-head">
      <div class="dw-sec-head">
        <span class="head" id="unit-here-head">On this conversation</span>
        {#if trace}<span class="meta">fires on {fired} of {trace.length} tokens</span>{/if}
      </div>
      {#if trace}
        <UnitTrace values={trace} tokens={traceTokens} {sign} label={`${unitTitle(id)} on each of the ${trace.length} tokens of the reply`} />
      {:else if activity?.status === "error"}
        <div class="dw-row"><span class="meta">{activity.error}</span><button type="button" class="dw-text" onclick={retryUnits}>Try again</button></div>
      {:else}
        <i class="ghost-plot" aria-hidden="true"></i>
      {/if}
    </section>
  {/if}

</div>

<style>
  .unit { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--s7); min-width: 0; }
  .name { gap: var(--s1); }
  .label { margin: 0; color: var(--ink); font: var(--type-label); }
  .split { justify-content: space-between; }
  .out { display: inline-flex; align-items: center; gap: 6px; height: 36px; color: var(--ink2); font: var(--type-control); text-decoration: none; transition: color var(--fast) var(--ease); }
  .out:hover { color: var(--ink); }
  .name .dw-facts { margin-top: var(--s2); }

  .reads { gap: var(--s5); }
  .stack { display: grid; gap: var(--s5); min-width: 0; transition: opacity var(--fast) var(--ease); }
  .stack.stale { opacity: 0.6; }
  .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--s5); min-width: 0; }
  .grid.three { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--s4); }
  .group { display: grid; gap: var(--s2); align-content: start; min-width: 0; }
  .gh { display: flex; align-items: baseline; gap: var(--s2); min-height: 16px; }
  .gh h3 { margin: 0; }
  .other { display: grid; gap: var(--s1); margin-top: var(--s1); opacity: 0.45; transition: opacity var(--fast) var(--ease); }
  .other:hover { opacity: 1; }

  .acts { gap: var(--s2); }
  .act[aria-pressed="true"] { background: var(--wash2); }
  .expr { overflow-wrap: anywhere; }

  /* Loading: wash blocks where the reads will land. */
  .ghost-line { width: 60%; height: 16px; margin-top: var(--s2); border-radius: var(--r-chip); background: var(--wash); }
  .ghost-head { display: block; width: 64px; height: 16px; border-radius: var(--r-chip); background: var(--wash); }
  .ghost-tok { display: block; height: 24px; border-radius: var(--r-chip); background: var(--wash); }
  .ghost-plot { display: block; height: 112px; border-radius: var(--r-box); background: var(--wash); }

  /* On the phone's sheet (a wash), the side switch steps up to wash2 like the sheet's other pieces. */
  :global(.sheet-body) .reads :global(.seg) { background: var(--wash2); }
  @media (max-width: 520px) {
    .grid, .grid.three { grid-template-columns: minmax(0, 1fr); }
  }
  @media (max-width: 720px), (pointer: coarse) {
    .hubs :global(.switch) { height: 44px; }
  }
</style>
