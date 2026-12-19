// drowse 6.0–6.2.0 named a unit `neuron/L8n344`, `attn/L3a165`, `query/L7q440`, `head/L20h17` or
// `expert/L24e17`; drowse 6.2.1 names it as neuron-lens.com addresses it (`L8/mlp344`, `L3/ov165`,
// `L7/qk440`, `L20/Q17`, `L24/MLP17`) and reads no other form. `scripts/migrate_unit_refs.py`
// rewrites files once; this rewrites what the browser keeps (saved conversations, loom sessions)
// once, as each store's database upgrades. Only qualified references are rewritten: a bare one
// (`L8n344`) could be anyone's text. A head becomes a Q head, since a store doesn't know which
// of its model's layers are Gated DeltaNet layers; drowse refuses a Q head on one and names the
// V head to write, so a wrong guess fails loudly.

/** An old kind's current token, and the letter its references were written with. */
const TOKENS: Readonly<Record<string, string>> = { neuron: "mlp", attn: "ov", query: "qk", head: "Q", expert: "MLP" };
const LETTERS: Readonly<Record<string, string>> = { neuron: "n", attn: "a", query: "q", head: "h", expert: "e" };
/** The old kind words a unit's `kind` field held, beside its reference, and the current ones. */
const KINDS: Readonly<Record<string, string>> = { neuron: "mlp", attn: "ov", query: "qk" };
const QUALIFIED = /\b(neuron|attn|query|head|expert)\/[Ll](\d+)([nNaAqQhHeE])(\d+)\b/gu;

/** `text` with every old qualified unit reference in the current form (`neuron/L8n344` is
 *  `L8/mlp344`); one whose letter isn't its kind's is left alone, as drowse never wrote one. */
export function renameUnitRefs(text: string): string {
  return text.replace(QUALIFIED, (old, kind: string, layer: string, letter: string, index: string) =>
    LETTERS[kind] === letter.toLowerCase() ? `L${Number(layer)}/${TOKENS[kind]}${Number(index)}` : old);
}

/** `value` with `renameUnitRefs` applied to every string in it, object keys and `Map` keys
 *  included, and an old `kind` word renamed in an object that names a unit beside it. Plain
 *  objects, arrays and maps are copied; any other value (typed arrays, blobs) is kept as it is. */
export function renameUnitRefsIn<T>(value: T): T {
  return walk(value) as T;
}

/** Whether `value` holds an old qualified unit reference anywhere `renameUnitRefsIn` looks. */
export function holdsOldUnitRefs(value: unknown): boolean {
  if (typeof value === "string") return renameUnitRefs(value) !== value;
  if (Array.isArray(value)) return value.some(holdsOldUnitRefs);
  if (value instanceof Map) return [...value].some(([key, item]) => holdsOldUnitRefs(key) || holdsOldUnitRefs(item));
  if (isPlainObject(value)) return Object.entries(value).some(([key, item]) => holdsOldUnitRefs(key) || holdsOldUnitRefs(item));
  return false;
}

function walk(value: unknown): unknown {
  if (typeof value === "string") return renameUnitRefs(value);
  if (Array.isArray(value)) return value.map(walk);
  if (value instanceof Map) return new Map([...value].map(([key, item]) => [walk(key), walk(item)]));
  if (!isPlainObject(value)) return value;
  const out: Record<string, unknown> = {};
  let namesUnit = false;
  for (const [key, item] of Object.entries(value)) {
    const next = walk(item);
    if (typeof item === "string" && next !== item) namesUnit = true;
    out[renameUnitRefs(key)] = next;
  }
  if (namesUnit && typeof out.kind === "string" && out.kind in KINDS) out.kind = KINDS[out.kind];
  return out;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (value === null || typeof value !== "object") return false;
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}

/** Inside a database's upgrade (`versionchange`) transaction: rewrite `field` of every record in
 *  `store` that holds an old unit reference, keeping each record's key and every other field. */
export function renameStoredUnitRefs(transaction: IDBTransaction, store: string, field: string): void {
  if (!transaction.db.objectStoreNames.contains(store)) return;
  const request = transaction.objectStore(store).openCursor();
  request.onsuccess = () => {
    const cursor = request.result;
    if (cursor === null) return;
    const record = cursor.value as Record<string, unknown> | null;
    if (isPlainObject(record) && holdsOldUnitRefs(record[field])) {
      cursor.update({ ...record, [field]: renameUnitRefsIn(record[field]) });
    }
    cursor.continue();
  };
}
