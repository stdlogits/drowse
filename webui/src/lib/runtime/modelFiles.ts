/** The files a hosted model variant ships, by weight format, as melatonin reads them. Kept apart
 *  from contracts.ts so the dashboard, which imports the contracts, does not bundle it. */

import type { CatalogFile, CatalogFileRole, WeightFormat } from "./contracts";

export interface CatalogFileRule {
  role: Exclude<CatalogFileRole, "core_pack" | "instrument">;
  /** The file's path, anchored. */
  pattern: RegExp;
  count: "one" | "optional" | "some";
}

/** The tokenizer side, the same for every weight format. `tokenizer_config.json` is required:
 *  melatonin's `Tokenizer.fromJson(tokenizer, tokenizerConfig)` merges its `added_tokens_decoder`
 *  as `AutoTokenizer` does, and some tokenizers (Qwen3.5's) define `<think>` and `</think>` only
 *  there. */
const TOKENIZER_FILES: readonly CatalogFileRule[] = [
  { role: "tokenizer", pattern: /^tokenizer\.json$/, count: "one" },
  { role: "tokenizer_config", pattern: /^tokenizer_config\.json$/, count: "one" },
  { role: "chat_template", pattern: /^chat_template\.jinja$/, count: "optional" },
  { role: "generation_config", pattern: /^generation_config\.json$/, count: "optional" },
];

const SAFETENSORS_F16_FILES: readonly CatalogFileRule[] = [
  { role: "configuration", pattern: /^config\.json$/, count: "one" },
  { role: "weight_manifest", pattern: /^model\.safetensors\.index\.json$/, count: "optional" },
  { role: "weight", pattern: /^model(?:-\d{5}-of-\d{5})?\.safetensors$/, count: "some" },
  ...TOKENIZER_FILES,
];

const MLC_Q4F32_1_FILES: readonly CatalogFileRule[] = [
  { role: "configuration", pattern: /^mlc-chat-config\.json$/, count: "one" },
  { role: "weight_manifest", pattern: /^tensor-cache\.json$/, count: "one" },
  { role: "weight", pattern: /^params_shard_\d+\.bin$/, count: "some" },
  ...TOKENIZER_FILES,
];

/** The files a model variant ships, by weight format. f16 safetensors are Hugging Face's layout:
 *  `config.json`, one `model.safetensors` or index-named shards. q4f32_1 is MLC's:
 *  `mlc-chat-config.json`, `tensor-cache.json` and its `params_shard_*.bin`. */
export const MODEL_FILE_LAYOUT: Readonly<Record<WeightFormat, readonly CatalogFileRule[]>> = {
  "safetensors-f16": SAFETENSORS_F16_FILES,
  "mlc-q4f32_1": MLC_Q4F32_1_FILES,
};

/** Where a variant's model files depart from `MODEL_FILE_LAYOUT`: a file no rule of its role
 *  matches, a required role missing or a single role repeated. Pack files are not checked. An
 *  f16 variant's index and its shards come together. */
export function modelFileProblems(
  weightFormat: WeightFormat,
  files: readonly Pick<CatalogFile, "path" | "role">[],
): string[] {
  const rules = MODEL_FILE_LAYOUT[weightFormat];
  const problems: string[] = [];
  const counts = new Map<CatalogFileRole, number>();
  for (const file of files) {
    if (file.role === "core_pack" || file.role === "instrument") continue;
    const rule = rules.find((r) => r.role === file.role);
    if (!rule) {
      problems.push(`${file.path}: role ${file.role} is not part of a ${weightFormat} model`);
    } else if (!rule.pattern.test(file.path)) {
      problems.push(`${file.path}: not a ${weightFormat} ${file.role} file`);
    }
    counts.set(file.role, (counts.get(file.role) ?? 0) + 1);
  }
  for (const rule of rules) {
    const count = counts.get(rule.role) ?? 0;
    if (count === 0 && rule.count !== "optional") problems.push(`missing ${rule.role}`);
    if (count > 1 && rule.count !== "some") problems.push(`${count} ${rule.role} files, not one`);
  }
  if (weightFormat === "safetensors-f16") {
    const indexed = counts.has("weight_manifest");
    const sharded = files.some((f) => f.role === "weight" && f.path !== "model.safetensors");
    if (indexed !== sharded) {
      problems.push(indexed
        ? "model.safetensors.index.json comes with sharded weights"
        : "sharded weights come with model.safetensors.index.json");
    }
    if (sharded && files.some((f) => f.path === "model.safetensors")) {
      problems.push("model.safetensors and shards together");
    }
  }
  return problems;
}
