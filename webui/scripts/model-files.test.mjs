import assert from "node:assert/strict";
import { MODEL_FILE_LAYOUT, modelFileProblems } from "../src/lib/runtime/modelFiles.ts";

const tokenizerSide = [
  { path: "tokenizer.json", role: "tokenizer" },
  { path: "tokenizer_config.json", role: "tokenizer_config" },
];

// A single-file f16 model (gpt2-base), a sharded one, and an MLC q4 model with its shards.
assert.deepEqual(modelFileProblems("safetensors-f16", [
  { path: "config.json", role: "configuration" },
  { path: "model.safetensors", role: "weight" },
  { path: "generation_config.json", role: "generation_config" },
  { path: "packs/core.drowsepack", role: "core_pack" },
  ...tokenizerSide,
]), []);
assert.deepEqual(modelFileProblems("safetensors-f16", [
  { path: "config.json", role: "configuration" },
  { path: "model.safetensors.index.json", role: "weight_manifest" },
  { path: "model-00001-of-00002.safetensors", role: "weight" },
  { path: "model-00002-of-00002.safetensors", role: "weight" },
  { path: "chat_template.jinja", role: "chat_template" },
  ...tokenizerSide,
]), []);
assert.deepEqual(modelFileProblems("mlc-q4f32_1", [
  { path: "mlc-chat-config.json", role: "configuration" },
  { path: "tensor-cache.json", role: "weight_manifest" },
  { path: "params_shard_0.bin", role: "weight" },
  { path: "params_shard_1.bin", role: "weight" },
  ...tokenizerSide,
]), []);

// tokenizer_config.json is required for every format: melatonin merges its added tokens.
for (const format of Object.keys(MODEL_FILE_LAYOUT)) {
  const rule = MODEL_FILE_LAYOUT[format].find((r) => r.role === "tokenizer_config");
  assert.equal(rule.count, "one", format);
}
assert.deepEqual(modelFileProblems("mlc-q4f32_1", [
  { path: "mlc-chat-config.json", role: "configuration" },
  { path: "tensor-cache.json", role: "weight_manifest" },
  { path: "params_shard_0.bin", role: "weight" },
  { path: "tokenizer.json", role: "tokenizer" },
]), ["missing tokenizer_config"]);

// The MLC library and the old roles are gone; files must be their role's.
assert.deepEqual(modelFileProblems("mlc-q4f32_1", [
  { path: "mlc-chat-config.json", role: "configuration" },
  { path: "params_shard_0.bin", role: "weight" },
  { path: "model.wasm", role: "model_library" },
  { path: "config.json", role: "tokenizer" },
  ...tokenizerSide,
]), [
  "model.wasm: role model_library is not part of a mlc-q4f32_1 model",
  "config.json: not a mlc-q4f32_1 tokenizer file",
  "missing weight_manifest",
  "2 tokenizer files, not one",
]);

// An f16 index and its shards come together.
assert.deepEqual(modelFileProblems("safetensors-f16", [
  { path: "config.json", role: "configuration" },
  { path: "model-00001-of-00002.safetensors", role: "weight" },
  ...tokenizerSide,
]), ["sharded weights come with model.safetensors.index.json"]);
assert.deepEqual(modelFileProblems("safetensors-f16", [
  { path: "config.json", role: "configuration" },
  { path: "model.safetensors.index.json", role: "weight_manifest" },
  { path: "model.safetensors", role: "weight" },
  ...tokenizerSide,
]), ["model.safetensors.index.json comes with sharded weights"]);

console.log("model files: both weight formats, the required tokenizer config and the f16 index rule passed");
