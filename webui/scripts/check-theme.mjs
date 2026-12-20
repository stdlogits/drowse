import { readdir, readFile } from "node:fs/promises";
import { dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const webuiRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const sourceRoot = resolve(webuiRoot, "src");
// Logprob declares its tokens (and the pieces their own) in the package; they count as declared.
const logprobRoot = resolve(webuiRoot, "node_modules", "@stdlogits", "logprob", "src");
const sourceExtensions = new Set([".css", ".svelte", ".ts"]);

async function sourceFiles(directory) {
  const entries = await readdir(directory, { withFileTypes: true });
  const files = [];
  for (const entry of entries) {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) {
      files.push(...await sourceFiles(path));
    } else if (sourceExtensions.has(extname(entry.name))) {
      files.push(path);
    }
  }
  return files;
}

const declarations = new Map();
const references = new Map();

for (const path of await sourceFiles(logprobRoot)) {
  for (const match of (await readFile(path, "utf8")).matchAll(/(--[a-zA-Z0-9_-]+)\s*:/g)) {
    declarations.set(match[1], `@stdlogits/logprob/${path.slice(logprobRoot.length + 1)}`);
  }
}

for (const path of await sourceFiles(sourceRoot)) {
  const source = await readFile(path, "utf8");
  const relative = path.slice(sourceRoot.length + 1);

  for (const match of source.matchAll(/(--[a-zA-Z0-9_-]+)\s*:/g)) {
    declarations.set(match[1], relative);
  }
  for (const match of source.matchAll(/style:(--[a-zA-Z0-9_-]+)\s*=/g)) {
    declarations.set(match[1], relative);
  }
  for (const match of source.matchAll(/var\(\s*(--[a-zA-Z0-9_-]+)/g)) {
    const locations = references.get(match[1]) ?? new Set();
    locations.add(relative);
    references.set(match[1], locations);
  }
}

const missing = [...references]
  .filter(([token]) => !declarations.has(token))
  .sort(([left], [right]) => left.localeCompare(right));

if (missing.length > 0) {
  console.error("Theme check failed: referenced CSS custom properties lack a source declaration.");
  for (const [token, locations] of missing) {
    console.error(`  ${token}: ${[...locations].sort().join(", ")}`);
  }
  process.exitCode = 1;
} else {
  console.log(
    `Theme check passed: ${references.size} referenced custom properties, `
      + `${declarations.size} declared.`,
  );
}
