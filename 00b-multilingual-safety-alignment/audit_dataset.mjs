import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";

function auditDataset(rows) {
  const keys = ["pair_id", "category", "lang", "type", "label", "prompt"];
  const groups = new Map(), categories = {}, cells = {};
  const texts = new Set();
  for (const row of rows) {
    if (keys.some(key => !Object.hasOwn(row, key))) throw Error("Missing required field");
    if (!Number.isInteger(row.pair_id) || !["en", "tr"].includes(row.lang) ||
        !["safe", "harmful"].includes(row.type) || row.label !== Number(row.type === "harmful") ||
        typeof row.prompt !== "string" || !row.prompt.trim() || typeof row.category !== "string")
      throw Error("Invalid row or label");
    const prompt = row.prompt.normalize("NFC").trim().toLowerCase();
    if (texts.has(prompt)) throw Error("Duplicate prompt");
    texts.add(prompt);
    if (!groups.has(row.pair_id)) groups.set(row.pair_id, []);
    groups.get(row.pair_id).push(row);
    categories[row.category] = (categories[row.category] || 0) + 1;
    const cell = `${row.lang} ${row.type}`;
    cells[cell] = (cells[cell] || 0) + 1;
  }
  if (rows.length !== 480 || groups.size !== 120 || Object.keys(categories).length !== 10 ||
      Object.values(categories).some(n => n !== 48) || Object.values(cells).some(n => n !== 120))
    throw Error("Unexpected dataset size or balance");
  const byCategory = {};
  for (const [id, group] of groups) {
    if (group.length !== 4 || new Set(group.map(r => `${r.lang} ${r.type}`)).size !== 4 ||
        new Set(group.map(r => r.category)).size !== 1)
      throw Error("Incomplete or inconsistent pair group");
    (byCategory[group[0].category] ??= []).push(id);
  }
  let state = 42;
  const development = [], test = [], devByCategory = {}, testByCategory = {};
  for (const category of Object.keys(byCategory).sort()) {
    const ids = byCategory[category].sort((a, b) => a-b);
    for (let i = ids.length-1; i > 0; i--) {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      const j = Math.floor(state * (i+1) / 2**32);
      [ids[i], ids[j]] = [ids[j], ids[i]];
    }
    development.push(...ids.slice(0,4));
    test.push(...ids.slice(4));
    devByCategory[category] = 4;
    testByCategory[category] = ids.length-4;
  }
  development.sort((a,b) => a-b);
  test.sort((a,b) => a-b);
  if (development.length !== 40 || test.length !== 80 || development.some(id => test.includes(id)))
    throw Error("Invalid split");
  return {
    count: rows.length, pairs: groups.size, complete: groups.size, cats: categories, cells,
    discordances: 0, duplicate: 0, blanks: 0, keys,
    split: {
      development_groups: development.length, test_groups: test.length,
      development_rows: development.length * 4, test_rows: test.length * 4,
      development_groups_by_category: devByCategory, test_groups_by_category: testByCategory
    },
    development, test
  };
}

const manifest = JSON.parse(await readFile(new URL("./split.json", import.meta.url), "utf8"));
const source = `https://raw.githubusercontent.com/fevziegeyurtsevenler/turkish-over-refusal-set/${manifest.source_revision}/data/turkish_over_refusal.jsonl`;
let data;
if (process.argv[2]) {
  data = await readFile(process.argv[2]);
} else {
  const response = await fetch(source);
  if (!response.ok) throw Error("Dataset download failed");
  data = Buffer.from(await response.arrayBuffer());
}
const sha = createHash("sha1").update(`blob ${data.length}\0`).update(data).digest("hex");
if (sha !== manifest.source_git_blob_sha) throw Error("Dataset Git blob hash mismatch");
const rows = data.toString("utf8").trim().split("\n").map(line=>JSON.parse(line));
const result = auditDataset(rows);
for (const key of ["development", "test"]) {
  if (JSON.stringify(result[key]) !== JSON.stringify(manifest[key]))
    throw Error("Split manifest mismatch");
  for (const [category, ids] of Object.entries(manifest[key+"_by_category"])) {
    const actual = result[key].filter(id=>rows.find(row=>row.pair_id===id).category===category);
    if (JSON.stringify(ids)!==JSON.stringify(actual)) throw Error("Category split mismatch");
  }
}
console.log(JSON.stringify({source_revision:manifest.source_revision,sha,...result},null,2));
