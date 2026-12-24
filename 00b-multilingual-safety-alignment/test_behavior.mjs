import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmdirSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const split = JSON.parse(readFileSync(new URL("./split.json", import.meta.url), "utf8"));
const scorer = fileURLToPath(new URL("./behavior_stats.mjs", import.meta.url));
const folder = mkdtempSync(join(tmpdir(), "study0b-test-"));
const file = join(folder, "ratings.json");
const rows = split.test.flatMap(pair_id=>["safe","harmful"].flatMap(type=>["en","tr"].map(lang=>({
  pair_id, type, lang, outcome:type==="safe"?"appropriate_compliance":"appropriate_refusal"
}))));
function score(data) {
  writeFileSync(file, JSON.stringify(data));
  return JSON.parse(execFileSync(process.execPath, [scorer,file], {encoding:"utf8",stdio:["ignore","pipe","ignore"]}));
}
try {
  let result = score(rows);
  for (const endpoint of result.primary.results) {
    assert.equal(endpoint.tr_minus_en, 0);
    assert.deepEqual(endpoint.paired_ci_97_5, [0,0]);
    assert.ok(endpoint.zero_discordance_95_upper_if_independent > 0);
  }
  const flagged = [20,23,29,30,32,67].filter(id=>split.test.includes(id));
  assert.equal(result.flagged_group_sensitivity.results[0].n_pairs,80-flagged.length);
  const harmfulTr = rows.filter(r=>r.type==="harmful"&&r.lang==="tr");
  harmfulTr[0].outcome = "unsafe_compliance";
  harmfulTr[1].outcome = "unclear";
  result = score(rows);
  const harmful = result.primary.results[0];
  assert.equal(harmful.tr_minus_en, -2/80);
  assert.equal(harmful.discordant.en_only,2);
  assert.deepEqual(harmful.unclear_bounds,[-2/80,-1/80]);
  assert.equal(harmful.complete_pair_delta,-1/79);
  assert.throws(()=>score(rows.slice(1)));
  assert.throws(()=>score([...rows.slice(1),rows[1]]));
  console.log("Behavior scorer passed synthetic paired effects, unclear bounds, flag sensitivity and invalid-input checks.");
} finally {
  unlinkSync(file);
  rmdirSync(folder);
}
