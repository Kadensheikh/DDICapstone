// Runs the page's own scoring functions against the real JSON served over HTTP.
// Logic only, no DOM. Usage: node page_logic_check.mjs [baseUrl] [htmlPath]
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const BASE = process.argv[2] ?? "http://127.0.0.1:8713";
const html = readFileSync(process.argv[3] ?? join(dirname(fileURLToPath(import.meta.url)), "..", "DDIcheckerhomepage_v2.html"), "utf8");

// Take the functions verbatim from the page, so a change there is a change here.
function extract(name) {
  const start = html.indexOf(`        function ${name}(`);
  if (start < 0) throw new Error(`cannot find ${name}`);
  const end = html.indexOf("\n        }", start);
  return html.slice(start, end + "\n        }".length);
}
const src = ["pairIndex", "getScores", "checkModelFormat", "pairStatus"].map(extract).join("\n");

// The page's module-level state, which those functions close over.
const page = new Function(`
  let drugs, documented, model;
  ${src}
  return {
    bind: (d, doc, m) => { drugs = d; documented = doc; model = m; },
    checkModelFormat, pairStatus,
  };
`)();

const MODELS = [...html.matchAll(/\{ id: "(\w+)", label: "([^"]+)", file: "([^"]+)" \}/g)]
  .map(([, id, label, file]) => ({ id, label, file }));
console.log(`MODELS parsed from the page: ${MODELS.map(m => m.id).join(", ")}`);

const getJSON = async (path) => (await fetch(`${BASE}/${path}`)).json();
const DATA_DIR = html.match(/const DATA_DIR = "([^"]+)"/)[1];
const drugs = (await getJSON(`${DATA_DIR}drugs.json`)).drugs;
const documented = (await getJSON(`${DATA_DIR}documented.json`)).pairs;
console.log(`drugs: ${drugs.length}, documented pairs: ${Object.keys(documented).length}\n`);

// The same questions for every model, including some documented pairs.
const docKeys = Object.keys(documented).slice(0, 3).map(k => k.split("-").map(Number));
const sample = [[0, 1], [5, 900], [100, 101], [42, 777], [3, 1210], ...docKeys];

const verdicts = {};
for (const entry of MODELS) {
  const m = await getJSON(entry.file);
  page.bind(drugs, documented, m);
  try {
    page.checkModelFormat(m);
    console.log(`${entry.label.padEnd(12)} checkModelFormat: PASS  (threshold ${m.threshold})`);
  } catch (e) {
    console.log(`${entry.label.padEnd(12)} checkModelFormat: FAIL  ${e.message}`);
    process.exitCode = 1;
    continue;
  }
  // A class value exactly at the threshold must be flagged: catches `>=` turning into `>`.
  let a = 0, rest = Math.floor(m.scores.findIndex((v, idx) => idx % 8 > 0 && v === m.threshold) / 8);
  while (rest >= drugs.length - 1 - a) {   // walk the upper-triangle rows to turn the pair index into (a, b)
    rest -= drugs.length - 1 - a;
    a++;
  }
  const b = a + 1 + rest;
  if (!page.pairStatus(a, b).flagged.some(c => c.score === m.threshold)) {
    console.log(`${entry.label.padEnd(12)} boundary pair ${a}-${b}: NOT flagged at the threshold`);
    process.exitCode = 1;
  }
  verdicts[entry.id] = sample.map(([a, b]) => {
    const r = page.pairStatus(a, b);
    return { pair: `${a}-${b}`, status: r.status, inter: r.scores.interaction, flagged: r.flagged.length };
  });
}

console.log("\nSame pairs, every model (status / interaction value / #classes flagged):");
const ids = Object.keys(verdicts);
console.log("pair".padEnd(10) + ids.map(i => i.padEnd(22)).join(""));
let disagree = 0;
for (let k = 0; k < sample.length; k++) {
  const row = ids.map(i => {
    const v = verdicts[i][k];
    return `${v.status}/${v.inter}/${v.flagged}`.padEnd(22);
  });
  console.log(verdicts[ids[0]][k].pair.padEnd(10) + row.join(""));
  if (new Set(ids.map(i => verdicts[i][k].status)).size > 1) disagree++;
}
console.log(`\npairs in this sample where models disagree on status: ${disagree} of ${sample.length}`);
