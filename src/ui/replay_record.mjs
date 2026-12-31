// D:\Trustmed\src\ui\replay_record.mjs
// Drives the real TrustMed page (app.js) in headless Edge and records what a user can see for each question.
// Used by replay_display.py (audit item AUD-01). Node 22 or newer (global WebSocket and fetch).
//   node src/ui/replay_record.mjs <page url> <questions.json> <out.json> <edge.exe> <port>
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [url, qFile, outFile, edge, port] = process.argv.slice(2);
const questions = JSON.parse(readFileSync(qFile, "utf8"));
const profile = mkdtempSync(join(tmpdir(), "trustmed-replay-"));
const browser = spawn(edge, ["--headless=new", "--disable-gpu", `--remote-debugging-port=${port}`,
  `--user-data-dir=${profile}`, "--window-size=1280,900", "about:blank"], { stdio: "ignore" });
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function target() {
  for (let i = 0; i < 60; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      const page = list.find(t => t.type === "page");
      if (page) return page.webSocketDebuggerUrl;
    } catch { /* not up yet */ }
    await sleep(500);
  }
  throw new Error("Edge did not start");
}

const ws = new WebSocket(await target());
await new Promise(r => ws.addEventListener("open", r, { once: true }));
let id = 0;
const pending = new Map();
ws.addEventListener("message", e => {
  const m = JSON.parse(e.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
});
const send = (method, params = {}) => new Promise(r => { const n = ++id; pending.set(n, r); ws.send(JSON.stringify({ id: n, method, params })); });
const run = async expr => {
  const m = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
  if (m.result?.exceptionDetails) throw new Error(JSON.stringify(m.result.exceptionDetails).slice(0, 400));
  return m.result?.result?.value;
};

await send("Page.enable");
await send("Page.navigate", { url });
for (let i = 0; i < 120 && !(await run("typeof ready !== 'undefined' && ready === true").catch(() => false)); i++) await sleep(500);

const out = [];
for (const q of questions) {
  const before = await run("document.querySelectorAll('.turn').length");
  await run(`(() => { const box = document.getElementById('q'); box.value = ${JSON.stringify(q.question)};
    box.dispatchEvent(new Event('input', { bubbles: true })); document.querySelector('form').requestSubmit(); })()`);
  let done = false;
  for (let i = 0; i < 200 && !done; i++) {
    await sleep(150);
    done = await run(`(() => { const t = document.querySelectorAll('.turn'); if (t.length <= ${before}) return false;
      const last = t[t.length - 1]; const res = last.querySelector('.result-body').parentElement;
      return (running.size === 0) && ((res && !res.hidden) || !last.querySelector('.notice.bad').hidden); })()`);
  }
  await sleep(300);
  const seen = await run(`(() => {
    const t = [...document.querySelectorAll('.turn')].pop();
    const passages = [...t.querySelectorAll('.mix-passage')];
    const texts = passages.map(n => n.innerText);
    passages.forEach(n => n.style.display = 'none');
    const shown = t.innerText;                       // everything visible, leaflet passages left out
    passages.forEach(n => n.style.display = '');
    const foot = t.querySelector('.result-foot');
    let details = null;
    if (foot && !foot.hidden) { t.querySelector('.toggle').click(); details = t.querySelector('.details').innerText; }
    return { shown, passages: texts, details, toggle_visible: Boolean(foot && !foot.hidden),
             badge: (t.querySelector('.badge') || {}).innerText || '' };
  })()`);
  out.push({ qid: q.qid, question: q.question, ...seen });
  process.stdout.write(`${q.qid} `);
}
writeFileSync(outFile, JSON.stringify(out, null, 1));
console.log(`\n${out.length} turns recorded -> ${outFile}`);
ws.close();
browser.kill();
