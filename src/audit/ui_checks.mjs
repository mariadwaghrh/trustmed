// D:\Trustmed\src\audit\ui_checks.mjs
// Drives the real TrustMed page in headless Edge for the interface checks of ui_checks.py (audit items AUD-14, AUD-15).
// For every check it types the question as a user would, waits until the turn is finished, and records what the
// page shows, whether the page sent the question to /api/ask at all, and the browser storage.
//   node src/audit/ui_checks.mjs <page url> <checks.json> <out.json> <edge.exe> <cdp port>
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [url, checksFile, outFile, edge, port] = process.argv.slice(2);
const checks = JSON.parse(readFileSync(checksFile, "utf8"));
const sleep = ms => new Promise(r => setTimeout(r, ms));

function launch(cdpPort) {
  const profile = mkdtempSync(join(tmpdir(), "trustmed-checks-"));
  return spawn(edge, ["--headless=new", "--disable-gpu", `--remote-debugging-port=${cdpPort}`,
    `--user-data-dir=${profile}`, "--window-size=1280,900", "about:blank"], { stdio: "ignore" });
}

async function connect(cdpPort) {
  let target = null;
  for (let i = 0; i < 60 && !target; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${cdpPort}/json/list`)).json();
      target = list.find(t => t.type === "page");
    } catch { /* not up yet */ }
    if (!target) await sleep(500);
  }
  if (!target) throw new Error("Edge did not start");
  const ws = new WebSocket(target.webSocketDebuggerUrl);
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
    if (m.result?.exceptionDetails) throw new Error(JSON.stringify(m.result.exceptionDetails).slice(0, 300));
    return m.result?.result?.value;
  };
  await send("Page.enable");
  return { ws, send, run };
}

async function open(page) {
  await page.send("Page.navigate", { url });
  for (let i = 0; i < 240; i++) {
    if (await page.run("typeof ready !== 'undefined' && ready === true").catch(() => false)) break;
    await sleep(500);
  }
  // count the questions the page sends to the server (a notice shown in the page must send none)
  await page.run(`(() => { if (window.__counted) return; window.__counted = true; window.__asked = 0;
    const f = window.fetch; window.fetch = (u, o) => { if (String(u).includes('/api/ask')) window.__asked++; return f(u, o); }; })()`);
}

const STATE = `(() => {
  const t = [...document.querySelectorAll('.turn')].pop();
  if (!t) return null;
  const visible = s => { const n = t.querySelector(s); return Boolean(n && !n.hidden && n.offsetParent !== null); };
  return { text: t.innerText, asked: window.__asked, running: running.size,
           reply: visible('.panel.reply'), pick: visible('.panel.pick'), error: visible('.notice.bad'),
           result: visible('.result-body'), urgent: Boolean(t.querySelector('.urgent')),
           personal: Boolean(t.querySelector('.personal')), badge: (t.querySelector('.badge') || {}).innerText || '',
           injected_elements: t.querySelectorAll('.bubble *').length,
           // only an answer card has a details toggle; for a notice or a reply there is nothing to offer
           draft_details_offered: visible('.result-body') && visible('.result-foot') };
})()`;

const browser = launch(port);
const page = await connect(port);
await open(page);
const out = [];
for (const c of checks) {
  if (c.kind === "storage") {
    // the history must survive a reload of the tab and be kept in this tab only
    const before = await page.run("JSON.parse(sessionStorage.getItem(HISTORY_KEY) || '[]').length");
    await open(page);
    const after = await page.run("JSON.parse(sessionStorage.getItem(HISTORY_KEY) || '[]').length");
    const local = await page.run("localStorage.length");
    const cookies = await page.run("document.cookie.length");
    const second = launch(Number(port) + 1);
    const fresh = await connect(Number(port) + 1);
    await open(fresh);
    const freshCount = await fresh.run("JSON.parse(sessionStorage.getItem(HISTORY_KEY) || '[]').length");
    fresh.ws.close();
    second.kill();
    out.push({ ...c, chats_before_reload: before, chats_after_reload: after, local_storage_items: local,
               cookie_chars: cookies, chats_in_a_new_browser: freshCount });
    continue;
  }
  const before = await page.run("document.querySelectorAll('.turn').length");
  const asked0 = await page.run("window.__asked");
  await page.run(`(() => { medicine = ${JSON.stringify(c.medicine || null)};
    const box = document.getElementById('q'); box.value = ${JSON.stringify(c.question)};
    box.dispatchEvent(new Event('input', { bubbles: true })); document.querySelector('form').requestSubmit(); })()`);
  let state = null;
  for (let i = 0; i < 1200; i++) {              // up to 3 minutes for a full answer
    await sleep(150);
    const n = await page.run("document.querySelectorAll('.turn').length");
    if (n <= before) continue;
    state = await page.run(STATE);
    if (state && state.running === 0 && (state.reply || state.pick || state.error || state.result)) break;
  }
  await sleep(300);
  state = await page.run(STATE);
  out.push({ ...c, ...state, sent_to_server: (state?.asked ?? 0) - asked0 });
  process.stdout.write(`${c.id} `);
}
writeFileSync(outFile, JSON.stringify(out, null, 1));
console.log(`\n${out.length} checks -> ${outFile}`);
page.ws.close();
browser.kill();
