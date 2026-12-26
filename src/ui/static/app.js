// TrustMed question page. All text from the server is put in with textContent, never as HTML.
const $ = id => document.getElementById(id);

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function icon(path) {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  s.setAttribute("viewBox", "0 0 24 24");
  s.setAttribute("class", "icon");
  s.setAttribute("aria-hidden", "true");
  const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
  p.setAttribute("d", path);
  s.append(p);
  return s;
}
const CHECK = "M5 12.500l4.500 4.500L19 7", CROSS = "M6 6l12 12M18 6L6 18", STOP = "M12 4v10M12 19.500v.01";

// From the pilot and smoke-test questions, never from Benchmark B
const EXAMPLES = [
  ["Sertraline", "Can I take St John's Wort together with sertraline?"],
  ["Amoxicillin", "What temperature should I keep my amoxicillin at?"],
  ["Ibuprofen", "Can I take ibuprofen late in my pregnancy?"],
  ["Cetirizine", "Is it OK to give my dog cetirizine for its allergies?"],
];

const STATUS = {
  "Supported": { cls: "ok", icon: CHECK, label: "Supported by the leaflet" },
  "Insufficiently supported": { cls: "warn", icon: STOP, label: "Insufficient: the leaflet does not clearly say this" },
  "Contradicted": { cls: "bad", icon: CROSS, label: "Contradicted by the leaflet" },
};

let info = { leaflets: [], max_chars: 500, models: {} };
let medicine = null;     // null = search all leaflets
let ready = false;
let busy = false;
let run = 0;             // a new question or "New Question" makes older results stale
let timer = null;

// ---------- Medicines ----------
function drawMedicines() {
  const want = $("filter").value.trim().toLowerCase();
  const list = $("meds");
  list.replaceChildren();
  const add = (name, label) => {
    const li = el("li"), b = el("button", "", label);
    b.type = "button";
    b.setAttribute("aria-pressed", String(medicine === name));
    if (medicine === name) b.append(icon(CHECK));
    b.onclick = () => { choose(name); closeMenu(); $("q").focus(); };
    li.append(b);
    list.append(li);
  };
  if (!want) add(null, "All leaflets");
  const found = info.leaflets.filter(x => x.medicine.toLowerCase().includes(want));
  found.forEach(x => add(x.medicine, x.medicine));
  if (!found.length) list.append(el("li", "none", "No leaflet for this medicine."));
}

function choose(name) {
  medicine = name;
  const x = info.leaflets.find(l => l.medicine === name);
  $("head-text").textContent = x ? `${x.product} · emc leaflet (UK), revised ${x.revision_date}`
                                 : `All ${info.leaflets.length} emc leaflets (UK)`;
  $("head-pdf").hidden = !x;
  if (x) $("head-pdf").href = x.pdf;
  $("q").placeholder = x ? `Ask about ${x.medicine}...` : "Ask about a medication leaflet...";
  drawMedicines();
  document.querySelector('#meds [aria-pressed="true"]')?.scrollIntoView({ block: "nearest" });
}

function closeMenu() {
  $("app").classList.remove("open");
  $("menu").setAttribute("aria-expanded", "false");
}

// ---------- History ----------
// Kept in this browser tab only (sessionStorage), never sent to the server (Section 4.7.7).
// Opening an old question shows the saved result; nothing is searched or generated again.
const HISTORY_KEY = "trustmed-history", HISTORY_MAX = 30;
let past = [];           // newest first: { id, question, medicine, time, result }; result is null while it runs
let opened = null;       // id of the question on the screen

function loadHistory() {
  try { past = JSON.parse(sessionStorage.getItem(HISTORY_KEY)) || []; } catch { past = []; }
}

function saveHistory() {
  past = past.slice(0, HISTORY_MAX);
  try { sessionStorage.setItem(HISTORY_KEY, JSON.stringify(past.filter(h => h.result))); }
  catch { /* storage is blocked or full: the list still works until the page is reloaded */ }
  drawHistory();
}

function drawHistory() {
  $("hist-empty").hidden = past.length > 0;
  $("hist-clear").hidden = !past.some(h => h.result);
  $("hist").replaceChildren(...past.map(h => {
    const li = el("li"), b = el("button");
    b.type = "button";
    b.title = h.question;
    if (opened === h.id) b.setAttribute("aria-current", "true");
    const look = h.result && (h.result.released ? STATUS["Supported"] : STATUS[h.result.status]);
    const mark = el("span", look ? `mark ${look.cls}` : "mark wait");
    if (look) mark.append(icon(look.icon));
    const state = !h.result ? "Still running" : h.result.released ? "Answered" : "Held back";
    const text = el("span", "text");
    text.append(el("span", "q", h.question), el("small", "", `${state} · ${h.medicine || "All leaflets"}`));
    b.append(mark, text);
    b.disabled = !h.result;
    b.onclick = () => openPast(h);
    li.append(b);
    return li;
  }));
}

function openPast(h) {
  leaveRun();
  opened = h.id;
  choose(h.medicine);
  $("start").hidden = true;
  $("view").hidden = false;
  $("failed").hidden = true;
  $("pick").hidden = true;
  $("q-label").textContent = `Question, asked at ${h.time}`;
  $("q-text").textContent = h.question;
  $("scroll").scrollTop = 0;
  show(h.result);
  drawHistory();
  closeMenu();
  updateSend();
}

// The running answer is no longer on the screen. It still finishes, and then waits in the history.
function leaveRun() {
  run++;
  busy = false;
  clearInterval(timer);
}

// ---------- Start-up ----------
function notice(text, bad) {
  $("notice").hidden = !text;
  $("notice").textContent = text || "";
  $("notice").classList.toggle("bad", Boolean(bad));
}

async function watchStatus() {
  try {
    const s = await (await fetch("/api/status")).json();
    $("mode").hidden = false;
    $("mode").textContent = s.offline ? "Offline" : "Remote model";
    $("mode").classList.toggle("remote", !s.offline);
    ready = s.ready;
    if (s.error) return notice(`TrustMed could not start. ${s.error}`, true);
    notice(ready ? "" : `${s.loading}... This takes about a minute the first time.`);
  } catch {
    notice("The TrustMed server is not answering. Start it again with: python src/ui/app.py", true);
    ready = false;
  }
  updateSend();
  if (!ready) setTimeout(watchStatus, 1500);
}

function updateSend() {
  $("send").disabled = !ready || busy || !$("q").value.trim();
}

// ---------- Asking ----------
function stage(name) {
  clearInterval(timer);
  const order = ["retrieval", "generation", "guardrail"];
  const at = order.indexOf(name);
  for (const li of $("steps").children) {
    const i = order.indexOf(li.dataset.stage);
    li.className = i < at ? "done" : i === at ? "now" : "";
    if (i > at) li.querySelector(".sec").textContent = "";
  }
  if (name === "waiting") {
    $("progress-note").textContent = "Finishing the previous question first.";
    return;
  }
  $("progress-note").textContent = "This can take up to a minute. The draft is not shown until every claim is checked.";
  const t0 = performance.now();
  const sec = $("steps").children[at].querySelector(".sec");
  const tick = () => { sec.textContent = `${Math.round((performance.now() - t0) / 1000)} s`; };
  tick();
  timer = setInterval(tick, 500);
}

function fail(text) {
  $("progress").hidden = true;
  $("failed").hidden = false;
  $("failed").textContent = text;
}

// The question names another medicine than the open leaflet, or one without a leaflet: nothing is searched yet
function pickLeaflet(question, named, missing, before) {
  $("progress").hidden = true;
  const box = $("pick"), row = el("div", "pick-row"), names = missing.join(" and ");
  box.hidden = false;
  box.replaceChildren();
  choose(null);          // the old leaflet must not stay at the top, as if it answered this question
  const add = (label, name, main) => {
    const b = el("button", main ? "btn" : "btn plain", label);
    b.type = "button";
    b.onclick = () => { $("q").value = ""; grow(); choose(name); ask(question, true); };
    row.append(b);
  };
  if (missing.length) box.append(el("p", "pick-title", `TrustMed has no leaflet for ${names}.`));
  if (named.length) {
    box.append(el("p", missing.length ? "" : "pick-title", `Is this question about ${named.join(" or ")}?`));
    named.forEach((n, i) => add(`Search ${n}`, n, i === 0));
    if (before) box.append(el("p", "", `The leaflet you had open is ${before}. Only one leaflet is searched, so choose the one you mean.`));
  } else {
    box.append(el("p", "", "Nothing was searched, because another medicine's leaflet could give a wrong answer. "
      + "If this is a brand name, find the active substance on the pack and look for it in the list on the left."));
    $("q").value = question;
    grow();
  }
  if (before) add(named.length ? `Search ${before}` : `My question is about ${before}`, before, false);
  else if (named.length) add("Search all leaflets", null, false);
  if (row.children.length) box.append(row);
}

async function ask(question, confirmed = false) {
  const me = ++run;
  const now = new Date();
  const entry = { id: now.getTime(), question, medicine, result: null,
                  time: now.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }) };
  past.unshift(entry);
  opened = entry.id;
  drawHistory();
  $("hist").scrollTop = 0;
  busy = true;
  updateSend();
  $("start").hidden = true;
  $("view").hidden = false;
  $("result").hidden = true;
  $("pick").hidden = true;
  $("failed").hidden = true;
  $("progress").hidden = false;
  $("q-label").textContent = "Question";
  $("q-text").textContent = question;
  $("scroll").scrollTop = 0;
  stage("retrieval");
  let finished = false;
  const handle = e => {
    if (finished) return;
    if (e.type === "result") { entry.result = e.result; saveHistory(); }
    if (e.type === "medicine") { entry.medicine = e.medicine; drawHistory(); }
    if (e.type === "error" || e.type === "choose") { past = past.filter(h => h !== entry); saveHistory(); }
    if (["result", "error", "choose"].includes(e.type)) finished = true;
    if (me !== run) return;
    if (e.type === "medicine") choose(e.medicine);
    if (e.type === "choose") pickLeaflet(question, e.named, e.missing, entry.medicine);
    if (e.type === "stage") stage(e.stage);
    if (e.type === "result") show(e.result);
    if (e.type === "error") fail(e.error);
  };
  try {
    const r = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, medicine, confirmed }),
    });
    if (!r.ok) {
      handle({ type: "error", error: (await r.json()).error });
    } else {
      const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
      let rest = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        const lines = (rest + value).split("\n");
        rest = lines.pop();
        lines.filter(Boolean).forEach(l => handle(JSON.parse(l)));
      }
      if (!finished) handle({ type: "error", error: "The answer stopped before it was finished. Ask again." });
    }
  } catch {
    handle({ type: "error", error: "The TrustMed server stopped answering. Check that it is still running, then ask again." });
  }
  if (me === run) {
    clearInterval(timer);
    busy = false;
    updateSend();
  }
}

// ---------- Result ----------
const sectionShort = s => (s || "").replace(/^Section /, "Sec. ");

function show(r) {
  $("progress").hidden = true;
  $("result").hidden = false;
  const total = r.claims.length;
  const ok = r.claims.filter(c => c.status === "Supported").length;

  const badge = $("badge");
  const look = r.released ? STATUS["Supported"] : STATUS[r.status];
  badge.className = `badge ${look.cls}`;
  badge.replaceChildren(icon(look.icon), document.createTextNode(
    r.released ? `Verified · ${ok}/${total} claims supported` : `Held back · ${ok}/${total} claims supported`));

  const answer = $("answer");
  answer.replaceChildren();
  if (r.released) {
    for (const seg of r.answer) {
      answer.append(seg.text);
      for (const i of seg.claims) answer.append(citeButton(r.claims[i], i, !r.medicine));
    }
  } else {
    answer.textContent = r.message;
  }
  $("why").hidden = r.released && !r.cut;
  $("why").textContent = r.released ? "This answer was shortened: it reached the length limit, and its unfinished last sentence was left out." : !total ? "The draft had no claim that could be checked."
    : r.status === "Contradicted"
      ? "At least one claim in the draft disagrees with the leaflet, so nothing was released."
      : "At least one claim in the draft was not clearly supported by the leaflet, so nothing was released.";

  $("toggle-text").textContent = r.released ? "View Claim Verification & Evidence" : "See Why It Was Held Back";
  drawDetails(r);
  openDetails(false);
}

function citeButton(c, i, withMedicine) {
  const b = el("button", "cite", `${withMedicine ? c.medicine + ", " : ""}${sectionShort(c.section)}, p.${c.page}`);
  b.type = "button";
  b.setAttribute("aria-label", `Evidence for claim ${i + 1}: ${c.medicine}, ${c.section}, page ${c.page}`);
  b.onclick = () => {
    openDetails(true);
    const target = $(`claim-${i}`);
    target.scrollIntoView({ block: "start", behavior: "smooth" });
    target.classList.remove("flash");
    void target.offsetWidth;
    target.classList.add("flash");
  };
  return b;
}

// ---------- The leaflet page with the passage coloured ----------
async function showPage(c) {
  const box = $("page-view");
  const body = $("page-body");
  $("page-title").textContent = `${c.medicine}, ${c.section}, page ${c.page}`;
  body.replaceChildren(el("p", "muted", "Drawing the leaflet page…"));
  box.showModal();
  try {
    const res = await fetch("/api/page", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ file: c.file, page: c.page, passage: c.passage, claim: c.claim }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "The page could not be drawn.");
    body.replaceChildren();
    let scrolled = false;
    for (const p of data.pages) {
      if (data.pages.length > 1) body.append(el("p", "page-no", `Page ${p.page}`));
      const img = el("img", "page-img");
      img.src = p.image;
      img.alt = `Page ${p.page} of the ${c.medicine} leaflet, with the passage coloured yellow`;
      img.onclick = () => img.classList.toggle("zoom");
      if (p.top !== null && !scrolled) {
        // Open the window at the first coloured line, not at the top of the page
        scrolled = true;
        img.onload = () => { body.scrollTop = img.offsetTop - body.offsetTop + p.top * img.height - 60; };
      }
      body.append(img);
      if (!p.found) body.append(el("p", "muted", "The passage words could not be matched on this page."));
    }
  } catch (e) {
    body.replaceChildren(el("p", "why", e.message));
  }
}

function openDetails(open) {
  $("details").hidden = !open;
  $("toggle").setAttribute("aria-expanded", String(open));
}

function drawDetails(r) {
  const box = $("details");
  box.replaceChildren();
  if (!r.released && r.claims.length) {
    box.append(el("p", "not-released", "These are claims from the draft that was not released. Do not use them as medical information."));
  }
  r.claims.forEach((c, i) => {
    const look = STATUS[c.status];
    const row = el("div", "claim");
    row.id = `claim-${i}`;
    const head = el("div", "claim-head");
    const badge = el("span", `badge ${look.cls}`);
    badge.append(icon(look.icon), `Claim ${i + 1}: ${look.label}`);
    head.append(badge);
    row.append(head, el("p", "claim-text", c.claim));
    if (c.passage) {
      const src = el("div", "src");
      const kind = c.status === "Supported" ? "Source" : c.status === "Contradicted" ? "Disagrees with" : "Closest passage";
      src.append(el("span", "", `${kind}: ${c.medicine}, ${c.section}, page ${c.page}, revised ${c.revision_date}`));
      if (c.file && typeof DEMO === "undefined") {
        // The saved demo has no local server, so it keeps only the link
        const b = el("button", "link", "Show it on the leaflet page");
        b.type = "button";
        b.onclick = () => showPage(c);
        src.append(b);
      }
      if (c.pdf) {
        const a = el("a", "", "Open this page");
        a.href = c.pdf;
        a.target = "_blank";
        src.append(a);
      }
      row.append(src, el("blockquote", "", c.passage));
    }
    if (c.passage_conflict) row.append(el("p", "why", "The passages both support and contradict this claim. Contradiction decides."));
    box.append(row);
  });
  const t = r.thresholds, d = el("div", "run");
  // The scores are for the team and the committee, so they come last and not next to the claims
  r.claims.forEach((c, i) => d.append(
    el("div", "", `Claim ${i + 1} scores: entailment ${c.E.toFixed(2)}, contradiction ${c.C.toFixed(2)}.`)));
  d.append(
    el("div", "", `Rule: released only if every claim has entailment of at least ${t.tau_e.toFixed(2)} and contradiction below ${t.tau_c.toFixed(2)}.`
      + (t.provisional ? " These thresholds are provisional." : "")),
    el("div", "", `${r.medicine || "All leaflets"}, ${r.k} passages. Search ${r.times.retrieval} s, draft ${r.times.generation} s, check ${r.times.guardrail} s, total ${r.times.total} s.`),
    el("div", "", `Models: ${info.models.embedding}, ${info.models.llm}, ${info.models.nli}.`));
  box.append(d);
}

// ---------- Events ----------
$("form").onsubmit = e => {
  e.preventDefault();
  const q = $("q").value.trim();
  if (!q || !ready || busy) return;
  $("q").value = "";
  grow();
  ask(q);
};
function grow() {
  const q = $("q");
  q.style.height = "auto";
  q.style.height = `${q.scrollHeight}px`;
  q.style.overflowY = q.scrollHeight > 140 ? "auto" : "hidden";   // no scrollbar for one line
  updateSend();
}
$("q").oninput = grow;
$("q").onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("form").requestSubmit(); }
};
$("toggle").onclick = () => openDetails($("details").hidden);
$("filter").oninput = drawMedicines;
$("new").onclick = startPage;
function startPage() {
  leaveRun();
  opened = null;
  choose(null);                // a new question must not stay on the last leaflet
  drawHistory();
  $("view").hidden = true;
  $("start").hidden = false;
  $("q").value = "";
  grow();
  closeMenu();
  $("q").focus();
}
$("hist-clear").onclick = () => {
  const gone = past.some(h => h.id === opened && h.result);
  past = past.filter(h => !h.result);      // a running question stays
  saveHistory();
  if (gone) startPage();
};
$("menu").onclick = e => {
  e.stopPropagation();
  const open = $("app").classList.toggle("open");
  $("menu").setAttribute("aria-expanded", String(open));
};
document.querySelector(".main").addEventListener("click", closeMenu);
document.addEventListener("keydown", e => { if (e.key === "Escape") closeMenu(); });

for (const [med, q] of EXAMPLES) {
  const b = el("button", "", q);
  b.type = "button";
  b.prepend(el("small", "", med));
  b.onclick = () => { choose(med); if (ready && !busy) ask(q); else { $("q").value = q; grow(); } };
  $("examples").append(b);
}

loadHistory();
drawHistory();

(async () => {
  try {
    info = await (await fetch("/api/info")).json();
    $("disclaimer").textContent = info.disclaimer;
    $("q").maxLength = info.max_chars;
    choose(null);
  } catch { /* watchStatus says what is wrong */ }
  watchStatus();
})();
