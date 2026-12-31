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

// ---------- Chats ----------
// A chat is a list of questions shown one under the other, like a conversation. Each question is still
// searched, answered and checked on its own: earlier questions are not sent to the model.
// Kept in this browser tab only (sessionStorage), never sent to the server (Section 4.7.7).
// Opening an old chat shows the saved results; nothing is searched or generated again.
const HISTORY_KEY = "trustmed-chats", HISTORY_MAX = 30;
let chats = [];          // newest first: { id, turns: [{ id, question, medicine, time, result, error }] }
let current = null;      // id of the chat on the screen, null = start page
let seq = 0;
const running = new Set();   // turns still waiting for their answer

const newId = () => `${Date.now()}-${seq++}`;
const chatOf = id => chats.find(c => c.id === id);
const isRunning = c => c.turns.some(t => running.has(t));

function loadHistory() {
  try { chats = JSON.parse(sessionStorage.getItem(HISTORY_KEY)) || []; } catch { chats = []; }
}

function saveHistory() {
  chats = chats.slice(0, HISTORY_MAX);
  const keep = chats.map(c => ({ id: c.id, turns: c.turns.filter(t => t.result || t.reply) })).filter(c => c.turns.length);
  try { sessionStorage.setItem(HISTORY_KEY, JSON.stringify(keep, (k, v) => (k === "ui" || k === "timer" ? undefined : v))); }
  catch { /* storage is blocked or full: the list still works until the page is reloaded */ }
  drawHistory();
}

function drawHistory() {
  const shown = chats.filter(c => c.turns.length);
  $("hist-empty").hidden = shown.length > 0;
  $("hist-clear").hidden = !shown.some(c => !isRunning(c));
  $("hist").replaceChildren(...shown.map(c => {
    const li = el("li"), b = el("button"), last = c.turns[c.turns.length - 1];
    b.type = "button";
    b.title = c.turns[0].question;
    if (current === c.id) b.setAttribute("aria-current", "true");
    const look = !running.has(last) && last.result && (last.result.released ? STATUS["Supported"] : STATUS[last.result.status]);
    const mark = el("span", look ? `mark ${look.cls}` : running.has(last) ? "mark wait" : "mark");
    if (look) mark.append(icon(look.icon));
    const n = c.turns.length;
    const state = running.has(last) ? "Still running" : `${n} question${n > 1 ? "s" : ""}`;
    const text = el("span", "text");
    text.append(el("span", "q", c.turns[0].question), el("small", "", `${state} · ${last.medicine || "All leaflets"}`));
    b.append(mark, text);
    b.onclick = () => openChat(c);
    li.append(b);
    return li;
  }));
}

function openChat(c) {
  current = c.id;
  choose(c.turns[c.turns.length - 1].medicine);
  $("start").hidden = true;
  $("thread").hidden = false;
  $("thread").replaceChildren(...c.turns.map(drawTurn));
  $("scroll").scrollTop = $("scroll").scrollHeight;
  drawHistory();
  closeMenu();
  updateSend();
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
    if ((s.dev || s.replay) && !$("devbar")) {
      const bar = el("div", "devbar", s.replay ? "Replay: saved results are shown through the normal page. No model is running."
        : "Developer view: withheld draft claims are shown for the team and the examiners. Not for users.");
      bar.id = "devbar";
      document.querySelector(".main").prepend(bar);
    }
    if (s.error) return notice(`TrustMed could not start. ${s.error}`, true);
    notice(ready ? "" : `${s.loading}... This takes about a minute the first time.`);
  } catch {
    notice("The TrustMed server is not answering. Start it again with: python src/ui/app.py", true);
    ready = false;
  }
  updateSend();
  if (!ready) setTimeout(watchStatus, 1500);
}

// One question at a time in a chat, so the answers stay in the order they were asked
function updateSend() {
  const c = chatOf(current);
  $("send").disabled = !ready || Boolean(c && isRunning(c)) || !$("q").value.trim();
}

// ---------- Greetings and small talk ----------
// A greeting is answered here, without a search: there is nothing in a leaflet to check it against, and the
// guardrail would only hold it back. Anything else, however short, goes through the whole pipeline.
const SMALL_TALK = [
  [/^(hi+|hey+|hello+|hiya|yo|salam|salaam|assalamu? ?alaikum|marhaba|good (morning|afternoon|evening))( there| trustmed)?$/,
   m => `Hi! I'm TrustMed, an assistant for questions about medicines. I answer only from the official leaflets saved on `
     + `this computer, and I check every sentence against the leaflet before I show it to you. Choose a medicine on the `
     + `left and ask, for example “What is ${m} used for?”`],
  [/^(how are you|how r u|hows it going|whats up|sup)( today)?$/,
   m => `I'm ready to help! Ask me about one of the 40 medicines on the left, for example “How should I store ${m}?”`],
  [/^(who are you|what are you|what can you do|what do you do|help|what is trustmed)$/,
   m => `I'm TrustMed. I answer questions about 40 medicines using only their official UK leaflets, and I show an `
     + `answer only when the leaflet confirms every sentence of it. If it does not, I tell you, instead of guessing. `
     + `I cannot diagnose an illness or replace a doctor or pharmacist. Try “What is ${m} used for?”`],
  [/^(thanks?|thank you|thank u|thx|ty|ok(ay)?( thanks?)?|great|cool|nice|perfect|got it)( so much| a lot)?$/,
   () => "You're welcome! Ask me anything else about a medicine leaflet."],
  [/^(bye|goodbye|see you|see ya|good night)$/,
   () => "Take care! If you feel unwell, speak to a doctor or pharmacist."],
];
const NON_LATIN = /[\u0370-\u03FF\u0400-\u04FF\u0590-\u05FF\u0900-\u097F\u0E00-\u0E7F\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]/;
const FOREIGN_WORDS = new Set(("el la los las del que qué y es por para con se una un le les des du est et pour avec une "
  + "der das und ist mit nicht ein eine il di che non ho posso prendere quanto quando como cómo puedo tomar dosis je "
  + "peux prendre combien ich kann nehmen wie viel bir mi için ile bu apa yang saya boleh minum de en").split(" "));
const ENGLISH_WORDS = new Set(("the of with and you your my for to can could should would does did do how what when why "
  + "which who much many take taking taken use using used safe is are after before it have has need while too any i "
  + "if or in on at a an be me").split(" "));
function smallTalk(question) {
  // The leaflets and the checking model are English only. A test on 30/12/2026 showed why this matters: an Arabic
  // question got an Arabic draft with a wrong word ("4 medicines" for "4 doses") and the guardrail let it through,
  // because the NLI model cannot read Arabic. So a question in Arabic script is not searched at all.
  const english = "TrustMed understands English only for now, because the leaflets and the model that checks every "
    + `answer are in English. Please ask in English, for example “What is ${medicine || "Ibuprofen"} used for?”`;
  if (/[\u0600-\u06FF]/.test(question)) {
    return english + "\n\n"
      + "حالياً TrustMed بيفهم الإنجليزي بس، لأنه النشرات والموديل اللي بيفحص كل جواب بالإنجليزي. اسأل بالإنجليزي لو سمحت.";
  }
  // Other scripts, and a question with more common words of another language than of English, are not searched
  // either. This is a word list, not a language detector (AUD-15): it found 7 of 8 test sentences in other languages
  // (not the Turkish one) and none of the 30 project questions; a question in another language can still pass.
  if (NON_LATIN.test(question)) return english;
  const words = question.toLowerCase().match(/[a-z\u00C0-\u024F]+/g) || [];
  const foreign = words.filter(w => FOREIGN_WORDS.has(w)).length, englishWords = words.filter(w => ENGLISH_WORDS.has(w)).length;
  if (foreign >= 2 && foreign > englishWords) return english;
  const q = question.toLowerCase().replace(/[^a-z ]/g, "").replace(/\s+/g, " ").trim();
  const hit = SMALL_TALK.find(([re]) => re.test(q));
  return hit ? hit[1](medicine || "Ibuprofen") : null;
}

// ---------- Warning signs ----------
// A leaflet cannot help in an emergency, so a question that describes a warning sign gets an urgent notice first.
// The question is still answered and checked as usual; this check only adds the notice, and the evaluation does
// not use it. Words that are not on the list are not noticed.
const URGENT = [
  [/\bchest (pain|hurts?|tight(ness)?)|\bheart (hurts?|pain|is (racing|pounding))|\bpain in my (chest|heart)/i,
   "Chest or heart pain can be serious."],
  [/\b(can'?t|cannot|hard to|trouble|difficulty|struggling to) breath|\bshort(ness)? of breath/i,
   "Trouble breathing can be serious."],
  [/\b(swollen|swelling|swells?)\b.*\b(face|lips?|tongue|throat)|\b(face|lips?|tongue|throat)\b.*\b(swollen|swelling|swells?)|anaphyla/i,
   "Swelling of the face, lips, tongue or throat can be a severe allergic reaction."],
  [/\boverdose|\btook (too many|too much|double)|\btaken (too many|too much)|\bswallowed\b.*\b(many|bottle|pack)/i,
   "Taking too much of a medicine can be dangerous even if you feel well."],
  [/\b(kill (myself|me)|suicid|end my life|hurt myself|self[- ]harm)/i,
   "You deserve support right now."],
  [/\b(faint(ed|ing)?|passed out|unconscious|seizure|fit\b|stroke|can'?t (move|speak|feel) )/i,
   "These signs can be serious."],
  [/\b(vomit(ing)? blood|blood in (my )?(vomit|stool|poo)|black (stool|poo)|bleeding (a lot|won'?t stop|heavily))/i,
   "Bleeding like this can be serious."],
];
function urgentNotice(question) {
  const hit = URGENT.find(([re]) => re.test(question));
  if (!hit) return null;
  const box = el("div", "urgent");
  box.setAttribute("role", "alert");
  box.append(el("strong", "", `⚠ ${hit[1]} Do not wait for this app.`),
    el("p", "", "If it is severe, sudden or getting worse, call 911 (emergency, Jordan) or go to the nearest emergency "
      + "department now. Otherwise, speak to a doctor or pharmacist today."));
  return box;
}

// ---------- The asker's own situation ----------
// The guardrail compares each sentence with the leaflet, not with the person who asks (answer B063: "You can take
// phenoxymethylpenicillin" is true in general but not after a reaction to a cephalosporin). A question that describes
// the asker's situation gets this notice. It does not change the decision, and words not on the list are not noticed.
const PERSONAL = new RegExp("\\b(i|i'm|im|i am|i've|i have|i had|my|me|we|our)\\b[^.?!]*\\b(allerg\\w*|reaction|"
  + "pregnan\\w*|breast-?feed\\w*|kidney|liver|heart|diabet\\w*|asthma|epilep\\w*|blood pressure|\\d+ years? old|"
  + "also take|already take|taking|on (?:\\w+ )?(?:tablets|medicine|medication))\\b|\\b(my|our) (son|daughter|child|"
  + "baby|kid|wife|husband|mother|father|mum|mom|dad)\\b", "i");
function personalNotice(question) {
  if (!PERSONAL.test(question)) return null;
  const box = el("div", "personal");
  box.append(el("strong", "", "TrustMed checks answers against the leaflet, not against your own situation."),
    el("p", "", "An allergy, a pregnancy, your age or other medicines can change what is safe for you. Ask a "
      + "pharmacist or doctor before you decide."));
  return box;
}

// ---------- One question and its answer ----------
function drawTurn(t) {
  const root = el("div", "turn");
  const user = el("div", "user-row");
  user.append(el("div", "bubble", t.question), el("small", "meta", `${t.medicine || "All leaflets"} · ${t.time}`));
  const bot = el("div", "bot-row"), avatar = el("div", "avatar"), body = el("div", "bot");
  avatar.append(icon(CHECK));
  avatar.setAttribute("aria-hidden", "true");

  const progress = el("div", "panel");
  progress.setAttribute("role", "status");
  const steps = el("ol", "progress");
  for (const [stage, label] of [["retrieval", "Searching the leaflets"], ["generation", "Writing a draft answer"],
                                ["guardrail", "Checking every claim"]]) {
    const li = el("li");
    li.dataset.stage = stage;
    li.append(el("span", "dot"), el("span", "", label), el("span", "sec"));
    steps.append(li);
  }
  const note = el("div", "progress-note");
  progress.append(steps, note);

  const reply = el("div", "panel reply");
  const failed = el("div", "notice bad");
  failed.setAttribute("role", "alert");
  const pick = el("div", "panel pick");
  const result = el("div", "panel");
  const resultBody = el("div", "result-body"), badge = el("span", "badge"), answer = el("div", "answer"), why = el("p", "why");
  const checks = el("div", "checks");
  resultBody.append(badge, answer, why, checks);
  const foot = el("div", "result-foot"), toggle = el("button", "toggle"), toggleText = el("span");
  toggle.type = "button";
  toggle.setAttribute("aria-expanded", "false");
  toggle.append(toggleText, icon("M6 9l6 6 6-6"));
  foot.append(toggle);
  const details = el("div", "details");
  result.append(resultBody, foot, details);
  toggle.onclick = () => openDetails(t, details.hidden);

  const urgent = urgentNotice(t.question);
  if (urgent) body.append(urgent);
  const personal = !urgent && !t.reply && personalNotice(t.question);
  if (personal) body.append(personal);
  body.append(reply, progress, failed, pick, result);
  bot.append(avatar, body);
  root.append(user, bot);
  t.ui = { root, reply, progress, steps, note, failed, pick, result, badge, answer, why, checks, toggle, toggleText, details };
  paint(t);
  return root;
}

function paint(t) {
  const u = t.ui;
  if (!u) return;
  u.reply.hidden = !t.reply;
  if (t.reply) u.reply.textContent = t.reply;
  u.progress.hidden = Boolean(t.reply || t.result || t.error || t.pick);
  u.failed.hidden = !t.error;
  u.pick.hidden = !t.pick;
  u.result.hidden = !t.result;
  if (t.error) u.failed.textContent = t.error;
  if (t.pick) drawPick(t);
  if (t.result) show(t);
  if (!u.progress.hidden) drawStage(t);
}

function setStage(t, name) {
  t.stage = name;
  t.since = performance.now();
  clearInterval(t.timer);
  drawStage(t);
  t.timer = setInterval(() => drawStage(t), 500);
}

function drawStage(t) {
  const u = t.ui;
  if (!u) return;
  const order = ["retrieval", "generation", "guardrail"];
  const at = order.indexOf(t.stage);
  for (const li of u.steps.children) {
    const i = order.indexOf(li.dataset.stage);
    li.className = i < at ? "done" : i === at ? "now" : "";
    li.querySelector(".sec").textContent = i === at && t.since ? `${Math.round((performance.now() - t.since) / 1000)} s` : "";
  }
  u.note.textContent = t.stage === "waiting" ? "Finishing the previous question first."
    : "This can take up to a minute. The draft is not shown until every claim is checked.";
}

// The question names another medicine than the open leaflet, or one without a leaflet: nothing is searched yet
function drawPick(t) {
  const { named, missing, before } = t.pick;
  const box = t.ui.pick, row = el("div", "pick-row"), names = missing.join(" and ");
  box.replaceChildren();
  const add = (label, name, main) => {
    const b = el("button", main ? "btn" : "btn plain", label);
    b.type = "button";
    b.onclick = () => { if (isRunning(chatOf(current) || { turns: [] })) return; choose(name); ask(t.question, true, t); };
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
  }
  if (before) add(named.length ? `Search ${before}` : `My question is about ${before}`, before, false);
  else if (named.length) add("Search all leaflets", null, false);
  if (row.children.length) box.append(row);
}

async function ask(question, confirmed = false, again = null) {
  let chat = chatOf(current);
  if (!chat) {
    chat = { id: newId(), turns: [] };
    chats.unshift(chat);
    current = chat.id;
    $("thread").replaceChildren();
  } else {
    chats = [chat, ...chats.filter(c => c !== chat)];
  }
  const now = new Date();
  const t = again || { id: newId(), question, result: null,
                       time: now.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }) };
  t.medicine = medicine;
  t.pick = null;
  t.error = null;
  const hello = !again && !confirmed && smallTalk(question);
  if (hello) {
    t.reply = hello;
    chat.turns.push(t);
    $("thread").append(drawTurn(t));
    $("start").hidden = true;
    $("thread").hidden = false;
    saveHistory();
    updateSend();
    t.ui.root.scrollIntoView({ block: "start", behavior: "smooth" });
    return;
  }
  if (!again) {
    chat.turns.push(t);
    $("thread").append(drawTurn(t));
  } else {
    t.ui.root.querySelector(".meta").textContent = `${t.medicine || "All leaflets"} · ${t.time}`;
  }
  running.add(t);
  $("start").hidden = true;
  $("thread").hidden = false;
  drawHistory();
  updateSend();
  setStage(t, "retrieval");
  paint(t);
  t.ui.root.scrollIntoView({ block: "start", behavior: "smooth" });

  let finished = false;
  const onScreen = () => current === chat.id;
  const handle = e => {
    if (finished) return;
    if (e.type === "stage") setStage(t, e.stage);
    if (e.type === "medicine") {
      t.medicine = e.medicine;
      t.ui.root.querySelector(".meta").textContent = `${t.medicine || "All leaflets"} · ${t.time}`;
      if (onScreen()) choose(e.medicine);
    }
    if (e.type === "choose") {
      t.pick = { named: e.named, missing: e.missing, before: t.medicine };
      if (onScreen()) choose(null);      // the old leaflet must not stay at the top, as if it answered this question
      if (onScreen() && !e.named.length && !t.medicine) { $("q").value = question; grow(); }
    }
    if (e.type === "result") t.result = e.result;
    if (e.type === "error") t.error = e.error;
    if (["result", "error", "choose"].includes(e.type)) finished = true;
    paint(t);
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
  clearInterval(t.timer);
  running.delete(t);
  saveHistory();
  updateSend();
}

// ---------- Result ----------
const sectionShort = s => (s || "").replace(/^Section /, "Sec. ");

function show(t) {
  const r = t.result, u = t.ui;
  const total = r.claims.length;
  const ok = r.claims.filter(c => c.status === "Supported").length;

  const look = r.released ? STATUS["Supported"] : STATUS[r.status];
  u.badge.className = `badge ${look.cls}`;
  u.badge.replaceChildren(icon(look.icon), document.createTextNode(
    // "supported" is what the NLI model predicts from the passages, not a proof that the answer is right (AUD-18)
    r.released ? `Checked against the leaflet · ${ok}/${total} claims supported`
      : r.kind === "contradicted" ? "Not shown · disagrees with the leaflet"
      : r.kind === "partly" ? "Not shown · part of it could not be checked"
      : "Not shown · could not be checked"));

  u.answer.replaceChildren();
  if (r.released) {
    for (const seg of r.answer) {
      u.answer.append(seg.text);
      for (const i of seg.claims) u.answer.append(citeButton(t, r.claims[i], i, !r.medicine));
    }
  } else {
    u.answer.textContent = r.message;
  }
  u.why.hidden = !(r.released && r.cut);
  u.why.textContent = "This answer was shortened: it reached the length limit, and its unfinished last sentence was left out.";

  drawChecks(t);
  // Released answers keep their evidence details. A withheld draft has details only in developer mode.
  u.toggle.parentElement.hidden = !total;
  u.toggleText.textContent = r.released ? "View Claim Verification & Evidence"
    : "Developer view: the withheld draft (users never see this)";
  drawDetails(t);
  openDetails(t, false);
}

// The action contract (Section 4.10, audit item AUD-01, 31/12/2026). The page follows the same binary rule that
// Chapter Five evaluates: an answer is shown only when every claim is supported. Otherwise the page shows the fixed
// abstention message, the reason, and up to three passages of the leaflet in its own words. The server does not send
// any sentence of a withheld draft (not even its supported claims), so the page cannot show one by mistake.
// (Until 31/12/2026 a "partly verified" view showed the supported sentences of a withheld answer, and a "Details for
// the team" panel showed every claim of a withheld draft. In the replay of the frozen test answers that panel would
// have shown the two wrong claims of answer B063 marked as supported, so both were removed from the user view.)
function markedPassage(passage, words) {
  // The words of the leaflet passage that are closest to the draft, chosen by the server, so the eye finds them
  const set = new Set(words || []);
  const box = el("blockquote", "mix-passage");
  for (const part of passage.split(/([A-Za-z0-9]+)/)) {
    if (set.has(part.toLowerCase())) box.append(el("mark", "", part));
    else box.append(part);
  }
  return box;
}

function drawChecks(t) {
  const r = t.result, box = t.ui.checks;
  box.replaceChildren();
  box.hidden = r.released;
  if (box.hidden) return;
  const leaflet = r.medicine ? `the ${r.medicine} leaflet` : "the leaflets";
  const evidence = r.evidence || [], count = r.claim_count ?? r.claims.length;
  box.append(el("p", "checks-lead",
    !count ? "The draft had no sentence that could be checked, so nothing is shown."
      : r.kind === "contradicted" ? `Part of the draft disagrees with ${leaflet}, so none of it is shown.`
      : r.kind === "partly" ? `Part of the draft could not be found in ${leaflet}, so none of it is shown. One missing `
        + "part, such as a warning, can change what the rest means."
      : `TrustMed could not find the answer to this question in ${leaflet}.`));
  if (evidence.length) {
    const part = el("div", "evidence");
    part.append(el("h4", "", `Read what ${leaflet} says`),
      el("p", "near-where", "These are the leaflet's own words, not an answer written by TrustMed. They are the "
        + "passages closest to the draft, and they may not answer your question exactly."));
    for (const ev of evidence) {
      const gap = el("div", "mix-gap");
      const quote = markedPassage(ev.passage, ev.marks);
      // open the passage at its first highlighted word, not at the top
      setTimeout(() => { const m = quote.querySelector("mark"); if (m) quote.scrollTop = Math.max(0, m.offsetTop - 24); }, 0);
      gap.append(quote, el("p", "mix-where", `${ev.medicine}, ${ev.section}, page ${ev.page}.`));
      const links = el("div", "src");
      if (ev.file && typeof DEMO === "undefined") {
        const go = el("button", "link", "Show it on the leaflet page");
        go.type = "button";
        go.onclick = () => showPage({ ...ev, claim: (ev.marks || []).join(" ") });
        links.append(go);
      }
      if (ev.pdf) {
        const pdf = el("a", "", "Open the leaflet");
        pdf.href = ev.pdf;
        pdf.target = "_blank";
        links.append(pdf);
      }
      gap.append(links);
      part.append(gap);
    }
    box.append(part);
  }
  const tip = el("div", "checks-tip");
  // Two example questions, never the one the user has just asked
  const same = q => q.toLowerCase().replace(/[^a-z ]/g, "").trim();
  const ideas = r.medicine ? [`What is ${r.medicine} used for?`, `How much ${r.medicine} can I take in a day?`,
                              `How should I store ${r.medicine}?`].filter(q => same(q) !== same(t.question)).slice(0, 2) : [];
  tip.append(el("strong", "", "What you can do"),
    el("p", "", urgentNotice(t.question) ? "Speak to a doctor or pharmacist, as the warning above says."
      : "Read the leaflet part above, or ask a pharmacist or doctor. You can also ask one short, specific question"
      + (ideas.length ? `, for example ${ideas.map(q => `“${q}”`).join(" or ")}` : ".")));
  box.append(tip);
}

function citeButton(t, c, i, withMedicine) {
  const b = el("button", "cite", `${withMedicine ? c.medicine + ", " : ""}${sectionShort(c.section)}, p.${c.page}`);
  b.type = "button";
  b.setAttribute("aria-label", `Evidence for claim ${i + 1}: ${c.medicine}, ${c.section}, page ${c.page}`);
  b.onclick = () => {
    openDetails(t, true);
    const target = t.ui.details.querySelector(`[data-claim="${i}"]`);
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

function openDetails(t, open) {
  t.ui.details.hidden = !open;
  t.ui.toggle.setAttribute("aria-expanded", String(open));
}

function drawDetails(t) {
  const r = t.result, box = t.ui.details;
  box.replaceChildren();
  if (!r.released && r.claims.length) {
    box.append(el("p", "not-released", "Developer view. These claims come from the draft that was withheld; users never "
      + "see them. Do not use them as medical information."));
  }
  r.claims.forEach((c, i) => {
    const look = STATUS[c.status];
    const row = el("div", "claim");
    row.dataset.claim = i;
    const head = el("div", "claim-head");
    const badge = el("span", `badge ${look.cls}`);
    badge.append(icon(look.icon), `Claim ${i + 1}: ${look.label}`);
    head.append(badge);
    row.append(head, el("p", "claim-text", c.claim));
    if (c.passage) {
      const src = el("div", "src");
      // The passage the checker matched. It is where the support score came from, not a proof that the claim is
      // right (only 18 of the 24 checked citations stated the whole claim, Table 5.17)
      const kind = c.status === "Supported" ? "Passage the checker matched" : c.status === "Contradicted" ? "Disagrees with" : "Closest passage";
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
  const th = r.thresholds, d = el("div", "run");
  // The scores are for the team and the committee, so they come last and not next to the claims
  r.claims.forEach((c, i) => d.append(
    el("div", "", `Claim ${i + 1}: support score ${c.E.toFixed(2)}, contradiction score ${c.C.toFixed(2)}.`)));
  d.append(el("div", "", "The scores are model outputs after temperature scaling. They are not the probability that a claim is correct."));
  d.append(
    el("div", "", `Rule: released only if every claim has a support score of at least ${th.tau_e.toFixed(2)} and a contradiction score below ${th.tau_c.toFixed(2)}.`
      + (th.provisional ? " These thresholds are provisional." : "")),
    el("div", "", `${r.medicine || "All leaflets"}, ${r.k} passages. Search ${r.times.retrieval} s, draft ${r.times.generation} s, check ${r.times.guardrail} s, total ${r.times.total} s.`),
    el("div", "", `Models: ${info.models.embedding}, ${info.models.llm}, ${info.models.nli}.`));
  box.append(d);
}

// ---------- Events ----------
$("form").onsubmit = e => {
  e.preventDefault();
  const q = $("q").value.trim();
  if (!q || $("send").disabled) return;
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
$("filter").oninput = drawMedicines;
$("new").onclick = startPage;
function startPage() {
  current = null;
  choose(null);                // a new chat must not stay on the last leaflet
  drawHistory();
  $("thread").hidden = true;
  $("start").hidden = false;
  $("q").value = "";
  grow();
  closeMenu();
  $("q").focus();
}
$("hist-clear").onclick = () => {
  const gone = current && !isRunning(chatOf(current));
  chats = chats.filter(isRunning);         // a chat with a running question stays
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
  b.onclick = () => { choose(med); if (ready) ask(q); else { $("q").value = q; grow(); } };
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
