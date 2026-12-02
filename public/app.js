// patchdiff search page (v2 UI mirror of v1)

const TYPES = ["buff", "nerf", "bug_fix", "new_content", "other"];
const NAMES = { buff: "Buff", nerf: "Nerf", bug_fix: "Bug fix", new_content: "New content", other: "Other change" };
const PLURALS = { buff: "buffs", nerf: "nerfs", bug_fix: "fixes", new_content: "additions", other: "other" };
const GLYPHS = { buff: "↑", nerf: "↓", bug_fix: "✓", new_content: "+", other: "~" };
const INFO_FLAGS = new Set(["multi_item", "item_looks_like_list", "regex_override"]);

let changeType = "";
let lastQuery = "";
let selectedRecordId = "";
let activeRecordRequest = 0;
const currentRecords = new Map();
const recordCache = new Map();

const form = document.getElementById("search-form");
const box = document.getElementById("q");
const status = document.getElementById("status");
const out = document.getElementById("results");
const patchNotesPanel = document.getElementById("patch-notes");

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function gameName(slug) {
  if (!slug) return "";
  let words = slug.split("-");
  for (let i = 0; i < words.length; i++) {
    words[i] = words[i].charAt(0).toUpperCase() + words[i].slice(1);
  }
  return words.join(" ").replace("Counter Strike", "Counter-Strike");
}

function plural(n, word) {
  if (n === 1) return n + " " + word;
  return n + " " + word + (/(s|ch|sh|x)$/.test(word) ? "es" : "s");
}

function day(d) {
  return `<span class="nowrap">${esc(d)}</span>`;
}

// wrap query terms in <mark>, text is escaped first
function highlight(text, terms) {
  let html = esc(text);
  let parts = [];
  for (let t of terms || []) {
    if (t && t.length > 1) parts.push(t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  }
  if (parts.length === 0) return html;
  let re = new RegExp("\\b(" + parts.join("|") + ")", "gi");
  return html.replace(re, "<mark>$1</mark>");
}

function typeOf(rec) {
  if (!rec.extracted) return "unknown";
  return rec.change_type || "other";
}

// only show numbers or a real before/after, a lone "increased" says nothing the type doesn't
function values(rec) {
  if (!rec.new_value) return "";
  if (!rec.old_value && !/\d/.test(rec.new_value)) return "";
  let old = rec.old_value ? `<span class="old">${esc(rec.old_value)}</span><span class="to">→</span>` : "";
  return `<div class="values">${old}<span class="new">${esc(rec.new_value)}</span></div>`;
}

function safeHttpUrl(raw) {
  if (!raw) return "";
  try {
    let u = new URL(String(raw));
    if (u.protocol === "https:" || u.protocol === "http:") return u.href;
  } catch {
    return "";
  }
  return "";
}

function buildHighlightedFragment(fullText, needle) {
  let frag = document.createDocumentFragment();
  let q = (needle || "").trim();
  if (!q) {
    frag.appendChild(document.createTextNode(fullText));
    return frag;
  }
  let lowerFull = fullText.toLowerCase();
  let lowerNeedle = q.toLowerCase();
  let idx = lowerFull.indexOf(lowerNeedle);
  if (idx === -1) {
    frag.appendChild(document.createTextNode(fullText));
    return frag;
  }
  let pos = 0;
  while (idx !== -1) {
    if (idx > pos) {
      frag.appendChild(document.createTextNode(fullText.slice(pos, idx)));
    }
    let mark = document.createElement("mark");
    mark.textContent = fullText.slice(idx, idx + q.length);
    frag.appendChild(mark);
    pos = idx + q.length;
    idx = lowerFull.indexOf(lowerNeedle, pos);
  }
  if (pos < fullText.length) {
    frag.appendChild(document.createTextNode(fullText.slice(pos)));
  }
  return frag;
}

function syncSelectedRow() {
  for (let el of out.querySelectorAll(".change[data-record-id]")) {
    el.classList.toggle("selected", Boolean(selectedRecordId) && el.dataset.recordId === selectedRecordId);
  }
}

function closePatchNotes() {
  selectedRecordId = "";
  activeRecordRequest += 1;
  syncSelectedRow();
  if (patchNotesPanel) {
    patchNotesPanel.hidden = true;
    patchNotesPanel.replaceChildren();
  }
}

function renderPatchNotes(rec, options = {}) {
  if (!patchNotesPanel) return;

  let head = document.createElement("div");
  head.className = "patch-notes-head";

  let titleWrap = document.createElement("div");
  titleWrap.className = "patch-notes-title-wrap";

  let kicker = document.createElement("span");
  kicker.className = "patch-notes-kicker";
  kicker.textContent = "Original patch notes";
  titleWrap.appendChild(kicker);

  let titleEl = document.createElement("h3");
  titleEl.className = "patch-notes-title";
  let titleText = (rec && rec.post_title) ? rec.post_title : "Patch Notes";
  let safeUrl = safeHttpUrl(rec && rec.url);
  if (safeUrl) {
    let link = document.createElement("a");
    link.className = "patch-notes-link";
    link.href = safeUrl;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = titleText;
    titleEl.appendChild(link);
  } else {
    titleEl.textContent = titleText;
  }
  titleWrap.appendChild(titleEl);

  let meta = document.createElement("div");
  meta.className = "patch-notes-meta";
  if (rec && rec.date) {
    let dateSpan = document.createElement("span");
    dateSpan.className = "patch-notes-date";
    dateSpan.textContent = rec.date;
    meta.appendChild(dateSpan);
  }
  if (rec && rec.version) {
    let verSpan = document.createElement("span");
    verSpan.className = "patch-notes-version";
    verSpan.textContent = "v" + rec.version;
    meta.appendChild(verSpan);
  }
  if (rec && rec.game) {
    let gameSpan = document.createElement("span");
    gameSpan.className = "patch-notes-game";
    gameSpan.textContent = gameName(rec.game);
    meta.appendChild(gameSpan);
  }
  if (meta.childNodes.length > 0) {
    titleWrap.appendChild(meta);
  }

  let closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "patch-notes-close";
  closeBtn.setAttribute("aria-label", "Close patch notes");
  closeBtn.textContent = "Close";
  closeBtn.addEventListener("click", closePatchNotes);

  head.append(titleWrap, closeBtn);

  let body = document.createElement("div");
  body.className = "patch-notes-body";

  if (options.loading) {
    let loadingEl = document.createElement("p");
    loadingEl.className = "patch-notes-empty";
    loadingEl.textContent = "Loading patch notes…";
    body.appendChild(loadingEl);
  } else if (options.error) {
    let errEl = document.createElement("p");
    errEl.className = "patch-notes-empty";
    errEl.textContent = options.error;
    body.appendChild(errEl);
  } else {
    let rawFull = rec && rec.full_text != null ? String(rec.full_text) : "";
    if (!rawFull.trim()) {
      let emptyEl = document.createElement("p");
      emptyEl.className = "patch-notes-empty";
      emptyEl.textContent = "Patch notes unavailable for this record";
      body.appendChild(emptyEl);
    } else {
      let textEl = document.createElement("div");
      textEl.className = "patch-notes-text";
      textEl.appendChild(buildHighlightedFragment(rawFull, rec ? rec.text : ""));
      body.appendChild(textEl);

      if (rec && rec.full_text_truncated) {
        let truncEl = document.createElement("p");
        truncEl.className = "patch-notes-truncated";
        truncEl.textContent = "Showing first 20,000 characters of patch notes.";
        body.appendChild(truncEl);
      }
    }
  }

  patchNotesPanel.replaceChildren(head, body);
  patchNotesPanel.hidden = false;
}

async function openRecord(recordId) {
  if (!recordId) return;
  selectedRecordId = recordId;
  syncSelectedRow();

  let summary = currentRecords.get(recordId) || { record_id: recordId };
  if (recordCache.has(recordId)) {
    renderPatchNotes(recordCache.get(recordId));
    if (patchNotesPanel) patchNotesPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    return;
  }

  let reqId = ++activeRecordRequest;
  renderPatchNotes(summary, { loading: true });
  if (patchNotesPanel) patchNotesPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });

  let res = await safeFetchJson("/api/record?id=" + encodeURIComponent(recordId));
  if (reqId !== activeRecordRequest) return;
  if (!res.ok) {
    renderPatchNotes(summary, { error: res.error || "Failed to load patch notes" });
    return;
  }
  let fullRec = (res.data && res.data.record) ? res.data.record : summary;
  recordCache.set(recordId, fullRec);
  renderPatchNotes(fullRec);
}

function changeRow(rec, terms) {
  let t = typeOf(rec);
  let glyph = GLYPHS[t] || "?";
  let itemCanon = rec.item_canon || rec.item || "";
  let item = rec.item
    ? `<button class="item" data-item="${esc(itemCanon)}" data-game="${esc(rec.game || "")}" title="Show every change to ${esc(rec.item)}">${esc(rec.item)}</button>`
    : `<span class="item none">No item found</span>`;
  let kind = t === "unknown" ? "Not labeled yet" : NAMES[t];
  let stat = rec.stat ? `<span class="stat">${esc(rec.stat)}</span>` : "";
  let trail = [];
  if (rec.section) trail.push(rec.section);
  if (rec.parent) trail.push(rec.parent);
  let trailHtml = trail.length ? `<p class="trail">Under ${esc(trail.join(" / "))}</p>` : "";
  let flags = (rec.flags || "").split(",").map((f) => f.trim()).filter(Boolean);
  let badFlags = flags.filter((f) => !INFO_FLAGS.has(f));
  let showWarn = rec.validated === false || rec.validated === 0 || badFlags.length > 0;
  let warnLabel = (badFlags.length ? badFlags : flags).join(", ").replace(/_/g, " ");
  let warn = showWarn
    ? `<span class="unverified" title="Failed check: ${esc(warnLabel || "unverified")}">⚠ Part of this extraction isn't in the original text, check the patch</span>`
    : "";
  let patch = rec.version ? `${rec.post_title || "Patch"} (${rec.version})` : (rec.post_title || "Patch");
  let safeUrl = safeHttpUrl(rec.url);
  let link = safeUrl
    ? `<a href="${esc(safeUrl)}" target="_blank" rel="noopener noreferrer" title="${esc(patch)}">Read the patch</a>`
    : `<span>Read the patch</span>`;
  let ridAttr = rec.record_id ? ` data-record-id="${esc(rec.record_id)}"` : "";
  let notesBtn = rec.record_id
    ? `<button type="button" class="notes-btn" data-record-id="${esc(rec.record_id)}">View patch notes</button>`
    : "";

  return `
    <article class="change ${t}"${ridAttr}>
      <div class="gutter" aria-hidden="true">${glyph}</div>
      <div>
        ${trailHtml}
        <div class="headline">${item}<span class="kind">${kind}</span>${stat}</div>
        ${values(rec)}
        <p class="bullet">${highlight(rec.text, terms)}</p>
        ${warn}
        ${notesBtn}
      </div>
      <div class="source">
        <span class="date">${esc(rec.date)}</span>
        <span class="game">${gameName(rec.game)}</span>
        ${link}
      </div>
    </article>`;
}

function diffstat(types) {
  let html = "";
  for (let t of types) html += `<i class="${t}" title="${NAMES[t] || t}"></i>`;
  return `<span class="diffstat">${html}</span>`;
}

function emptyState(query) {
  return `<div class="empty">
    <h2>Nothing matched &ldquo;${esc(query)}&rdquo;.</h2>
    <p>Patch notes name things exactly, so try the item's in-game name, a stat like &ldquo;recoil&rdquo; or &ldquo;cooldown&rdquo;, or clear the game and year filters on the left.</p>
  </div>`;
}

function showList(data) {
  let results = data.results || [];
  currentRecords.clear();
  for (let rec of results) {
    if (rec && rec.record_id) currentRecords.set(rec.record_id, rec);
  }
  let n = results.length;
  if (n === 0) {
    status.innerHTML = "";
    out.innerHTML = emptyState(data.query || lastQuery);
    return;
  }
  let line = `<b>${plural(n, "change")}</b> for &ldquo;${esc(data.query || lastQuery)}&rdquo;`;
  if (data.expanded_to && data.expanded_to.length) {
    line += `, also searching for <span class="also">${esc(data.expanded_to.join(", "))}</span>`;
  }
  status.innerHTML = line;
  let html = "";
  for (let rec of results) html += changeRow(rec, data.terms);
  out.innerHTML = html;
}

// newest patch first, each patch shows its changes to this item
function showHistory(tl, fromQuery) {
  currentRecords.clear();
  if (!tl || !tl.changes || tl.changes.length === 0) {
    status.innerHTML = "";
    out.innerHTML = emptyState(tl ? tl.item : "");
    return;
  }
  for (let rec of tl.changes) {
    if (rec && rec.record_id) currentRecords.set(rec.record_id, rec);
  }
  status.innerHTML = fromQuery ? `Your question was answered as the history of <b>${esc(tl.item)}</b>.` : "";

  let byDate = {};
  let dates = [];
  for (let rec of tl.changes) {
    if (!byDate[rec.date]) {
      byDate[rec.date] = [];
      dates.push(rec.date);
    }
  }
  dates.sort().reverse();
  for (let rec of tl.changes) {
    byDate[rec.date].push(rec);
  }

  let tally = "";
  let counts = tl.counts || {};
  for (let t of TYPES) {
    if (counts[t]) tally += `<span class="kind ${t}"><b>${counts[t]}</b>${PLURALS[t]}</span>`;
  }

  let patches = "";
  for (let d of dates) {
    let types = [];
    let rows = "";
    for (let rec of byDate[d]) {
      types.push(typeOf(rec) === "unknown" ? "other" : typeOf(rec));
      rows += changeRow(rec, []);
    }
    let patchTitle = byDate[d][0].post_title ? esc(byDate[d][0].post_title) : "Patch Notes";
    patches += `
      <section class="patch">
        <div class="patch-date"><b>${d}</b>${diffstat(types)}<small>${patchTitle}</small></div>
        <div>${rows}</div>
      </section>`;
  }

  let back = fromQuery ? "" : `<button class="back" id="back">Back to the results for &ldquo;${esc(lastQuery)}&rdquo;</button>`;
  let gameLabel = tl.changes[0]?.game ? gameName(tl.changes[0].game) : "";
  let fromDay = day(dates[dates.length - 1]);
  let toDay = day(dates[0]);

  out.innerHTML = `
    ${back}
    <header class="history-head">
      <h2>${esc(tl.item)}</h2>
      <p>${gameLabel}. Changed ${plural(tl.changes.length, "time")} across ${plural(dates.length, "patch")}, from ${fromDay} to ${toDay}.</p>
      <div class="tally">${tally}</div>
    </header>
    ${patches}`;
  if (!fromQuery) {
    let backBtn = document.getElementById("back");
    if (backBtn) backBtn.onclick = () => run(lastQuery);
  }
}

// needs query-intent routing, not implemented in v2
/*
function showBoard(board, query) {
  let what = board.change_type ? PLURALS[board.change_type] : "changes";
  if (board.items.length === 0) {
    status.innerHTML = "";
    out.innerHTML = emptyState(query);
    return;
  }
  status.innerHTML = `Your question was answered as a count: <b>${plural(board.items.length, "item")}</b> with ${board.at_least} or more ${what}.`;
  let rows = "";
  for (let r of board.items) {
    rows += `<tr>
      <td><button class="item" data-item="${esc(r.item)}" data-game="${esc(r.game)}">${esc(r.item)}</button></td>
      <td>${diffstat(r.types)}</td>
      <td class="n">${r.count}</td>
      <td class="when">${gameName(r.game)}, last on ${esc(r.last)}</td>
    </tr>`;
  }
  out.innerHTML = `<table class="board">
    <thead><tr><th>Item</th><th>Changes by type</th><th class="n">Total</th><th class="when">Latest</th></tr></thead>
    <tbody>${rows}</tbody>
  </table>`;
}
*/

async function safeFetchJson(url) {
  try {
    let res = await fetch(url);
    let text = await res.text();
    let data;
    try {
      data = JSON.parse(text);
    } catch {
      data = null;
    }
    if (!res.ok) {
      let msg = (data && data.error) ? data.error : `Request failed (${res.status})`;
      return { ok: false, status: res.status, error: msg, data };
    }
    return { ok: true, status: res.status, data: data || {} };
  } catch {
    return { ok: false, status: 0, error: "Network error: failed to connect to search service", data: null };
  }
}

function buildApiAndPageParams(query) {
  let apiP = new URLSearchParams();
  let pageP = new URLSearchParams();

  apiP.set("q", query);
  apiP.set("mode", "hybrid");
  pageP.set("q", query);

  let game = document.getElementById("game").value;
  let fromVal = document.getElementById("from").value.trim();
  let toVal = document.getElementById("to").value.trim();

  if (game) {
    apiP.set("game", game);
    pageP.set("game", game);
  }
  if (fromVal) {
    apiP.set("from", `${fromVal}-01-01`);
    pageP.set("from", fromVal);
  }
  if (toVal) {
    apiP.set("to", `${toVal}-12-31`);
    pageP.set("to", toVal);
  }
  if (changeType) {
    apiP.set("type", changeType);
    pageP.set("type", changeType);
  }
  return { apiP, pageP };
}

async function run(query) {
  query = query.trim();
  if (!query) return;
  closePatchNotes();
  lastQuery = query;
  box.value = query;
  document.body.classList.add("searched");

  let { apiP, pageP } = buildApiAndPageParams(query);
  history.replaceState(null, "", "?" + pageP.toString());

  status.innerHTML = "Searching…";
  let res = await safeFetchJson("/api/search?" + apiP.toString());
  if (!res.ok) {
    status.innerHTML = `<span class="unverified">${esc(res.error)}</span>`;
    out.innerHTML = "";
    return;
  }

  // needs query-intent routing, not implemented in v2
  // if (res.data.mode === "timeline") showHistory(res.data.timeline, true);
  // else if (res.data.mode === "leaderboard") showBoard(res.data.leaderboard, query);
  showList(res.data);
}

async function openItem(item, game) {
  closePatchNotes();
  status.innerHTML = "Loading history…";
  let res = await safeFetchJson("/api/timeline?item=" + encodeURIComponent(item) + "&game=" + encodeURIComponent(game));
  if (!res.ok) {
    status.innerHTML = `<span class="unverified">${esc(res.error)}</span>`;
    out.innerHTML = "";
    return;
  }
  document.body.classList.add("searched");
  showHistory(res.data.timeline, false);
  window.scrollTo(0, 0);
}

// a real record with a before and after value, shown on the landing page
async function loadSpecimen() {
  let res = await safeFetchJson("/api/search?q=kill+reward&k=10&mode=hybrid");
  if (!res.ok || !res.data || !res.data.results) return;
  let pick = null;
  for (let rec of res.data.results) {
    if (!pick && rec.old_value && rec.new_value && /\d/.test(rec.new_value)) {
      pick = rec;
    }
  }
  if (!pick) return;
  if (pick.record_id) currentRecords.set(pick.record_id, pick);
  let spot = document.getElementById("specimen");
  if (spot) {
    spot.innerHTML = changeRow(pick, ["kill", "reward"]);
    spot.hidden = false;
  }
}

async function loadGames() {
  let res = await safeFetchJson("/api/stats");
  if (!res.ok || !res.data || !res.data.games) return;
  let select = document.getElementById("game");
  for (let g of res.data.games) {
    let opt = document.createElement("option");
    opt.value = g.game;
    opt.textContent = gameName(g.game);
    select.appendChild(opt);
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  run(box.value);
});

document.getElementById("examples").addEventListener("click", (e) => {
  let a = e.target.closest("a");
  if (!a) return;
  e.preventDefault();
  run(a.textContent);
});

document.getElementById("types").addEventListener("click", (e) => {
  let btn = e.target.closest(".type");
  if (!btn) return;
  for (let b of document.querySelectorAll(".type")) b.classList.remove("on");
  btn.classList.add("on");
  changeType = btn.dataset.type || "";
  if (lastQuery) run(lastQuery);
});

for (let id of ["game", "from", "to"]) {
  document.getElementById(id).addEventListener("change", () => {
    if (lastQuery) run(lastQuery);
  });
}

// item names in rows open that item's history; clicking a row or "View patch notes" opens patch notes
const sheet = document.querySelector(".sheet");
sheet.addEventListener("click", (e) => {
  if (e.target.closest("#patch-notes")) return;
  let itemBtn = e.target.closest(".item[data-item]");
  if (itemBtn) {
    openItem(itemBtn.dataset.item, itemBtn.dataset.game);
    return;
  }
  if (e.target.closest("a")) return;
  let notesBtn = e.target.closest(".notes-btn[data-record-id]");
  if (notesBtn) {
    openRecord(notesBtn.dataset.recordId);
    return;
  }
  let sel = window.getSelection ? window.getSelection() : null;
  if (sel && sel.toString().length > 0) return;
  let row = e.target.closest(".change[data-record-id]");
  if (row && row.dataset.recordId) {
    openRecord(row.dataset.recordId);
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && patchNotesPanel && !patchNotesPanel.hidden) {
    closePatchNotes();
  }
});

// restore a search from the url so links and refreshes work
loadGames().then(() => {
  let p = new URLSearchParams(location.search);
  if (p.get("game")) document.getElementById("game").value = p.get("game");
  if (p.get("from")) {
    document.getElementById("from").value = p.get("from").split("-")[0];
  }
  if (p.get("to")) {
    document.getElementById("to").value = p.get("to").split("-")[0];
  }
  if (p.get("type")) {
    changeType = p.get("type");
    for (let b of document.querySelectorAll(".type")) {
      b.classList.toggle("on", (b.dataset.type || "") === changeType);
    }
  }
  if (p.get("q")) run(p.get("q"));
  else loadSpecimen();
});
