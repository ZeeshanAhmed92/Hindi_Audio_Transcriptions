/* Alerts page: filtered, paginated, grouped-per-segment alert list +
   preview panel on the right. */

/* Two levels. The page opens on `keywords` — one row per watched word, the
   way the Keywords page lists them — and clicking a row drills into `alerts`,
   which is the table this page always had, filtered to that keyword and split
   into its match tiers.

   The flat list answers "what came in", which is one column mixing every
   watched word together. What an operator actually asks is "what did HFCL
   catch", and only then wants the chunks. */
let state = { view: "keywords", keyword: null, page: 1, pageSize: 10,
              sort: "newest", total: 0, tier: "", tierCounts: {} };
let bar;

/* The Search page's three tabs, because an alert IS the keyword's search now
   (matcher.py): the same spellings, sorted into the same tabs by how they
   read as the keyword. What a keyword shows here is what typing it on Search
   shows, filed under the time it aired.

   Distant spellings are listed but never counted as new — for a short name
   that tab is where ordinary words land (SWFI: सभी, "all", 81,024 chunks). */
const TIER_TAB = { 0: "Exact match", 1: "Close spellings", 2: "Distant spellings" };
const TIER_HINT = {
  0: "The keyword's own spellings, found in the transcript",
  1: "Spellings that read almost the same as the keyword — often the ASR's misspelling of it",
  2: "Spellings that only partly read like the keyword. Never counted as new; check against the clip.",
};

function renderTabs() {
  const host = document.getElementById("alerts-tabs");
  if (!host) return;
  const tiers = Object.keys(state.tierCounts)
    .filter(t => state.tierCounts[t] > 0).map(Number).sort((a, b) => a - b);
  // One group, or none: a lone tab reading "Exact match 41" is furniture. Say
  // "Alerts" and let the count above the table do the counting.
  if (tiers.length < 2) {
    host.innerHTML = `<button class="active">Alerts</button>`;
    return;
  }
  const n = x => (x || 0).toLocaleString();
  host.innerHTML = tiers.map(t =>
    `<button data-tier="${t}" title="${esc(TIER_HINT[t] || "")}"${
      String(t) === state.tier ? ' class="active"' : ""}>${esc(TIER_TAB[t] || "Other")
    }<span class="tab-count">${n(state.tierCounts[String(t)])}</span></button>`).join("");
  host.querySelectorAll("button[data-tier]").forEach(btn => {
    btn.addEventListener("click", () => {
      const t = btn.dataset.tier;
      state.tier = state.tier === t ? "" : t;   // pressing the live tab clears it
      state.page = 1;                           // page 3 of exact is not page 3 of fuzzy
      load();
    });
  });
}

// Keyword tag: ≈ marks a distant spelling (or an old near-match alert), ✎ a
// keyword found in the corrected transcript rather than the raw ASR text.
function kwTag(k) {
  const fuzzy = k.match_type === "distant" || k.match_type === "fuzzy";
  const corr = k.match_source === "corrected";
  const cls = "kw-tag" + (fuzzy ? " kw-fuzzy" : "") + (corr ? " kw-corrected" : "");
  const tips = [];
  if (fuzzy) tips.push("Distant spelling — verify against the clip");
  if (corr) tips.push("Matched in the ByT5-corrected transcript");
  const title = tips.length ? ` title="${esc(tips.join(" · "))}"` : "";
  const pre = (fuzzy ? "≈ " : "") + (corr ? "✎ " : "");
  return `<span class="${cls}"${title}>${pre}${esc(k.keyword)}</span>`;
}

/* Story tone on the Alerts page (user 2026-11-15: "make tone tagging at the time when story is splitted using 12B model
   ... show them on alerts page ... in this way we wont have to run model at search time on alerts"): every alerted
   chunk gets the tone the 12B gave its story when the stories were split -- positive / negative / neutral, or "ad" /
   "other" when the chunk is not news. Looked up from the story engine (:5014) after the rows are drawn; no model runs
   here. No story category (user 2026-11-15). Chunks outside the hours that have stories get no chip. */
const STORY_ENGINE = `${location.protocol}//${location.hostname}:5014`;
const TONE_CHIP = { positive: "background:#d9f2d9;color:#1e6b1e", negative: "background:#f8d7d7;color:#9b1c1c",
                    neutral: "background:#e8e8e8;color:#444" };
function storyChip(txt, style, tip) {
  return `<span class="tone-chip" style="display:inline-block;margin:3px 3px 0 0;padding:1px 7px;border-radius:9px;font-size:11px;${style}" title="${esc(tip)}">${esc(txt)}</span>`;
}
let toneRun = 0;
async function storyTags(rows) {
  const run = ++toneRun;                       // a newer page of rows cancels the lookup still running
  const segs = [...new Set(rows.map(r => r.segment_id).filter(Boolean))];
  if (!segs.length) return;
  // the alert's keywords pick, of the stories a chunk overlaps, the one that talks about them (one chip per alert)
  const kw = rows.filter(r => r.segment_id && (r.keywords || []).length)
    .map(r => `${r.segment_id}:${r.keywords.map(k => String(k.keyword || "").replace(/[|;:]/g, " ")).join("|")}`).join(";");
  let d = null;
  try { d = await (await fetch(`${STORY_ENGINE}/api/story_tags?segs=${segs.join(",")}&kw=${encodeURIComponent(kw)}`)).json(); } catch (e) { return; }
  if (run !== toneRun) return;
  for (const [seg, list] of Object.entries(d || {})) {
    if (!list.length) continue;
    const seen = new Set(); let html = "";
    for (const s of list) {
      const key = s.type === "news" ? s.tone : s.type; if (!key || seen.has(key)) continue; seen.add(key);
      const when = `story ${String(s.start).slice(11)} - ${String(s.end).slice(11)}`;
      html += s.type !== "news" ? storyChip(s.type, "background:#eee;color:#555", `${when}: not news (${s.type})`)
                                : storyChip(s.tone, TONE_CHIP[s.tone] || "", `${when}: tone of this news (Gemma 4 12B, at story splitting)`);
    }
    for (const cell of document.querySelectorAll(`#alerts-body tr[data-seg="${seg}"] td.cell-time`))
      if (html && !cell.querySelector(".tone-chip")) cell.insertAdjacentHTML("beforeend", `<div class="story-tags">${html}</div>`);
  }
}

function alertRow(r) {
  const air = fmtAir(r.air_time);
  const kws = r.keywords || [];
  const st = r.status === "new"
    ? `<span class="pill st-new">New</span>`
    : `<span class="pill st-viewed">Viewed</span>`;
  // display_* carries the corrected word with the spelling it replaced in
  // brackets (जीशान (जिशान)); the plain field is the transcript as stored.
  const txt = r.display_text || r.text;
  const corr = r.display_corrected_text || r.corrected_text;
  const showCorr = corr && corr !== txt;
  return `
    <tr data-seg="${r.segment_id}">
      <td class="cell-time">${air.time12}<span class="sub">${air.dateStr}</span></td>
      <td>${sevBadge(r.severity)}</td>
      <td>
        <div class="alert-text">${highlight(txt, r.variants)}</div>
        ${showCorr ? `<div class="alert-corrected"><span class="corr-label">✎ corrected</span> ${highlight(corr, r.variants)}</div>` : ""}
        ${matchedRow([txt, showCorr ? corr : null], r.variants, r.language)}
        <div class="kw-row">Keywords:
          ${kws.map(kwTag).join(", ")}
        </div>
      </td>
      <td><div class="cell-channel">
        ${chanLogo(r.channel_slug, r.channel_name)}
        <div class="chan-name">${esc(r.channel_name)}<span class="sub">${esc(r.language)}</span></div>
      </div></td>
      <td>${st}</td>
      <td><div class="cell-actions">
        <!-- No play button: clicking the row opens the alert in the player,
             which is also what marks it viewed. -->
        <button class="icon-ghost" title="Bookmark (coming soon)">&#9734;</button>
        <button class="icon-ghost" title="More">&#8942;</button>
      </div></td>
    </tr>`;
}

/* ---- level one: a row per keyword ---- */

/* Which tiers caught it, as a line of counted pills. The point of the column
   is that "HFCL, 33 chunks" and "HFCL, 33 chunks all of them near matches"
   are very different mornings, and the second needs an operator's eyes. */
function foundBy(r) {
  const bits = [];
  if (r.tier_0) bits.push(`<span class="pill sev-low" title="${esc(TIER_HINT[0])}">${r.tier_0} exact</span>`);
  if (r.tier_1) bits.push(`<span class="pill st-new" title="${esc(TIER_HINT[1])}">${r.tier_1} close</span>`);
  if (r.tier_2) bits.push(`<span class="pill sev-med" title="${esc(TIER_HINT[2])}">${r.tier_2} distant</span>`);
  return bits.join(" ") || `<span class="faint">—</span>`;
}

function kwSummaryRow(r) {
  const air = r.last_at ? fmtAir(r.last_at) : null;
  return `
    <tr class="kw-sum-row" data-id="${r.group_id}" data-kw="${esc(r.keyword)}"
        title="Show this keyword's alerts">
      <td>
        <span class="kw-sum-name">${esc(r.keyword)}</span>
        ${r.unread ? `<span class="pill st-new kw-sum-unread">${r.unread} new</span>` : ""}
        ${r.enabled ? "" : `<span class="pill st-off" title="This keyword is switched off; these are alerts it raised before that">off</span>`}
        ${r.variants > 1 ? `<div class="faint kw-sum-sub">${r.variants} spellings matched</div>` : ""}
      </td>
      <td>${sevBadge(r.severity)}</td>
      <td class="kw-sum-n">${(r.chunks || 0).toLocaleString()}</td>
      <td>${foundBy(r)}</td>
      <td>${r.channels || 0}</td>
      <td>${air ? `${esc(air.time12)}<div class="faint">${esc(air.dateStr)}</div>`
                : `<span class="faint">—</span>`}</td>
    </tr>`;
}

async function loadKeywords() {
  const body = document.getElementById("kw-body");
  try {
    const d = await apiGet(`/api/dash/alerts/by_keyword?${filterParams(bar.getState())}`);
    const rows = d.rows || [];
    document.getElementById("alerts-count").textContent =
      `${(d.total_chunks || 0).toLocaleString()} alerts across `
      + `${rows.length} keyword${rows.length === 1 ? "" : "s"}`;
    body.innerHTML = rows.length
      ? rows.map(kwSummaryRow).join("")
      : `<tr><td colspan="6" class="tbl-empty">No keyword has alerted under these
           filters. <a href="/keywords">Add a keyword</a> to start watching for one.</td></tr>`;
    body.querySelectorAll(".kw-sum-row").forEach(tr => {
      tr.addEventListener("click", () => openKeyword(tr.dataset.id, tr.dataset.kw));
    });
  } catch (e) {
    body.innerHTML = `<tr><td colspan="6" class="tbl-empty">Failed to load: ${esc(e.message)}</td></tr>`;
  }
}

/* ---- moving between the two levels ---- */

function setView(view) {
  state.view = view;
  const on = view === "alerts";
  document.getElementById("kw-view").classList.toggle("hidden", on);
  document.getElementById("alert-view").classList.toggle("hidden", !on);
  document.getElementById("alerts-tabs").classList.toggle("hidden", !on);
  document.getElementById("alerts-foot").classList.toggle("hidden", !on);
  const crumb = document.getElementById("alerts-crumb");
  if (!on) {
    crumb.textContent = "Keywords";
    return;
  }
  // The way back is the breadcrumb itself, not a separate button parked in a
  // corner — it is the only thing on the strip that changed.
  crumb.innerHTML = `<a href="#" class="crumb-back">← Keywords</a>
    <span class="crumb-sep">/</span> ${esc(state.keyword.keyword)}`;
  crumb.querySelector(".crumb-back").addEventListener("click", e => {
    e.preventDefault(); closeKeyword();
  });
}

function openKeyword(id, keyword) {
  state.keyword = { id: String(id), keyword };
  state.page = 1;
  state.tier = "";           // a tier picked for one keyword means nothing here
  setView("alerts");
  load();
}

function closeKeyword() {
  state.keyword = null;
  state.page = 1;
  state.tier = "";
  setView("keywords");
  load();
}

async function load() {
  if (state.view === "keywords") return loadKeywords();
  const body = document.getElementById("alerts-body");
  const params = filterParams(bar.getState(), {
    page: state.page, page_size: state.pageSize,
    sort: state.sort === "oldest" ? "oldest" : "newest",
    match_tier: state.tier,
    // Overrides whatever the filter bar's own keyword picker holds: drilling
    // into HFCL while the bar says "modi" would otherwise AND the two and
    // show an empty table with no explanation.
    keywords: state.keyword ? state.keyword.id : "",
  });
  try {
    const d = await apiGet(`/api/dash/alerts?${params}`);
    state.total = d.total;
    // The server drops a tab that the current filters emptied, and says so by
    // echoing back what it actually applied. Following that keeps the active
    // tab from being one the counts no longer contain.
    state.tierCounts = d.tier_counts || {};
    state.tier = d.match_tier || "";
    renderTabs();
    document.getElementById("alerts-count").textContent = `${d.total} alerts found`;
    if (!d.rows.length) {
      body.innerHTML = `<tr><td colspan="6" class="tbl-empty">No alerts match the current filters.</td></tr>`;
    } else {
      body.innerHTML = d.rows.map(alertRow).join("");
      bindRows(d.rows);
      storyTags(d.rows);       // tone of the alerted chunk's story (12B at story splitting; :5014 lookup)
      // Not awaited: the roman readings arrive after the rows are already on
      // screen, so a slow reading model never delays the alerts themselves.
      // The watched words are this page's "what was typed": an alert row is a
      // keyword's own search, so its spellings read back as the keyword the
      // same way a search term's do.
      fillMatchedWords("#alerts-body",
                       d.rows.flatMap(r => (r.keywords || []).map(k => k.keyword)));
    }
    renderPager(document.getElementById("pager"), {
      page: state.page, total: d.total, pageSize: state.pageSize,
      onPage: p => { state.page = p; load(); },
    });
    const lo = d.total === 0 ? 0 : (state.page - 1) * state.pageSize + 1;
    const hi = Math.min(state.page * state.pageSize, d.total);
    document.getElementById("range-label").textContent = `${lo} – ${hi} of ${d.total}`;
  } catch (e) {
    body.innerHTML = `<tr><td colspan="6" class="tbl-empty">Failed to load: ${esc(e.message)}</td></tr>`;
  }
}

function bindRows(rows) {
  const byId = Object.fromEntries(rows.map(r => [String(r.segment_id), r]));
  document.querySelectorAll("#alerts-body tr[data-seg]").forEach(tr => {
    const seg = tr.dataset.seg;
    const openIt = async () => {
      document.querySelectorAll("#alerts-body tr").forEach(x => x.classList.toggle("selected", x === tr));
      const r = byId[seg];
      Player.open(seg, { variants: r ? r.variants : [] });
      // Mark viewed + flip the pill in place.
      try {
        await apiPost(`/api/dash/alerts/segment/${seg}/viewed`);
        const pill = tr.querySelector(".pill");
        if (pill) { pill.className = "pill st-viewed"; pill.textContent = "Viewed"; }
      } catch (e) {}
    };
    tr.addEventListener("click", e => {
      if (e.target.closest(".icon-ghost")) return;
      openIt();
    });
  });
}

/* Export Excel, the way the Search page exports: a sheet per tab (Exact match,
   Close spellings, Distant spellings), each with every alert chunk of that
   tab under the current filters -- the keyword drilled into, or every keyword
   when standing on the list -- in the table's columns
   (dashboard.api_alerts_xlsx). All tabs, whichever one is open, so each
   sheet's rows equal its tab's count. Fetched rather than linked so the button
   can say it is working.

   A dashboard started before the route existed answers 404; it then gets the
   old one-tab CSV rather than an error, until the dashboard is restarted. */
async function exportExcel(btn) {
  const params = filterParams(bar.getState(), {
    sort: state.sort,
    keywords: state.keyword ? state.keyword.id : "",
  });
  const label = btn.innerHTML;
  btn.disabled = true;
  btn.textContent = "Exporting…";
  try {
    const r = await fetch(`/api/dash/alerts/export.xlsx?${params}`);
    if (r.status === 404) {
      params.set("match_tier", state.view === "alerts" ? state.tier : "");
      window.open(`/api/dash/alerts/export.csv?${params}`, "_blank");
      toast("Excel export starts working after the dashboard restarts — this is the old CSV.", "error");
      return;
    }
    if (!r.ok) {
      let msg = `HTTP ${r.status}`;
      try { msg = (await r.json()).error || msg; } catch (e) { /* not JSON */ }
      throw new Error(msg);
    }
    const blob = await r.blob();
    const cd = r.headers.get("Content-Disposition") || "";
    const name = (cd.match(/filename="([^"]+)"/) || [])[1] || "alerts.xlsx";
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    // Revoked later: revoking at once can cancel the save in some browsers.
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
    toast(`Exported ${name}`, "ok");
  } catch (e) {
    toast(`Export failed: ${e.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.innerHTML = label;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  bar = makeFilterBar(document.getElementById("filterbar"), {
    // No search box (user, 2026-09-28): the page lists each keyword's chunks
    // and the operator does not search within them.
    dateRange: true, keywords: true, channels: true, severity: true, status: true,
    onChange: () => { state.page = 1; load(); },
  });

  document.getElementById("sort-select").addEventListener("change", e => {
    state.sort = e.target.value; state.page = 1; load();
  });
  document.getElementById("page-size").addEventListener("change", e => {
    state.pageSize = parseInt(e.target.value, 10); state.page = 1; load();
  });
  // Restored BEFORE the first load below, so the control and the table agree
  // on the first paint rather than after a second request.
  rememberControl("sort-select", v => { state.sort = v; });
  rememberControl("page-size", v => { state.pageSize = parseInt(v, 10); });
  const exportBtn = document.getElementById("btn-export");
  exportBtn.addEventListener("click", () => exportExcel(exportBtn));
  document.getElementById("btn-mark-all").addEventListener("click", async () => {
    // Confirm FIRST, naming the number and saying plainly when nothing narrows
    // it. This button used to fire on a single unguarded click, and with an
    // empty filter bar that is the whole archive: it took all 7,900 alerts on
    // 10 Aug because a double-click landed on it with no filter set.
    const st = bar.getState();
    const narrowed = Boolean(
      st.from || st.to ||
      (st.keywords || []).length || (st.channels || []).length ||
      (st.severities || []).length || (st.statuses || []).length);
    const n = (state.total || 0).toLocaleString();
    if (!window.confirm(narrowed
        ? `Mark ${n} alert(s) matching the current filters as read?`
        : `No filters are set — this marks ALL ${n} alerts in the archive as `
          + `read, not just the ones on screen.\n\nContinue?`)) return;
    try {
      const params = filterParams(bar.getState());
      const r = await apiPost(`/api/dash/alerts/mark_all_read?${params}`);
      // Say how many. A bulk status change that touched more than the operator
      // was looking at should be visible the moment it happens.
      toast(r && typeof r.updated === "number"
        ? `Marked ${r.updated} alert${r.updated === 1 ? "" : "s"} as read`
        : "All matching alerts marked as read", "ok");
      load();
    } catch (e) { toast(`Failed: ${e.message}`, "error"); }
  });

  setView("keywords");
  load();
  setInterval(() => { if (state.page === 1) load(); }, 60000);  // gentle auto-refresh
});
