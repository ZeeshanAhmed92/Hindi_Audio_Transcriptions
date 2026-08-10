/* Alerts page: filtered, paginated, grouped-per-segment alert list +
   preview panel on the right. */

let state = { page: 1, pageSize: 10, sort: "newest", total: 0 };
let bar;

// Keyword tag: ≈ marks a fuzzy (near-match) tier, ✎ marks a keyword found in
// the ByT5-corrected transcript rather than the raw ASR text.
function kwTag(k) {
  const fuzzy = k.match_type === "fuzzy";
  const corr = k.match_source === "corrected";
  const cls = "kw-tag" + (fuzzy ? " kw-fuzzy" : "") + (corr ? " kw-corrected" : "");
  const tips = [];
  if (fuzzy) tips.push("Near-match (fuzzy) — verify against the clip");
  if (corr) tips.push("Matched in the ByT5-corrected transcript");
  const title = tips.length ? ` title="${esc(tips.join(" · "))}"` : "";
  const pre = (fuzzy ? "≈ " : "") + (corr ? "✎ " : "");
  return `<span class="${cls}"${title}>${pre}${esc(k.keyword)}</span>`;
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
      <td class="muted mono">${fmtDur(r.duration_sec)}</td>
      <td>${st}</td>
      <td><div class="cell-actions">
        <button class="play-btn" title="Play">&#9654;</button>
        <button class="icon-ghost" title="Bookmark (coming soon)">&#9734;</button>
        <button class="icon-ghost" title="More">&#8942;</button>
      </div></td>
    </tr>`;
}

async function load() {
  const body = document.getElementById("alerts-body");
  const params = filterParams(bar.getState(), {
    page: state.page, page_size: state.pageSize,
    sort: state.sort === "oldest" ? "oldest" : "newest",
  });
  try {
    const d = await apiGet(`/api/dash/alerts?${params}`);
    state.total = d.total;
    document.getElementById("alerts-count").textContent = `${d.total} alerts found`;
    document.getElementById("strip-count").textContent = `${d.total} alerts`;
    if (!d.rows.length) {
      body.innerHTML = `<tr><td colspan="7" class="tbl-empty">No alerts match the current filters.</td></tr>`;
    } else {
      body.innerHTML = d.rows.map(alertRow).join("");
      bindRows(d.rows);
      // Not awaited: the roman readings arrive after the rows are already on
      // screen, so a slow reading model never delays the alerts themselves.
      fillMatchedWords("#alerts-body");
    }
    renderPager(document.getElementById("pager"), {
      page: state.page, total: d.total, pageSize: state.pageSize,
      onPage: p => { state.page = p; load(); },
    });
    const lo = d.total === 0 ? 0 : (state.page - 1) * state.pageSize + 1;
    const hi = Math.min(state.page * state.pageSize, d.total);
    document.getElementById("range-label").textContent = `${lo} – ${hi} of ${d.total}`;
  } catch (e) {
    body.innerHTML = `<tr><td colspan="7" class="tbl-empty">Failed to load: ${esc(e.message)}</td></tr>`;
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

document.addEventListener("DOMContentLoaded", () => {
  bar = makeFilterBar(document.getElementById("filterbar"), {
    dateRange: true, keywords: true, channels: true,
    searchBox: "Search alerts…", severity: true, status: true,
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
  document.getElementById("btn-export").addEventListener("click", () => {
    const params = filterParams(bar.getState(), { sort: state.sort });
    window.open(`/api/dash/alerts/export.csv?${params}`, "_blank");
  });
  document.getElementById("btn-mark-all").addEventListener("click", async () => {
    // Confirm FIRST, naming the number and saying plainly when nothing narrows
    // it. This button used to fire on a single unguarded click, and with an
    // empty filter bar that is the whole archive: it took all 7,900 alerts on
    // 10 Aug because a double-click landed on it with no filter set.
    const st = bar.getState();
    const narrowed = Boolean(
      st.q || st.from || st.to ||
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

  load();
  setInterval(() => { if (state.page === 1) load(); }, 60000);  // gentle auto-refresh
});
