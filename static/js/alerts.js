/* Alerts page: filtered, paginated, grouped-per-segment alert list +
   preview panel on the right. */

let state = { page: 1, pageSize: 10, sort: "newest", total: 0 };
let bar;

function alertRow(r) {
  const air = fmtAir(r.air_time);
  const kws = r.keywords || [];
  const st = r.status === "new"
    ? `<span class="pill st-new">New</span>`
    : `<span class="pill st-viewed">Viewed</span>`;
  return `
    <tr data-seg="${r.segment_id}">
      <td class="cell-time">${air.time12}<span class="sub">${air.dateStr}</span></td>
      <td>${sevBadge(r.severity)}</td>
      <td>
        <div class="alert-text">${highlight(r.text, r.variants)}</div>
        <div class="kw-row">Keywords:
          ${kws.map(k => `<span class="kw-tag">${esc(k.keyword)}</span>`).join(", ")}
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
    document.getElementById("strip-count").textContent = `${d.total} ALERTS`;
    if (!d.rows.length) {
      body.innerHTML = `<tr><td colspan="7" class="tbl-empty">No alerts match the current filters.</td></tr>`;
    } else {
      body.innerHTML = d.rows.map(alertRow).join("");
      bindRows(d.rows);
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
        refreshBell();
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
    dateRange: true, keywords: true, channels: true, programs: true,
    searchBox: "Search alerts…", severity: true, status: true,
    onChange: () => { state.page = 1; load(); },
  });

  document.getElementById("sort-select").addEventListener("change", e => {
    state.sort = e.target.value; state.page = 1; load();
  });
  document.getElementById("page-size").addEventListener("change", e => {
    state.pageSize = parseInt(e.target.value, 10); state.page = 1; load();
  });
  document.getElementById("btn-export").addEventListener("click", () => {
    const params = filterParams(bar.getState(), { sort: state.sort });
    window.open(`/api/dash/alerts/export.csv?${params}`, "_blank");
  });
  document.getElementById("btn-mark-all").addEventListener("click", async () => {
    try {
      const params = filterParams(bar.getState());
      await apiPost(`/api/dash/alerts/mark_all_read?${params}`);
      toast("All matching alerts marked as read", "ok");
      refreshBell(); load();
    } catch (e) { toast(`Failed: ${e.message}`, "error"); }
  });

  load();
  setInterval(() => { if (state.page === 1) load(); }, 60000);  // gentle auto-refresh
});
