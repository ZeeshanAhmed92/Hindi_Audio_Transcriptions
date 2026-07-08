/* Search page: on-demand keyword search across ALL transcripts with
   automatic transliteration of the English query. */

let state = { page: 1, pageSize: 10, total: 0, variants: [] };
let bar;

function resultRow(r) {
  const air = fmtAir(r.air_time);
  return `
    <tr data-seg="${r.segment_id}">
      <td class="cell-time">${air.time12}<span class="sub">${air.dateStr}</span></td>
      <td><div class="alert-text">${highlight(r.text, state.variants)}</div></td>
      <td><div class="cell-channel">
        ${chanLogo(r.channel_slug, r.channel_name)}
        <div class="chan-name">${esc(r.channel_name)}<span class="sub">${esc(r.language)}</span></div>
      </div></td>
      <td class="muted mono">${fmtDur(r.duration_sec)}</td>
      <td><div class="cell-actions">
        <button class="play-btn" title="Play">&#9654;</button>
      </div></td>
    </tr>`;
}

async function load() {
  const body = document.getElementById("search-body");
  const st = bar.getState();
  if (!st.q) {
    body.innerHTML = `<tr><td colspan="5" class="tbl-empty">Type a keyword above to search all transcripts.
      English queries are automatically transliterated into Hindi, Kannada, Tamil and Telugu.</td></tr>`;
    document.getElementById("search-count").textContent = "";
    document.getElementById("strip-count").textContent = "SEARCH RESULTS";
    document.getElementById("variant-note").textContent = "";
    document.getElementById("pager").innerHTML = "";
    document.getElementById("range-label").textContent = "";
    return;
  }
  body.innerHTML = `<tr><td colspan="5" class="tbl-empty">Searching…</td></tr>`;
  const params = filterParams(st, { page: state.page, page_size: state.pageSize });
  try {
    const d = await apiGet(`/api/dash/search?${params}`);
    state.total = d.total;
    state.variants = d.variants || [];
    document.getElementById("search-count").textContent = `${d.total} results found`;
    document.getElementById("strip-count").textContent = `${d.total} RESULTS`;
    const shown = state.variants.slice(0, 10).join(" · ");
    document.getElementById("variant-note").textContent =
      state.variants.length ? `Searched as: ${shown}${state.variants.length > 10 ? " …" : ""}` : "";
    if (!d.rows.length) {
      body.innerHTML = `<tr><td colspan="5" class="tbl-empty">No matches for “${esc(st.q)}”.</td></tr>`;
    } else {
      body.innerHTML = d.rows.map(resultRow).join("");
      document.querySelectorAll("#search-body tr[data-seg]").forEach(tr => {
        tr.addEventListener("click", () => {
          document.querySelectorAll("#search-body tr").forEach(x => x.classList.toggle("selected", x === tr));
          Player.open(tr.dataset.seg, { variants: state.variants, title: "PREVIEW" });
        });
      });
    }
    renderPager(document.getElementById("pager"), {
      page: state.page, total: d.total, pageSize: state.pageSize,
      onPage: p => { state.page = p; load(); },
    });
    const lo = d.total === 0 ? 0 : (state.page - 1) * state.pageSize + 1;
    const hi = Math.min(state.page * state.pageSize, d.total);
    document.getElementById("range-label").textContent = `${lo} – ${hi} of ${d.total}`;
  } catch (e) {
    body.innerHTML = `<tr><td colspan="5" class="tbl-empty">Search failed: ${esc(e.message)}</td></tr>`;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  bar = makeFilterBar(document.getElementById("filterbar"), {
    dateRange: true, channels: true,
    searchBox: "Search any keyword…", severity: true,
    onChange: () => { state.page = 1; load(); },
  });
  document.getElementById("page-size").addEventListener("change", e => {
    state.pageSize = parseInt(e.target.value, 10); state.page = 1; load();
  });
});
