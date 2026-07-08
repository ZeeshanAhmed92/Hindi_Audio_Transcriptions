/* Transcripts page: chronological browser over everything transcribed. */

let state = { page: 1, pageSize: 25, total: 0 };
let bar;

function row(r) {
  const air = fmtAir(r.air_time);
  return `
    <tr data-seg="${r.segment_id}">
      <td class="cell-time">${air.time12}<span class="sub">${air.dateStr}</span></td>
      <td><div class="alert-text">${esc(r.text)}</div></td>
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
  const body = document.getElementById("tr-body");
  const params = filterParams(bar.getState(), { page: state.page, page_size: state.pageSize });
  try {
    const d = await apiGet(`/api/dash/transcripts?${params}`);
    state.total = d.total;
    document.getElementById("tr-count").textContent = `${d.total} segments`;
    document.getElementById("strip-count").textContent = `${d.total} SEGMENTS`;
    if (!d.rows.length) {
      body.innerHTML = `<tr><td colspan="5" class="tbl-empty">No transcripts yet.
        Enable transcription for a channel under Settings → Channels.</td></tr>`;
    } else {
      body.innerHTML = d.rows.map(row).join("");
      document.querySelectorAll("#tr-body tr[data-seg]").forEach(tr => {
        tr.addEventListener("click", () => {
          document.querySelectorAll("#tr-body tr").forEach(x => x.classList.toggle("selected", x === tr));
          Player.open(tr.dataset.seg, { title: "PREVIEW" });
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
    body.innerHTML = `<tr><td colspan="5" class="tbl-empty">Failed to load: ${esc(e.message)}</td></tr>`;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  bar = makeFilterBar(document.getElementById("filterbar"), {
    dateRange: true, channels: true,
    onChange: () => { state.page = 1; load(); },
  });
  document.getElementById("page-size").addEventListener("change", e => {
    state.pageSize = parseInt(e.target.value, 10); state.page = 1; load();
  });
  load();
  setInterval(() => { if (state.page === 1) load(); }, 60000);
});
