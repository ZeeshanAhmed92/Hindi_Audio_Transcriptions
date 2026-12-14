/* Transcripts page: editorial feed grouped by channel — channel identity
   dot + live pulse + oversized group header, dense per-row timestamp/text/
   severity underneath.

   Channels ingest concurrently, so raw chronological order interleaves
   almost every row (multiple channels land the same air_time down to the
   second) — grouping by "consecutive same channel" would produce a new
   full-width header on nearly every row. Instead we bucket the whole page
   by channel and order the buckets by each channel's most recent segment,
   so the newest-active channel's section still leads, but each section is
   a real, scannable block instead of noise. */

let state = { page: 1, pageSize: 25, total: 0 };
let bar;
let liveMap = {};  // channel_slug -> true if recorder currently recording

async function refreshLiveMap() {
  try {
    const r = await apiGet("/api/dash/channels");
    liveMap = Object.fromEntries(r.channels.map(c => [c.slug, c.state === "running"]));
  } catch (e) { /* keep last known map */ }
}

function sevTag(r) {
  if (!r.severity) return "";
  const title = (r.matched_keywords || []).join(", ");
  return `<span title="${esc(title)}">${sevBadge(r.severity)}</span>`;
}

function trRow(r) {
  const air = fmtAir(r.air_time);
  // display_* is the same transcript with each word the word bank corrected
  // followed by the spelling it replaced — जीशान (जिशान). Added server-side
  // at render time; `text` remains the transcript exactly as stored.
  const txt = r.display_text || r.text;
  const corr = r.display_corrected_text || r.corrected_text;
  const hasCorr = corr && corr !== txt;
  const textCell = hasCorr
    ? `<div class="tr-row-text">
         <span class="tr-orig">${highlight(txt, r.matched_variants)}</span>
         <span class="tr-corr" hidden>${highlight(corr, r.matched_variants)}</span>
       </div>`
    : `<div class="tr-row-text">${highlight(txt, r.matched_variants)}</div>`;
  /* The right-hand column, and nothing rendered at all when it would be empty.
     No play button: the whole row opens the chunk in the player, so it was a
     second target for a click the row already takes. No duration: every row is
     a fixed 20- or 30-second chunk, so it printed one of two numbers down the
     entire feed.
     What is left is a severity badge and, on a ByT5-corrected chunk, one
     toggle — and most rows have neither. An empty div would still hold its
     width AND the row's 16px gap, which is the gutter the duration used to
     live in; omitting it hands all of that to the transcript. */
  const meta = sevTag(r)
    + (hasCorr ? `<button class="tr-corr-toggle" title="Show/hide the ByT5-corrected transcript">&#9998;</button>` : "");
  return `
    <div class="tr-row" data-seg="${r.segment_id}">
      <div class="tr-row-time">${air.time12}<span class="tr-row-date">${air.dateStr}</span></div>
      ${textCell}
      ${meta ? `<div class="tr-row-meta">${meta}</div>` : ""}
    </div>`;
}

function trGroup(rows, names, idx) {
  const first = rows[0];
  const isLive = !!liveMap[first.channel_slug];
  const name = names.get(first.channel_slug) || first.channel_slug;
  return `
    <div class="tr-group" style="animation-delay:${Math.min(idx, 6) * 30}ms">
      <div class="tr-group-head">
        ${chanLogo(first.channel_slug, name)}
        <h2 class="tr-group-title">${esc(name)}</h2>
        ${isLive ? livePulse() : ""}
        <span class="tr-group-meta">${esc((first.language || "").toUpperCase())} &middot; ${rows.length} segment${rows.length > 1 ? "s" : ""}</span>
      </div>
      ${rows.map(trRow).join("")}
    </div>`;
}

function renderFeed(rows) {
  const feed = document.getElementById("tr-feed");
  if (!rows.length) {
    feed.innerHTML = `<div class="tbl-empty">No transcripts yet.
      Enable transcription for a channel under Settings &rarr; Channels.</div>`;
    return;
  }
  const names = new Map();
  const buckets = new Map();  // channel_slug -> rows[], each already newest-first
  for (const r of rows) {
    names.set(r.channel_slug, r.channel_name);
    if (!buckets.has(r.channel_slug)) buckets.set(r.channel_slug, []);
    buckets.get(r.channel_slug).push(r);
  }
  const groups = [...buckets.values()].sort((a, b) => (a[0].air_time < b[0].air_time ? 1 : -1));
  feed.innerHTML = groups.map((g, i) => trGroup(g, names, i)).join("");

  feed.querySelectorAll(".tr-row[data-seg]").forEach(row => {
    row.addEventListener("click", () => {
      feed.querySelectorAll(".tr-row").forEach(x => x.classList.toggle("selected", x === row));
      Player.open(row.dataset.seg, { title: "PREVIEW" });
    });
  });
  feed.querySelectorAll(".tr-corr-toggle").forEach(btn => {
    btn.addEventListener("click", e => {
      e.stopPropagation();  // don't open the player
      const cell = btn.closest(".tr-row").querySelector(".tr-row-text");
      const orig = cell.querySelector(".tr-orig"), corr = cell.querySelector(".tr-corr");
      const showCorr = orig.hidden;  // currently showing corrected? -> back to orig
      orig.hidden = !showCorr; corr.hidden = showCorr;
      btn.classList.toggle("active", !showCorr);
    });
  });
}

async function load() {
  const feed = document.getElementById("tr-feed");
  feed.classList.add("loading");
  const params = filterParams(bar.getState(), { page: state.page, page_size: state.pageSize });
  try {
    const [d] = await Promise.all([apiGet(`/api/dash/transcripts?${params}`), refreshLiveMap()]);
    state.total = d.total;
    document.getElementById("tr-count").textContent = `${d.total} segments`;
    renderFeed(d.rows);
    renderPager(document.getElementById("pager"), {
      page: state.page, total: d.total, pageSize: state.pageSize,
      onPage: p => { state.page = p; load(); },
    });
    const lo = d.total === 0 ? 0 : (state.page - 1) * state.pageSize + 1;
    const hi = Math.min(state.page * state.pageSize, d.total);
    document.getElementById("range-label").textContent = `${lo} – ${hi} of ${d.total}`;
  } catch (e) {
    feed.innerHTML = `<div class="tbl-empty">Failed to load: ${esc(e.message)}</div>`;
  } finally {
    feed.classList.remove("loading");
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
  rememberControl("page-size", v => { state.pageSize = parseInt(v, 10); });

  /* Export what the filter bar is showing. The count is named first, and
     "every transcript ever recorded" is said in those words when nothing
     narrows it: this page opens on the whole archive, so an unguarded Export
     is 1.2M rows and a very long wait that looks like a hang. */
  document.getElementById("btn-export").addEventListener("click", () => {
    const st = bar.getState();
    const narrowed = Boolean(st.from || st.to || (st.channels || []).length);
    const n = (state.total || 0).toLocaleString();
    if (!confirm(narrowed
        ? `Export ${n} transcript chunk(s) matching the current filters as CSV?`
        : `Export ALL ${n} transcript chunks — every channel, every date?\n\n`
          + `Set a date range or pick channels first to export less.`)) return;
    window.open(`/api/dash/transcripts/export.csv?${filterParams(st)}`, "_blank");
  });

  load();
  setInterval(() => { if (state.page === 1) load(); }, 60000);
});
