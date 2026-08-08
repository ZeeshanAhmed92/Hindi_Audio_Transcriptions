/* Transcription queue: submit channel x date x hour jobs and watch them run.
   Replaces driving POST /transcribe by hand. */

const sel = { channels: new Set(), dates: new Set(), hours: new Set() };
let slotCache = {};      // "slug|date" -> [slot, ...] from the recorder
let expanded = new Set(); // job_ids showing their per-slot detail

const $ = id => document.getElementById(id);

/* ---------- formatting ---------- */

function dur(sec) {
  if (sec == null) return "—";
  sec = Math.round(sec);
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60), s = sec % 60;
  if (m < 60) return `${m}m ${String(s).padStart(2, "0")}s`;
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m`;
}

function hours(sec) {
  if (!sec) return "—";
  return sec >= 3600 ? `${(sec / 3600).toFixed(1)} h` : `${Math.round(sec / 60)} min`;
}

const STATUS_CLASS = {
  completed: "sev-low", running: "st-new", queued: "st-new",
  cancelled: "st-viewed", error: "sev-high",
};

/* ---------- health strip ---------- */

async function loadHealth() {
  let s;
  try { s = await apiGet("/api/dash/queue/stats"); }
  catch { $("health-updated").textContent = "engine unreachable"; return; }

  const g = s.governor || {}, r = s.resources || {};
  const gpuPct = r.gpu_total_mib
    ? Math.round(100 * (r.gpu_total_mib - r.gpu_free_mib) / r.gpu_total_mib) : null;

  const cells = [
    ["Workers busy", `${s.inflight} / ${g.target ?? s.target}`,
      `ceiling ${g.ceiling ?? "?"} · ${Math.round((g.target_util ?? 0) * 100)}% target`],
    ["Queued", s.backlog ?? 0,
      (s.slots?.processing || 0) + " running · " + (s.slots?.error || 0) + " errored"],
    ["GPU", gpuPct == null ? "—" : `${gpuPct}%`,
      r.gpu_free_mib == null ? "" : `${(r.gpu_free_mib / 1024).toFixed(1)} GB free`],
    ["Memory", r.mem_available_mib == null ? "—" : `${(r.mem_available_mib / 1024).toFixed(0)} GB`,
      "available"],
    ["CPU load", r.load_ratio == null ? "—" : `${Math.round(r.load_ratio * 100)}%`,
      `${r.cpu_count ?? "?"} cores`],
    ["Speed", s.mean_rtf ? `${s.mean_rtf}x` : "—", "recent realtime factor"],
  ];

  $("health-grid").innerHTML = cells.map(([k, v, sub]) => `
    <div class="meta-item">
      <span class="faint">${esc(k)}</span>
      <div style="font-size:17px; font-weight:700; margin-top:2px;">${esc(String(v))}</div>
      ${sub ? `<span class="faint" style="font-size:10.5px;">${esc(sub)}</span>` : ""}
    </div>`).join("");

  // A stalled recorder looks exactly like a hang from here — nothing in
  // flight, no throttling — so say so explicitly and outrank the throttle
  // notice, because it's the reason nothing is moving.
  const t = $("health-throttle");
  const rec = s.recorder || {};
  if (rec.ok === false) {
    t.classList.remove("hidden");
    t.innerHTML = `⛔ <b>Recorder downloads are failing</b> — the queue is waiting, not stuck. ` +
      `${s.backlog} slot(s) stay pending and keep their retries; work resumes automatically. ` +
      `Down ${dur(rec.down_for_sec)}, ${rec.failed_attempts} attempt(s).` +
      (rec.last_error ? `<br><span class="mono">${esc(rec.last_error)}</span>` : "");
  } else if (g.throttle_reasons && g.throttle_reasons.length) {
    t.classList.remove("hidden");
    t.innerHTML = `⚠ Throttled to protect the machine — ${esc(g.throttle_reasons.join("; "))}`;
  } else {
    t.classList.add("hidden");
  }
  $("health-updated").textContent = new Date().toLocaleTimeString();
}

/* ---------- pickers ---------- */

let allChannels = [];

/* Channels and dates are the shared multi-select dropdown — the same control
   the filter bar uses on Search and Alerts. It brings its own type-to-filter
   box, which is what the separate "Filter channels…" input used to be, and
   keeps a selection visible as "N selected" even while filtered out of view. */
let chanDD = null;
let dateDD = null;

async function loadChannels() {
  let data;
  try {
    data = await apiGet("/api/dash/channels");
  } catch (e) {
    toast(`Could not load channels — ${e.message}`, "err");
    return;
  }
  allChannels = data.channels || data || [];
  // Channels already enabled for continuous ingest sort first — they're the
  // ones most likely to be wanted, and there are ~150 in total. The ● says
  // why they are at the top.
  allChannels.sort((a, b) => (b.enabled ? 1 : 0) - (a.enabled ? 1 : 0) ||
                             String(a.name || a.slug).localeCompare(String(b.name || b.slug)));
  chanDD.setItems(allChannels.map(c => ({
    value: c.slug, label: (c.name || c.slug) + (c.enabled ? " ●" : ""),
  })));
}

function onChannelsChanged(slugs) {
  sel.channels = new Set(slugs);
  // Dates come from the recorder per channel, so the downstream picks are no
  // longer valid once the channel set changes.
  sel.dates.clear(); sel.hours.clear(); slotCache = {};
  dateDD.setSelected([]);
  loadDates(); renderHours(); refreshPreview();
}

async function loadDates() {
  if (!sel.channels.size) {
    dateDD.setItems([]);
    return;
  }
  // Union across the selected channels so a date that exists for any of them
  // is offerable; per-channel availability is resolved server-side at submit.
  const all = new Set();
  for (const slug of sel.channels) {
    try {
      const d = await apiGet(`/api/dash/jobs/dates?slug=${encodeURIComponent(slug)}`);
      (d.dates || []).forEach(x => all.add(x));
    } catch { /* channel with no recordings — skip */ }
  }
  const dates = [...all].sort().reverse();
  dateDD.setItems(dates.map(d => ({ value: d, label: fmtYmd(d) })));
}

/* '20260806' -> '6 Aug 2026'. The raw form is what the API wants and what
   slots.date stores, so it stays as the option's value. */
function fmtYmd(d) {
  const s = String(d);
  if (!/^\d{8}$/.test(s)) return s;
  const dt = new Date(`${s.slice(0, 4)}-${s.slice(4, 6)}-${s.slice(6)}T00:00:00`);
  return isNaN(dt) ? s : dt.toLocaleDateString(undefined,
    { day: "numeric", month: "short", year: "numeric" });
}

async function onDatesChanged(dates) {
  sel.dates = new Set(dates);
  await loadSlots();
  renderHours(); refreshPreview();
}

async function loadSlots() {
  for (const slug of sel.channels) {
    for (const date of sel.dates) {
      const key = `${slug}|${date}`;
      if (slotCache[key]) continue;
      try {
        const r = await apiGet(
          `/api/dash/jobs/slots?slug=${encodeURIComponent(slug)}&date=${encodeURIComponent(date)}`);
        slotCache[key] = r.slots || [];
      } catch { slotCache[key] = []; }
    }
  }
}

/* An hour is offerable if ANY selected channel/date has a finished recording
   for it. Hours with none are shown disabled with the reason, so it's obvious
   why they can't be picked rather than them silently vanishing. */
function hourAvailability() {
  const avail = {}, reason = {};
  for (let h = 0; h < 24; h++) avail[String(h).padStart(2, "0")] = false;
  for (const slug of sel.channels) {
    for (const date of sel.dates) {
      for (const s of (slotCache[`${slug}|${date}`] || [])) {
        const hh = String(s.basename).slice(0, 2);
        if (s.available) avail[hh] = true;
        else if (!reason[hh]) reason[hh] = s.reason;
      }
    }
  }
  return { avail, reason };
}

function renderHours() {
  const box = $("hour-chips");
  if (!sel.channels.size || !sel.dates.size) {
    box.innerHTML = `<span class="faint">Pick a date first</span>`;
    return;
  }
  const { avail, reason } = hourAvailability();
  box.innerHTML = Object.keys(avail).sort().map(hh => {
    const ok = avail[hh];
    if (!ok) sel.hours.delete(hh);
    const on = ok && sel.hours.has(hh);
    return `<span class="chip ${on ? "" : "off"}" data-hour="${hh}"
                  ${ok ? "" : `style="opacity:.25; cursor:not-allowed" title="${esc(reason[hh] || "no recording")}"`}>
              ${hh}:00</span>`;
  }).join("");

  box.querySelectorAll(".chip[data-hour]").forEach(el => {
    const hh = el.dataset.hour;
    if (!avail[hh]) return;
    el.onclick = () => {
      sel.hours.has(hh) ? sel.hours.delete(hh) : sel.hours.add(hh);
      el.classList.toggle("off");
      refreshPreview();
    };
  });
}

function refreshPreview() {
  const n = sel.channels.size * sel.dates.size * sel.hours.size;
  const ok = sel.channels.size && sel.dates.size && sel.hours.size;
  $("job-submit").disabled = !ok;
  $("job-preview").textContent = ok
    ? `up to ${n} hour${n === 1 ? "" : "s"} of audio · ` +
      `${sel.channels.size} channel${sel.channels.size === 1 ? "" : "s"} × ` +
      `${sel.dates.size} date${sel.dates.size === 1 ? "" : "s"} × ${sel.hours.size} hour${sel.hours.size === 1 ? "" : "s"}`
    : "Select channels, dates and hours";
}

/* ---------- submit ---------- */

async function submitJob() {
  const btn = $("job-submit");
  btn.disabled = true;
  btn.textContent = "Queueing…";
  try {
    const r = await apiPost("/api/dash/jobs", {
      channels: [...sel.channels],
      dates: [...sel.dates],
      hours: [...sel.hours],
      language: $("job-language").value,
      mode: $("job-mode").value,
    });
    const queued = r.total_slots - r.skipped;
    toast(`Queued ${queued} hour${queued === 1 ? "" : "s"}` +
          (r.skipped ? ` (${r.skipped} already transcribed, skipped)` : ""), "ok");
    if (r.problems?.length) r.problems.forEach(p => toast(p));
    sel.hours.clear(); renderHours(); refreshPreview();
    loadJobs();
  } catch (e) {
    toast(e.message || "Could not queue job", "err");
  } finally {
    btn.textContent = "Queue transcription";
    refreshPreview();
  }
}

/* ---------- jobs table ---------- */

async function loadJobs() {
  let data;
  try { data = await apiGet("/api/dash/jobs"); }
  catch (e) {
    $("jobs-body").innerHTML = `<tr><td colspan="7" class="tbl-empty">${esc(e.message)}</td></tr>`;
    return;
  }
  const jobs = data.jobs || [];
  $("jobs-count").textContent = jobs.length ? `${jobs.length}` : "";
  $("jobs-refreshed").textContent = new Date().toLocaleTimeString();

  if (!jobs.length) {
    $("jobs-body").innerHTML =
      `<tr><td colspan="7" class="tbl-empty">No jobs yet — queue one above.</td></tr>`;
    return;
  }

  const rows = [];
  for (const j of jobs) {
    const live = j.status === "running" || j.status === "queued";
    // A finished job reports the wall time we froze at completion; a running
    // one reports worker-seconds so far, which is the honest number while
    // several slots are in flight at once.
    const elapsed = j.wall_sec != null ? dur(j.wall_sec) : dur(j.proc_sec_total);
    const audio = j.audio_sec_total || j.audio_sec;
    const speed = (audio && j.wall_sec) ? `${(audio / j.wall_sec).toFixed(1)}x`
                : (audio && j.proc_sec_total) ? `${(audio / j.proc_sec_total).toFixed(1)}x` : "—";
    const open = expanded.has(j.job_id);

    rows.push(`
      <tr>
        <td>
          <span class="chan-name">${esc(j.label || j.job_id.slice(0, 8))}</span>
          <span class="pill-sub mono">${esc(j.job_id.slice(0, 8))} · ${esc(j.language || "")}</span>
        </td>
        <td><span class="badge ${STATUS_CLASS[j.status] || ""}">${esc(j.status)}</span></td>
        <td>
          <div>${j.done_slots}/${j.counted_slots} <span class="faint">(${j.percent}%)</span></div>
          ${j.error_slots ? `<span class="pill-sub" style="color:var(--high)">${j.error_slots} failed</span>` : ""}
          ${j.skipped ? `<span class="pill-sub">${j.skipped} already done</span>` : ""}
        </td>
        <td>${esc(elapsed)}${live ? ' <span class="faint">so far</span>' : ""}</td>
        <td>${esc(hours(audio))}</td>
        <td class="mono">${esc(speed)}</td>
        <td class="cell-actions">
          <button class="btn ghost" data-toggle="${esc(j.job_id)}">${open ? "Hide" : "Slots"}</button>
          ${live
            ? `<button class="btn ghost danger-ghost" data-cancel="${esc(j.job_id)}">Cancel</button>`
            : `<button class="btn ghost danger-ghost" data-del="${esc(j.job_id)}"
                       data-label="${esc(j.label || j.job_id.slice(0, 8))}">Delete</button>`}
        </td>
      </tr>`);

    if (open) {
      rows.push(`<tr><td colspan="7" id="slots-${esc(j.job_id)}"
                     style="background:rgba(255,255,255,.02)">
                   <span class="faint">Loading slots…</span></td></tr>`);
    }
  }
  $("jobs-body").innerHTML = rows.join("");

  $("jobs-body").querySelectorAll("[data-toggle]").forEach(b => {
    b.onclick = () => {
      const id = b.dataset.toggle;
      expanded.has(id) ? expanded.delete(id) : expanded.add(id);
      loadJobs();
    };
  });
  $("jobs-body").querySelectorAll("[data-cancel]").forEach(b => {
    b.onclick = async () => {
      b.disabled = true;
      try {
        const r = await apiPost(`/api/dash/jobs/${b.dataset.cancel}/cancel`, {});
        toast(`Cancelled — ${r.cancelled_pending} queued dropped, ` +
              `${r.signalled_in_flight} stopping mid-file`);
        loadJobs();
      } catch (e) { toast(e.message, "err"); b.disabled = false; }
    };
  });
  $("jobs-body").querySelectorAll("[data-del]").forEach(b => {
    b.onclick = async () => {
      if (!confirm(`Delete job "${b.dataset.label}"?\n\n` +
                   `Only the job's record goes. Everything it transcribed ` +
                   `stays in the archive.`)) return;
      b.disabled = true;
      try {
        await apiDelete(`/api/dash/jobs/${b.dataset.del}`);
        expanded.delete(b.dataset.del);   // don't re-request slots for it
        toast("Job deleted — transcripts untouched");
        loadJobs();
      } catch (e) { toast(e.message, "err"); b.disabled = false; }
    };
  });

  for (const id of expanded) loadJobSlots(id);
}

async function loadJobSlots(jobId) {
  const cell = document.getElementById(`slots-${jobId}`);
  if (!cell) return;
  let d;
  try { d = await apiGet(`/api/dash/jobs/${jobId}`); }
  catch (e) { cell.innerHTML = `<span class="faint">${esc(e.message)}</span>`; return; }

  const slots = d.slots || [];
  if (!slots.length) { cell.innerHTML = `<span class="faint">No slots</span>`; return; }

  cell.innerHTML = `
    <table class="tbl" style="margin:0; background:transparent;">
      <thead><tr>
        <th style="width:28%">Slot</th><th style="width:12%">Status</th>
        <th style="width:12%">Elapsed</th><th style="width:10%">Speed</th>
        <th style="width:10%">Chunks</th><th>Detail</th>
      </tr></thead>
      <tbody>${slots.map(s => `
        <tr>
          <td><span class="mono">${esc(s.channel_slug)}</span>
              <span class="pill-sub">${esc(s.air_time || "")}</span></td>
          <td><span class="badge ${s.status === "done" ? "sev-low"
                    : s.status === "error" ? "sev-high" : ""}">${esc(s.status)}</span></td>
          <td>${esc(dur(s.proc_sec))}</td>
          <td class="mono">${s.rtf ? esc(s.rtf + "x") : "—"}</td>
          <td>${s.n_chunks ?? "—"}</td>
          <td class="faint" style="font-size:11px;">
            ${s.error_msg ? esc(String(s.error_msg).split("\n").pop().slice(0, 120))
              : s.worker_pid ? `worker ${s.worker_pid}` : ""}
          </td>
        </tr>`).join("")}
      </tbody>
    </table>`;
}

/* ---------- boot ---------- */

$("job-submit").onclick = submitJob;
chanDD = makeDropdown($("job-channels"),
  { allLabel: "All Channels", items: [], searchable: true,
    onChange: onChannelsChanged });
dateDD = makeDropdown($("job-dates"),
  { allLabel: "Select dates", items: [], onChange: onDatesChanged,
    emptyLabel: "Pick a channel first" });
$("hours-all").onclick = () => {
  const { avail } = hourAvailability();
  Object.keys(avail).forEach(h => avail[h] && sel.hours.add(h));
  renderHours(); refreshPreview();
};
$("hours-none").onclick = () => { sel.hours.clear(); renderHours(); refreshPreview(); };

/* The language list comes from the server so it always matches the
   checkpoints actually present in Models/. A language whose .nemo is missing
   is shown disabled rather than dropped — queueing it would fail at the
   worker with a file-not-found that reads like a bug. */
async function loadLanguages() {
  let d;
  try { d = await apiGet("/api/dash/languages"); }
  catch (e) { return; }              // keep the hindi fallback already in the DOM
  // Not named `sel` — that is the module-level selection object, and
  // shadowing it here would be a trap for the next edit.
  const box = $("job-language");
  const keep = box.value || "hindi";
  box.innerHTML = (d.languages || []).map(l =>
    `<option value="${esc(l.name)}"${l.available ? "" : " disabled"}>${esc(l.label)}` +
    `${l.available ? "" : " — model missing"}</option>`).join("");
  box.value = keep;
  if (!box.value) box.value = "hindi";
}

loadLanguages();
loadChannels();
loadHealth();
loadJobs();
setInterval(loadHealth, 5000);
setInterval(loadJobs, 5000);
