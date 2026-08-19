/* Overview (home): one screen answering what is being monitored, how much has
   been transcribed, and what is waiting on a human.

   Everything comes from a single GET /api/dash/overview, so the page has one
   loading state and one refresh instead of eight racing panels. */

const $ = id => document.getElementById(id);
const REFRESH_MS = 30000;

let snap = null;          // last payload, kept so a resize can re-draw charts
let trendView = "chart";

/* ---------------- formatting ---------------- */

/* Auto-compact, for stat tiles: 1,284 · 12.9K · 1.4M. */
function compact(n) {
  n = Number(n || 0);
  if (n >= 1e6) return (n / 1e6).toFixed(n >= 1e7 ? 0 : 1).replace(/\.0$/, "") + "M";
  if (n >= 10000) return (n / 1000).toFixed(n >= 1e5 ? 0 : 1).replace(/\.0$/, "") + "K";
  return n.toLocaleString();
}

function hoursText(h) {
  h = Number(h || 0);
  if (h >= 1000) return compact(Math.round(h));
  if (h >= 10) return Math.round(h).toLocaleString();
  return h.toFixed(1);
}

/* "2026-08-10" -> "10 Aug" */
function dayLabel(iso) {
  const [Y, M, D] = String(iso).split("-").map(Number);
  return `${D} ${MONTHS[(M || 1) - 1]}`;
}

function isToday(iso) {
  const d = new Date();
  const pad = n => String(n).padStart(2, "0");
  return iso === `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

/* "2026-08-10 11:00:00" -> "Today 11:00 AM" / "9 Aug, 6:00 PM" */
function airLabel(air) {
  if (!air) return "—";
  const { time12, dateStr } = fmtAir(air);
  const hm = time12.replace(/:\d\d /, " ");
  return isToday(String(air).slice(0, 10)) ? `Today, ${hm}` : `${dateStr}, ${hm}`;
}

function ago(iso) {
  if (!iso) return "";
  const then = new Date(String(iso).replace(" ", "T")).getTime();
  if (!then) return "";
  const mins = Math.round((Date.now() - then) / 60000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins} min ago`;
  const h = Math.round(mins / 60);
  if (h < 24) return `${h} h ago`;
  return `${Math.round(h / 24)} d ago`;
}

const JOB_PILL = {
  completed: "sev-low", running: "st-new", queued: "st-new",
  cancelled: "st-off", error: "sev-high",
};

function statusPill(status) {
  const s = String(status || "").toLowerCase();
  const cls = JOB_PILL[s] || "st-new";
  return `<span class="pill ${cls}">${esc(s.charAt(0).toUpperCase() + s.slice(1))}</span>`;
}

/* ---------------- column chart ----------------
   One series per chart on purpose: hours and alerts are measures of different
   scale, and putting them on one plot would need two y-axes — which invents a
   correlation the data does not contain. Two charts, one axis each.

   Rendered at the container's real pixel width (not a scaled viewBox) so the
   axis type stays at its intended size, and redrawn on resize. */

const C_PAD = { top: 18, right: 6, bottom: 22, left: 40 };
const C_PLOT_H = 132;
const BAR_MAX_W = 24;

/* Round the axis top up to something a person would say out loud. */
function niceTop(max) {
  if (max <= 0) return 1;
  const pow = Math.pow(10, Math.floor(Math.log10(max)));
  for (const step of [1, 2, 2.5, 5, 10]) {
    const top = step * pow;
    if (top >= max) return top;
  }
  return 10 * pow;
}

function columnChart(host, opts) {
  const rows = opts.rows || [];
  const w = Math.max(260, host.clientWidth || 320);
  const h = C_PAD.top + C_PLOT_H + C_PAD.bottom;
  const plotW = w - C_PAD.left - C_PAD.right;
  const total = rows.reduce((a, r) => a + (r.value || 0), 0);

  if (!rows.length || total <= 0) {
    host.innerHTML = `<div class="chart-empty">No activity in this period</div>`;
    return;
  }

  const max = Math.max(...rows.map(r => r.value || 0));
  const top = niceTop(max);
  const band = plotW / rows.length;
  const barW = Math.min(BAR_MAX_W, Math.max(4, band - 8));
  const y = v => C_PAD.top + C_PLOT_H - (v / top) * C_PLOT_H;
  const ticks = [0, top / 2, top];

  // Label selectively: the peak, and today (the period the reader came for).
  // A number over every column would go unread.
  const peak = rows.reduce((b, r, i) => (r.value > rows[b].value ? i : b), 0);
  const labelled = new Set([peak, rows.length - 1]);

  const gid = `${host.id}-grad`;
  const parts = [];
  parts.push(`<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img"
      aria-label="${esc(opts.aria || "")}">`);
  // Columns lift from a deeper shade at the baseline to the full hue at the
  // cap. No glow: the bloom softened the cap and the 2px gap between bars,
  // which is the spacing the eye reads the series by.
  parts.push(`<defs>
      <linearGradient id="${gid}" x1="0" y1="1" x2="0" y2="0">
        <stop offset="0%" stop-color="${opts.color}" stop-opacity=".45"/>
        <stop offset="100%" stop-color="${opts.color}" stop-opacity="1"/>
      </linearGradient>
    </defs>`);

  // Gridlines: solid hairlines one step off the surface, never dashed.
  for (const t of ticks) {
    parts.push(`<line x1="${C_PAD.left}" x2="${w - C_PAD.right}" y1="${y(t).toFixed(1)}"
        y2="${y(t).toFixed(1)}" stroke="var(--border)" stroke-width="1"/>`);
    parts.push(`<text x="${C_PAD.left - 8}" y="${(y(t) + 3.5).toFixed(1)}" text-anchor="end"
        font-size="10" fill="var(--faint)" style="font-variant-numeric:tabular-nums">${
          esc(opts.tick ? opts.tick(t) : compact(t))}</text>`);
  }

  rows.forEach((r, i) => {
    const cx = C_PAD.left + band * i + band / 2;
    const x = cx - barW / 2;
    const v = r.value || 0;
    const barH = Math.max(0, C_PAD.top + C_PLOT_H - y(v));
    // 4px rounded data-end, square at the baseline — a rect with a uniform
    // radius would round the foot too and detach the bar from its axis.
    if (barH > 0) {
      const rad = Math.min(4, barH, barW / 2);
      const yTop = (C_PAD.top + C_PLOT_H - barH).toFixed(1);
      const base = C_PAD.top + C_PLOT_H;
      parts.push(`<path d="M${x.toFixed(1)} ${base} V${(+yTop + rad).toFixed(1)}
          a${rad} ${rad} 0 0 1 ${rad} ${-rad} h${(barW - 2 * rad).toFixed(1)}
          a${rad} ${rad} 0 0 1 ${rad} ${rad} V${base} Z"
          fill="url(#${gid})"/>`);
    }
    if (labelled.has(i) && v > 0) {
      parts.push(`<text x="${cx.toFixed(1)}" y="${(y(v) - 6).toFixed(1)}" text-anchor="middle"
          font-size="10.5" font-weight="700" fill="var(--text)"
          style="font-variant-numeric:tabular-nums">${esc(opts.fmt(v))}</text>`);
    }
    // x labels thin out: every third day, plus the last one.
    const isLast = i === rows.length - 1;
    if (i % 3 === 0 || isLast) {
      parts.push(`<text x="${cx.toFixed(1)}" y="${h - 7}" text-anchor="middle"
          font-size="10" fill="var(--faint)">${esc(isLast ? "Today" : dayLabel(r.date))}</text>`);
    }
    // Hit target spans the whole band and the full plot height, so a 1px bar
    // is as easy to hover as the peak. Focusable, so a keyboard reaches it.
    parts.push(`<g class="band" tabindex="0" data-i="${i}" role="listitem"
        aria-label="${esc(r.aria || "")}">
        <rect class="band-ring" x="${(C_PAD.left + band * i).toFixed(1)}" y="${C_PAD.top}"
              width="${band.toFixed(1)}" height="${C_PLOT_H}" rx="4"/>
        <rect x="${(C_PAD.left + band * i).toFixed(1)}" y="${C_PAD.top}"
              width="${band.toFixed(1)}" height="${C_PLOT_H}" fill="transparent"/>
      </g>`);
  });
  parts.push(`</svg><div class="chart-tip" id="${host.id}-tip"></div>`);
  host.innerHTML = parts.join("");

  const tip = host.querySelector(".chart-tip");
  const show = i => {
    const r = rows[i];
    const cx = C_PAD.left + band * i + band / 2;
    tip.innerHTML = r.tip;
    tip.classList.add("on");
    // Keep the tooltip inside the card rather than letting it hang off the
    // first and last bands.
    const half = tip.offsetWidth / 2;
    tip.style.left = `${Math.min(Math.max(cx, half + 2), w - half - 2)}px`;
    tip.style.top = `${Math.max(y(r.value || 0) - 8, 24)}px`;
  };
  const hide = () => tip.classList.remove("on");
  host.querySelectorAll(".band").forEach(g => {
    const i = +g.dataset.i;
    g.addEventListener("mouseenter", () => show(i));
    g.addEventListener("focus", () => show(i));
    g.addEventListener("mouseleave", hide);
    g.addEventListener("blur", hide);
  });
}

function drawCharts() {
  if (!snap) return;
  const daily = snap.daily || [];
  const hours = daily.reduce((a, d) => a + d.hours, 0);
  const alerts = daily.reduce((a, d) => a + d.alerts, 0);
  $("hours-total").textContent = `${hoursText(hours)} h total`;
  $("alerts-total").textContent = `${compact(alerts)} total`;

  const partial = d => isToday(d.date)
    ? `<div class="t-partial">Today so far</div>` : "";

  columnChart($("chart-hours"), {
    color: "var(--viz-1)",
    aria: "Broadcast hours transcribed per day over the last 14 days",
    fmt: v => (v >= 100 ? Math.round(v).toLocaleString() : v.toFixed(1)),
    tick: v => (v >= 10 ? Math.round(v) : v),
    rows: daily.map(d => ({
      date: d.date, value: d.hours,
      aria: `${dayLabel(d.date)}: ${d.hours} hours from ${d.slots} recordings`,
      tip: `<div class="t-date">${esc(dayLabel(d.date))}</div>
            <div class="t-row"><b>${esc(d.hours.toFixed(1))} h</b> transcribed</div>
            <div class="t-row">${esc(d.slots.toLocaleString())} recording${d.slots === 1 ? "" : "s"}</div>
            ${partial(d)}`,
    })),
  });

  columnChart($("chart-alerts"), {
    color: "var(--viz-2)",
    aria: "Alerts raised per day over the last 14 days",
    fmt: v => compact(v),
    rows: daily.map(d => ({
      date: d.date, value: d.alerts,
      aria: `${dayLabel(d.date)}: ${d.alerts} alerts, ${d.high} high severity`,
      tip: `<div class="t-date">${esc(dayLabel(d.date))}</div>
            <div class="t-row"><b>${esc(d.alerts.toLocaleString())}</b> alert${d.alerts === 1 ? "" : "s"}</div>
            <div class="t-row">${esc(d.high.toLocaleString())} high severity</div>
            ${partial(d)}`,
    })),
  });
}

function drawTrendTable() {
  const rows = (snap.daily || []).slice().reverse();
  $("trend-table").innerHTML = `
    <table class="tbl">
      <thead><tr>
        <th style="width:26%">Date</th>
        <th style="width:20%">Hours transcribed</th>
        <th style="width:18%">Recordings</th>
        <th style="width:18%">Alerts</th>
        <th>High severity</th>
      </tr></thead>
      <tbody>${rows.map(d => `
        <tr style="cursor:default">
          <td class="cell-time">${esc(dayLabel(d.date))}${
            isToday(d.date) ? ` <span class="faint">(so far)</span>` : ""}</td>
          <td class="mono">${esc(d.hours.toFixed(1))}</td>
          <td class="mono">${esc(d.slots.toLocaleString())}</td>
          <td class="mono">${esc(d.alerts.toLocaleString())}</td>
          <td class="mono">${esc(d.high.toLocaleString())}</td>
        </tr>`).join("")}
      </tbody>
    </table>`;
}

/* ---------------- sections ---------------- */

function renderNotices(d) {
  const out = [];
  const rec = d.engine.recorder || {};
  if (rec.ok === false) {
    out.push(["bad", "⛔",
      `<b>Recorder downloads are failing.</b> Nothing new is coming in — ` +
      `${d.queue.pending} recording(s) stay queued and resume on their own. ` +
      `Down ${Math.round((rec.down_for_sec || 0) / 60)} min, ` +
      `${rec.failed_attempts || 0} attempt(s).`]);
  }
  const reasons = d.engine.throttle_reasons || [];
  if (reasons.length) {
    out.push(["", "⚠",
      `<b>Throttled to protect the machine.</b> ${esc(reasons.join("; "))}`]);
  }
  if (d.coverage.slots_error) {
    // The button queues exactly the failed recordings. Sending the operator to
    // the Queue form instead meant re-deriving which channels and dates broke,
    // and then trusting that the range they typed covered them.
    out.push(["", "⚠",
      `<b>${d.coverage.slots_error} recording(s) failed to transcribe.</b> ` +
      `<button class="btn ghost" id="requeue-all">Re-queue all of them</button> ` +
      `<span class="faint">or open a channel's “failed” below to see the hours.</span>`]);
  }
  if (!d.review.llm.ok) {
    out.push(["", "⚠",
      `<b>Name review is unavailable.</b> ${esc(d.review.llm.reason || "no model configured")}`]);
  }
  $("ov-notices").innerHTML = out.map(([cls, icon, html]) =>
    `<div class="ov-notice ${cls}"><span class="n-icon">${icon}</span><div>${html}</div></div>`
  ).join("");
  const all = $("requeue-all");
  // {} is "every failure" — the server reads the scope from `slots`, so the
  // count here is only what the operator is asked to confirm.
  if (all) all.onclick = () => requeueFailed({}, all, d.coverage.slots_error);
}

/* Stroke icons, sized to the 38px tile. Kept inline rather than as a sprite —
   there are four of them and they never change. (The hours and clock glyphs
   went with the two hours tiles.) */
const ICON = {
  onair: `<circle cx="12" cy="12" r="2.5"/><path d="M7.8 7.8a6 6 0 0 0 0 8.4M16.2 7.8a6 6 0 0 1 0 8.4"/><path d="M4.9 4.9a10 10 0 0 0 0 14.2M19.1 4.9a10 10 0 0 1 0 14.2"/>`,
  bell: `<path d="M18 8a6 6 0 1 0-12 0c0 6-2 7-2 7h16s-2-1-2-7"/><path d="M13.7 20a2 2 0 0 1-3.4 0"/>`,
  bank: `<path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H19v15H6.5A2.5 2.5 0 0 0 4 20.5z"/><path d="M4 20.5A2.5 2.5 0 0 1 6.5 18H19v3H6.5A2.5 2.5 0 0 1 4 20.5z"/>`,
  // A word being rewritten: struck through, with the replacement above it.
  fix: `<path d="M4 15h9"/><path d="M4 19h13"/><path d="m14 4 3 3-7 7-3.5.5.5-3.5z"/>`,
};

/* ---- the word-bank corrections tile ----

   Its own request on its own clock. The overview payload is rebuilt every 30
   seconds; this number comes from a 0.18s aggregate over 410k audit rows and
   moves when a transcript lands, so paying for it 120 times an hour buys
   nothing. Half-hourly, and the tile says when it last asked — a number with
   its own refresh rate has to carry its own timestamp or it silently reads as
   live. */
const WB_CARD_MS = 30 * 60 * 1000;
const wbCard = { data: null, at: null, failed: false };

function wbCardSub() {
  if (wbCard.failed) return `<span class="bad">could not refresh</span>`;
  if (!wbCard.data) return `checking…`;
  const d = wbCard.data;
  const bits = [`in ${compact(d.chunks)} chunk${d.chunks === 1 ? "" : "s"}`];
  if (d.last_24h) bits.push(`${compact(d.last_24h)} today`);
  // The stamp is the point of the 30-minute cadence: without it the tile
  // looks as live as the three beside it, which refresh every 30 seconds.
  return `${bits.join(" · ")}<span class="kpi-stamp">updated ${esc(wbCard.at || "")}</span>`;
}

async function loadWordbankCard() {
  try {
    wbCard.data = await apiGet("/api/dash/overview/wordbank");
    wbCard.failed = false;
    wbCard.at = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch (e) {
    wbCard.failed = true;
  }
  // Repaint just this tile when the tiles are already on screen; a full
  // renderKpis would need the overview payload, which this does not have.
  const el = document.getElementById("kpi-wordbank");
  if (!el) return;
  const v = el.querySelector(".kpi-value");
  const s = el.querySelector(".kpi-sub");
  if (v && wbCard.data) v.textContent = compact(wbCard.data.corrections);
  if (s) s.innerHTML = wbCardSub();
}

function iconTile(name) {
  return `<span class="kpi-icon"><svg width="19" height="19" viewBox="0 0 24 24"
    fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"
    stroke-linejoin="round">${ICON[name]}</svg></span>`;
}

/* A 14-point sparkline of a real series. Only the two metrics that HAVE a
   daily history get one — a trend line drawn for a number we never stored
   would be decoration pretending to be data. */
function sparkline(values, color) {
  const w = 74, h = 26, pad = 2;
  const max = Math.max(...values, 1);
  const step = (w - pad * 2) / Math.max(1, values.length - 1);
  const pts = values.map((v, i) => [
    pad + i * step,
    h - pad - (v / max) * (h - pad * 2),
  ]);
  const line = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join(" ");
  const area = `${line} L${pts[pts.length - 1][0].toFixed(1)} ${h} L${pts[0][0].toFixed(1)} ${h} Z`;
  const [lx, ly] = pts[pts.length - 1];
  return `<span class="kpi-spark"><svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true">
    <path d="${area}" fill="${color}" opacity=".12"/>
    <path d="${line}" fill="none" stroke="${color}" stroke-width="1.75"
          stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="${lx.toFixed(1)}" cy="${ly.toFixed(1)}" r="2.2" fill="${color}"/>
  </svg></span>`;
}

function renderKpis(d) {
  const c = d.coverage, ch = d.channels, al = d.alerts, rv = d.review;
  const daily = d.daily || [];
  const alertSpark = sparkline(daily.map(x => x.alerts), "var(--viz-2)");

  /* Four tiles. The two hours cards — total broadcast hours and the last 24 —
     were removed: the hours are still on the page, per day in the chart below
     and per channel in the table under that, which is where a number that
     varies by channel and by day is actually read. */
  const cards = [
    { icon: "onair", accent: "#34d399", label: "Channels on air",
      value: String(ch.on_air),
      sub: `${ch.monitored} monitored of ${ch.available} available` },
    { icon: "bell", accent: "#fbbf24", label: "Alerts to read",
      value: compact(al.unread), spark: alertSpark,
      sub: al.high_7d
        ? `<span class="bad">${compact(al.high_7d)} high severity</span> in the last 7 days`
        : `${compact(al.last_7d)} raised in the last 7 days` },
    { icon: "bank", accent: "#8b5cf6", label: "Word bank",
      value: compact(rv.bank_enabled),
      sub: `${compact(rv.bank_total)} pair${rv.bank_total === 1 ? "" : "s"} in the bank` },
    // Filled in by its own 30-minute fetch, not from this payload — see
    // loadWordbankCard. Rendered here as a placeholder so the row of tiles
    // does not reflow when the slower request lands.
    { icon: "fix", accent: "#22d3ee", label: "Corrections made",
      value: wbCard.data ? compact(wbCard.data.corrections) : "—",
      sub: wbCardSub(), id: "kpi-wordbank" },
  ];

  $("ov-kpis").innerHTML = cards.map((k, i) => `
    <div class="card kpi-card${k.lead ? " lead" : ""}"${k.id ? ` id="${k.id}"` : ""}
         style="--accent:${k.accent}; animation-delay:${i * 45}ms">
      <div class="kpi-top">${iconTile(k.icon)}${k.spark || ""}</div>
      <div class="kpi-foot">
        <span class="kpi-label">${esc(k.label)}</span>
        <span class="kpi-value">${esc(k.value)}${
          k.unit ? `<span class="unit">${esc(k.unit)}</span>` : ""}</span>
      </div>
      <div class="kpi-sub">${k.sub}</div>
    </div>`).join("");
}

/* ---------------- top keywords ---------------- */

/* One short line for the window the board covers. It is not a calendar day —
   18:00 the previous date to midnight at the end of today — so it is spelled
   out, and while it is still running the strip says how far it has counted.

   24-hour clock, alone on this page: the window's own edges are 18:00 and
   midnight, and "12:00:00 AM" for the far edge of a 30-hour span that also
   contains a midnight is a puzzle rather than a label. */
const stampDay = s => `${fmtAir(s).dateStr.replace(/\s+\d{4}$/, "")} ${s.slice(11, 16)}`;

function windowLabel(w) {
  const range = `${stampDay(w.from)} → ${stampDay(w.to)}`;
  if (!w.elapsed_to || w.elapsed_to >= w.to) return range;
  return `${range} · counted to ${w.elapsed_to.slice(11, 16)}`;
}

function renderTopKeywords(d) {
  const w = d.top_keywords || {};
  const rows = w.rows || [];
  $("viral-window").textContent = w.from ? windowLabel(w) : "";
  const body = $("viral-body");
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="6" class="tbl-empty">
      No keyword has been heard yet in this window.</td></tr>`;
    return;
  }
  // Bars are relative to the leader, not to the total: the question the board
  // answers is "how does the rest of the day compare with the top story", and
  // against a total of a few hundred every bar but the first would be a sliver.
  const top = rows[0].mentions || 1;
  body.innerHTML = rows.map((r, i) => {
    // No red/green on the delta: green and red are severity everywhere else on
    // this product, and a keyword being said more often is not a severity.
    const rise = r.prev
      ? (r.rise > 0
          ? `<span class="kw-rise up">▲ ${r.rise.toLocaleString()}</span>`
          : r.rise < 0
            ? `<span class="kw-rise down">▼ ${Math.abs(r.rise).toLocaleString()}</span>`
            : `<span class="kw-rise flat">no change</span>`)
      : `<span class="kw-rise up">new today</span>`;
    return `
      <tr>
        <td class="kw-rank">${i + 1}</td>
        <td><strong>${esc(r.term)}</strong></td>
        <td>
          <div class="kw-bar-row">
            <span class="kw-mentions">${r.mentions.toLocaleString()}</span>
            <span class="meter"><i style="width:${
              Math.max(2, Math.round((r.mentions / top) * 100))}%"></i></span>
          </div>
        </td>
        <td class="mono">${r.channels}</td>
        <td>${rise}</td>
        <td class="mono muted">${r.latest ? esc(r.latest.slice(11, 16)) : "—"}</td>
      </tr>`;
  }).join("");
}

/* ---- failed recordings ----
   The card used to say "12 failed" and stop there, which left the operator
   two pages away from doing anything about it: find which hours, then rebuild
   that range by hand in the Queue form. Both halves are here now — the hours
   are named, and re-queueing works from the channel, so the count on screen
   and the work queued cannot disagree. */

const openFailures = new Set();       // channel slugs expanded, kept across polls

async function requeueFailed(body, btn, n) {
  // Re-queueing is real transcription work at job priority, so the count goes
  // in front of the operator before the queue fills with it.
  if (!confirm(`Re-queue ${n} failed recording(s)? They are transcribed ahead `
               + `of the rolling backfill.`)) return;
  if (btn) btn.disabled = true;
  try {
    const r = await apiPost("/api/dash/jobs/requeue-failed", body);
    toast(`Re-queued ${r.queued} recording(s) — watch the transcription queue.`, "ok");
    load();
  } catch (e) {
    toast(e.message, "error");
    if (btn) btn.disabled = false;
  }
}

/* The hours themselves, under the channel that lost them. */
function failedDetail(c) {
  const shown = c.failed || [];
  const more = c.errors - shown.length;
  return `
    <tr class="fail-detail">
      <td colspan="7">
        <div class="fail-head">
          <b>${c.errors} recording(s) failed on ${esc(c.name)}</b>
          <button class="btn ghost fail-requeue" data-slug="${esc(c.slug)}"
                  data-n="${c.errors}">
            Re-queue ${c.errors === 1 ? "it" : `all ${c.errors}`}</button>
        </div>
        <div class="fail-hours">
          ${shown.map(f => `<span class="fail-hour" title="${
              esc(f.reason || "no reason recorded")}${
              f.attempts ? ` · ${f.attempts} attempt(s)` : ""}">
              ${esc(airLabel(f.air_time))}</span>`).join("")}
          ${more > 0 ? `<span class="fail-hour faint">+${more} more</span>` : ""}
        </div>
        ${shown[0] && shown[0].reason
          ? `<div class="fail-why">Last error: <span class="mono">${
               esc(shown[0].reason)}</span></div>` : ""}
      </td>
    </tr>`;
}

function renderChannels(d) {
  const rows = d.channels.rows || [];
  $("chan-strip").textContent =
    `Channels being transcribed · ${d.channels.on_air} on air`;
  $("chan-note").textContent =
    `${d.channels.monitored} monitored · ${d.alerts.keywords} keyword(s) watched`;
  const paused = rows.filter(c => !c.enabled).length;
  $("chan-foot").innerHTML =
    `<b>${rows.length}</b> channel(s) with transcripts` +
    (paused ? ` · ${paused} no longer monitored` : "") +
    ` · scroll for the full list`;

  if (!rows.length) {
    $("chan-body").innerHTML =
      `<tr><td colspan="7" class="tbl-empty">No channels enabled yet —
        turn one on in <a href="/channels" class="link-cta">Channels</a>.</td></tr>`;
    return;
  }

  $("chan-body").innerHTML = rows.map(c => `
    <tr style="cursor:default">
      <td>
        <div class="cell-channel">
          ${chanLogo(c.slug, c.name)}
          <span class="chan-name">${esc(c.name)}
            <span class="sub">${esc(c.slug)}</span>
          </span>
        </div>
      </td>
      <td>${c.on_air ? livePulse()
            : c.enabled ? `<span class="muted"><span class="state-dot"></span>Idle</span>`
            : `<span class="faint"><span class="state-dot paused"></span>Paused</span>`}
        ${c.errors ? `<button class="fail-toggle" data-slug="${esc(c.slug)}"
              title="Show which recordings failed, and re-queue them">
              ${c.errors} failed ${openFailures.has(c.slug) ? "▾" : "▸"}</button>` : ""}
        ${c.queued ? `<div class="sub">${c.queued} queued</div>` : ""}
      </td>
      <td class="mono">${c.hours_24h ? esc(c.hours_24h.toFixed(1)) + " h"
                                     : `<span class="faint">—</span>`}</td>
      <td class="mono">${esc(hoursText(c.hours))} h</td>
      <td><span class="lang-tag">${esc(c.language || "—")}</span></td>
      <td class="mono">${c.alerts_7d ? esc(c.alerts_7d.toLocaleString())
                                     : `<span class="faint">0</span>`}</td>
      <td>${c.last_air ? `${esc(airLabel(c.last_air))}
             <span class="sub">${esc(ago(c.last_air))}</span>`
           : `<span class="faint">Never</span>`}</td>
    </tr>
    ${c.errors && openFailures.has(c.slug) ? failedDetail(c) : ""}`).join("");

  $("chan-body").querySelectorAll(".fail-toggle").forEach(b => b.onclick = () => {
    const slug = b.dataset.slug;
    openFailures.has(slug) ? openFailures.delete(slug) : openFailures.add(slug);
    renderChannels(d);        // re-render from the data already in hand
  });
  $("chan-body").querySelectorAll(".fail-requeue").forEach(b => b.onclick = () =>
    requeueFailed({ channels: [b.dataset.slug] }, b, Number(b.dataset.n)));
}

function renderQueue(d) {
  const jobs = d.queue.jobs || [];
  const active = jobs.filter(j => j.status === "running" || j.status === "queued").length;
  // "no active jobs", not "idle" — continuous ingest can still be transcribing
  // when nobody has submitted a job, and the footer below says so.
  $("queue-note").textContent = active
    ? `${active} active job${active === 1 ? "" : "s"}` : "no active jobs";
  $("queue-foot").innerHTML = d.queue.pending || d.queue.processing
    ? `<b>${d.queue.pending.toLocaleString()}</b> recording(s) waiting ·
       ${d.queue.processing} transcribing now`
    : `Nothing waiting — the queue is clear`;

  if (!jobs.length) {
    $("queue-body").innerHTML =
      `<div class="tbl-empty">No transcription jobs submitted yet.</div>`;
    return;
  }

  $("queue-body").innerHTML = jobs.map(j => {
    const spec = j.spec || {};
    const nch = (spec.channels || []).length, nd = (spec.dates || []).length;
    const total = j.counted_slots || 0;
    const pct = Math.round(j.percent || 0);
    const cls = j.status === "error" ? "bad"
      : j.status === "completed" ? "done"
      : j.status === "cancelled" ? "idle" : "";
    return `
      <div class="job-row">
        <div>
          <div class="job-name">${esc(j.label || j.job_id)}</div>
          <div class="job-sub">${nch || "?"} channel(s) · ${nd || "?"} date(s) ·
            ${esc(j.language || "—")} · ${esc(ago(j.created_at) || "")}</div>
        </div>
        <div class="job-meter">
          <div class="meter ${cls}"><i style="width:${pct}%"></i></div>
          <div class="job-sub">${(j.done_slots || 0).toLocaleString()} of
            ${total.toLocaleString()} done · ${pct}%${
              j.error_slots ? ` · <span style="color:var(--high)">${j.error_slots} failed</span>` : ""}</div>
        </div>
        <div class="job-right">${statusPill(j.status)}</div>
      </div>`;
  }).join("");
}

function renderReview(d) {
  const jobs = d.review.jobs || [];
  $("review-note").textContent = d.review.running
    ? "1 running" : `${esc(d.review.llm.model || "")}`;
  $("review-foot").innerHTML = d.review.pending
    ? `<b>${d.review.pending.toLocaleString()}</b> name(s) awaiting approval`
    : `Nothing awaiting approval · ${d.review.applied.toLocaleString()} applied to date`;

  if (!jobs.length) {
    $("review-body").innerHTML =
      `<div class="tbl-empty">No review jobs yet — a review proposes corrected
        spellings for names, which a person approves before anything changes.</div>`;
    return;
  }

  $("review-body").innerHTML = jobs.map(j => {
    const total = j.segments_total || 0;
    const pct = total ? Math.round(100 * (j.segments_done || 0) / total) : 0;
    const cls = j.status === "error" ? "bad"
      : j.status === "completed" ? "done"
      : j.status === "cancelled" ? "idle" : "";
    return `
      <div class="job-row">
        <div>
          <div class="job-name">${esc(j.label || j.job_id)}</div>
          <div class="job-sub">${esc(j.language || "—")} ·
            ${(j.findings_count || 0).toLocaleString()} name(s) found${
              j.cost_usd ? ` · $${Number(j.cost_usd).toFixed(2)}` : ""} ·
            ${esc(ago(j.created_at) || "")}</div>
        </div>
        <div class="job-meter">
          <div class="meter ${cls}"><i style="width:${pct}%"></i></div>
          <div class="job-sub">${(j.segments_done || 0).toLocaleString()} of
            ${total.toLocaleString()} segments · ${pct}%</div>
        </div>
        <div class="job-right">${statusPill(j.status)}</div>
      </div>`;
  }).join("");
}

/* ---------------- load ---------------- */

let loading = false;

async function load() {
  // Tab-focus and the timer can both fire at once; a second fetch would only
  // race the first to repaint the same numbers.
  if (loading) return;
  loading = true;
  const main = document.querySelector("main.page");
  if (snap) main.classList.add("ov-loading");   // hold the old render, no skeleton
  let d;
  try {
    d = await apiGet("/api/dash/overview");
  } catch (e) {
    $("ov-stamp").textContent = "could not refresh";
    main.classList.remove("ov-loading");
    if (!snap) toast(`Could not load the overview — ${e.message}`, "error");
    return;
  } finally {
    loading = false;
  }
  snap = d;
  main.classList.remove("ov-loading");

  renderNotices(d);
  renderKpis(d);
  renderTopKeywords(d);
  drawCharts();
  if (trendView === "table") drawTrendTable();
  renderChannels(d);
  renderQueue(d);
  renderReview(d);
  $("ov-stamp").textContent = `Updated ${new Date().toLocaleTimeString()}`;
}

$("ov-refresh").addEventListener("click", load);

$("trend-view").addEventListener("click", e => {
  const btn = e.target.closest("button");
  if (!btn) return;
  trendView = btn.dataset.view;
  $("trend-view").querySelectorAll("button").forEach(b =>
    b.classList.toggle("active", b === btn));
  $("ov-charts").classList.toggle("hidden", trendView === "table");
  $("trend-table").classList.toggle("hidden", trendView !== "table");
  if (trendView === "table") drawTrendTable(); else drawCharts();
});

/* Charts are drawn at real pixel widths, so a resized window needs a redraw. */
let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { if (trendView === "chart") drawCharts(); }, 150);
});

/* Polling pauses while the tab is hidden — an overview left open overnight
   should not keep waking the box up. */
setInterval(() => { if (!document.hidden) load(); }, REFRESH_MS);
document.addEventListener("visibilitychange", () => { if (!document.hidden) load(); });

/* The corrections tile keeps its own half-hourly clock. It is NOT refreshed by
   visibilitychange along with everything else: coming back to the tab should
   not re-run a 410k-row aggregate, and the tile already says how old its
   number is, so a stale one is readable rather than misleading. */
setInterval(() => { if (!document.hidden) loadWordbankCard(); }, WB_CARD_MS);

load();
loadWordbankCard();
