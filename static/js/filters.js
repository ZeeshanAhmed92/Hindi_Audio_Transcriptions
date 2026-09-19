/* Shared filter bar + pagination.

   makeFilterBar(container, {
     dateRange: true, keywords: true, channels: true,
     searchBox: "Search alerts…", searchChips: "Search words…",
     severity: true, status: true,
     onChange: fn
   }) -> { getState(), addTerm(t) }
   State: {from, to, keywords[], channels[], severities[], statuses[], q, terms[]}

   searchChips is the multi-term variant used by the Search page: Enter turns
   the text into a removable chip and results are the OR-union of all chips;
   text still being typed counts as a provisional term so live search keeps
   working mid-word.
*/

/* Date + time range as a single popover control.

   Extracted from the filter bar so the Reports and Queue forms can use the
   same thing instead of two bare <input type="datetime-local"> boxes. Picking
   a range is the same act on every page and should not look like three
   different applications; the summary text ("6 Aug 2026 10:00 – …") is also
   far easier to read at a glance than two raw datetime widgets.

   The popover is a two-month range calendar with named presets down the side:
   a range is one gesture (click the first day, click the last) and every day
   between the two is shaded, so the range is READ off the calendar rather
   than reconstructed from two date boxes that never showed their relation.

   makeDateRange(container, {allLabel, onChange}) -> {get, set, clear}
*/
/* The To bound is INCLUSIVE (`air_time <= ?`), so closing a day at 23:59
   would drop everything in the last 59 seconds of it — 1,267 segments in the
   archive start at :59:20 or :59:40, because a 20-second segment beginning at
   :59:40 is perfectly ordinary. The seconds are explicit for that reason;
   dashboard._dt passes a string this long through untouched. */
const END_OF_DAY = "23:59:59";
const DAY_NAMES = ["Su", "Mo", "Tu", "We", "Th", "Fr", "Sa"];
const MONTH_NAMES = ["January", "February", "March", "April", "May", "June",
  "July", "August", "September", "October", "November", "December"];

/* Local-time date helpers. `new Date("2026-08-06")` parses as UTC and lands on
   the 5th anywhere west of Greenwich, which is how a "Today" preset picks
   yesterday — so dates are only ever built from explicit parts. */
const dtYmd = d => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")
  }-${String(d.getDate()).padStart(2, "0")}`;
const dtParse = s => {
  const [y, m, d] = String(s || "").split("-").map(Number);
  return y ? new Date(y, m - 1, d) : null;
};
const dtAddDays = (d, n) => new Date(d.getFullYear(), d.getMonth(), d.getDate() + n);
const dtAddMonths = (d, n) => new Date(d.getFullYear(), d.getMonth() + n, 1);

/* "14:30" -> {h12: 2, min: 30, ap: "PM"} and back. The picker speaks the
   12-hour clock the operators do; the API takes 24-hour. */
function to12(hhmm) {
  const [h, m] = String(hhmm || "00:00").split(":").map(Number);
  return { h12: h % 12 === 0 ? 12 : h % 12, min: m || 0, ap: h < 12 ? "AM" : "PM" };
}
function to24(h12, min, ap) {
  let h = Number(h12) % 12;
  if (ap === "PM") h += 12;
  return `${String(h).padStart(2, "0")}:${String(min).padStart(2, "0")}`;
}

const DT_PRESETS = [
  { key: "today", label: "Today" },
  { key: "yesterday", label: "Yesterday" },
  { key: "last7", label: "Last 7 Days" },
  { key: "last30", label: "Last 30 Days" },
  { key: "month", label: "This Month" },
  { key: "lastmonth", label: "Last Month" },
  { key: "custom", label: "Custom Range" },
];

/* [fromDate, toDate] for a named preset, both inclusive. */
function presetRange(key) {
  const today = new Date();
  const d0 = new Date(today.getFullYear(), today.getMonth(), today.getDate());
  switch (key) {
    case "today": return [d0, d0];
    case "yesterday": return [dtAddDays(d0, -1), dtAddDays(d0, -1)];
    case "last7": return [dtAddDays(d0, -6), d0];
    case "last30": return [dtAddDays(d0, -29), d0];
    case "month": return [new Date(d0.getFullYear(), d0.getMonth(), 1),
                          new Date(d0.getFullYear(), d0.getMonth() + 1, 0)];
    case "lastmonth": return [new Date(d0.getFullYear(), d0.getMonth() - 1, 1),
                              new Date(d0.getFullYear(), d0.getMonth(), 0)];
    default: return null;
  }
}

function makeDateRange(container, cfg = {}) {
  const allLabel = cfg.allLabel || "All time";
  container.classList.add("dd");

  const hourOpts = sel => Array.from({ length: 12 }, (_, i) => i + 1).map(h =>
    `<option value="${h}"${h === sel ? " selected" : ""}>${h}</option>`).join("");
  const minOpts = sel => Array.from({ length: 60 }, (_, i) => i).map(m =>
    `<option value="${m}"${m === sel ? " selected" : ""}>${String(m).padStart(2, "0")}</option>`).join("");
  const apOpts = sel => ["AM", "PM"].map(a =>
    `<option value="${a}"${a === sel ? " selected" : ""}>${a}</option>`).join("");

  const timeRow = (side, hhmm) => {
    const t = to12(hhmm);
    return `<div class="dtp-time" data-side="${side}">
      <span class="dtp-time-label">${side === "from" ? "From" : "To"}</span>
      <select class="dtp-h">${hourOpts(t.h12)}</select><span class="dtp-colon">:</span
      ><select class="dtp-m">${minOpts(t.min)}</select
      ><select class="dtp-ap">${apOpts(t.ap)}</select>
    </div>`;
  };

  container.innerHTML = `
    <div class="filter-control is-placeholder">
      <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>
      <span class="dt-text">${esc(allLabel)}</span><span class="chev">&#9662;</span>
    </div>
    <div class="dt-pop">
      <div class="dtp">
        <div class="dtp-presets">
          ${DT_PRESETS.map(p =>
            `<button class="dtp-preset" type="button" data-preset="${p.key}">${esc(p.label)}</button>`).join("")}
        </div>
        <div class="dtp-main">
          <div class="dtp-cals">
            <div class="dtp-cal" data-side="0">
              <div class="dtp-cal-head">
                <button class="dtp-nav dtp-prev" type="button" title="Previous month">&#8249;</button>
                <span class="dtp-month"></span>
                <!-- Only reachable once the second month is dropped for width:
                     the forward arrow lives on that month, and hiding it would
                     otherwise strand the calendar in the past. -->
                <button class="dtp-nav dtp-next dtp-next-solo" type="button" title="Next month">&#8250;</button>
              </div>
              <div class="dtp-grid"></div>
            </div>
            <div class="dtp-cal" data-side="1">
              <div class="dtp-cal-head">
                <span class="dtp-month"></span>
                <button class="dtp-nav dtp-next" type="button" title="Next month">&#8250;</button>
              </div>
              <div class="dtp-grid"></div>
            </div>
          </div>
          <div class="dtp-times">
            ${timeRow("from", "00:00")}
            ${timeRow("to", "23:59")}
          </div>
          <div class="dtp-foot">
            <span class="dtp-summary muted"></span>
            <!-- type=button: these live inside forms too, where a bare
                 <button> would submit the form instead of applying. -->
            <button class="btn dt-clear" type="button">Clear</button>
            <button class="btn primary dt-apply" type="button">Apply</button>
          </div>
        </div>
      </div>
    </div>`;

  const ctl = container.querySelector(".filter-control");
  const pop = container.querySelector(".dt-pop");
  const q = s => container.querySelector(s);
  // `preset` is committed with the dates because the compact label names the
  // range rather than spelling it out, and only the popover knows whether the
  // operator pressed "Last 30 Days" or picked two days by hand.
  const state = { from: "", to: "", preset: "" };   // committed, API shape
  // Draft, edited inside the popover and only copied into `state` on Apply.
  const draft = { from: "", to: "", fromTime: "00:00", toTime: "23:59", preset: "" };
  let view = new Date();                        // left-hand month
  view = new Date(view.getFullYear(), view.getMonth(), 1);
  let hoverDay = "";                            // half-made range preview

  /* Date and time are picked separately but the API takes one datetime, so
     they are joined here. 11:59 PM on the To side means the END of that
     minute — see END_OF_DAY: a 20-second segment starting at :59:40 is
     ordinary, and an exclusive-feeling 23:59:00 would drop it. Any other
     time is taken literally: To 10:00 AM means up to 10:00:00. */
  const join = (d, t, isEnd) =>
    d ? `${d}T${isEnd && t === "23:59" ? END_OF_DAY : t}` : "";

  function monthGrid(base) {
    const y = base.getFullYear(), m = base.getMonth();
    const first = new Date(y, m, 1);
    const start = dtAddDays(first, -first.getDay());   // back to Sunday
    const today = dtYmd(new Date());
    // The end of the shaded band while a range is half-made: the day under
    // the pointer stands in for the un-picked end, so the range is visible
    // before it is committed.
    const provisional = draft.from && !draft.to && hoverDay > draft.from
      ? hoverDay : draft.to;
    let out = `<div class="dtp-dow">${DAY_NAMES.map(d => `<span>${d}</span>`).join("")}</div>`;
    out += `<div class="dtp-days">`;
    for (let i = 0; i < 42; i++) {
      const d = dtAddDays(start, i);
      const key = dtYmd(d);
      const outside = d.getMonth() !== m;
      const isFrom = key === draft.from;
      const isTo = key === (draft.to || provisional);
      const inRange = draft.from && provisional
        && key > draft.from && key < provisional;
      const cls = ["dtp-day"];
      if (outside) cls.push("out");
      if (key === today) cls.push("today");
      if (isFrom || isTo) cls.push("edge");
      if (isFrom) cls.push("edge-from");
      if (isTo) cls.push("edge-to");
      if (inRange) cls.push("in-range");
      out += `<button type="button" class="${cls.join(" ")}" data-d="${key}">${d.getDate()}</button>`;
    }
    return out + `</div>`;
  }

  function renderCalendars() {
    const months = [view, dtAddMonths(view, 1)];
    container.querySelectorAll(".dtp-cal").forEach((cal, i) => {
      cal.querySelector(".dtp-month").textContent =
        `${MONTH_NAMES[months[i].getMonth()]} ${months[i].getFullYear()}`;
      cal.querySelector(".dtp-grid").innerHTML = monthGrid(months[i]);
    });
    container.querySelectorAll(".dtp-preset").forEach(b =>
      b.classList.toggle("active", b.dataset.preset === draft.preset));
    const fmtDay = s => {
      const d = dtParse(s);
      return d ? `${d.getDate()} ${MONTHS[d.getMonth()]} ${d.getFullYear()}` : "…";
    };
    q(".dtp-summary").textContent = draft.from
      ? `${fmtDay(draft.from)} – ${fmtDay(draft.to || draft.from)}`
      : "Pick a start day, then an end day";
  }

  function readTimes() {
    container.querySelectorAll(".dtp-time").forEach(row => {
      const v = to24(row.querySelector(".dtp-h").value,
                     row.querySelector(".dtp-m").value,
                     row.querySelector(".dtp-ap").value);
      if (row.dataset.side === "from") draft.fromTime = v; else draft.toTime = v;
    });
  }

  function writeTimes() {
    container.querySelectorAll(".dtp-time").forEach(row => {
      const t = to12(row.dataset.side === "from" ? draft.fromTime : draft.toTime);
      row.querySelector(".dtp-h").value = String(t.h12);
      row.querySelector(".dtp-m").value = String(t.min);
      row.querySelector(".dtp-ap").value = t.ap;
    });
  }

  /* A click extends the range when one is half-made and starts a new one
     otherwise, which is what makes picking "6th to the 9th" two clicks and
     picking a different range afterwards two more — never a Clear in
     between. */
  function pickDay(key) {
    if (!draft.from || draft.to) {
      draft.from = key; draft.to = "";
    } else if (key < draft.from) {
      draft.from = key;
    } else {
      draft.to = key;
    }
    draft.preset = "custom";
    renderCalendars();
  }

  function applyPreset(key) {
    const r = presetRange(key);
    draft.preset = key;
    if (r) {
      draft.from = dtYmd(r[0]);
      draft.to = dtYmd(r[1]);
      draft.fromTime = "00:00";
      draft.toTime = "23:59";
      // Show the end of the range: "Last 30 Days" spans two months and the
      // right-hand calendar is the one with today on it.
      view = new Date(r[1].getFullYear(), r[1].getMonth() - 1, 1);
      writeTimes();
    }
    renderCalendars();
  }

  function syncDraftFromState() {
    const split = v => String(v || "").split("T");
    draft.from = split(state.from)[0] || "";
    draft.to = split(state.to)[0] || "";
    draft.fromTime = (split(state.from)[1] || "00:00").slice(0, 5);
    draft.toTime = (split(state.to)[1] || "23:59").slice(0, 5);
    draft.preset = state.from ? "custom" : "";
    // Anchored on the START of the range, so it reads forward from the left
    // calendar. Anchoring on the end put a two-month range's beginning off
    // screen, which is where the range one is editing usually starts.
    const anchor = dtParse(draft.from) || dtParse(draft.to) || new Date();
    view = new Date(anchor.getFullYear(), anchor.getMonth(), 1);
    writeTimes();
    renderCalendars();
  }

  function renderText() {
    const t = container.querySelector(".dt-text");
    if (!state.from && !state.to) {
      t.textContent = allLabel; ctl.classList.add("is-placeholder"); return;
    }
    ctl.classList.remove("is-placeholder");
    const f = v => {
      if (!v) return "…";
      const a = fmtAir(v + (v.length <= 16 ? ":00" : ""));
      return `${a.dateStr} ${a.time12.replace(/:\d\d /, " ")}`;
    };
    const full = `${f(state.from)} – ${f(state.to)}`;
    // Compact mode names the range instead of spelling it out. A committed
    // range is 44 characters — "2 Aug 2026 12:00 AM – 21 Aug 2026 11:59 PM" —
    // and a control that grows to hold it pushes Keywords and Channels
    // sideways every time a date is picked. Pages that use it say where the
    // range is stated instead; on Search it is a stat above the results.
    t.textContent = cfg.compact
      ? ((DT_PRESETS.find(p => p.key === state.preset) || {}).label || "Custom range")
      : full;
    // Either way the exact range is one hover away.
    ctl.title = full;
  }

  function close() { setDdOpen(container, false); }

  function apply() {
    readTimes();
    // One day picked is that whole day: the calendar cannot express "from the
    // 6th onwards" and pretending it can would silently search to today.
    const to = draft.to || draft.from;
    state.from = join(draft.from, draft.fromTime, false);
    state.to = join(to, draft.toTime, true);
    state.preset = draft.preset || "custom";
    close();
    renderText(); cfg.onChange && cfg.onChange({ ...state });
  }

  ctl.addEventListener("click", () => {
    const opening = !container.classList.contains("open");
    document.querySelectorAll(".dd.open").forEach(d => d !== container && setDdOpen(d, false));
    setDdOpen(container, opening);
    if (opening) {
      syncDraftFromState();
      // 640px of calendar opens off the right edge of a narrow window, and a
      // popover you have to scroll the page sideways to reach is unusable.
      const r = ctl.getBoundingClientRect();
      pop.classList.toggle("flip-right",
        r.left + pop.offsetWidth > window.innerWidth - 12);
    }
  });

  pop.addEventListener("click", e => e.stopPropagation());
  q(".dtp-prev").addEventListener("click", () => { view = dtAddMonths(view, -1); renderCalendars(); });
  container.querySelectorAll(".dtp-next").forEach(b =>
    b.addEventListener("click", () => { view = dtAddMonths(view, 1); renderCalendars(); }));
  container.querySelectorAll(".dtp-preset").forEach(b =>
    b.addEventListener("click", () => applyPreset(b.dataset.preset)));
  pop.addEventListener("click", e => {
    const day = e.target.closest(".dtp-day");
    if (day) pickDay(day.dataset.d);
  });
  pop.addEventListener("mouseover", e => {
    const day = e.target.closest(".dtp-day");
    if (day && draft.from && !draft.to && day.dataset.d !== hoverDay) {
      hoverDay = day.dataset.d; renderCalendars();
    }
  });
  container.querySelectorAll(".dtp-time select").forEach(s =>
    s.addEventListener("change", () => { readTimes(); draft.preset = "custom"; renderCalendars(); }));

  q(".dt-apply").addEventListener("click", apply);
  q(".dt-clear").addEventListener("click", () => {
    draft.from = draft.to = ""; draft.preset = "";
    draft.fromTime = "00:00"; draft.toTime = "23:59";
    state.from = state.to = "";
    writeTimes(); renderCalendars(); close();
    renderText(); cfg.onChange && cfg.onChange({ ...state });
  });

  renderText();
  renderCalendars();
  return {
    get: () => ({ ...state }),
    set(from, to) {
      state.from = from || ""; state.to = to || "";
      syncDraftFromState();
      renderText();
    },
    clear() { this.set("", ""); },
  };
}


function makeFilterBar(container, cfg) {
  container.classList.add("filterbar");
  container.innerHTML = "";
  const state = { from: "", to: "", q: "" };
  const dds = {};
  const chips = { severity: null, status: null };
  const store = stateStore("filters");
  const fire = () => { store.save(snapshot()); cfg.onChange && cfg.onChange(getState()); };

  function group(label, inner) {
    const g = document.createElement("div");
    g.className = "filter-group";
    g.innerHTML = `<div class="filter-label">${esc(label)}</div>`;
    g.appendChild(inner);
    container.appendChild(g);
    return inner;
  }

  /* ---- Date & Time range ---- */
  if (cfg.dateRange) {
    const wrap = document.createElement("div");
    group("Date & Time", wrap);
    dds.dt = makeDateRange(wrap, {
      allLabel: "All time",
      // Pages that state the range elsewhere ask for the short label here.
      compact: !!cfg.compactDate,
      onChange: r => { state.from = r.from; state.to = r.to; fire(); },
    });
  }

  /* ---- Keywords / Channels dropdowns ---- */
  if (cfg.keywords) {
    const el = document.createElement("div");
    group("Keywords", el);
    dds.keywords = makeDropdown(el, { allLabel: "All Keywords", items: [], onChange: fire });
    // A root id stands for its whole group on both pages that use this, so the
    // count says how many sub-keywords ride along with the pick.
    apiGet("/api/dash/keywords").then(kws =>
      dds.keywords.setItems(kws.map(k => ({
        value: k.id,
        label: k.children && k.children.length
          ? `${k.keyword} (+${k.children.length})` : k.keyword,
      })))
    ).catch(() => {});
  }
  if (cfg.channels) {
    const el = document.createElement("div");
    group("Channels", el);
    dds.channels = makeDropdown(el, { allLabel: "All Channels", items: [], onChange: fire });
    apiGet("/api/dash/channels").then(r =>
      dds.channels.setItems(r.channels.map(c => ({ value: c.slug, label: c.name })))
    ).catch(() => {});
  }
  /* ---- Search box ---- */
  if (cfg.searchBox) {
    const el = document.createElement("div");
    el.innerHTML = `<div class="filter-control">
      <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
      <input type="search" placeholder="${esc(cfg.searchBox)}">
    </div>`;
    group("Search", el);
    const inp = el.querySelector("input");
    let deb;
    inp.addEventListener("input", () => {
      clearTimeout(deb);
      deb = setTimeout(() => { state.q = inp.value.trim(); fire(); }, 350);
    });
    inp.addEventListener("keydown", e => {
      if (e.key === "Enter") { clearTimeout(deb); state.q = inp.value.trim(); fire(); }
    });
    chips.searchInput = inp;
  }

  /* ---- Search chips (multi-term OR search) ---- */
  if (cfg.searchChips) {
    state.terms = [];
    const el = document.createElement("div");
    el.innerHTML = `<div class="filter-control chips-control">
      <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
      <span class="term-chips"></span>
      <input type="search" placeholder="${esc(cfg.searchChips)}">
    </div>`;
    // `chipsHost` lifts this control out of the bar and into somewhere else on
    // the page — Search puts it in the wide bar above the filters, where the
    // query is the page's headline rather than one filter among five. It is
    // the same control either way: same chips, same state, same events.
    if (cfg.chipsHost) {
      el.querySelector(".filter-control").classList.add("chips-hosted");
      cfg.chipsHost.appendChild(el.firstElementChild);
    } else {
      group("Search", el);
    }
    const host = cfg.chipsHost || el;
    const inp = host.querySelector("input");
    const box = host.querySelector(".term-chips");
    host.querySelector(".filter-control").addEventListener("click", () => inp.focus());
    const renderChips = () => {
      // title carries the full text: a chip may now be a boolean expression
      // long enough to be ellipsized.
      box.innerHTML = state.terms.map((t, i) =>
        `<span class="term-chip" title="${esc(t)}"><span class="chip-text">${esc(t)}</span
         ><span class="chip-x" data-i="${i}">&#10005;</span></span>`).join("");
      box.querySelectorAll(".chip-x").forEach(x =>
        x.addEventListener("click", e => {
          e.stopPropagation();
          state.terms.splice(parseInt(x.dataset.i, 10), 1);
          renderChips(); fire();
        }));
    };
    const addTerm = t => {
      t = (t || "").trim();
      if (!t || state.terms.includes(t)) return;
      state.terms.push(t);
      inp.value = "";
      renderChips(); fire();
    };
    // NOTHING fires while typing. This box used to run a whole search on a
    // 350 ms pause, and `snapshot()` sends the half-typed value as a real
    // term — so "brijesh kulkarni patil" launched full cold searches for
    // "brij", "brijesh", "brijesh ku" … each one a novel term paying a beam
    // decode in every decoded language, all contending for one transliteration
    // service and one database. Measured on the live dashboard: the query
    // alone 8.2 s, the same query with four typed prefixes in flight 71.3 s.
    //
    // And every one of those answers was thrown away — `search.js` numbers its
    // requests and ignores any that is not the newest, so the page never
    // showed a prefix result it waited for. Aborting on the client would not
    // help either; Flask does not stop a request when the caller disconnects.
    //
    // Nothing is lost by removing it: Enter commits the word as a chip and
    // searches, and the Search button's `commit` does the same for whatever is
    // half-typed. The live-filtering sibling of this control is `searchBox`
    // (Alerts, Reports), which keeps its debounce because it narrows rows that
    // are already loaded.
    inp.addEventListener("keydown", e => {
      if (e.key === "Enter") { addTerm(inp.value); }
      else if (e.key === "Backspace" && !inp.value && state.terms.length) {
        state.terms.pop(); renderChips(); fire();
      }
    });
    // `commit` is the Search button's click: whatever is half-typed becomes a
    // chip, and an empty box just re-runs what is already there.
    chips.termChips = { addTerm, renderChips, input: inp,
                        commit: () => (inp.value.trim() ? addTerm(inp.value) : fire()) };
  }

  /* ---- Severity / Status chip groups ---- */
  /* Chips are normally all ON, and "all on" means "not filtering" — right for
     Alerts, where every row HAS a severity, so the two are the same set.

     They start OFF where the dimension is OPTIONAL (`startOff`). A search hit
     is a line of transcript and usually raised no alert at all, so on that
     page "all three severities" is not the same set as "no filter" — and
     treating it as such made the control non-monotonic: all three showed
     2,372 hits for modi, and un-picking one dropped it to 0, because two
     chips is a real filter that admits only alerted segments. Starting off
     makes every step monotonic: nothing picked is unfiltered, and each chip
     can only ever add rows. */
  function chipGroup(label, defs, key, startOff = false) {
    const el = document.createElement("div");
    el.className = "chip-row";
    const active = new Set(startOff ? [] : defs.map(d => d.value));
    el.innerHTML = defs.map(d => `
      <span class="chip ${d.cls}${startOff ? " off" : ""}" data-v="${d.value}">${esc(d.label)} <span class="x">&#10005;</span></span>`).join("");
    group(label, el);
    /* The whole chip toggles. It used to only ever turn ON from the body —
       `if (active.has(v)) return` — with turning off reachable solely through
       the small ✕. So on Alerts, where all three severities start on, clicking
       High or Low did nothing at all unless you happened to hit the ✕, and the
       control read as broken. Every click now visibly changes the chip. */
    el.querySelectorAll(".chip").forEach(chip => {
      const v = chip.dataset.v;
      const set = on => {
        if (on) { active.add(v); chip.classList.remove("off"); }
        else { active.delete(v); chip.classList.add("off"); }
        chip.setAttribute("aria-pressed", String(on));
        fire();
      };
      // The ✕ stays an explicit "exclude this one", and stops the click
      // reaching the body handler, which would toggle it straight back on.
      chip.querySelector(".x").addEventListener("click", e => {
        e.stopPropagation(); set(false);
      });
      chip.addEventListener("click", () => set(!active.has(v)));
      chip.setAttribute("aria-pressed", String(active.has(v)));
    });
    return {
      getActive: () => [...active],
      // Off-by-default groups filter as soon as anything is picked; on-by-
      // default ones only once something has been un-picked.
      isFiltered: () => startOff ? active.size > 0 : active.size !== defs.length,
      // Restoring stores the RAW active set, never getState()'s view of it:
      // "all three on" and "none on" both report as unfiltered, and which one
      // a group is in decides what the next click does.
      setActive(values) {
        active.clear();
        (values || []).forEach(v => active.add(String(v)));
        el.querySelectorAll(".chip").forEach(c =>
          c.classList.toggle("off", !active.has(c.dataset.v)));
      },
      reset: () => {
        active.clear();
        if (!startOff) defs.forEach(d => active.add(d.value));
        el.querySelectorAll(".chip").forEach(c => c.classList.toggle("off", startOff));
      },
    };
  }
  if (cfg.severity) {
    chips.severity = chipGroup("Severity", [
      { value: "high", label: "High", cls: "sev-high" },
      { value: "medium", label: "Medium", cls: "sev-medium" },
      { value: "low", label: "Low", cls: "sev-low" },
    ], "severity", cfg.severity === "optional");
  }
  if (cfg.status) {
    chips.status = chipGroup("Status", [
      { value: "new", label: "New", cls: "st-new" },
      { value: "viewed", label: "Viewed", cls: "st-viewed" },
    ], "status", cfg.status === "optional");
  }

  /* ---- Clear ---- */
  const clearBtn = document.createElement("button");
  clearBtn.className = "clear-filters";
  clearBtn.textContent = "Clear Filters";
  clearBtn.addEventListener("click", () => clearAll());
  function clearAll() {
    // Clear the memory too, or the next visit to this page would restore
    // exactly what was just cleared.
    store.clear();
    state.from = state.to = state.q = "";
    // dds.dt is cleared by the Object.values(dds) sweep below, along with
    // every other dropdown — the date control is now one of them.
    if (chips.searchInput) chips.searchInput.value = "";
    if (chips.termChips) {
      state.terms = [];
      chips.termChips.input.value = "";
      chips.termChips.renderChips();
    }
    Object.values(dds).forEach(d => d.clear());
    chips.severity && chips.severity.reset();
    chips.status && chips.status.reset();
    fire();
  }
  container.appendChild(clearBtn);

  function getState() {
    const sevs = chips.severity && chips.severity.isFiltered() ? chips.severity.getActive() : [];
    const sts = chips.status && chips.status.isFiltered() ? chips.status.getActive() : [];
    let terms;
    if (chips.termChips) {
      terms = [...state.terms];
      const pending = chips.termChips.input.value.trim();
      if (pending && !terms.includes(pending)) terms.push(pending);
    }
    return {
      from: state.from, to: state.to, q: state.q, terms,
      keywords: dds.keywords ? dds.keywords.getSelected() : [],
      channels: dds.channels ? dds.channels.getSelected() : [],
      severities: sevs,
      statuses: sts,
    };
  }

  /* What is worth remembering — the CONTROLS' own values, not getState()'s
     interpretation of them. Only keys the bar actually has are written, so a
     page that gains a control later cannot read a neighbour's leftovers. */
  function snapshot() {
    const s = { from: state.from, to: state.to };
    if (chips.searchInput) s.q = state.q;
    if (chips.termChips) {
      s.terms = [...state.terms];
      // Text still being typed counts as a provisional term, so a search
      // interrupted mid-word comes back mid-word.
      s.pending = chips.termChips.input.value;
    }
    if (dds.channels) s.channels = dds.channels.getSelected();
    if (dds.keywords) s.keywords = dds.keywords.getSelected();
    if (chips.severity) s.severities = chips.severity.getActive();
    if (chips.status) s.statuses = chips.status.getActive();
    return s;
  }

  /* Put a remembered state back, WITHOUT firing onChange: every page runs its
     own first load straight after building the bar, and firing here would
     make that two requests for one screen. */
  function restore() {
    const s = store.load();
    if (!s) return false;
    if (dds.dt && (s.from || s.to)) {
      dds.dt.set(s.from, s.to);
      state.from = s.from || ""; state.to = s.to || "";
    }
    if (dds.channels && s.channels) dds.channels.setSelected(s.channels);
    if (dds.keywords && s.keywords) dds.keywords.setSelected(s.keywords);
    if (chips.searchInput && s.q) {
      chips.searchInput.value = s.q; state.q = s.q;
    }
    if (chips.termChips) {
      state.terms = [...(s.terms || [])];
      chips.termChips.input.value = s.pending || "";
      chips.termChips.renderChips();
    }
    if (chips.severity && s.severities) chips.severity.setActive(s.severities);
    if (chips.status && s.statuses) chips.status.setActive(s.statuses);
    return true;
  }

  /* The bar is pinned under the masthead, so whatever pins BELOW it — the
     preview panel — has to know how tall it is, and that is not a constant: a
     row of search-term chips wraps, the bar grows a second line, and a hardcoded
     offset would either overlap the panel or leave a gap. Published as a custom
     property and watched, so the CSS stays the one place the geometry lives. */
  const publishHeight = () => document.documentElement.style.setProperty(
    "--filterbar-h", `${Math.round(container.getBoundingClientRect().height)}px`);
  publishHeight();
  if (window.ResizeObserver) new ResizeObserver(publishHeight).observe(container);
  else window.addEventListener("resize", publishHeight);

  const restored = restore();
  publishHeight();   // restored chips can add a row before the first paint
  return {
    getState, restored, snapshot,
    addTerm: chips.termChips ? chips.termChips.addTerm : undefined,
    commit: chips.termChips ? chips.termChips.commit : undefined,
    clear: clearAll,
    /* Put a whole saved search back into the controls and run it. Written
       through the same path a remembered state takes — store it, then restore
       it — so a saved search and a restored tab cannot drift apart. */
    apply(spec) {
      store.save(Object.assign({}, snapshot(), spec || {}));
      restore();
      publishHeight();
      fire();
    },
  };
}

/* Build query-string params from filter state (shared shape across APIs). */
function filterParams(st, extra = {}) {
  const p = new URLSearchParams();
  if (st.from) p.set("from", st.from);
  if (st.to) p.set("to", st.to);
  if (st.terms) st.terms.forEach(t => p.append("q", t));
  else if (st.q) p.set("q", st.q);
  if (st.keywords.length) p.set("keywords", st.keywords.join(","));
  if (st.channels.length) p.set("channels", st.channels.join(","));
  if (st.severities.length) p.set("severities", st.severities.join(","));
  if (st.statuses.length === 1) p.set("status", st.statuses[0]);
  // Empty extras are dropped, not sent blank: an unselected tab must leave the
  // request looking exactly like one that has no tabs at all.
  for (const [k, v] of Object.entries(extra))
    if (v !== "" && v !== null && v !== undefined) p.set(k, v);
  return p;
}

/* ---- pagination ---- */
function renderPager(el, { page, total, pageSize, onPage }) {
  const pages = Math.max(1, Math.ceil(total / pageSize));
  const btn = (p, label, opts = {}) =>
    `<button data-p="${p}" ${opts.active ? 'class="active"' : ""} ${opts.disabled ? "disabled" : ""}>${label}</button>`;
  const parts = [btn(page - 1, "&laquo;", { disabled: page <= 1 })];
  const win = [];
  for (let p = 1; p <= pages; p++) {
    if (p <= 2 || p > pages - 1 || Math.abs(p - page) <= 1) win.push(p);
  }
  let last = 0;
  for (const p of win) {
    if (p - last > 1) parts.push(`<span class="ell">…</span>`);
    parts.push(btn(p, p, { active: p === page }));
    last = p;
  }
  parts.push(btn(page + 1, "&raquo;", { disabled: page >= pages }));
  el.innerHTML = parts.join("");
  el.querySelectorAll("button[data-p]").forEach(b =>
    b.addEventListener("click", () => onPage(parseInt(b.dataset.p, 10))));
}
