/* Shared filter bar + pagination.

   makeFilterBar(container, {
     dateRange: true, keywords: true, channels: true, programs: true,
     searchBox: "Search alerts…", searchChips: "Search words…",
     severity: true, status: true,
     onChange: fn
   }) -> { getState(), addTerm(t) }
   State: {from, to, keywords[], channels[], severities[], statuses[], q, terms[]}

   searchChips is the multi-term variant used by the Search page: Enter (or
   a suggestion click via addTerm) turns the text into a removable chip and
   results are the OR-union of all chips; text still being typed counts as a
   provisional term so live search keeps working mid-word.
*/

/* Date + time range as a single popover control.

   Extracted from the filter bar so the Reports and Queue forms can use the
   same thing instead of two bare <input type="datetime-local"> boxes. Picking
   a range is the same act on every page and should not look like three
   different applications; the summary text ("6 Aug 2026 10:00 – …") is also
   far easier to read at a glance than two raw datetime widgets.

   makeDateRange(container, {allLabel, onChange}) -> {get, set, clear}
*/
/* Hour options for the time selects. The archive is organised one slot per
   broadcast hour, so an hour is the finest boundary that means anything here
   — and 24 options can be picked in one click, where a datetime-local field
   makes you type or arrow through four separate sub-fields. */
/* The To bound is INCLUSIVE (`air_time <= ?`), so closing a day at 23:59
   would drop everything in the last 59 seconds of it — 1,267 segments in the
   archive start at :59:20 or :59:40, because a 20-second segment beginning at
   :59:40 is perfectly ordinary. The seconds are explicit for that reason;
   dashboard._dt passes a string this long through untouched. */
const END_OF_DAY = "23:59:59";

const DT_HOURS = Array.from({ length: 24 }, (_, h) => {
  const ampm = h < 12 ? "AM" : "PM";
  const h12 = h % 12 === 0 ? 12 : h % 12;
  return { value: `${String(h).padStart(2, "0")}:00`, label: `${h12}:00 ${ampm}` };
});

function makeDateRange(container, cfg = {}) {
  const allLabel = cfg.allLabel || "All time";
  container.classList.add("dd");
  // The last option on the To side is a full second before midnight, not
  // 23:59 — see END_OF_DAY.
  const hourOpts = end => DT_HOURS.map(o =>
    `<option value="${o.value}">${o.label}</option>`).join("")
    + (end ? `<option value="${END_OF_DAY}">11:59 PM</option>` : "");
  container.innerHTML = `
    <div class="filter-control is-placeholder">
      <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>
      <span class="dt-text">${esc(allLabel)}</span><span class="chev">&#9662;</span>
    </div>
    <div class="dt-pop">
      <label>From</label>
      <div class="dt-row">
        <input type="date" class="dt-from-d">
        <select class="dt-from-t"><option value="">Start of day</option>${hourOpts(false)}</select>
      </div>
      <label>To</label>
      <div class="dt-row">
        <input type="date" class="dt-to-d">
        <select class="dt-to-t"><option value="">End of day</option>${hourOpts(true)}</select>
      </div>
      <div class="dt-actions">
        <!-- type=button: these now live inside forms too, where a bare
             <button> would submit the form instead of applying the range. -->
        <button class="btn dt-clear" type="button">Clear</button>
        <button class="btn primary dt-apply" type="button">Apply</button>
      </div>
    </div>`;
  const ctl = container.querySelector(".filter-control");
  const q = s => container.querySelector(s);
  const fromD = q(".dt-from-d"), fromT = q(".dt-from-t");
  const toD = q(".dt-to-d"), toT = q(".dt-to-t");
  const state = { from: "", to: "" };

  /* Date and time are picked separately but the API takes one datetime, so
     they are joined here. The default per side is what makes a single-day
     pick behave: leaving the times alone means 00:00 on the From date and
     23:59:59 on the To date, so choosing the same date twice covers that
     whole day. Defaulting both to 00:00 would return nothing at all.

     A time picked explicitly is taken literally — To 10:00 AM means up to
     10:00:00, not "through the 10 AM hour". Pick 11:00 AM to include all of
     the 10 o'clock hour. */
  const join = (d, t, endOfDay) => d ? `${d}T${t || (endOfDay ? END_OF_DAY : "00:00")}` : "";

  ctl.addEventListener("click", () => {
    document.querySelectorAll(".dd.open").forEach(d => d !== container && d.classList.remove("open"));
    container.classList.toggle("open");
  });

  function renderText() {
    const t = container.querySelector(".dt-text");
    if (!state.from && !state.to) {
      t.textContent = allLabel; ctl.classList.add("is-placeholder"); return;
    }
    ctl.classList.remove("is-placeholder");
    const f = v => {
      if (!v) return "…";
      const a = fmtAir(v.replace("T", " ") + (v.length <= 16 ? ":00" : ""));
      return `${a.dateStr} ${a.time12.replace(/:\d\d /, " ")}`;
    };
    t.textContent = `${f(state.from)} – ${f(state.to)}`;
  }
  function apply() {
    state.from = join(fromD.value, fromT.value, false);
    state.to = join(toD.value, toT.value, true);
    container.classList.remove("open");
    renderText(); cfg.onChange && cfg.onChange({ ...state });
  }
  q(".dt-apply").addEventListener("click", apply);
  q(".dt-clear").addEventListener("click", () => {
    fromD.value = toD.value = "";
    fromT.value = toT.value = "";
    state.from = state.to = "";
    container.classList.remove("open");
    renderText(); cfg.onChange && cfg.onChange({ ...state });
  });
  renderText();
  return {
    get: () => ({ ...state }),
    set(from, to) {
      state.from = from || ""; state.to = to || "";
      const split = v => (v || "").split("T");
      [fromD.value, fromT.value] = [split(state.from)[0] || "", split(state.from)[1] || ""];
      [toD.value, toT.value] = [split(state.to)[0] || "", split(state.to)[1] || ""];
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
  const fire = () => cfg.onChange && cfg.onChange(getState());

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
  if (cfg.programs) {
    const el = document.createElement("div");
    el.innerHTML = `<div class="filter-control is-placeholder" style="opacity:.5;cursor:not-allowed;" title="No program metadata available">
      <span>All Programs</span><span class="chev">&#9662;</span></div>`;
    group("Programs", el);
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
    group("Search", el);
    const inp = el.querySelector("input");
    const box = el.querySelector(".term-chips");
    el.querySelector(".filter-control").addEventListener("click", () => inp.focus());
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
    let deb;
    inp.addEventListener("input", () => {
      clearTimeout(deb);
      deb = setTimeout(fire, 350);
    });
    inp.addEventListener("keydown", e => {
      if (e.key === "Enter") { clearTimeout(deb); addTerm(inp.value); }
      else if (e.key === "Backspace" && !inp.value && state.terms.length) {
        state.terms.pop(); renderChips(); fire();
      }
    });
    chips.termChips = { addTerm, renderChips, input: inp };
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
    el.querySelectorAll(".chip").forEach(chip => {
      const v = chip.dataset.v;
      chip.querySelector(".x").addEventListener("click", e => {
        e.stopPropagation();
        active.delete(v); chip.classList.add("off"); fire();
      });
      chip.addEventListener("click", () => {
        if (active.has(v)) return;
        active.add(v); chip.classList.remove("off"); fire();
      });
    });
    return {
      getActive: () => [...active],
      // Off-by-default groups filter as soon as anything is picked; on-by-
      // default ones only once something has been un-picked.
      isFiltered: () => startOff ? active.size > 0 : active.size !== defs.length,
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
  clearBtn.addEventListener("click", () => {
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
  });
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
  return { getState, addTerm: chips.termChips ? chips.termChips.addTerm : undefined };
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
  for (const [k, v] of Object.entries(extra)) p.set(k, v);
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
