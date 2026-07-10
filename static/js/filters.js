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
    wrap.className = "dd";
    wrap.innerHTML = `
      <div class="filter-control is-placeholder">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>
        <span class="dt-text">All time</span><span class="chev">&#9662;</span>
      </div>
      <div class="dt-pop">
        <label>From</label><input type="datetime-local" class="dt-from">
        <label>To</label><input type="datetime-local" class="dt-to">
        <div class="dt-actions">
          <button class="btn dt-clear">Clear</button>
          <button class="btn primary dt-apply">Apply</button>
        </div>
      </div>`;
    group("Date & Time", wrap);
    const ctl = wrap.querySelector(".filter-control");
    ctl.addEventListener("click", () => {
      document.querySelectorAll(".dd.open").forEach(d => d !== wrap && d.classList.remove("open"));
      wrap.classList.toggle("open");
    });
    const renderText = () => {
      const t = wrap.querySelector(".dt-text");
      if (!state.from && !state.to) { t.textContent = "All time"; ctl.classList.add("is-placeholder"); return; }
      ctl.classList.remove("is-placeholder");
      const f = v => {
        if (!v) return "…";
        const a = fmtAir(v.replace("T", " ") + (v.length <= 16 ? ":00" : ""));
        return `${a.dateStr} ${a.time12.replace(/:\d\d /, " ")}`;
      };
      t.textContent = `${f(state.from)} – ${f(state.to)}`;
    };
    wrap.querySelector(".dt-apply").addEventListener("click", () => {
      state.from = wrap.querySelector(".dt-from").value;
      state.to = wrap.querySelector(".dt-to").value;
      wrap.classList.remove("open");
      renderText(); fire();
    });
    wrap.querySelector(".dt-clear").addEventListener("click", () => {
      state.from = state.to = "";
      wrap.querySelector(".dt-from").value = wrap.querySelector(".dt-to").value = "";
      wrap.classList.remove("open");
      renderText(); fire();
    });
    chips.dtRender = renderText;
  }

  /* ---- Keywords / Channels dropdowns ---- */
  if (cfg.keywords) {
    const el = document.createElement("div");
    group("Keywords", el);
    dds.keywords = makeDropdown(el, { allLabel: "All Keywords", items: [], onChange: fire });
    apiGet("/api/dash/keywords").then(kws =>
      dds.keywords.setItems(kws.map(k => ({ value: k.id, label: k.keyword })))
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
      box.innerHTML = state.terms.map((t, i) =>
        `<span class="term-chip">${esc(t)}<span class="chip-x" data-i="${i}">&#10005;</span></span>`).join("");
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
  function chipGroup(label, defs, key) {
    const el = document.createElement("div");
    el.className = "chip-row";
    const active = new Set(defs.map(d => d.value));
    el.innerHTML = defs.map(d => `
      <span class="chip ${d.cls}" data-v="${d.value}">${esc(d.label)} <span class="x">&#10005;</span></span>`).join("");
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
      isFiltered: () => active.size !== defs.length,
      reset: () => {
        defs.forEach(d => active.add(d.value));
        el.querySelectorAll(".chip").forEach(c => c.classList.remove("off"));
      },
    };
  }
  if (cfg.severity) {
    chips.severity = chipGroup("Severity", [
      { value: "high", label: "High", cls: "sev-high" },
      { value: "medium", label: "Medium", cls: "sev-medium" },
      { value: "low", label: "Low", cls: "sev-low" },
    ], "severity");
  }
  if (cfg.status) {
    chips.status = chipGroup("Status", [
      { value: "new", label: "New", cls: "st-new" },
      { value: "viewed", label: "Viewed", cls: "st-viewed" },
    ], "status");
  }

  /* ---- Clear ---- */
  const clearBtn = document.createElement("button");
  clearBtn.className = "clear-filters";
  clearBtn.textContent = "Clear Filters";
  clearBtn.addEventListener("click", () => {
    state.from = state.to = state.q = "";
    if (chips.dtRender) {
      container.querySelectorAll(".dt-from, .dt-to").forEach(i => i.value = "");
      chips.dtRender();
    }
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
