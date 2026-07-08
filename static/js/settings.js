/* Settings page: Channels + Keywords tabs. */

const LANGS = ["hindi", "kannada", "tamil", "telugu"];

/* ---------------- tabs ---------------- */
document.querySelectorAll(".tabs button").forEach(b => {
  b.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach(x => x.classList.toggle("active", x === b));
    document.getElementById("tab-channels").classList.toggle("hidden", b.dataset.tab !== "channels");
    document.getElementById("tab-keywords").classList.toggle("hidden", b.dataset.tab !== "keywords");
  });
});

/* ---------------- channels ---------------- */
async function loadChannels() {
  const body = document.getElementById("channels-body");
  try {
    const { recorder_ok, channels } = await apiGet("/api/dash/channels");
    document.getElementById("recorder-status").innerHTML = recorder_ok
      ? `<span style="color:var(--low)">● Recorder connected</span>`
      : `<span style="color:var(--high)">● Recorder unreachable — showing cached channels</span>`;
    if (!channels.length) {
      body.innerHTML = `<td colspan="6" class="tbl-empty">No channels. Create sources in the recorder first.</td>`;
      return;
    }
    body.innerHTML = channels.map(c => `
      <tr data-slug="${esc(c.slug)}">
        <td><div class="cell-channel">
          ${chanLogo(c.slug, c.name)}
          <div class="chan-name">${esc(c.name)}<span class="sub">${esc(c.slug)}</span></div>
        </div></td>
        <td><span class="${c.state === "running" ? "" : "muted"}">${esc(c.state || "—")}</span></td>
        <td>${c.wav_export ? `<span class="tag">WAV</span>` : `<span class="faint">—</span>`}</td>
        <td>
          <select class="input chan-lang">
            ${LANGS.map(l => `<option value="${l}" ${l === c.language ? "selected" : ""}>${l[0].toUpperCase() + l.slice(1)}</option>`).join("")}
          </select>
        </td>
        <td>
          <label class="switch">
            <input type="checkbox" class="chan-enabled" ${c.enabled ? "checked" : ""}>
            <span class="track"></span>
          </label>
        </td>
        <td class="faint" style="word-break:break-all; font-size:11px;">${esc(c.url || "")}</td>
      </tr>`).join("");

    body.querySelectorAll("tr").forEach(tr => {
      const slug = tr.dataset.slug;
      const save = async () => {
        try {
          const res = await apiPost(`/api/dash/channels/${encodeURIComponent(slug)}`, {
            language: tr.querySelector(".chan-lang").value,
            enabled: tr.querySelector(".chan-enabled").checked,
          });
          toast(`Saved ${slug}` + (res.wav_export_set === false ? " (recorder unreachable — WAV export not enabled)" : ""), "ok");
        } catch (e) { toast(`Save failed: ${e.message}`, "error"); }
      };
      tr.querySelector(".chan-lang").addEventListener("change", save);
      tr.querySelector(".chan-enabled").addEventListener("change", save);
    });
  } catch (e) {
    body.innerHTML = `<td colspan="6" class="tbl-empty">Failed to load: ${esc(e.message)}</td>`;
  }
}

/* ---------------- keywords ---------------- */
const SEV_LABEL = s => s[0].toUpperCase() + s.slice(1);

function keywordRow(k) {
  const created = (k.created_at || "").slice(0, 16);
  return `
    <tr data-id="${k.id}">
      <td><strong>${esc(k.keyword)}</strong></td>
      <td>
        <select class="input kw-sev" style="min-height:28px;padding:3px 8px;">
          ${["high", "medium", "low"].map(s => `<option value="${s}" ${s === k.severity ? "selected" : ""}>${SEV_LABEL(s)}</option>`).join("")}
        </select>
      </td>
      <td><a href="#" class="kw-expand">${k.variant_count} variants</a></td>
      <td class="muted">${esc(created)}</td>
      <td>
        <label class="switch">
          <input type="checkbox" class="kw-enabled" ${k.enabled ? "checked" : ""}>
          <span class="track"></span>
        </label>
      </td>
      <td><button class="btn danger-ghost kw-del" style="padding:4px 10px;">Delete</button></td>
    </tr>
    <tr class="kw-variants hidden" data-for="${k.id}">
      <td colspan="6" style="background:var(--surface-2);">
        ${LANGS.map(l => {
          const vs = (k.variants || {})[l] || [];
          return `<div class="lang-label">${l}</div>
                  <div class="variant-chips">${vs.length
                    ? vs.map(v => `<span class="variant-chip">${esc(v)}</span>`).join("")
                    : `<span class="faint">none</span>`}</div>`;
        }).join("")}
      </td>
    </tr>`;
}

async function loadKeywords() {
  const body = document.getElementById("keywords-body");
  try {
    const kws = await apiGet("/api/dash/keywords");
    if (!kws.length) {
      body.innerHTML = `<td colspan="6" class="tbl-empty">No keywords yet — add one above.</td>`;
      return;
    }
    body.innerHTML = kws.map(keywordRow).join("");
    bindKeywordRows(body);
  } catch (e) {
    body.innerHTML = `<td colspan="6" class="tbl-empty">Failed to load: ${esc(e.message)}</td>`;
  }
}

function bindKeywordRows(body) {
  body.querySelectorAll("tr[data-id]").forEach(tr => {
    const id = tr.dataset.id;
    tr.querySelector(".kw-expand").addEventListener("click", e => {
      e.preventDefault();
      body.querySelector(`.kw-variants[data-for="${id}"]`).classList.toggle("hidden");
    });
    const save = async () => {
      try {
        await apiPatch(`/api/dash/keywords/${id}`, {
          severity: tr.querySelector(".kw-sev").value,
          enabled: tr.querySelector(".kw-enabled").checked,
        });
        toast("Keyword updated", "ok");
      } catch (e) { toast(`Update failed: ${e.message}`, "error"); }
    };
    tr.querySelector(".kw-sev").addEventListener("change", save);
    tr.querySelector(".kw-enabled").addEventListener("change", save);
    tr.querySelector(".kw-del").addEventListener("click", async () => {
      if (!confirm("Delete this keyword and all of its alerts?")) return;
      try {
        await apiDelete(`/api/dash/keywords/${id}`);
        toast("Keyword deleted", "ok");
        loadKeywords();
      } catch (e) { toast(`Delete failed: ${e.message}`, "error"); }
    });
  });
}

document.getElementById("kw-add").addEventListener("click", async () => {
  const input = document.getElementById("kw-input");
  const keyword = input.value.trim();
  if (!keyword) { toast("Enter a keyword first", "error"); return; }
  const btn = document.getElementById("kw-add");
  const status = document.getElementById("kw-add-status");
  btn.disabled = true;
  status.textContent = "Transliterating…";
  try {
    const res = await apiPost("/api/dash/keywords", {
      keyword, severity: document.getElementById("kw-severity").value,
    });
    input.value = "";
    toast(`Added “${keyword}” — ${res.variant_count} variants (${res.translit_source})`, "ok");
    loadKeywords();
  } catch (e) {
    toast(`Add failed: ${e.message}`, "error");
  } finally {
    btn.disabled = false;
    status.textContent = "";
  }
});
document.getElementById("kw-input").addEventListener("keydown", e => {
  if (e.key === "Enter") document.getElementById("kw-add").click();
});

loadChannels();
loadKeywords();
