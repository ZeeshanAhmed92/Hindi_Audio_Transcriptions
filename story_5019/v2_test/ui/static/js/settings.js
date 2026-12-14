/* Settings: the channel table — which sources are transcribed, and in what
   language. Keywords moved to their own page (keywords.js). */

/* Channel ASR languages, filled from /api/dash/languages before the first
   render so the dropdown always matches the checkpoints actually installed.
   This was hard-coded to four, which meant a channel could not be set to
   Marathi at all. The literals below are only a fallback for the API being
   unreachable — the four that predate the multi-language work, so the page
   degrades to its old behaviour instead of rendering nothing.

   english is transcribed by the separate Parakeet service, so it belongs in
   this dropdown even though it has no local checkpoint. */
let CHAN_LANGS = ["hindi", "kannada", "tamil", "telugu", "english"];

async function loadLanguages() {
  try {
    const d = await apiGet("/api/dash/languages");
    const all = (d.languages || []).filter(l => l.available);
    if (all.length) CHAN_LANGS = all.map(l => l.name);
  } catch (e) { /* keep the fallback above */ }
}

/* What kind of feed a channel is, decided by the recorder's URL.

   The two kinds are a multicast stream off the dish (udp://@224.2.2.x) and a
   YouTube live watch page — and the URL is the only honest way to tell them
   apart. The obvious shortcut, the "YT" in the slug, is wrong: 42 of the 114
   YouTube feeds have no YT in their name (ABPNewsUP, ArgusNews, BTVI …), so
   naming would file them under UDP.

   "unknown" is the recorder being unreachable: the cached view has no URL for
   any channel, and a filter that silently emptied the table then would look
   like the channels had disappeared. */
function chanSource(c) {
  const u = (c.url || "").trim().toLowerCase();
  if (!u) return "unknown";
  if (u.startsWith("udp://")) return "udp";
  if (/^https?:\/\/([^/]*\.)?(youtube\.com|youtu\.be)\b/.test(u)) return "youtube";
  return "other";
}

const SOURCE_LABEL = { udp: "UDP", youtube: "YouTube", other: "Other", unknown: "" };

/* One filter with three values: "enabled" (the default view — every channel
   being transcribed, whatever it is fed by), or a source kind. */
const state = { channels: [], source: "enabled", q: "" };

function inFilter(c) {
  return state.source === "enabled" ? c.enabled : chanSource(c) === state.source;
}

function visible() {
  const q = state.q.trim().toLowerCase();
  const rows = state.channels.filter(c => inFilter(c) &&
    (!q || `${c.name} ${c.slug} ${c.url || ""}`.toLowerCase().includes(q)));
  // Enabled first inside UDP and YouTube too. They are ~38 of 165 and the only
  // ones with anything to check; the recorder's own order buried them among
  // sources that have never produced a transcript. Stable sort, so within each
  // group the recorder's ordering survives.
  return rows.sort((a, b) => (b.enabled ? 1 : 0) - (a.enabled ? 1 : 0));
}

function channelRow(c) {
  const kind = chanSource(c);
  return `
    <tr data-slug="${esc(c.slug)}">
      <td><div class="cell-channel">
        ${chanLogo(c.slug, c.name)}
        <div class="chan-name">${esc(c.name)}<span class="sub">${esc(c.slug)}</span></div>
      </div></td>
      <td><span class="${c.state === "running" ? "" : "muted"}">${esc(c.state || "—")}</span></td>
      <td>${c.wav_export ? `<span class="tag">WAV</span>` : `<span class="faint">—</span>`}</td>
      <td>
        <select class="input chan-lang">
          ${CHAN_LANGS.map(l => `<option value="${l}" ${l === c.language ? "selected" : ""}>${l[0].toUpperCase() + l.slice(1)}</option>`).join("")}
        </select>
      </td>
      <td>
        <label class="switch">
          <input type="checkbox" class="chan-enabled" ${c.enabled ? "checked" : ""}>
          <span class="track"></span>
        </label>
      </td>
      <td class="faint" style="word-break:break-all; font-size:11px;">
        ${SOURCE_LABEL[kind] ? `<span class="tag src-${kind}">${SOURCE_LABEL[kind]}</span> ` : ""}
        ${esc(c.url || "")}
      </td>
    </tr>`;
}

function render() {
  const body = document.getElementById("channels-body");
  const rows = visible();
  const total = state.channels.length;
  document.getElementById("settings-count").textContent = total
    ? `${rows.length === total ? total : `${rows.length} of ${total}`} channel${total === 1 ? "" : "s"}`
      + ` · ${state.channels.filter(c => c.enabled).length} transcribing`
    : "";
  if (!total) {
    body.innerHTML = `<tr><td colspan="6" class="tbl-empty">No channels. Create sources in the recorder first.</td></tr>`;
    return;
  }
  if (!rows.length) {
    // Name the reason. With the recorder down every channel is "unknown"
    // source, and "no UDP channels" would be a lie about the channel list.
    const blind = state.source !== "enabled" &&
                  state.channels.every(c => chanSource(c) === "unknown");
    body.innerHTML = `<tr><td colspan="6" class="tbl-empty">${blind
      ? `The recorder is unreachable, so no channel's source URL is known — ` +
        `UDP and YouTube cannot be told apart until it answers.`
      : state.source === "enabled" && !state.q
      ? `No channel is being transcribed. Switch to UDP or YouTube and turn one on.`
      : "No channel matches this filter."}</td></tr>`;
    return;
  }
  body.innerHTML = rows.map(channelRow).join("");
  body.querySelectorAll("tr").forEach(tr => {
    const slug = tr.dataset.slug;
    const save = async () => {
      try {
        const res = await apiPost(`/api/dash/channels/${encodeURIComponent(slug)}`, {
          language: tr.querySelector(".chan-lang").value,
          enabled: tr.querySelector(".chan-enabled").checked,
        });
        // Keep the in-memory copy in step, or the next re-render (a filter
        // change) would paint the value the operator just replaced.
        const c = state.channels.find(x => x.slug === slug);
        if (c) {
          c.language = tr.querySelector(".chan-lang").value;
          c.enabled = tr.querySelector(".chan-enabled").checked;
        }
        render();
        toast(`Saved ${slug}` + (res.wav_export_set === false ? " (recorder unreachable — WAV export not enabled)" : ""), "ok");
      } catch (e) { toast(`Save failed: ${e.message}`, "error"); }
    };
    tr.querySelector(".chan-lang").addEventListener("change", save);
    tr.querySelector(".chan-enabled").addEventListener("change", save);
  });
}

/* Each option says how many channels it would show, so the split is visible
   without applying the filter. */
function labelFilterOptions() {
  const counts = { udp: 0, youtube: 0, other: 0, unknown: 0 };
  state.channels.forEach(c => { counts[chanSource(c)]++; });
  const sel = document.getElementById("source-filter");
  const setLabel = (value, text) => {
    const o = [...sel.options].find(x => x.value === value);
    if (o) o.textContent = text;
  };
  setLabel("enabled", `Enabled (${state.channels.filter(c => c.enabled).length})`);
  setLabel("udp", `UDP (${counts.udp})`);
  setLabel("youtube", `YouTube (${counts.youtube})`);
  // Only offered when such a channel exists — an option that can only ever
  // show nothing is worse than no option.
  let other = [...sel.options].find(x => x.value === "other");
  if (counts.other && !other) {
    other = new Option("", "other");
    sel.appendChild(other);
  }
  if (other) other.textContent = `Other (${counts.other})`;
  if (!counts.other && other) other.remove();
}

async function loadChannels() {
  const body = document.getElementById("channels-body");
  try {
    const { recorder_ok, channels } = await apiGet("/api/dash/channels");
    document.getElementById("recorder-status").innerHTML = recorder_ok
      ? `<span style="color:var(--low)">● Recorder connected</span>`
      : `<span style="color:var(--high)">● Recorder unreachable — showing cached channels</span>`;
    state.channels = channels || [];
    labelFilterOptions();
    render();
  } catch (e) {
    body.innerHTML = `<tr><td colspan="6" class="tbl-empty">Failed to load: ${esc(e.message)}</td></tr>`;
  }
}

document.getElementById("source-filter").addEventListener("change", e => {
  state.source = e.target.value; render();
});
document.getElementById("chan-search").addEventListener("input", e => {
  state.q = e.target.value; render();
});
rememberControl("source-filter", v => { state.source = v; });
rememberControl("chan-search", v => { state.q = v; });

/* A tab that used this page before the two filters merged has "" — the old
   "All sources" — remembered for this control. Assigning "" to a <select>
   with no such option blanks it AND reads back as "", so rememberControl's
   own "did the value take?" check cannot catch it, and the page would open on
   a blank filter showing nothing. Anything unrecognised falls back to the
   default view. */
{
  const sel = document.getElementById("source-filter");
  if (![...sel.options].some(o => o.value === sel.value && sel.value)) {
    sel.value = "enabled";
    state.source = "enabled";
  }
}

/* Languages first: the renderer reads CHAN_LANGS at call time, so fetching
   after it would paint the fallback list and leave it there. */
loadLanguages().then(loadChannels);
