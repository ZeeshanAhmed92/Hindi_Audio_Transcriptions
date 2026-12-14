/* Preview panel: resolves playback through /api/dash/play/<segment_id>,
   plays MP4 natively, HLS via hls.js, raw .ts via mpegts.js, and polls the
   recorder's snapshot/preview builds when the MP4 isn't ready yet. */

const Player = (() => {
  let hls = null, mpegts = null, pollTimer = null;
  let current = null;   // {segStart, segEnd, meta}

  const $ = id => document.getElementById(id);

  /* hls.js and mpegts.js are 632 KB between them, and four pages used to load
     and parse both before painting a single row — on every navigation, for a
     panel that is empty until somebody clicks a result. They are fetched the
     first time a recording actually needs one. Most playbacks need neither:
     the recorder's built MP4 plays natively. */
  const VENDOR = Object.assign({
    hls: "/static/vendor/hls.min.js",
    mpegts: "/static/vendor/mpegts.min.js",
  }, window.VENDOR_URLS || {});
  const _loading = {};

  function loadVendor(name) {
    if (window[name === "hls" ? "Hls" : "mpegts"]) return Promise.resolve(true);
    if (!_loading[name]) {
      _loading[name] = new Promise(resolve => {
        const s = document.createElement("script");
        s.src = VENDOR[name];
        s.onload = () => resolve(true);
        // A missing or blocked library must degrade to "this format is not
        // supported here", not to a promise that never settles.
        s.onerror = () => resolve(false);
        document.head.appendChild(s);
      });
    }
    return _loading[name];
  }

  /* Bumped whenever the panel is torn down. Loading a player library is now
     asynchronous, so a click on another row can land between the request and
     the script arriving — and without this the late arrival would attach a
     second engine to the video element behind the row now on screen. */
  let engineSeq = 0;

  function destroyEngines() {
    engineSeq++;
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    if (hls) { hls.destroy(); hls = null; }
    if (mpegts) { try { mpegts.destroy(); } catch (e) {} mpegts = null; }
    const v = $("preview-video");
    v.pause(); v.removeAttribute("src"); v.load();
  }

  function overlay(text) {
    const o = $("preview-overlay");
    if (text === null) { o.classList.add("hidden"); return; }
    o.classList.remove("hidden");
    $("preview-overlay-text").textContent = text;
  }

  function seekWhenReady(video, sec) {
    const onMeta = () => {
      try { video.currentTime = sec || 0; } catch (e) {}
      video.play().catch(() => {});
      video.removeEventListener("loadedmetadata", onMeta);
    };
    video.addEventListener("loadedmetadata", onMeta);
  }

  function playMp4(url, seek) {
    const v = $("preview-video");
    overlay(null);
    v.src = url;
    seekWhenReady(v, seek);
  }

  async function playHls(url, seek) {
    const v = $("preview-video");
    const seq = engineSeq;
    // Safari plays HLS itself, so it never pays for the library.
    if (!v.canPlayType("application/vnd.apple.mpegurl")) await loadVendor("hls");
    if (seq !== engineSeq) return;        // another row took the panel
    overlay(null);
    if (window.Hls && Hls.isSupported()) {
      hls = new Hls({ maxBufferLength: 30 });
      hls.loadSource(url);
      hls.attachMedia(v);
      seekWhenReady(v, seek);
    } else if (v.canPlayType("application/vnd.apple.mpegurl")) {
      v.src = url;
      seekWhenReady(v, seek);
    } else {
      overlay("HLS playback not supported in this browser");
    }
  }

  async function playTs(url, seek) {
    const v = $("preview-video");
    const seq = engineSeq;
    await loadVendor("mpegts");
    if (seq !== engineSeq) return;        // another row took the panel
    if (window.mpegts && window.mpegts.isSupported()) {
      overlay(null);
      mpegts = window.mpegts.createPlayer({ type: "mpegts", isLive: false, url });
      mpegts.attachMediaElement(v);
      mpegts.load();
      seekWhenReady(v, seek);
    } else {
      overlay("This recording is still being prepared — try again shortly.");
    }
  }

  const BUILD_BUDGET_MS = 180000;

  /* Measured build time is ~5 s, so a flat 2 s poll spent up to 2 s of every
     playback just waiting for the next check. Poll twice a second while a
     build is plausibly finishing, then back off so a genuinely stuck build
     doesn't hammer the recorder for three minutes. The budget is tracked in
     wall-clock time so changing the intervals can't change how long we wait
     before falling back. */
  function pollDelay(elapsedMs) {
    if (elapsedMs < 15000) return 500;
    if (elapsedMs < 45000) return 1000;
    return 2000;
  }

  function pollBuild(kind, key, seek, tsUrl) {
    const url = kind === "snapshot"
      ? `/api/dash/snapshot_status?key=${encodeURIComponent(key)}`
      : `/api/dash/preview_status?token=${encodeURIComponent(key)}`;
    const started = Date.now();
    const tick = async () => {
      const elapsed = Date.now() - started;
      try {
        const st = await apiGet(url);
        if (st.state === "ready" && st.url) { playMp4(st.url, seek); return; }
        if (st.state === "error" || elapsed > BUILD_BUDGET_MS) {
          // Build failed — fall back to the raw .ts.
          if (tsUrl) playTs(tsUrl, seek);
          else overlay("Video preparation failed");
          return;
        }
      } catch (e) { /* transient — keep polling */ }
      // Count up so the wait reads as progress rather than a frozen panel.
      overlay(`Preparing seekable video… ${Math.round((Date.now() - started) / 1000)}s`);
      pollTimer = setTimeout(tick, pollDelay(Date.now() - started));
    };
    overlay("Preparing seekable video…");
    tick();
  }

  /* The recorder builds one seekable MP4 per channel-hour and every chunk in
     that hour shares it: the first play of an hour waits ~5 s, the rest are
     instant. Asking for it while the pointer rests on a play button starts
     exactly the build the click would have started, just earlier — the
     recorder dedups by slot, so repeat calls are a lookup, not another build.
     The dwell matters: without it, sweeping the pointer down a 25-row table
     would kick off a build for every hour it crossed. */
  const WARM_DWELL_MS = 350;
  const warmed = new Set();
  let warmTimer = null;

  function warm(segmentId) {
    const id = String(segmentId || "");
    if (!id || warmed.has(id)) return;
    warmed.add(id);
    apiGet(`/api/dash/play/${id}`).catch(() => warmed.delete(id));
  }

  function segmentIdFrom(el) {
    if (el.dataset && el.dataset.seg) return el.dataset.seg;
    const row = el.closest("[data-seg]");
    return row ? row.dataset.seg : null;
  }

  /* No page has a play button any more — the row itself is the target
     everywhere — so the row is what warms. Named per list rather than "any row
     with a data-seg", so a table that gains rows later has to opt in instead of
     silently asking the recorder to build an hour for every row a pointer
     crosses on its way somewhere else. */
  const WARM_SEL = "#search-body tr[data-seg], #alerts-body tr[data-seg], "
                 + "#tr-feed .tr-row[data-seg]";

  document.addEventListener("mouseover", e => {
    const btn = e.target.closest && e.target.closest(WARM_SEL);
    if (!btn) return;
    const seg = segmentIdFrom(btn);
    if (!seg) return;
    clearTimeout(warmTimer);
    warmTimer = setTimeout(() => warm(seg), WARM_DWELL_MS);
  });
  document.addEventListener("mouseout", e => {
    if (e.target.closest && e.target.closest(WARM_SEL)) clearTimeout(warmTimer);
  });

  function metaItem(label, value, muted, wide) {
    return `<div class="meta-item${wide ? " wide" : ""}">
      <div class="meta-label">${esc(label)}</div>
      <div class="meta-value ${muted ? "muted" : ""}">${value}</div>
    </div>`;
  }

  /* Parent/sub pairs for one segment, deduped: one term can match twice in a
     segment and raise an alert each time, and the panel is a description of the
     segment, not a count of its rows. Shared by the chips below and the text
     export, so the two can never disagree about what matched. */
  function kwPairList(kws) {
    const seen = new Set();
    const out = [];
    (kws || []).forEach(k => {
      if (!k.keyword) return;
      const parent = k.parent_keyword || "";
      const key = `${parent} ${k.keyword}`;
      if (seen.has(key)) return;
      seen.add(key);
      out.push({ parent, keyword: k.keyword });
    });
    return out;
  }

  /* Both halves of every keyword match, parent and sub.
     An alert fires on whichever keyword row matched, and that may be a
     SUB-keyword — an alternate reading of its parent (rupaye under rupai). The
     API used to collapse the pair to the parent's name, which answers "what is
     this alert about" and hides "which spelling of it did the channel actually
     say" — the second one being what tells a real hit from a keyword that
     merely looks close. Both, so neither has to be guessed at. */
  function kwPairs(kws) {
    const out = kwPairList(kws).map(p => p.parent
      ? `<span class="kw-pair"><span class="kw-parent">${esc(p.parent)}</span>` +
        `<span class="kw-arrow">&rsaquo;</span>` +
        `<span class="kw-sub">${esc(p.keyword)}</span></span>`
      : `<span class="kw-pair"><span class="kw-parent">${esc(p.keyword)}</span></span>`);
    return out.length ? out.join("") : `<span class="muted">—</span>`;
  }

  function renderMeta(d, variants) {
    const m = d.metadata || {};
    const air = fmtAir(m.air_time);
    const kws = (m.keywords || []);
    const sev = kws.length
      ? sevBadge(kws.reduce((a, k) => (SEV_ORDER[k.severity] > SEV_ORDER[a] ? k.severity : a), "low"))
      : `<span class="muted">—</span>`;
    // Two grids, because the two panels answer different questions. Alerts and
    // Transcripts describe a broadcast moment in full. Search sits beside a
    // results row that already states the air time, the duration and the
    // channel, so repeating them under the video is furniture: it keeps the
    // three facts the row does NOT carry.
    const full = ($("preview-panel").dataset.full === "1");
    const items = full ? [
      metaItem("Channel", esc(m.channel || "—")),
      metaItem("Language", esc((m.language || "—").replace(/^./, c => c.toUpperCase()))),
      metaItem(kws.length > 1 ? "Keywords" : "Keyword", kwPairs(kws), false, true),
    ] : [
      metaItem("Channel", esc(m.channel || "—")),
      metaItem("Language", esc((m.language || "—").replace(/^./, c => c.toUpperCase()))),
      metaItem("Air Time", m.air_time ? `${air.dateStr} ${air.time12}` : "—"),
      metaItem("Duration", esc(fmtDur(m.duration_sec))),
      metaItem("Severity", sev),
      // The recording this chunk was cut from, and the chunk's own id. Both
      // are what an operator quotes when asking someone else to look at the
      // same moment — until now they were only reachable from the exported
      // .txt, which meant exporting a file to read one line of it.
      metaItem("Source", esc(m.source_ref || "—"), !m.source_ref),
      metaItem("Segment", `<span class="mono">${esc(current ? current.segmentId : "—")}</span>`),
      // Last and full-width: a parent › sub pair is the longest thing in the
      // grid, and in Devanagari at that.
      metaItem(kws.length > 1 ? "Keywords" : "Keyword", kwPairs(kws), false, true),
    ];
    $("preview-meta").innerHTML = items.join("");

    const hlVariants = variants && variants.length ? variants
      : kws.map(k => k.matched_variant).filter(Boolean);
    // Kept, not just rendered: the highlight toggle repaints from these
    // without asking the server for a segment the panel already holds.
    transcript = { text: m.display_text || m.text || "", variants: hlVariants };
    paintTranscript();
  }

  /* The transcript, marked or plain. Loose matching, for the same reason the
     results table uses it: a row opened from a proximity match would
     otherwise show its transcript with nothing marked in it, which is the one
     place the operator came to look for WHY. */
  let transcript = { text: "", variants: [] };

  function paintTranscript() {
    const box = $("preview-transcript");
    if (!box) return;
    const on = !hlBox() || hlBox().checked;
    const t = transcript.text;
    box.innerHTML = (on
      ? markRanges(t, matchRangesLoose(t, transcript.variants).ranges)
      : esc(t)) || `<span class="muted">No transcript text</span>`;
    clampTranscript();
  }

  const hlBox = () => $("preview-highlights");

  /* Collapse to three lines, and offer the rest only when there IS a rest.
     scrollHeight against clientHeight is the only honest test — the text is
     Devanagari as often as not, so no character count predicts how many lines
     it takes. */
  function clampTranscript() {
    const box = $("preview-transcript"), more = $("preview-more");
    if (!more) return;                        // panel without the control
    box.classList.add("clamped");
    more.textContent = "Show more ▾";
    const overflows = box.scrollHeight - box.clientHeight > 2;
    more.classList.toggle("hidden", !overflows);
    if (!more.dataset.bound) {
      more.dataset.bound = "1";
      more.addEventListener("click", () => {
        const clamped = box.classList.toggle("clamped");
        more.textContent = clamped ? "Show more ▾" : "Show less ▴";
      });
    }
  }

  /* ---- transport ----------------------------------------------------------
     The video element carries no `controls`, so this is the whole of it: one
     bar spanning the COMPLETE video, plus play/pause and mute. The bar used to
     map the playhead onto the 20-second chunk while the browser's own bar
     mapped it onto the hour — two bars, disagreeing about what "position"
     meant, one of them unstyleable.
     Times either side are broadcast times, not offsets. This panel exists to
     answer "what went out, and when": 16:59:26 is quotable, 59:26 is not. */
  const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  const hmsOfDay = s => secToHms(((Math.round(s) % 86400) + 86400) % 86400);

  /* Absolute seconds of the broadcast day at video position t. Two origins to
     map from: the recorder's hour file, which starts `fileStart` seconds after
     the top of its hour (the 05:00 file starts at ~05:53 every day; a channel
     that dropped starts late too), and a clip built here, which starts
     wherever it was cut. Taking the hour file to start on the hour put the
     trim marks up to 55 minutes away from what was on screen. */
  function absAt(t) {
    if (!current) return 0;
    return (current.clip ? current.clipStartAbs : current.slotSec + current.fileStart) + (t || 0);
  }
  const absNow = () => absAt($("preview-video").currentTime || 0);

  function paintTransport() {
    const v = $("preview-video"), fill = $("preview-t-bar");
    if (!current || !fill) return;
    const dur = v.duration;
    const known = isFinite(dur) && dur > 0;
    fill.style.width = (known ? clamp((v.currentTime / dur) * 100, 0, 100) : 0) + "%";
    $("preview-t-start").textContent = hmsOfDay(absNow());
    $("preview-t-end").textContent = known ? hmsOfDay(absAt(dur)) : "--:--:--";

    /* The bar carries role="slider" so the arrow keys are announced as doing
       something; a slider with no value announces as an empty one, so the
       value travels with it. valuetext is the broadcast time rather than the
       offset, for the same reason the labels either side are: "16:59:26" is
       the answer this panel exists to give, "1766" is not. */
    const hit = $("preview-bar-hit");
    if (hit) {
      hit.setAttribute("aria-valuemin", "0");
      hit.setAttribute("aria-valuemax", known ? Math.round(dur) : 0);
      hit.setAttribute("aria-valuenow", Math.round(v.currentTime || 0));
      hit.setAttribute("aria-valuetext", hmsOfDay(absNow()));
    }

    // Where this chunk falls inside the hour — the reason the panel is open,
    // marked on a bar that is otherwise 3600 seconds of anything.
    const chunk = $("preview-chunk");
    const haveChunk = known && !current.clip && current.segEnd > current.segStart;
    chunk.classList.toggle("hidden", !haveChunk);
    if (haveChunk) {
      chunk.style.left = clamp((current.segStart / dur) * 100, 0, 100) + "%";
      chunk.style.width = clamp(((current.segEnd - current.segStart) / dur) * 100, .5, 100) + "%";
    }
    paintTrimBand(known ? dur : 0);
  }

  function paintPlay() {
    const b = $("preview-play");
    if (!b) return;
    const paused = $("preview-video").paused;
    b.innerHTML = paused ? "&#9654;" : "&#10074;&#10074;";
    b.setAttribute("aria-label", paused ? "Play" : "Pause");
  }

  function paintMute() {
    const b = $("preview-mute");
    if (!b) return;
    const v = $("preview-video");
    b.innerHTML = (v.muted || !v.volume) ? "&#128264;" : "&#128266;";
  }

  function goFullscreen() {
    const v = $("preview-video");
    // webkit* for Safari, which still has no standard Element fullscreen on
    // <video> — and it is the browser most likely to be used for review.
    (v.requestFullscreen || v.webkitEnterFullscreen || v.webkitRequestFullscreen)
      .call(v);
  }

  /* ---- keyboard -----------------------------------------------------------

     Reviewing a chunk is "back a bit, again, again" — the operator is checking
     a word against the audio and needs the same small step repeatedly. Doing
     that by dragging a 7px bar across an hour-long file means each nudge is a
     pointer-precision problem: one pixel of a 573px bar spanning 3600 seconds
     is 6.3 seconds, so the bar cannot express a 5-second step at all.

     Bound to the document rather than the video, because the video is never
     focused — it is rendered without `controls`, so nothing focuses it — and
     an operator who has just clicked a result would otherwise have to click
     the player first to make the keys work.

     Steps: 5s is about a clause, 30s is about a story, 10s on J/L because that
     is what YouTube trains into everyone's hands.  */
  const SEEK_STEP = 5;
  const SEEK_BIG = 30;
  const SEEK_JL = 10;
  const VOL_STEP = 0.1;

  const isTyping = t => !!t && (t.isContentEditable ||
    /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName || ""));

  /* The panel is open AND showing something. `current` alone is not enough —
     it survives a close, so a stale one would let the arrow keys hijack a page
     with no player on screen. */
  function playerLive() {
    const body = $("preview-body");
    return !!current && !!body && !body.classList.contains("hidden");
  }

  function nudge(sec) {
    const v = $("preview-video"), dur = v.duration;
    if (!isFinite(dur) || dur <= 0) return;
    // Just short of the end: landing exactly on duration fires `ended` and
    // some browsers then refuse to seek backwards without a reload.
    v.currentTime = clamp((v.currentTime || 0) + sec, 0, Math.max(0, dur - 0.05));
    paintTransport();
  }

  function setVolume(delta) {
    const v = $("preview-video");
    v.volume = clamp((v.volume || 0) + delta, 0, 1);
    if (v.volume > 0) v.muted = false;     // turning it up must undo the mute
    paintMute();
  }

  let keysBound = false;

  function bindKeys() {
    if (keysBound) return;
    keysBound = true;
    document.addEventListener("keydown", e => {
      // Never steal a key from a form field: the search box, the keyword
      // inputs and the trim readouts all live on pages that host this panel.
      if (!playerLive() || isTyping(e.target)) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;   // browser shortcuts win
      const v = $("preview-video");
      const big = e.shiftKey;
      switch (e.key) {
        case "ArrowLeft":  nudge(-(big ? SEEK_BIG : SEEK_STEP)); break;
        case "ArrowRight": nudge(  big ? SEEK_BIG : SEEK_STEP);  break;
        case "j": case "J": nudge(-SEEK_JL); break;
        case "l": case "L": nudge(SEEK_JL); break;
        case "ArrowUp":    setVolume(VOL_STEP); break;
        case "ArrowDown":  setVolume(-VOL_STEP); break;
        case "Home":       nudge(-Infinity); break;
        case "End":        nudge(Infinity); break;
        case "m": case "M": v.muted = !v.muted; break;
        case " ": case "k": case "K":
          if (v.paused) v.play().catch(() => {}); else v.pause();
          break;
        default: return;                  // not ours — leave the event alone
      }
      // Only reached when a case matched: Space scrolls the page and the
      // arrows scroll the results list behind the panel.
      e.preventDefault();
    });
  }

  let transportBound = false;

  function bindTransport() {
    if (transportBound) return;
    transportBound = true;
    const v = $("preview-video"), bar = $("preview-bar");
    ["timeupdate", "loadedmetadata", "durationchange", "seeked"]
      .forEach(ev => v.addEventListener(ev, paintTransport));
    ["play", "pause", "ended"].forEach(ev => v.addEventListener(ev, paintPlay));
    v.addEventListener("volumechange", paintMute);

    $("preview-play").onclick = () => {
      if (v.paused) v.play().catch(() => {}); else v.pause();
    };
    $("preview-mute").onclick = () => { v.muted = !v.muted; };
    const fsSmall = $("preview-fs-small");
    if (fsSmall) fsSmall.onclick = goFullscreen;

    /* Click or drag anywhere on the bar. Handlers live on the padded wrapper
       so the whole 23px is grabbable, but the position is still mapped off the
       7px bar itself — that is the line the operator is aiming at, and the
       padding must not shift where 10:30:00 sits.
       Pointer capture, so a drag that leaves the bar — which every drag does —
       keeps seeking instead of stopping dead the moment the pointer clears it. */
    const hit = $("preview-bar-hit") || bar;
    let dragging = false;
    const seekTo = e => {
      const r = bar.getBoundingClientRect(), dur = v.duration;
      if (!isFinite(dur) || dur <= 0 || !r.width) return;
      v.currentTime = clamp((e.clientX - r.left) / r.width, 0, 1) * dur;
      paintTransport();
    };
    hit.addEventListener("pointerdown", e => {
      dragging = true;
      try { hit.setPointerCapture(e.pointerId); } catch (err) {}
      seekTo(e);
    });
    hit.addEventListener("pointermove", e => { if (dragging) seekTo(e); });
    ["pointerup", "pointercancel"].forEach(ev => hit.addEventListener(ev, e => {
      dragging = false;
      try { hit.releasePointerCapture(e.pointerId); } catch (err) {}
    }));

    bindKeys();
    bindTrim();
  }

  /* ---- trim ---------------------------------------------------------------
     Two marks, both in absolute seconds of the broadcast day, both set from
     the playhead: you find the moment by watching it, so the control that
     records it is the one you are already looking at. Absolute rather than
     offsets into the video, because that is the coordinate the recorder cuts
     in — and it survives the panel switching from the hour file to a clip. */
  let trim = { start: null, end: null };

  function paintTrim() {
    const s = $("trim-start-val"), e = $("trim-stop-val");
    if (!s) return;
    s.textContent = trim.start === null ? "--:--:--" : hmsOfDay(trim.start);
    e.textContent = trim.end === null ? "--:--:--" : hmsOfDay(trim.end);
    s.classList.toggle("set", trim.start !== null);
    e.classList.toggle("set", trim.end !== null);
    paintTrimBand($("preview-video").duration || 0);
  }

  /* Clipping mode: the trim controls in, the transcript and its export out.
     Leaving it drops the marks — the window was for the clip you decided not
     to make, and coming back to a stale pair of marks would be worse than
     coming back to none. */
  function setClipping(on) {
    const panel = $("preview-panel");
    if (!panel) return;
    panel.classList.toggle("clipping", !!on);
    if (on) return;
    resetTrim();
    // The transcript measured 0 tall while it was hidden, so its "Show more"
    // has to be worked out again now that it is back on screen.
    clampTranscript();
  }

  function paintTrimBand(dur) {
    const band = $("preview-trimband");
    if (!band) return;
    const a = trim.start, b = trim.end;
    const show = dur > 0 && a !== null && b !== null && b > a;
    band.classList.toggle("hidden", !show);
    if (!show) return;
    const t0 = a - absAt(0), t1 = b - absAt(0);
    band.style.left = clamp((t0 / dur) * 100, 0, 100) + "%";
    band.style.width = clamp(((t1 - t0) / dur) * 100, .5, 100) + "%";
  }

  function resetTrim() {
    trim = { start: null, end: null };
    lastClip = null;
    paintTrim();
  }

  /* A mark is the whole second it shows. The recorder cuts on whole seconds,
     so a mark kept to the millisecond was displayed rounded and then cut on a
     different second from the one on screen. */
  const markNow = () => Math.round(absNow());

  function bindTrim() {
    if (!$("trim-start")) return;                 // panel without trim controls
    $("trim-start").onclick = () => {
      if (!current) return;
      trim.start = markNow();
      // A start that lands after the stop would ask the recorder for a
      // backwards window; the stop is the stale half, so it goes.
      if (trim.end !== null && trim.end <= trim.start) trim.end = null;
      lastClip = null;
      paintTrim();
    };
    $("trim-stop").onclick = () => {
      if (!current) return;
      const at = markNow();
      if (trim.start !== null && at <= trim.start) {
        toast("The stop mark has to come after the start mark", "error");
        return;
      }
      trim.end = at;
      lastClip = null;
      paintTrim();
    };
    $("preview-clip").onclick = () => setClipping(true);
    $("clip-cancel").onclick = () => setClipping(false);
    $("preview-download").onclick = () => downloadClip($("preview-download"));
  }

  async function open(segmentId, opts = {}) {
    destroyEngines();
    $("preview-empty").classList.add("hidden");
    $("preview-body").classList.remove("hidden");
    if (opts.title) $("preview-title").textContent = opts.title;
    overlay("Loading…");

    let d;
    try {
      d = await apiGet(`/api/dash/play/${segmentId}`);
    } catch (e) {
      overlay(`Playback unavailable: ${e.message}`);
      $("preview-meta").innerHTML = "";
      $("preview-transcript").textContent = "";
      return;
    }

    // meta is kept, not just rendered: the text export is built from it in the
    // browser rather than asking the server for what the panel already has.
    const sameChunk = current && String(current.segmentId) === String(segmentId);
    current = { segStart: d.seg_start || 0, segEnd: d.seg_end || 0, segmentId,
                slotSec: d.slot_seconds_of_day || 0, fileStart: d.file_start_sec || 0,
                clip: false, clipStartAbs: 0, meta: d.metadata || {} };
    renderMeta(d, opts.variants);
    bindTransport();
    // A new chunk is a new question, so the marks go and the panel comes back
    // to its reading state. The SAME chunk is not: the results list re-opens
    // the row it is already showing whenever another batch of rows arrives,
    // and that must not throw away a trim the operator has spent the last
    // minute finding, nor shut the controls while they are using them.
    if (!sameChunk) setClipping(false); else paintTrim();
    $("preview-t-bar").style.width = "0%";
    $("preview-t-start").textContent = hmsOfDay(absAt(current.segStart));
    $("preview-t-end").textContent = "--:--:--";
    paintPlay();
    paintMute();

    // The label is the template's, icon and all — rewriting it here as text
    // would strip the SVG out of the button on the first row opened.
    const exportBtn = $("preview-export");
    exportBtn.disabled = false;
    exportBtn.onclick = () => exportText(exportBtn);

    if (hlBox() && !hlBox().dataset.bound) {
      hlBox().dataset.bound = "1";
      hlBox().addEventListener("change", paintTranscript);
    }

    if (!d.video_url) {
      overlay(d.reason || "No video available for this slot");
      return;
    }
    // opts.startSec (story rows, test 2026-11-15): where the story starts in the recording; the chunk opened starts at
    // or up to a chunk before it, so the video moves on by the difference (only a forward step of under a minute).
    const ahead = opts.startSec != null && d.seg_start != null ? opts.startSec - d.seg_start : 0;
    const seek = (d.seek_sec || 0) + (ahead > 0 && ahead < 60 ? ahead : 0);
    if (d.video_type === "application/vnd.apple.mpegurl") {
      playHls(d.video_url, seek);
    } else if (d.video_type === "video/mp4") {
      playMp4(d.video_url, seek);
    } else if (d.snapshot_key) {
      pollBuild("snapshot", d.snapshot_key, seek, d.video_url);
    } else if (d.preview_token) {
      pollBuild("preview", d.preview_token, seek, d.video_url);
    } else {
      playTs(d.video_url, seek);
    }
  }

  /* ---- Export: this chunk as a text file ----
     Built in the browser from the metadata the panel is already showing, so it
     is instant and needs no endpoint. The transcript is the copy on screen
     (word-bank annotations included), and the facts above it are what make an
     exported line quotable later: which channel said it, and when. */
  function exportText(btn) {
    if (!current || !current.meta) { toast("Select a result first", "error"); return; }
    const m = current.meta;
    const air = fmtAir(m.air_time);
    const kws = kwPairList(m.keywords).map(p =>
      p.parent ? `${p.parent} > ${p.keyword}` : p.keyword);
    const body = [
      "Transcript export",
      "",
      `Channel    : ${m.channel || "—"}${m.channel_slug ? ` (${m.channel_slug})` : ""}`,
      `Language   : ${(m.language || "—").replace(/^./, c => c.toUpperCase())}`,
      `Air time   : ${m.air_time ? `${air.dateStr} ${air.time12}` : "—"}`,
      `Duration   : ${fmtDur(m.duration_sec)}`,
      `Keywords   : ${kws.length ? kws.join("; ") : "—"}`,
      `Segment id : ${current.segmentId}`,
      "",
      // plain_text, not display_text: on screen the panel above shows the
      // replaced spelling in brackets, because an operator checking the clip
      // needs to see it. A .txt handed to someone else is a transcript, and
      // "महिंद्रा (महेंद्र)" in it is this system's bookkeeping, not what was
      // said. Same choice the CSV export makes.
      (m.plain_text || m.text || "(no transcript text)"),
      "",
    ].join("\n");

    // A UTF-8 BOM: these files get handed on, and a Devanagari transcript
    // opened in a Windows editor that guesses the encoding comes out as mojibake
    // without it. Costs one character and nothing reads it as content.
    const blob = new Blob(["﻿" + body], { type: "text/plain;charset=utf-8" });
    // <channel>_<date>_<time>.txt — sorts by channel then chronologically, which
    // is how a folder of these gets read.
    const stamp = String(m.air_time || "").replace(/[^0-9]/g, "");
    const name = [m.channel_slug || "segment",
                  stamp.slice(0, 8) || "unknown",
                  stamp.slice(8, 14) || String(current.segmentId)].join("_");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${name}.txt`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    // Revoked on the next turn of the loop: revoking synchronously can cancel
    // the download in some browsers before it has read the blob.
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
    toast(`Exported ${name}.txt`, "ok");
  }

  /* ---- Create Clip / Download --------------------------------------------
     The recorder cuts an MP4 for a window of the recording. That window is the
     trim marks when both are set and the chunk itself when they are not, so
     "give me this result as a file" needs no marking at all — open the
     controls and press Download.
     The video in the panel is left alone: you are still choosing the window,
     and swapping the hour underneath you for the piece you just cut would take
     away the thing you were aiming at. The last build is kept, so pressing
     Download twice on one window saves the file again rather than cutting it
     again. */
  let lastClip = null;   // {key, jobId, url, name}

  function trimWindow() {
    if (trim.start !== null && trim.end !== null && trim.end > trim.start)
      return { start: trim.start, end: trim.end, custom: true };
    if (!current) return null;
    return { start: Math.floor(absAt(current.segStart)),
             end: Math.ceil(absAt(current.segEnd)), custom: false };
  }

  async function ensureClip(w, btn, label) {
    if (!w) throw new Error("no chunk is open");
    const key = `${current.segmentId}:${Math.round(w.start)}:${Math.round(w.end)}`;
    if (lastClip && lastClip.key === key) return lastClip;
    // The window is always sent, the chunk's included: only the page knows
    // where the hour's file begins without asking the recorder again.
    const body = { segment_id: current.segmentId, start_sec: w.start, end_sec: w.end };

    let job = await apiPost("/api/dash/export_clip", body);
    const jid = job.job_id, name = job.filename || "clip.mp4";
    const started = Date.now();
    while (true) {
      const url = job.url || job.download_url;
      if (job.state === "done" && url) {
        lastClip = { key, jobId: jid, url, name };
        return lastClip;
      }
      if (job.state === "error") throw new Error(job.error || "clip build failed");
      if (Date.now() - started > BUILD_BUDGET_MS) throw new Error("clip build timed out");
      if (btn) btn.textContent = `${label} ${Math.round((job.progress || 0) * 100)}%`;
      await new Promise(r => setTimeout(r, 1200));
      job = await apiGet(`/api/dash/export_status?job_id=${encodeURIComponent(jid)}`);
    }
  }

  /* Through our own origin, never the recorder's: a cross-origin href makes
     the browser ignore `download`, so the file opens in a tab instead of
     saving. The route sets Content-Disposition, which settles the name too. */
  function saveFile(clip) {
    const a = document.createElement("a");
    a.href = `/api/dash/clip_file?job_id=${encodeURIComponent(clip.jobId)}` +
             `&name=${encodeURIComponent(clip.name)}`;
    a.download = clip.name;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  async function withBusy(btn, label, fn) {
    const html = btn.innerHTML;
    btn.disabled = true;
    btn.textContent = `${label} 0%`;
    try { await fn(); } finally { btn.disabled = false; btn.innerHTML = html; }
  }

  async function downloadClip(btn) {
    // One mark alone used to fall through to the chunk's own 20 seconds, so
    // the file matched neither mark. Both, or neither.
    if ((trim.start === null) !== (trim.end === null)) {
      toast(trim.end === null ? "Set Stop Trim too, or Cancel to download just this chunk"
                              : "Set Start Trim too, or Cancel to download just this chunk", "error");
      return;
    }
    const w = trimWindow();
    await withBusy(btn, "Cutting…", async () => {
      try {
        const clip = await ensureClip(w, btn, "Cutting…");
        saveFile(clip);
        toast(`Clip saved as ${clip.name}`, "ok");
      } catch (e) {
        toast(`Clip failed: ${e.message}`, "error");
      }
    });
  }

  return { open, warm };
})();
