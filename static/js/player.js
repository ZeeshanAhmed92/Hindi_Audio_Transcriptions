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

  document.addEventListener("mouseover", e => {
    const btn = e.target.closest && e.target.closest(".play-btn, .f-play");
    if (!btn) return;
    const seg = segmentIdFrom(btn);
    if (!seg) return;
    clearTimeout(warmTimer);
    warmTimer = setTimeout(() => warm(seg), WARM_DWELL_MS);
  });
  document.addEventListener("mouseout", e => {
    if (e.target.closest && e.target.closest(".play-btn, .f-play")) clearTimeout(warmTimer);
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
    $("preview-meta").innerHTML = [
      metaItem("Channel", esc(m.channel || "—")),
      metaItem("Language", esc((m.language || "—").replace(/^./, c => c.toUpperCase()))),
      metaItem("Air Time", m.air_time ? `${air.dateStr} ${air.time12}` : "—"),
      metaItem("Duration", esc(fmtDur(m.duration_sec))),
      metaItem("Severity", sev),
      // Last and full-width: a parent › sub pair is the longest thing in the
      // grid, and in Devanagari at that.
      metaItem(kws.length > 1 ? "Keywords" : "Keyword", kwPairs(kws), false, true),
    ].join("");

    const hlVariants = variants && variants.length ? variants
      : kws.map(k => k.matched_variant).filter(Boolean);
    // Loose, for the same reason the results table is: a row opened from a
    // proximity match would otherwise show its transcript with nothing marked
    // in it, which is the one place the operator has come to look for WHY.
    const ptxt = m.display_text || m.text || "";
    $("preview-transcript").innerHTML =
      markRanges(ptxt, matchRangesLoose(ptxt, hlVariants).ranges)
      || `<span class="muted">No transcript text</span>`;
  }

  /* The bar maps the playhead onto the chunk, and there are two sources to map
     from: the recorder's hour-long MP4, where the chunk is a window inside it
     and currentTime is absolute, and a clip built by Create Clip, which IS the
     chunk and starts at zero. */
  function bindProgress() {
    const v = $("preview-video");
    v.ontimeupdate = () => {
      if (!current) return;
      const { segStart, segEnd, clip } = current;
      const span = Math.max(1, clip ? (v.duration || segEnd - segStart) : segEnd - segStart);
      const pos = clip ? v.currentTime : v.currentTime - segStart;
      const pct = Math.min(100, Math.max(0, (pos / span) * 100));
      $("preview-t-bar").style.width = `${pct}%`;
    };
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
    current = { segStart: d.seg_start || 0, segEnd: d.seg_end || 0, segmentId,
                meta: d.metadata || {} };
    renderMeta(d, opts.variants);
    bindProgress();

    // Absolute segment air times on the range display.
    const at = (d.metadata || {}).air_time || "";
    const startHms = at.split(" ")[1] || secToHms(d.seg_start);
    const endSecOfDay = (d.slot_seconds_of_day || 0) + (d.seg_end || 0);
    $("preview-t-start").textContent = startHms;
    $("preview-t-end").textContent = secToHms(endSecOfDay % 86400);
    $("preview-t-bar").style.width = "0%";

    const exportBtn = $("preview-export");
    exportBtn.disabled = false;
    exportBtn.textContent = "⇩ Export text";
    exportBtn.onclick = () => exportText(exportBtn);

    const clipBtn = $("preview-clip");
    clipBtn.disabled = false;
    clipBtn.textContent = "✂ Create Clip";
    clipBtn.onclick = () => buildClip(segmentId, clipBtn);

    if (!d.video_url) {
      overlay(d.reason || "No video available for this slot");
      return;
    }
    const seek = d.seek_sec || 0;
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
      (m.display_text || m.text || "(no transcript text)"),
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

  /* ---- Create Clip: trim the chunk out of the recording and play it here ----
     The recorder builds an MP4 for exactly this chunk's window — the trim
     points ARE the chunk's start and end (dashboard's /api/dash/export_clip
     passes them straight through) — and the result replaces whatever is in the
     panel's player, so the clip is checked where it was made rather than in a
     download folder. The hour MP4 keeps playing while the build runs. */
  async function buildClip(segmentId, btn) {
    btn.disabled = true;
    btn.textContent = "Clipping… 0%";
    try {
      let job = await apiPost("/api/dash/export_clip", { segment_id: segmentId });
      const jid = job.job_id;
      while (true) {
        const url = job.url || job.download_url;
        if (job.state === "done" && url) {
          // Another row may have taken the panel while this was building; its
          // clip is not this segment's.
          if (!current || current.segmentId !== segmentId) return;
          destroyEngines();
          current = { ...current, clip: true };
          bindProgress();
          $("preview-t-bar").style.width = "0%";
          playMp4(url, 0);
          toast("Clip ready — playing the trimmed chunk", "ok");
          break;
        }
        if (job.state === "error") throw new Error(job.error || "clip build failed");
        btn.textContent = `Clipping… ${Math.round((job.progress || 0) * 100)}%`;
        await new Promise(r => setTimeout(r, 1500));
        job = await apiGet(`/api/dash/export_status?job_id=${encodeURIComponent(jid)}`);
      }
    } catch (e) {
      toast(`Clip failed: ${e.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "✂ Create Clip";
    }
  }

  return { open, warm };
})();
