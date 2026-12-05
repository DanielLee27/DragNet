// explorer.js — section 3: browse single 7-day forecasts.
// Also draws the Kp "ribbon" (one bar per day), used both as the hero figure
// and as the scrubber for choosing a forecast epoch.

(function () {
  "use strict";
  var D = DN.data, C = DN.charts, U = DN.ui, esc = C.esc;

  var WINDOW_H = 168;                                       // forecast length drawn, hours
  var CHART_H = 300, SW_H = 150;
  var MARGIN = { top: 26, right: 46, bottom: 26, left: 48 }; // shared by both charts so their x axes line up
  var ribbonGeom = {};                                      // remembered pixel geometry per ribbon id

  var casesCache = {};
  function casesFor(satKey) {
    if (!casesCache[satKey]) casesCache[satKey] = D.casesForSatellite(DN.app.data, satKey);
    return casesCache[satKey];
  }
  function currentCases() { return casesFor(DN.state.sat); }
  function currentCase() { return currentCases()[DN.state.caseIdx] || null; }

  function kpClass(kp) { return kp >= 7 ? "kp--storm" : kp >= 5 ? "kp--active" : "kp--calm"; }

  // ---------------------------------------------------------------------
  // The Kp ribbon
  // ---------------------------------------------------------------------
  //   holder  element to draw into
  //   opts    { from, to (ms), height, cases?, selected? (a case), annotatePeak? }
  function drawRibbon(holder, opts) {
    var W = holder.clientWidth || 800, H = opts.height;
    var labelH = 18, tickH = opts.cases ? 12 : 0;
    var barsBottom = H - labelH - tickH, barsTop = 4;
    var sx = C.linear(opts.from, opts.to, 0, W);
    var sy = C.linear(0, 9, barsBottom, barsTop);
    var days = D.kpRange(DN.app.data, opts.from, opts.to - D.DAY);
    var barW = Math.max(1, W / Math.max(1, (opts.to - opts.from) / D.DAY) - 0.4);
    ribbonGeom[holder.id] = { W: W, from: opts.from, to: opts.to };

    var svg = '<svg width="' + W + '" height="' + H + '" aria-hidden="true">';
    // faint line at Kp 5 (the conventional "storm level" threshold on the Kp scale)
    svg += '<line class="ribbon__rule" x1="0" x2="' + W + '" y1="' + sy(5) + '" y2="' + sy(5) + '"/>';

    // highlighted 7-day window of the selected forecast (behind the bars)
    if (opts.selected) {
      var wx0 = sx(opts.selected.t0_ms), wx1 = sx(opts.selected.t0_ms + WINDOW_H * D.HOUR);
      svg += '<rect class="ribbon__window" x="' + wx0.toFixed(1) + '" y="0" width="' + Math.max(2, wx1 - wx0).toFixed(1) + '" height="' + (H - labelH) + '"/>';
    }

    var peak = null;
    days.forEach(function (d) {
      if (d.kp === null) return;
      if (!peak || d.kp > peak.kp) peak = d;
      var y = sy(d.kp);
      svg += '<rect class="' + kpClass(d.kp) + '" x="' + sx(d.t).toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + barW.toFixed(2) + '" height="' + Math.max(0, barsBottom - y).toFixed(1) + '"/>';
    });

    // one small tick per forecast epoch
    if (opts.cases) opts.cases.forEach(function (c) {
      svg += '<rect class="case-tick' + (c.regime === "storm" ? " case-tick--storm" : "") + '" x="' + (sx(c.t0_ms) - 0.75).toFixed(1) + '" y="' + (barsBottom + 3) + '" width="1.5" height="' + (c.regime === "storm" ? 8 : 5) + '"/>';
    });

    // month labels: every month if there is room, otherwise every 2nd, 3rd …
    var first = new Date(opts.from), months = [];
    for (var y0 = first.getUTCFullYear(), m0 = first.getUTCMonth() + 1; ; m0++) {
      var t = Date.UTC(y0, m0, 1);
      if (t > opts.to) break;
      months.push(t);
    }
    var every = Math.max(1, Math.ceil(months.length / Math.max(1, W / 64)));
    var lastLabelX = -Infinity;
    months.forEach(function (t, k) {
      var d = new Date(t), jan = d.getUTCMonth() === 0;
      svg += '<line class="ribbon__month" x1="' + sx(t).toFixed(1) + '" x2="' + sx(t).toFixed(1) + '" y1="' + (H - labelH) + '" y2="' + (H - labelH + (jan ? 6 : 3)) + '"/>';
      // label every Nth month, always label January (it carries the year), never crowd the previous label
      var x = sx(t), wanted = k % every === 0 || jan;
      if (wanted && x < W - 30 && x - lastLabelX >= (jan ? 34 : 58)) {
        lastLabelX = x + (jan ? 30 : 0);   // "Jan 2024" is a longer label, so reserve more room after it
        svg += '<text class="ribbon__label" x="' + (x + 3).toFixed(1) + '" y="' + (H - 3) + '">' + C.MONTHS[d.getUTCMonth()] + (jan ? " " + d.getUTCFullYear() : "") + "</text>";
      }
    });

    // name the single most disturbed day
    if (opts.annotatePeak && peak) {
      var px = sx(peak.t) + barW / 2, right = px > W - 170;
      svg += '<text class="ribbon__peak" x="' + (right ? px - 8 : px + 8).toFixed(1) + '" y="14" text-anchor="' + (right ? "end" : "start") + '">' +
        esc(C.dateLabel(peak.t)) + ", Kp " + peak.kp + "</text>";
    }

    // cursor at the selected epoch
    if (opts.selected) {
      var cx = sx(opts.selected.t0_ms);
      svg += '<line class="ribbon__cursor" x1="' + cx.toFixed(1) + '" x2="' + cx.toFixed(1) + '" y1="0" y2="' + (H - labelH) + '"/>' +
        '<circle class="ribbon__handle" cx="' + cx.toFixed(1) + '" cy="' + (H - labelH - 4) + '" r="5"/>';
    }
    holder.innerHTML = svg + "</svg>";
  }

  // Turn a pointer event on a ribbon into a time (ms).
  function ribbonTime(evt, holder) {
    var g = ribbonGeom[holder.id];
    if (!g) return NaN;
    return g.from + (C.pointerX(evt, holder) / g.W) * (g.to - g.from);
  }

  // Date range for the ribbons: the test split if the file names it, else whatever the cases cover.
  function ribbonRange(cases) {
    var data = DN.app.data, test = data.meta.splits.test;
    var from = test ? D.parseUTC(test[0]) : NaN, to = test ? D.parseUTC(test[1]) + D.DAY : NaN;
    var all = cases && cases.length ? cases : data.cases;
    if (all.length) {
      var lo = Infinity, hi = -Infinity;
      all.forEach(function (c) { lo = Math.min(lo, c.t0_ms); hi = Math.max(hi, c.t0_ms); });
      if (!isFinite(from) || lo < from) from = lo - 3 * D.DAY;
      if (!isFinite(to) || hi + WINDOW_H * D.HOUR > to) to = hi + (WINDOW_H + 48) * D.HOUR;
    }
    if (!isFinite(from) || !isFinite(to)) {   // no cases and no split dates: fall back to the space-weather record
      var ms = data.spaceweather.dates_ms.filter(isFinite);
      from = ms.length ? ms[0] : 0; to = ms.length ? ms[ms.length - 1] + D.DAY : D.DAY;
    }
    return { from: from, to: to };
  }

  function renderHeroRibbon() {
    var holder = document.getElementById("hero-ribbon");
    if (!holder) return;   // the current page layout has no hero ribbon
    var r = ribbonRange(null);
    drawRibbon(holder, { from: r.from, to: r.to, height: 180, annotatePeak: true });
    document.getElementById("hero-ribbon-caption").textContent =
      "Geomagnetic activity, " + C.dateLabel(r.from) + " to " + C.dateLabel(r.to - D.DAY);
  }

  // ---------------------------------------------------------------------
  // Selecting a forecast
  // ---------------------------------------------------------------------
  function select(satKey, idx) {
    var state = DN.state;
    state.sat = satKey;
    var n = casesFor(satKey).length;
    state.caseIdx = Math.max(0, Math.min(n - 1, idx));
    render();
  }
  function step(delta) { select(DN.state.sat, DN.state.caseIdx + delta); }
  function stepStorm(dir) {
    var j = D.findCase(currentCases(), DN.state.caseIdx, dir, function (c) { return c.regime === "storm"; });
    if (j >= 0) select(DN.state.sat, j);
  }
  function selectById(id) {
    var c = DN.app.data.cases.filter(function (x) { return x.id === id; })[0];
    if (!c) return;
    select(c.satellite, casesFor(c.satellite).indexOf(casesFor(c.satellite).filter(function (x) { return x.id === id; })[0]));
  }

  // ---------------------------------------------------------------------
  // Rendering
  // ---------------------------------------------------------------------
  function render() { U.keepFocus(draw); }
  function draw() {
    renderControls();
    renderScrubber();
    renderLegend();
    renderChart();
    renderWeather();
    renderReadout();
    document.getElementById("ex-caption").innerHTML =
      "Signed along-track error in kilometres. The shaded band is DragNet's prediction ± 1σ and ± 2σ after conformal adjustment; " +
      "a well-behaved forecast keeps the dark line inside it. Kp and F10.7 are daily values. " + DN.app.kindTag;
  }

  function renderControls() {
    var data = DN.app.data, state = DN.state;
    // satellites named in meta, plus any that only appear in the cases
    var keys = data.meta.satellites.map(function (s) { return s.key; });
    data.cases.forEach(function (c) { if (c.satellite && keys.indexOf(c.satellite) < 0) keys.push(c.satellite); });
    U.segmented(document.getElementById("ex-sat"), keys.map(function (k) {
      var s = U.satellite(data, k);
      return { value: k, label: s.name + (s.role === "heldout" ? " (held out)" : ""), title: s.norad_id ? "NORAD " + s.norad_id : "" };
    }), state.sat, function (k) {
      // keep roughly the same date when switching satellite
      var cur = currentCase();
      select(k, cur ? D.nearestCaseIndex(casesFor(k), cur.t0_ms) : 0);
    });

    var featured = data.cases.filter(function (c) { return c.featured; }).slice(0, 8);
    var cur = currentCase();
    var holder = document.getElementById("ex-featured");
    holder.innerHTML = featured.length ? featured.map(function (c) {
      var on = cur && cur.id === c.id;
      // Short label on the button (the bracketed data note is dropped); the full title is its tooltip
      // and is shown in the panel beside the chart once chosen.
      var full = c.title || C.dateLabel(c.t0_ms);
      var short = full.replace(/\s*\([^()]*simulated[^()]*\)\s*$/i, "") || full;
      return '<button type="button" class="chip' + (c.regime === "storm" ? " chip--storm" : "") + (on ? " is-on" : "") + '" aria-pressed="' + !!on + '" data-value="' + esc(c.id) + '" title="' + esc(full) + '">' +
        esc(short) + ' <span class="chip__sat">' + esc(U.satellite(data, c.satellite).name) + "</span></button>";
    }).join("") : '<span class="muted">No featured forecasts in this file.</span>';
    Array.prototype.forEach.call(holder.querySelectorAll("button"), function (b) {
      b.addEventListener("click", function () { selectById(b.getAttribute("data-value")); });
    });
    document.getElementById("ex-baselines").checked = state.caseBaselines;
  }

  function renderScrubber() {
    var cases = currentCases(), cur = currentCase(), state = DN.state;
    var holder = document.getElementById("ex-ribbon");
    var r = ribbonRange(cases);
    drawRibbon(holder, { from: r.from, to: r.to, height: 104, cases: cases, selected: cur });

    // slider semantics for screen readers
    holder.setAttribute("aria-valuemin", "1");
    holder.setAttribute("aria-valuemax", String(Math.max(1, cases.length)));
    holder.setAttribute("aria-valuenow", String(state.caseIdx + 1));
    holder.setAttribute("aria-valuetext", cur ? C.dateLabel(cur.t0_ms) + ", " + (cur.regime === "storm" ? "storm" : "quiet") : "no forecasts");

    document.getElementById("ex-where").innerHTML = cur
      ? "Forecast <strong>" + (state.caseIdx + 1) + "</strong> of " + cases.length + ", starting <strong>" + esc(C.dateLabel(cur.t0_ms)) + "</strong>"
      : "No forecasts for this satellite in the data file.";
    document.getElementById("ex-prev").disabled = !cur || state.caseIdx <= 0;
    document.getElementById("ex-next").disabled = !cur || state.caseIdx >= cases.length - 1;
    var isStorm = function (c) { return c.regime === "storm"; };
    document.getElementById("ex-prev-storm").disabled = D.findCase(cases, state.caseIdx, -1, isStorm) < 0;
    document.getElementById("ex-next-storm").disabled = D.findCase(cases, state.caseIdx, 1, isStorm) < 0;
  }

  function renderLegend() {
    var data = DN.app.data;
    var html =
      '<span class="legend__item"><span class="swatch m-sgp4" aria-hidden="true"></span>SGP4\'s actual error</span>' +
      '<span class="legend__item"><span class="swatch swatch--dash m-dragnet" aria-hidden="true"></span>DragNet\'s predicted error' +
      '<span class="swatch swatch--band1" aria-hidden="true"></span>± 1σ<span class="swatch swatch--band2" aria-hidden="true"></span>± 2σ</span>' +
      '<span class="legend__item"><span class="swatch m-dragnet" aria-hidden="true"></span>Left after DragNet\'s correction</span>';
    if (DN.state.caseBaselines) ["gbt", "mean"].forEach(function (k) {
      html += '<span class="legend__item"><span class="swatch swatch--thin m-' + k + '" aria-hidden="true"></span>Left after ' + esc(U.modelLabel(data, k).toLowerCase()) + "</span>";
    });
    document.getElementById("ex-legend").innerHTML = html;
  }

  // Horizons of the current case (or the file-wide list if the case lacks its own).
  function caseHorizons(c) {
    return c && Array.isArray(c.horizons_h) && c.horizons_h.length ? c.horizons_h : DN.app.data.meta.horizons_h;
  }
  // The horizon index being read out; defaults to the last one (7 days).
  function hoverIndex(series) {
    var i = DN.state.caseH;
    return i === null || i >= series.length ? series.length - 1 : i;
  }

  function renderChart() {
    var plot = document.getElementById("ex-chart"), c = currentCase();
    if (!c) { plot.innerHTML = '<p class="empty">Choose a satellite that has forecasts.</p>'; return; }
    var series = D.caseSeries(c, DN.app.data.meta.horizons_h);
    var W = plot.clientWidth || 640;
    var x0 = MARGIN.left, x1 = W - MARGIN.right, y0 = CHART_H - MARGIN.bottom, y1 = MARGIN.top;
    var sx = C.linear(0, WINDOW_H, x0, x1);
    var extras = DN.state.caseBaselines ? ["gbt", "mean"] : [];

    // vertical range: everything drawn, always including zero
    var lo = 0, hi = 0, any = false;
    function grow(v) { if (D.isNum(v)) { any = true; lo = Math.min(lo, v); hi = Math.max(hi, v); } }
    series.forEach(function (p) {
      grow(p.truth); grow(p.residual.dragnet);
      if (p.pred !== null) { grow(p.pred); if (p.sigma !== null) { grow(p.pred + 2 * p.sigma); grow(p.pred - 2 * p.sigma); } }
      extras.forEach(function (k) { grow(p.residual[k]); });
    });
    if (!any) { plot.innerHTML = '<p class="empty">This forecast has no usable values.</p>'; return; }
    var pad = (hi - lo || 1) * 0.08;
    lo -= pad; hi += pad;
    var sy = C.linear(lo, hi, y0, y1);
    function pts(get) { return series.map(function (p) { var v = get(p); return D.isNum(v) ? { x: sx(p.h), y: sy(v) } : null; }); }

    var svg = '<svg width="' + W + '" height="' + CHART_H + '" role="img" aria-label="SGP4 error, DragNet prediction and remaining error over seven days. Values are in the panel beside the chart.">';
    C.ticks(lo, hi, 6).forEach(function (t) {
      svg += '<line class="' + (t === 0 ? "zero" : "grid") + '" x1="' + x0 + '" x2="' + x1 + '" y1="' + sy(t) + '" y2="' + sy(t) + '"/>' +
        '<text class="tick" x="' + (x0 - 8) + '" y="' + (sy(t) + 4) + '" text-anchor="end">' + C.tickNum(t) + "</text>";
    });
    svg += '<text class="axis-title" x="' + x0 + '" y="' + (y1 - 12) + '" text-anchor="end">km</text>';
    for (var d = 0; d * 24 <= WINDOW_H; d++) {
      svg += '<text class="tick" x="' + sx(d * 24) + '" y="' + (y0 + 17) + '" text-anchor="middle">' + (d === 0 ? "epoch" : "+" + d + " d") + "</text>";
    }
    // uncertainty bands around the prediction
    [2, 1].forEach(function (k) {
      var band = series.map(function (p) {
        return p.pred !== null && p.sigma !== null ? { x: sx(p.h), y0: sy(p.pred - k * p.sigma), y1: sy(p.pred + k * p.sigma) } : null;
      });
      svg += '<path class="band band--' + k + '" d="' + C.bandPath(band) + '"/>';
    });
    extras.forEach(function (k) { svg += '<path class="line line--thin m-' + k + '" d="' + C.linePath(pts(function (p) { return p.residual[k]; })) + '"/>'; });
    svg += '<path class="line line--dash m-dragnet" d="' + C.linePath(pts(function (p) { return p.pred; })) + '"/>';
    svg += '<path class="line m-dragnet" d="' + C.linePath(pts(function (p) { return p.residual.dragnet; })) + '"/>';
    svg += '<path class="line m-sgp4" d="' + C.linePath(pts(function (p) { return p.truth; })) + '"/>';

    // guide + markers at the horizon being read out
    var i = hoverIndex(series), p = series[i];
    if (p) {
      svg += '<line class="guide" x1="' + sx(p.h) + '" x2="' + sx(p.h) + '" y1="' + y1 + '" y2="' + y0 + '"/>';
      [["m-dragnet dot--hollow", p.pred], ["m-dragnet", p.residual.dragnet], ["m-sgp4", p.truth]].forEach(function (m) {
        if (D.isNum(m[1])) svg += '<circle class="dot ' + m[0] + '" cx="' + sx(p.h) + '" cy="' + sy(m[1]).toFixed(1) + '" r="4.5"/>';
      });
    }
    // small dots on the truth line so the sampled horizons are visible
    pts(function (q) { return q.truth; }).forEach(function (q, k) { if (q && k !== i) svg += '<circle class="dot m-sgp4" cx="' + q.x.toFixed(1) + '" cy="' + q.y.toFixed(1) + '" r="2.5"/>'; });
    plot.innerHTML = svg + "</svg>";
  }

  // F10.7 range over the whole file, so the right-hand axis stays put while scrubbing.
  var f107Range = null;
  function getF107Range() {
    if (f107Range) return f107Range;
    var vals = DN.app.data.spaceweather.f107.filter(D.isNum);
    var lo = vals.length ? Math.min.apply(null, vals) : 60, hi = vals.length ? Math.max.apply(null, vals) : 300;
    f107Range = [Math.floor(lo / 20) * 20, Math.ceil(hi / 20) * 20];
    if (f107Range[0] === f107Range[1]) f107Range[1] += 20;
    return f107Range;
  }

  function renderWeather() {
    var plot = document.getElementById("ex-sw"), c = currentCase();
    if (!c) { plot.innerHTML = ""; return; }
    var days = D.swWindow(DN.app.data, c.t0_ms, WINDOW_H);
    if (!days.length) { plot.innerHTML = '<p class="empty">The space-weather record does not cover this week.</p>'; return; }
    var W = plot.clientWidth || 640;
    var x0 = MARGIN.left, x1 = W - MARGIN.right, y1 = 20, y0 = SW_H - 24;
    var sx = C.linear(0, WINDOW_H, x0, x1), sk = C.linear(0, 9, y0, y1);
    var fr = getF107Range(), sf = C.linear(fr[0], fr[1], y0, y1);

    var svg = '<svg width="' + W + '" height="' + SW_H + '" role="img" aria-label="Daily highest Kp as bars and F10.7 solar flux as a line for the same seven days.">';
    [0, 3, 6, 9].forEach(function (t) {
      svg += '<line class="grid" x1="' + x0 + '" x2="' + x1 + '" y1="' + sk(t) + '" y2="' + sk(t) + '"/>' +
        '<text class="tick" x="' + (x0 - 8) + '" y="' + (sk(t) + 4) + '" text-anchor="end">' + t + "</text>";
    });
    svg += '<text class="axis-title" x="' + x0 + '" y="10" text-anchor="end">Kp</text>' +
      '<text class="axis-title f107-text" x="' + (x1 + 6) + '" y="10">F10.7</text>';
    [fr[0], (fr[0] + fr[1]) / 2, fr[1]].forEach(function (t) {
      svg += '<text class="tick f107-text" x="' + (x1 + 6) + '" y="' + (sf(t) + 4) + '">' + Math.round(t) + "</text>";
    });
    var labelEvery = (x1 - x0) / 8 < 44 ? 2 : 1;
    days.forEach(function (d, k) {
      var bx = sx(d.x0) + 1.5, bw = Math.max(1, sx(d.x1) - sx(d.x0) - 3);
      if (d.kp !== null) {
        svg += '<rect class="' + kpClass(d.kp) + '" x="' + bx.toFixed(1) + '" y="' + sk(d.kp).toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + (y0 - sk(d.kp)).toFixed(1) + '"/>';
        if (bw > 22) svg += '<text class="bar-label" x="' + (bx + bw / 2).toFixed(1) + '" y="' + (sk(d.kp) - 4).toFixed(1) + '" text-anchor="middle">' + d.kp + "</text>";
      }
      if (k % labelEvery === 0 && d.x1 - d.x0 > 12) {
        var dt = new Date(D.parseUTC(d.date));
        svg += '<text class="tick" x="' + (bx + bw / 2).toFixed(1) + '" y="' + (y0 + 16) + '" text-anchor="middle">' + dt.getUTCDate() + " " + C.MONTHS[dt.getUTCMonth()] + "</text>";
      }
    });
    var fpts = days.map(function (d) { return d.f107 !== null ? { x: sx((d.x0 + d.x1) / 2), y: sf(d.f107) } : null; });
    svg += '<path class="line line--f107" d="' + C.linePath(fpts) + '"/>';
    fpts.forEach(function (q) { if (q) svg += '<circle class="dot dot--f107" cx="' + q.x.toFixed(1) + '" cy="' + q.y.toFixed(1) + '" r="2.8"/>'; });
    svg += '<line class="axis" x1="' + x0 + '" x2="' + x1 + '" y1="' + y0 + '" y2="' + y0 + '"/>';

    var series = D.caseSeries(c, DN.app.data.meta.horizons_h), p = series[hoverIndex(series)];
    if (p) svg += '<line class="guide" x1="' + sx(p.h) + '" x2="' + sx(p.h) + '" y1="' + y1 + '" y2="' + y0 + '"/>';
    plot.innerHTML = svg + "</svg>";
  }

  function renderReadout() {
    var el = document.getElementById("ex-readout"), c = currentCase(), data = DN.app.data;
    if (!c) { el.innerHTML = ""; return; }
    var sat = U.satellite(data, c.satellite);
    var series = D.caseSeries(c, data.meta.horizons_h), p = series[hoverIndex(series)];
    var sw = c.sw && typeof c.sw === "object" ? c.sw : {};
    function num(v, digits) { return D.isNum(v) ? v.toFixed(digits) : "–"; }

    var html = "<h3>" + esc(c.title || sat.name + ", " + C.dateLabel(c.t0_ms)) + "</h3>" +
      '<p class="readout__epoch">' + esc(sat.name) + ", epoch " + esc(C.dateLabel(c.t0_ms, true)) + "</p>" +
      '<p class="badges"><span class="badge ' + (c.regime === "storm" ? "badge--storm" : "badge--quiet") + '">' + (c.regime === "storm" ? "Storm week" : "Quiet week") + "</span>" +
      (c.split === "heldout" || sat.role === "heldout" ? '<span class="badge">Held-out satellite</span>' : "") +
      (c.ood ? '<span class="badge badge--ood">Low confidence</span>' : "") + "</p>";
    if (c.ood) html += '<p class="readout__ood">The space weather this week is outside the range DragNet was trained on, so treat this prediction as low-confidence.</p>';

    html += '<dl class="facts"><div><dt>Highest Kp</dt><dd>' + num(sw.kp_max, 1) + "</dd></div><div><dt>Highest daily Ap</dt><dd>" + num(sw.ap_max, 0) +
      "</dd></div><div><dt>Mean Ap</dt><dd>" + num(sw.ap_mean, 0) + "</dd></div><div><dt>Mean F10.7</dt><dd>" + num(sw.f107_mean, 0) + "</dd></div></dl>";

    if (p) {
      html += "<h4>At " + (p.h === 0 ? "epoch" : esc(C.horizonLabel(p.h))) + '</h4><dl class="values">' +
        '<div><dt><span class="swatch m-sgp4" aria-hidden="true"></span>SGP4\'s actual error</dt><dd>' + C.km(p.truth, true) + " km</dd></div>" +
        '<div><dt><span class="swatch swatch--dash m-dragnet" aria-hidden="true"></span>DragNet predicted</dt><dd>' + C.km(p.pred, true) + (p.sigma !== null ? " ± " + C.km(p.sigma) : "") + " km</dd></div>" +
        '<div><dt><span class="swatch m-dragnet" aria-hidden="true"></span>Left after correction</dt><dd>' + C.km(p.residual.dragnet, true) + " km</dd></div>";
      if (DN.state.caseBaselines) ["gbt", "mean"].forEach(function (k) {
        html += '<div><dt><span class="swatch swatch--thin m-' + k + '" aria-hidden="true"></span>Left after ' + esc(U.modelLabel(data, k).toLowerCase()) + "</dt><dd>" + C.km(p.residual[k], true) + " km</dd></div>";
      });
      html += "</dl>";
      if (p.z !== null) {
        var where = p.z <= 1 ? "inside the 1σ band" : p.z <= 2 ? "inside the 2σ band" : "outside the 2σ band";
        html += '<p class="readout__verdict' + (p.z > 2 ? " readout__verdict--miss" : "") + '">The true error landed ' + p.z.toFixed(1) + "σ from the prediction, " + where + ".</p>";
      }
      if (D.isNum(p.truth) && D.isNum(p.residual.dragnet)) {
        var before = Math.abs(p.truth), after = Math.abs(p.residual.dragnet);
        html += '<p class="readout__verdict">' + (after < before ? "The correction removed " + C.km(before - after) + " km of error here."
          : after > before ? "The correction made this one worse by " + C.km(after - before) + " km." : "The correction changed nothing here.") + "</p>";
      }
    }
    el.innerHTML = html;
  }

  // ---------------------------------------------------------------------
  // Events
  // ---------------------------------------------------------------------
  function init() {
    var state = DN.state, data = DN.app.data;

    // Start on a featured storm if there is one (the May 2024 storm when present), else the newest forecast.
    var start = data.cases.filter(function (c) { return c.featured && c.regime === "storm"; })[0] ||
      data.cases.filter(function (c) { return c.featured; })[0];
    if (start) { state.sat = start.satellite; state.caseIdx = casesFor(start.satellite).map(function (c) { return c.id; }).indexOf(start.id); }
    else {
      var firstWithCases = data.meta.satellites.filter(function (s) { return casesFor(s.key).length; })[0];
      state.sat = firstWithCases ? firstWithCases.key : (data.cases[0] ? data.cases[0].satellite : (data.meta.satellites[0] || {}).key || null);
      state.caseIdx = Math.max(0, casesFor(state.sat).length - 1);
    }

    // Scrubbing: press or drag on the ribbon to pick the nearest forecast epoch.
    var ribbon = document.getElementById("ex-ribbon"), dragging = false;
    function pick(evt) {
      var idx = D.nearestCaseIndex(currentCases(), ribbonTime(evt, ribbon));
      if (idx >= 0 && idx !== state.caseIdx) select(state.sat, idx);
    }
    ribbon.addEventListener("pointerdown", function (evt) { dragging = true; try { ribbon.setPointerCapture(evt.pointerId); } catch (e) {} pick(evt); });
    ribbon.addEventListener("pointermove", function (evt) { if (dragging) pick(evt); });
    ["pointerup", "pointercancel"].forEach(function (name) { ribbon.addEventListener(name, function () { dragging = false; }); });
    ribbon.addEventListener("keydown", function (evt) {
      var n = currentCases().length;
      var moves = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -10, PageUp: 10 };
      if (moves[evt.key]) { step(moves[evt.key]); evt.preventDefault(); }
      else if (evt.key === "Home") { select(state.sat, 0); evt.preventDefault(); }
      else if (evt.key === "End") { select(state.sat, n - 1); evt.preventDefault(); }
    });

    document.getElementById("ex-prev").addEventListener("click", function () { step(-1); });
    document.getElementById("ex-next").addEventListener("click", function () { step(1); });
    document.getElementById("ex-prev-storm").addEventListener("click", function () { stepStorm(-1); });
    document.getElementById("ex-next-storm").addEventListener("click", function () { stepStorm(1); });
    document.getElementById("ex-baselines").addEventListener("change", function (evt) { state.caseBaselines = evt.target.checked; render(); });

    // Reading values off the case chart: hover, or arrow keys when the chart has focus.
    var chart = document.getElementById("ex-chart"), swPlot = document.getElementById("ex-sw");
    function hover(evt, el) {
      var c = currentCase();
      if (!c) return;
      var width = el.clientWidth - MARGIN.left - MARGIN.right;
      var idx = C.nearestIndex(caseHorizons(c), ((C.pointerX(evt, el) - MARGIN.left) / width) * WINDOW_H);
      if (idx !== state.caseH) { state.caseH = idx; renderChart(); renderWeather(); renderReadout(); }
    }
    chart.addEventListener("pointermove", function (evt) { hover(evt, chart); });
    swPlot.addEventListener("pointermove", function (evt) { hover(evt, swPlot); });
    chart.addEventListener("keydown", function (evt) {
      var c = currentCase();
      if (!c || (evt.key !== "ArrowLeft" && evt.key !== "ArrowRight")) return;
      var n = caseHorizons(c).length, i = state.caseH === null ? n - 1 : state.caseH;
      state.caseH = Math.max(0, Math.min(n - 1, i + (evt.key === "ArrowRight" ? 1 : -1)));
      renderChart(); renderWeather(); renderReadout();
      evt.preventDefault();
    });

    // Hero ribbon: choose a day, land on the nearest forecast in the explorer.
    var hero = document.getElementById("hero-ribbon");
    if (hero) {
      hero.addEventListener("click", function (evt) {
        var idx = D.nearestCaseIndex(currentCases(), ribbonTime(evt, hero));
        if (idx < 0) return;
        select(state.sat, idx);
        var smooth = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        document.getElementById("explorer").scrollIntoView({ behavior: smooth ? "smooth" : "auto", block: "start" });
      });
      C.onResize(hero, renderHeroRibbon);
    }

    C.onResize(document.getElementById("ex-ribbon"), function () { renderScrubber(); renderChart(); renderWeather(); });
  }

  DN.explorer = { init: init, render: render, renderHeroRibbon: renderHeroRibbon };
})();
