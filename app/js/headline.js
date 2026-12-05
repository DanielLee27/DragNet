// headline.js — section 1: along-track error vs prediction horizon.
// Two panels (quiet, storm), one line pair per model: solid = median,
// dashed = 90th percentile. SGP4 alone is always drawn.

(function () {
  "use strict";
  var D = DN.data, C = DN.charts, U = DN.ui, esc = C.esc;

  var REGIMES = ["quiet", "storm"];
  var HEIGHT = 300;
  var MARGIN = { top: 26, right: 14, bottom: 34, left: 46 };
  var plotWidth = 0;   // remembered from the last draw, used to turn a mouse position into a horizon

  // Which models are drawn right now: SGP4 and DragNet always, baselines when ticked.
  function visibleModels() {
    return U.MODEL_ORDER.filter(function (key) {
      return key === "sgp4" || key === "dragnet" || DN.state.baselines[key];
    });
  }

  // The split this section shows: the shared choice if the summary table has it, else the first one it does have.
  function currentSplit(data) {
    var have = D.availableSplits(data, "summary");
    return have.indexOf(DN.state.split) >= 0 ? DN.state.split : have[0] || null;
  }

  function render() {
    var data = DN.app.data, state = DN.state;
    var split = currentSplit(data);
    var horizons = data.meta.horizons_h;
    var models = visibleModels();

    // ---- controls ----
    U.segmented(document.getElementById("hl-split"),
      D.availableSplits(data, "summary").map(function (s) { return { value: s, label: U.SPLIT_LABEL[s] || s }; }),
      split, function (v) { state.split = v; DN.rerender(); });
    U.segmented(document.getElementById("hl-scale"), [
      { value: "panel", label: "Fit each panel", title: "Each panel gets its own vertical scale" },
      { value: "shared", label: "Same for both", title: "Quiet and storm share one vertical scale" },
      { value: "log", label: "Logarithmic", title: "Shared logarithmic scale" },
    ], state.scale, function (v) { state.scale = v; DN.rerender(); });
    U.segmented(document.getElementById("hl-horizon"),
      horizons.map(function (h, i) { return { value: String(i), label: C.horizonLabel(h) }; }),
      String(state.hIdx), function (v) { state.hIdx = Number(v); DN.rerender(); });

    // ---- collect the series: series[regime][model] = [{h, n, median, p90} | null, …] ----
    var series = {};
    REGIMES.forEach(function (regime) {
      series[regime] = {};
      models.forEach(function (m) { series[regime][m] = split ? D.summarySeries(data, split, regime, m) : []; });
    });

    renderLegend(data);
    renderPanels(data, series, models, horizons);
    renderFinding(data, series, horizons, split);
    renderTable(data, series, models, horizons);

    // The exact storm definition is listed under Method; here it is said plainly.
    document.getElementById("hl-caption").innerHTML =
      "Absolute along-track error, in kilometres. A storm period is a forecast during which Kp reached 5 or more; " +
      "quiet is everything else. Point at a chart to read another forecast length. " + DN.app.kindTag;
  }

  // Legend. The two baselines are checkboxes; SGP4 and DragNet cannot be hidden.
  function renderLegend(data) {
    var html = U.MODEL_ORDER.map(function (key) {
      var swatch = '<span class="swatch m-' + key + '" aria-hidden="true"></span>';
      if (key === "sgp4" || key === "dragnet") return '<span class="legend__item">' + swatch + esc(U.modelLabel(data, key)) + "</span>";
      return '<label class="legend__item legend__item--toggle">' +
        '<input type="checkbox" data-value="' + key + '"' + (DN.state.baselines[key] ? " checked" : "") + ">" +
        swatch + esc(U.modelLabel(data, key)) + "</label>";
    }).join("");
    html += '<span class="legend__key"><svg width="30" height="8" aria-hidden="true"><line x1="0" y1="4" x2="30" y2="4" class="key-line"/></svg>median' +
      '<svg width="30" height="8" aria-hidden="true"><line x1="0" y1="4" x2="30" y2="4" class="key-line key-line--dash"/></svg>90th percentile</span>';
    var holder = document.getElementById("hl-legend");
    holder.innerHTML = html;
    Array.prototype.forEach.call(holder.querySelectorAll("input"), function (box) {
      box.addEventListener("change", function () {
        DN.state.baselines[box.getAttribute("data-value")] = box.checked;
        DN.rerender();
      });
    });
  }

  // Largest and smallest plotted value in one regime (medians and p90s of the visible models).
  function extent(seriesForRegime) {
    var lo = Infinity, hi = 0;
    Object.keys(seriesForRegime).forEach(function (m) {
      seriesForRegime[m].forEach(function (p) {
        if (!p) return;
        [p.median, p.p90].forEach(function (v) { if (D.isNum(v)) { hi = Math.max(hi, v); if (v > 0) lo = Math.min(lo, v); } });
      });
    });
    return { lo: lo, hi: hi };
  }

  function renderPanels(data, series, models, horizons) {
    var holder = document.getElementById("hl-panels");
    var state = DN.state;
    // Build the two panel shells once; afterwards only their contents change.
    if (!holder.querySelector(".panel")) {
      holder.innerHTML = REGIMES.map(function (r) {
        return '<div class="panel panel--' + r + '"><div class="panel__head"></div><div class="panel__plot" data-regime="' + r + '"></div></div>';
      }).join("");
    }
    // Range covering both panels, for the shared and logarithmic scales.
    var quietExt = extent(series.quiet), stormExt = extent(series.storm);
    var both = { lo: Math.min(quietExt.lo, stormExt.lo), hi: Math.max(quietExt.hi, stormExt.hi) };

    REGIMES.forEach(function (regime) {
      var panel = holder.querySelector(".panel--" + regime);
      var plot = panel.querySelector(".panel__plot");
      var sgp4AtH = series[regime].sgp4[state.hIdx];
      var n = sgp4AtH && sgp4AtH.n;
      panel.querySelector(".panel__head").innerHTML =
        '<h3>' + U.REGIME_LABEL[regime] + '</h3><span class="n-badge' + (regime === "storm" ? " n-badge--storm" : "") + '">' +
        (n == null ? "no forecasts" : "n = " + n + " forecast" + (n === 1 ? "" : "s")) + "</span>";

      var W = plot.clientWidth || 480;
      var x0 = MARGIN.left, x1 = W - MARGIN.right, y0 = HEIGHT - MARGIN.bottom, y1 = MARGIN.top;
      plotWidth = x1 - x0;
      var maxH = horizons.length ? horizons[horizons.length - 1] : 168;
      var sx = C.linear(0, maxH || 1, x0, x1);

      // Vertical scale, depending on the chosen mode.
      var own = extent(series[regime]);
      var ext = state.scale === "panel" ? own : both;
      var sy, yTicks;
      if (!(ext.hi > 0)) {
        plot.innerHTML = '<p class="empty">No ' + regime + " results in this split.</p>";
        return;
      }
      if (state.scale === "log") {
        var lo = Math.pow(10, Math.floor(Math.log10(Math.max(ext.lo, 1e-3)))), hi = Math.pow(10, Math.ceil(Math.log10(ext.hi)));
        sy = C.log(lo, hi, y0, y1); yTicks = C.logTicks(lo, hi);
      } else {
        var top = C.niceMax(ext.hi, 5);
        sy = C.linear(0, top, y0, y1); yTicks = C.ticks(0, top, 5);
      }

      var svg = '<svg width="' + W + '" height="' + HEIGHT + '" role="img" aria-label="' + esc(U.REGIME_LABEL[regime]) +
        ': along-track error against prediction horizon. Exact values are in the table below.">';
      // gridlines + y labels
      yTicks.forEach(function (t) {
        var y = sy(t);
        svg += '<line class="grid" x1="' + x0 + '" x2="' + x1 + '" y1="' + y + '" y2="' + y + '"/>' +
          '<text class="tick" x="' + (x0 - 8) + '" y="' + (y + 4) + '" text-anchor="end">' + C.tickNum(t) + "</text>";
      });
      svg += '<text class="axis-title" x="' + x0 + '" y="' + (y1 - 12) + '" text-anchor="end">km</text>';
      // x axis: one tick per day
      for (var d = 0; d * 24 <= maxH; d++) {
        svg += '<line class="axis" x1="' + sx(d * 24) + '" x2="' + sx(d * 24) + '" y1="' + y0 + '" y2="' + (y0 + 5) + '"/>' +
          '<text class="tick" x="' + sx(d * 24) + '" y="' + (y0 + 18) + '" text-anchor="middle">' + d + "</text>";
      }
      svg += '<line class="axis" x1="' + x0 + '" x2="' + x1 + '" y1="' + y0 + '" y2="' + y0 + '"/>' +
        '<text class="axis-title" x="' + x1 + '" y="' + (HEIGHT - 2) + '" text-anchor="end">prediction horizon, days</text>';

      // guide line at the selected horizon
      var hSel = horizons[state.hIdx];
      if (D.isNum(hSel)) svg += '<line class="guide" x1="' + sx(hSel) + '" x2="' + sx(hSel) + '" y1="' + y1 + '" y2="' + y0 + '"/>';

      // the lines: baselines first so SGP4 and DragNet sit on top
      models.forEach(function (m) {
        var pts = series[regime][m];
        ["p90", "median"].forEach(function (stat) {
          var xy = pts.map(function (p) { return p && D.isNum(p[stat]) ? { x: sx(p.h), y: sy(p[stat]) } : null; });
          svg += '<path class="line m-' + m + (stat === "p90" ? " line--dash" : "") + '" d="' + C.linePath(xy) + '"/>';
          xy.forEach(function (q, i) {
            if (!q) return;
            var sel = i === state.hIdx;
            if (stat === "median" || sel) svg += '<circle class="dot m-' + m + (stat === "p90" ? " dot--hollow" : "") + '" cx="' + q.x.toFixed(1) + '" cy="' + q.y.toFixed(1) + '" r="' + (sel ? 4.5 : 2.5) + '"/>';
          });
        });
      });
      plot.innerHTML = svg + "</svg>";
    });
  }

  // One plain sentence stating the result at the selected horizon, computed from the table.
  function renderFinding(data, series, horizons, split) {
    var i = DN.state.hIdx, parts = [];
    REGIMES.forEach(function (regime) {
      var a = series[regime].sgp4[i], b = series[regime].dragnet[i];
      if (!a || !b || !D.isNum(a.median) || !D.isNum(b.median)) return;
      var change = D.percentChange(a.median, b.median);
      var verdict = change === null ? "" : Math.abs(change) < 0.5 ? ", no change" :
        ", " + Math.abs(change).toFixed(0) + "% " + (change < 0 ? "lower" : "higher");
      parts.push((regime === "quiet" ? "in quiet periods" : "in storms") + " the median error goes from <strong>" + C.km(a.median) +
        " km</strong> with SGP4 alone to <strong>" + C.km(b.median) + " km</strong> with DragNet" + verdict +
        // flag small samples only when they really are small
        (regime === "storm" && a.n != null && a.n < 100 ? " (only " + a.n + " forecast" + (a.n === 1 ? "" : "s") + ")" : ""));
    });
    var el = document.getElementById("hl-finding");
    if (!parts.length) { el.textContent = split ? "No results at this horizon." : "The data file has no summary table."; return; }
    var text = "At " + C.horizonLabel(horizons[i]) + ", " + parts.join("; ") + ".";
    el.innerHTML = text;
  }

  // Exact numbers at the selected horizon, for every visible model.
  function renderTable(data, series, models, horizons) {
    var i = DN.state.hIdx;
    function cell(regime, m, stat) {
      var p = series[regime][m][i], base = series[regime].sgp4[i];
      if (!p || !D.isNum(p[stat])) return '<td class="num">–</td>';
      var change = m === "sgp4" || !base ? null : D.percentChange(base[stat], p[stat]);
      var note = change === null ? "" : ' <span class="delta ' + (change <= 0 ? "delta--down" : "delta--up") + '">' +
        (change <= 0 ? "−" : "+") + Math.abs(change).toFixed(0) + "%</span>";
      return '<td class="num">' + C.km(p[stat]) + note + "</td>";
    }
    function nOf(regime) { var p = series[regime].sgp4[i]; return p && p.n != null ? p.n : "–"; }
    var html = '<table><caption>Error at ' + esc(C.horizonLabel(horizons[i])) + ", km. Percentages compare with SGP4 alone.</caption>" +
      '<thead><tr><th rowspan="2" scope="col">Model</th><th colspan="2" scope="colgroup">Quiet, n = ' + nOf("quiet") +
      '</th><th colspan="2" scope="colgroup" class="th-storm">Storm, n = ' + nOf("storm") + "</th></tr>" +
      '<tr><th scope="col" class="num">median</th><th scope="col" class="num">90th pct</th><th scope="col" class="num th-storm">median</th><th scope="col" class="num th-storm">90th pct</th></tr></thead><tbody>';
    models.forEach(function (m) {
      html += '<tr><th scope="row"><span class="swatch m-' + m + '" aria-hidden="true"></span>' + esc(U.modelLabel(data, m)) + "</th>" +
        cell("quiet", m, "median") + cell("quiet", m, "p90") + cell("storm", m, "median") + cell("storm", m, "p90") + "</tr>";
    });
    document.getElementById("hl-table").innerHTML = html + "</tbody></table>";
  }

  // Hovering a panel selects the nearest horizon (the buttons do the same for keyboard users).
  function init() {
    var holder = document.getElementById("hl-panels");
    holder.addEventListener("pointermove", function (evt) {
      var plot = evt.target.closest && evt.target.closest(".panel__plot");
      if (!plot || !plotWidth) return;
      var horizons = DN.app.data.meta.horizons_h;
      var maxH = horizons[horizons.length - 1] || 1;
      var hours = ((C.pointerX(evt, plot) - MARGIN.left) / plotWidth) * maxH;
      var idx = C.nearestIndex(horizons, hours);
      if (idx !== DN.state.hIdx) { DN.state.hIdx = idx; DN.rerender(); }
    });
    C.onResize(holder, render);
  }

  DN.headline = { init: init, render: render };
})();
