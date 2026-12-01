// calibration.js — section 2: how often the truth falls inside DragNet's
// predicted 1-sigma and 2-sigma bands, by horizon, quiet vs storm,
// before and after the conformal adjustment.

(function () {
  "use strict";
  var D = DN.data, C = DN.charts, U = DN.ui, esc = C.esc;

  var REGIMES = ["quiet", "storm"];
  var BANDS = [
    { key: "1", label: "1σ band", target: 0.683 },
    { key: "2", label: "2σ band", target: 0.954 },
  ];
  var HEIGHT = 260;
  var MARGIN = { top: 12, right: 14, bottom: 34, left: 46 };

  function currentSplit(data) {
    var have = D.availableSplits(data, "coverage");
    return have.indexOf(DN.state.split) >= 0 ? DN.state.split : have[0] || null;
  }

  function render() {
    var data = DN.app.data, state = DN.state;
    var split = currentSplit(data);
    var horizons = data.meta.horizons_h;

    U.segmented(document.getElementById("cal-split"),
      D.availableSplits(data, "coverage").map(function (s) { return { value: s, label: U.SPLIT_LABEL[s] || s }; }),
      split, function (v) { state.split = v; DN.rerender(); });
    U.segmented(document.getElementById("cal-mode"), [
      { value: "both", label: "Before and after" }, { value: "raw", label: "Before" }, { value: "adj", label: "After" },
    ], state.calMode, function (v) { state.calMode = v; DN.rerender(); });

    var series = {};
    REGIMES.forEach(function (r) { series[r] = split ? D.coverageSeries(data, split, r) : []; });
    var showRaw = state.calMode !== "adj", showAdj = state.calMode !== "raw";

    // ---- legend ----
    document.getElementById("cal-legend").innerHTML =
      '<span class="legend__item"><span class="swatch r-quiet" aria-hidden="true"></span>Quiet periods</span>' +
      '<span class="legend__item"><span class="swatch r-storm" aria-hidden="true"></span>Storm periods</span>' +
      '<span class="legend__key">' +
      (showAdj ? '<svg width="30" height="8" aria-hidden="true"><line x1="0" y1="4" x2="30" y2="4" class="key-line"/></svg>after adjustment' : "") +
      (showRaw ? '<svg width="30" height="8" aria-hidden="true"><line x1="0" y1="4" x2="30" y2="4" class="key-line key-line--dash"/></svg>before adjustment' : "") +
      '<svg width="12" height="14" aria-hidden="true"><line x1="6" y1="1" x2="6" y2="13" class="key-line key-line--thin"/></svg>95% range from sample size</span>';

    // ---- panels ----
    var holder = document.getElementById("cal-panels");
    if (!holder.querySelector(".panel")) {
      holder.innerHTML = BANDS.map(function (b) {
        return '<div class="panel"><div class="panel__head"><h3>' + b.label + '</h3><span class="n-badge">target ' +
          (b.target * 100).toFixed(1) + '%</span></div><div class="panel__plot" data-band="' + b.key + '"></div></div>';
      }).join("");
    }

    BANDS.forEach(function (band) {
      var plot = holder.querySelector('[data-band="' + band.key + '"]');
      var W = plot.clientWidth || 480;
      var x0 = MARGIN.left, x1 = W - MARGIN.right, y0 = HEIGHT - MARGIN.bottom, y1 = MARGIN.top;
      var maxH = horizons.length ? horizons[horizons.length - 1] : 168;
      var sx = C.linear(0, maxH || 1, x0, x1);

      // Lowest value to show (including whiskers), rounded down to a multiple of 10%.
      var lowest = band.target, any = false;
      REGIMES.forEach(function (r) {
        series[r].forEach(function (p) {
          if (!p) return;
          [showRaw ? p["raw" + band.key] : null, showAdj ? p["adj" + band.key] : null].forEach(function (v) {
            if (!D.isNum(v)) return;
            any = true;
            var w = D.wilsonInterval(v, p.n);
            lowest = Math.min(lowest, w ? w[0] : v);
          });
        });
      });
      if (!any) { plot.innerHTML = '<p class="empty">No coverage results in this split.</p>'; return; }
      var yMin = Math.max(0, Math.floor(lowest * 10 - 0.5) / 10);
      var sy = C.linear(yMin, 1, y0, y1);

      var svg = '<svg width="' + W + '" height="' + HEIGHT + '" role="img" aria-label="Share of forecasts whose true error fell inside the ' +
        band.label + ", by horizon. Exact values are in the table below.\">";
      C.ticks(yMin, 1, 5).forEach(function (t) {
        svg += '<line class="grid" x1="' + x0 + '" x2="' + x1 + '" y1="' + sy(t) + '" y2="' + sy(t) + '"/>' +
          '<text class="tick" x="' + (x0 - 8) + '" y="' + (sy(t) + 4) + '" text-anchor="end">' + Math.round(t * 100) + "%</text>";
      });
      for (var d = 0; d * 24 <= maxH; d++) {
        svg += '<line class="axis" x1="' + sx(d * 24) + '" x2="' + sx(d * 24) + '" y1="' + y0 + '" y2="' + (y0 + 5) + '"/>' +
          '<text class="tick" x="' + sx(d * 24) + '" y="' + (y0 + 18) + '" text-anchor="middle">' + d + "</text>";
      }
      svg += '<line class="axis" x1="' + x0 + '" x2="' + x1 + '" y1="' + y0 + '" y2="' + y0 + '"/>' +
        '<text class="axis-title" x="' + x1 + '" y="' + (HEIGHT - 2) + '" text-anchor="end">prediction horizon, days</text>';
      // target line
      svg += '<line class="target" x1="' + x0 + '" x2="' + x1 + '" y1="' + sy(band.target) + '" y2="' + sy(band.target) + '"/>';
      var hSel = horizons[state.hIdx];
      if (D.isNum(hSel)) svg += '<line class="guide" x1="' + sx(hSel) + '" x2="' + sx(hSel) + '" y1="' + y1 + '" y2="' + y0 + '"/>';

      REGIMES.forEach(function (r, ri) {
        var nudge = ri === 0 ? -3 : 3;   // shift the two regimes sideways a little so whiskers do not overlap
        [["raw", showRaw], ["adj", showAdj]].forEach(function (kind) {
          if (!kind[1]) return;
          var field = kind[0] + band.key, isRaw = kind[0] === "raw";
          var xy = series[r].map(function (p) { return p && D.isNum(p[field]) ? { x: sx(p.h) + nudge, y: sy(p[field]), p: p } : null; });
          // whiskers only on the "main" series: adjusted when shown, otherwise raw
          if (!isRaw || !showAdj) xy.forEach(function (q) {
            var w = q && D.wilsonInterval(q.p[field], q.p.n);
            if (w) svg += '<line class="whisker r-' + r + '" x1="' + q.x.toFixed(1) + '" x2="' + q.x.toFixed(1) + '" y1="' + sy(w[0]).toFixed(1) + '" y2="' + sy(w[1]).toFixed(1) + '"/>';
          });
          svg += '<path class="line r-' + r + (isRaw ? " line--dash" : "") + '" d="' + C.linePath(xy) + '"/>';
          xy.forEach(function (q, i) {
            if (q) svg += '<circle class="dot r-' + r + (isRaw ? " dot--hollow" : "") + '" cx="' + q.x.toFixed(1) + '" cy="' + q.y.toFixed(1) + '" r="' + (i === state.hIdx ? 4.5 : 2.8) + '"/>';
          });
        });
      });
      plot.innerHTML = svg + "</svg>";
    });

    // ---- table at the selected horizon ----
    var i = state.hIdx;
    var html = '<table><caption>Coverage at ' + esc(C.horizonLabel(horizons[i])) + ". Targets: 68.3% for 1σ, 95.4% for 2σ.</caption><thead><tr>" +
      '<th rowspan="2" scope="col">Periods</th><th rowspan="2" scope="col" class="num">n</th><th colspan="2" scope="colgroup">Inside 1σ</th><th colspan="2" scope="colgroup">Inside 2σ</th></tr>' +
      '<tr><th scope="col" class="num">before</th><th scope="col" class="num">after</th><th scope="col" class="num">before</th><th scope="col" class="num">after</th></tr></thead><tbody>';
    REGIMES.forEach(function (r) {
      var p = series[r][i] || {};
      html += '<tr><th scope="row"><span class="swatch r-' + r + '" aria-hidden="true"></span>' + U.REGIME_LABEL[r] + '</th><td class="num">' +
        (p.n != null ? p.n : "–") + '</td><td class="num">' + C.pct(p.raw1) + '</td><td class="num">' + C.pct(p.adj1) +
        '</td><td class="num">' + C.pct(p.raw2) + '</td><td class="num">' + C.pct(p.adj2) + "</td></tr>";
    });
    document.getElementById("cal-table").innerHTML = html + "</tbody></table>";

    document.getElementById("cal-caption").innerHTML =
      "The conformal adjustment rescales the predicted σ using the validation block only. Whiskers show how far a coverage " +
      "figure could move by chance at that sample size (95% Wilson interval), which is why storm points carry long ones. " + DN.app.kindTag;
  }

  function init() {
    var holder = document.getElementById("cal-panels");
    holder.addEventListener("pointermove", function (evt) {
      var plot = evt.target.closest && evt.target.closest(".panel__plot");
      if (!plot) return;
      var horizons = DN.app.data.meta.horizons_h;
      var maxH = horizons[horizons.length - 1] || 1;
      var width = plot.clientWidth - MARGIN.left - MARGIN.right;
      var idx = C.nearestIndex(horizons, ((C.pointerX(evt, plot) - MARGIN.left) / width) * maxH);
      if (idx !== DN.state.hIdx) { DN.state.hIdx = idx; DN.rerender(); }
    });
    C.onResize(holder, render);
  }

  DN.calibration = { init: init, render: render };
})();
