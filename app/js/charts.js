// charts.js — the small set of drawing helpers every chart shares.
// Charts are plain SVG built as strings: each render function computes pixel
// positions with a scale, then writes <path>, <line>, <text> markup.

(function () {
  "use strict";
  var isNum = DN.data.isNum;

  // ---- text helpers --------------------------------------------------------

  // Escape text that comes from the data file before putting it in HTML/SVG.
  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (ch) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch];
    });
  }

  // Kilometres with sensible precision: 0.42, 3.4, 27, 412
  function km(v, signed) {
    if (!isNum(v)) return "–";
    var a = Math.abs(v);
    var s = a < 1 ? a.toFixed(2) : a < 10 ? a.toFixed(1) : a.toFixed(0);
    var sign = v < 0 ? "−" : signed && v > 0 ? "+" : "";
    return sign + s;
  }

  // Axis tick label: the plain number, with a proper minus sign (0, 5, 0.1, −20)
  function tickNum(v) { return String(Number(v.toPrecision(6))).replace("-", "−"); }

  function pct(fraction) { return isNum(fraction) ? (fraction * 100).toFixed(0) + "%" : "–"; }

  // "6 h", "1 day", "5 days"
  function horizonLabel(h) {
    if (!isNum(h)) return "";
    if (h < 24) return h + " h";
    var d = h / 24, txt = d % 1 === 0 ? String(d) : d.toFixed(1);
    return txt + (d === 1 ? " day" : " days");
  }

  var MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  // "10 May 2024" (UTC)
  function dateLabel(ms, withTime) {
    if (!isFinite(ms)) return "unknown date";
    var d = new Date(ms);
    var s = d.getUTCDate() + " " + MONTHS[d.getUTCMonth()] + " " + d.getUTCFullYear();
    if (withTime) s += ", " + String(d.getUTCHours()).padStart(2, "0") + ":" + String(d.getUTCMinutes()).padStart(2, "0") + " UTC";
    return s;
  }

  // ---- scales --------------------------------------------------------------

  // Returns a function mapping a data value to a pixel position.
  function linear(d0, d1, r0, r1) {
    var span = d1 - d0 || 1;
    return function (v) { return r0 + ((v - d0) / span) * (r1 - r0); };
  }
  function log(d0, d1, r0, r1) {
    var l0 = Math.log10(d0), span = Math.log10(d1) - l0 || 1;
    return function (v) { return r0 + ((Math.log10(Math.max(v, d0)) - l0) / span) * (r1 - r0); };
  }

  // "Nice" round tick values covering [min, max], about `count` of them.
  function ticks(min, max, count) {
    if (!(max > min)) return [min];
    var rawStep = (max - min) / Math.max(1, count);
    var mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    var norm = rawStep / mag;
    var step = (norm < 1.5 ? 1 : norm < 3.5 ? 2 : norm < 7.5 ? 5 : 10) * mag;
    var out = [];
    for (var v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : Number(v.toPrecision(12)));
    return out;
  }
  // Round a maximum up to the next nice tick so the top gridline sits above the data.
  function niceMax(max, count) {
    if (!(max > 0)) return 1;
    var t = ticks(0, max, count), step = t.length > 1 ? t[1] - t[0] : max;
    return Math.ceil(max / step - 1e-9) * step;
  }
  // Tick values for a log axis: 0.1, 1, 10, 100 …
  function logTicks(min, max) {
    var out = [];
    for (var e = Math.floor(Math.log10(min)); e <= Math.ceil(Math.log10(max)); e++) {
      var v = Math.pow(10, e);
      if (v >= min * 0.999 && v <= max * 1.001) out.push(v);
    }
    return out;
  }

  // ---- shapes --------------------------------------------------------------

  // SVG path through points [{x, y}], lifting the pen wherever y is null
  // (that is how gaps in the data show up as gaps in the line).
  function linePath(points) {
    var d = "", penDown = false;
    points.forEach(function (p) {
      if (!p || !isNum(p.x) || !isNum(p.y)) { penDown = false; return; }
      d += (penDown ? "L" : "M") + p.x.toFixed(1) + " " + p.y.toFixed(1);
      penDown = true;
    });
    return d;
  }

  // Closed band between an upper and a lower line; points with nulls are dropped.
  function bandPath(points) {   // [{x, y0, y1}]
    var ok = points.filter(function (p) { return p && isNum(p.x) && isNum(p.y0) && isNum(p.y1); });
    if (ok.length < 2) return "";
    var top = ok.map(function (p) { return p.x.toFixed(1) + " " + p.y1.toFixed(1); });
    var bottom = ok.slice().reverse().map(function (p) { return p.x.toFixed(1) + " " + p.y0.toFixed(1); });
    return "M" + top.join("L") + "L" + bottom.join("L") + "Z";
  }

  // Index of the value in `values` closest to v.
  function nearestIndex(values, v) {
    var best = 0, dist = Infinity;
    values.forEach(function (x, i) { var d = Math.abs(x - v); if (d < dist) { dist = d; best = i; } });
    return best;
  }

  // Mouse/touch x position inside an element, in that element's pixels.
  function pointerX(evt, el) { return evt.clientX - el.getBoundingClientRect().left; }

  // Re-run `fn` when an element changes width (charts are drawn in real pixels).
  function onResize(el, fn) {
    var last = 0;
    if (typeof ResizeObserver === "undefined") { window.addEventListener("resize", fn); return; }
    new ResizeObserver(function () {
      var w = el.clientWidth;
      if (Math.abs(w - last) > 1) { last = w; fn(); }
    }).observe(el);
  }

  DN.charts = {
    esc: esc, km: km, tickNum: tickNum, pct: pct, horizonLabel: horizonLabel, dateLabel: dateLabel, MONTHS: MONTHS,
    linear: linear, log: log, ticks: ticks, niceMax: niceMax, logTicks: logTicks,
    linePath: linePath, bandPath: bandPath, nearestIndex: nearestIndex, pointerX: pointerX, onResize: onResize,
  };
})();
