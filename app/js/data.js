// data.js — pure data-shaping functions. No DOM in this file, so the same code
// runs in the browser (as window.DN.data) and in Node (see dev/smoke.js).
//
// Every function is defensive: the export may contain nulls, missing optional
// fields or empty groups, and none of that should throw.

(function (root) {
  "use strict";

  var HOUR = 3600000, DAY = 86400000;

  // ---- small helpers -------------------------------------------------------

  // True for real, finite numbers only (null, undefined, NaN, strings -> false).
  function isNum(v) { return typeof v === "number" && isFinite(v); }

  function arr(v) { return Array.isArray(v) ? v : []; }

  // Parse an ISO time as UTC. "2024-05-10T00:00:00" (no zone) is read as UTC
  // too, because browsers would otherwise treat it as local time.
  function parseUTC(iso) {
    if (typeof iso !== "string") return NaN;
    var s = iso.trim();
    if (/^\d{4}-\d{2}-\d{2}$/.test(s)) s += "T00:00:00Z";
    else if (!/(Z|[+-]\d{2}:?\d{2})$/.test(s)) s = s.replace(" ", "T") + "Z";
    return Date.parse(s);
  }

  // ---- normalise the raw export -------------------------------------------

  // Returns a copy of the top-level structure with every expected field
  // present, so the rest of the app never has to check for undefined.
  function normalize(raw) {
    raw = raw && typeof raw === "object" ? raw : {};
    var meta = raw.meta && typeof raw.meta === "object" ? raw.meta : {};
    var sw = raw.spaceweather && typeof raw.spaceweather === "object" ? raw.spaceweather : {};

    var cases = arr(raw.cases).filter(function (c) {
      return c && typeof c === "object" && isFinite(parseUTC(c.t0));
    }).map(function (c) {
      // Add a numeric time once, so sorting and searching are cheap later.
      var copy = Object.assign({}, c);
      copy.t0_ms = parseUTC(c.t0);
      return copy;
    });

    var horizons = arr(meta.horizons_h).filter(isNum);
    if (!horizons.length && cases.length) horizons = arr(cases[0].horizons_h).filter(isNum);
    if (!horizons.length) {
      // Last resort: collect horizons from the summary table.
      var seen = {};
      arr(raw.summary).forEach(function (r) { if (r && isNum(r.horizon_h)) seen[r.horizon_h] = true; });
      horizons = Object.keys(seen).map(Number).sort(function (a, b) { return a - b; });
    }

    var dates = arr(sw.dates);
    return {
      meta: {
        generated_utc: meta.generated_utc || null,
        data_kind: meta.data_kind === "real" ? "real" : "synthetic", // unknown -> treat as synthetic (the cautious choice)
        note: typeof meta.note === "string" ? meta.note : "",
        satellites: arr(meta.satellites).filter(function (s) { return s && s.key; }),
        horizons_h: horizons,
        splits: meta.splits && typeof meta.splits === "object" ? meta.splits : {},
        models: arr(meta.models).filter(function (m) { return m && m.key; }),
        storm_definition: typeof meta.storm_definition === "string" ? meta.storm_definition : "",
      },
      spaceweather: {
        dates: dates,
        dates_ms: dates.map(parseUTC),
        f107: arr(sw.f107), f107_81: arr(sw.f107_81), ap_avg: arr(sw.ap_avg), kp_max: arr(sw.kp_max),
      },
      summary: arr(raw.summary).filter(Boolean),
      coverage: arr(raw.coverage).filter(Boolean),
      cases: cases,
    };
  }

  // ---- headline figure -----------------------------------------------------

  // One line of the headline chart: for a split / regime / model, the summary
  // row at each horizon (null where the export has no row).
  function summarySeries(data, split, regime, model) {
    return data.meta.horizons_h.map(function (h) {
      var row = null;
      for (var i = 0; i < data.summary.length; i++) {
        var r = data.summary[i];
        if (r.split === split && r.regime === regime && r.model === model && r.horizon_h === h) { row = r; break; }
      }
      if (!row) return null;
      return {
        h: h,
        n: isNum(row.n) ? row.n : null,
        median: isNum(row.median_abs_km) ? row.median_abs_km : null,
        p90: isNum(row.p90_abs_km) ? row.p90_abs_km : null,
        rmse: isNum(row.rmse_km) ? row.rmse_km : null,
      };
    });
  }

  // Which splits actually appear in a table ("summary" or "coverage"),
  // returned in a fixed, sensible order.
  function availableSplits(data, table) {
    var present = {};
    arr(data[table]).forEach(function (r) { if (r && r.split) present[r.split] = true; });
    return ["test", "heldout", "val"].filter(function (s) { return present[s]; });
  }

  // Percentage change from a baseline value to a model value.
  // Negative = the model's error is smaller. null when it cannot be computed.
  function percentChange(baseline, value) {
    if (!isNum(baseline) || !isNum(value) || baseline === 0) return null;
    return ((value - baseline) / baseline) * 100;
  }

  // ---- calibration ---------------------------------------------------------

  function coverageSeries(data, split, regime) {
    return data.meta.horizons_h.map(function (h) {
      for (var i = 0; i < data.coverage.length; i++) {
        var r = data.coverage[i];
        if (r.split === split && r.regime === regime && r.horizon_h === h) {
          return {
            h: h, n: isNum(r.n) ? r.n : null,
            raw1: isNum(r.cov_1sigma_raw) ? r.cov_1sigma_raw : null,
            raw2: isNum(r.cov_2sigma_raw) ? r.cov_2sigma_raw : null,
            adj1: isNum(r.cov_1sigma) ? r.cov_1sigma : null,
            adj2: isNum(r.cov_2sigma) ? r.cov_2sigma : null,
          };
        }
      }
      return null;
    });
  }

  // 95% Wilson score interval for a proportion p measured on n samples.
  // This is the "how much could this coverage number move by chance" whisker;
  // it gets wide when n is small, which is exactly the storm situation.
  function wilsonInterval(p, n) {
    if (!isNum(p) || !isNum(n) || n <= 0) return null;
    var z = 1.96, z2 = z * z;
    var centre = (p + z2 / (2 * n)) / (1 + z2 / n);
    var half = (z * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / (1 + z2 / n);
    return [Math.max(0, centre - half), Math.min(1, centre + half)];
  }

  // ---- case explorer -------------------------------------------------------

  // All cases for one satellite, oldest first.
  function casesForSatellite(data, satKey) {
    return data.cases
      .filter(function (c) { return c.satellite === satKey; })
      .sort(function (a, b) { return a.t0_ms - b.t0_ms; });
  }

  // Index of the case whose epoch is closest to a time (ms). -1 if no cases.
  function nearestCaseIndex(cases, ms) {
    var best = -1, bestDist = Infinity;
    for (var i = 0; i < cases.length; i++) {
      var d = Math.abs(cases[i].t0_ms - ms);
      if (d < bestDist) { bestDist = d; best = i; }
    }
    return best;
  }

  // Next (dir = +1) or previous (dir = -1) case index matching a test
  // function, starting from index i. Returns -1 if there is none.
  function findCase(cases, i, dir, test) {
    for (var j = i + dir; j >= 0 && j < cases.length; j += dir) if (test(cases[j])) return j;
    return -1;
  }

  // Everything the case chart needs, one entry per horizon:
  //   truth     SGP4's actual along-track error (signed, km)
  //   pred      DragNet's predicted error, sigma its calibrated 1-sigma
  //   residual  what is left after correction = truth - pred, per model
  function caseSeries(c, fallbackHorizons) {
    var hs = arr(c.horizons_h).length ? arr(c.horizons_h) : arr(fallbackHorizons);
    var truth = arr(c.sgp4_err_km);
    var pred = c.pred && typeof c.pred === "object" ? c.pred : {};
    function modelMean(key, k) {
      var m = pred[key];
      return m && isNum(arr(m.mean)[k]) ? m.mean[k] : null;
    }
    var dnSigma = pred.dragnet ? arr(pred.dragnet.sigma) : [];
    return hs.map(function (h, k) {
      var t = isNum(truth[k]) ? truth[k] : null;
      var point = { h: h, truth: t, pred: modelMean("dragnet", k), sigma: isNum(dnSigma[k]) ? Math.abs(dnSigma[k]) : null, residual: {} };
      ["dragnet", "gbt", "mean"].forEach(function (key) {
        var p = modelMean(key, k);
        point.residual[key] = t !== null && p !== null ? t - p : null;
      });
      // How many sigmas away from the prediction did the truth land?
      point.z = point.residual.dragnet !== null && point.sigma ? Math.abs(point.residual.dragnet) / point.sigma : null;
      return point;
    });
  }

  // Daily space weather for a window starting at t0 and lasting `hours`.
  // Each entry carries x0/x1 = where that UTC day sits on the forecast's
  // hour axis (clipped to the window), so bars line up with the error chart.
  function swWindow(data, t0_ms, hours) {
    var sw = data.spaceweather, out = [];
    var end = t0_ms + hours * HOUR;
    for (var i = 0; i < sw.dates_ms.length; i++) {
      var d0 = sw.dates_ms[i];
      if (!isFinite(d0) || d0 + DAY <= t0_ms || d0 >= end) continue;
      out.push({
        date: sw.dates[i],
        x0: Math.max(0, (d0 - t0_ms) / HOUR),
        x1: Math.min(hours, (d0 + DAY - t0_ms) / HOUR),
        kp: isNum(sw.kp_max[i]) ? sw.kp_max[i] : null,
        ap: isNum(sw.ap_avg[i]) ? sw.ap_avg[i] : null,
        f107: isNum(sw.f107[i]) ? sw.f107[i] : null,
        f107_81: isNum(sw.f107_81[i]) ? sw.f107_81[i] : null,
      });
    }
    return out;
  }

  // Daily Kp between two times, for the long timeline ribbon.
  function kpRange(data, from_ms, to_ms) {
    var sw = data.spaceweather, out = [];
    for (var i = 0; i < sw.dates_ms.length; i++) {
      var t = sw.dates_ms[i];
      if (isFinite(t) && t >= from_ms && t <= to_ms) out.push({ t: t, date: sw.dates[i], kp: isNum(sw.kp_max[i]) ? sw.kp_max[i] : null });
    }
    return out;
  }

  var api = {
    isNum: isNum, parseUTC: parseUTC, normalize: normalize,
    summarySeries: summarySeries, availableSplits: availableSplits, percentChange: percentChange,
    coverageSeries: coverageSeries, wilsonInterval: wilsonInterval,
    casesForSatellite: casesForSatellite, nearestCaseIndex: nearestCaseIndex, findCase: findCase,
    caseSeries: caseSeries, swWindow: swWindow, kpRange: kpRange,
    HOUR: HOUR, DAY: DAY,
  };

  if (typeof module !== "undefined" && module.exports) module.exports = api;   // Node
  root.DN = root.DN || {};
  root.DN.data = api;                                                          // browser
})(typeof window !== "undefined" ? window : globalThis);
