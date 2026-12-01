// smoke.js — quick sanity check of the pure data functions in js/data.js.
//
//   node app/dev/smoke.js
//
// Loads the sample fixture and (if present) the real export, runs every
// data-shaping function over them, then throws deliberately broken inputs at
// the same functions to make sure nothing crashes. Exits with code 1 on failure.

const fs = require("fs");
const path = require("path");
const vm = require("vm");
const D = require("../js/data.js");

let failures = 0;
function check(label, ok, detail) {
  if (!ok) failures++;
  console.log((ok ? "  ok   " : "  FAIL ") + label + (detail ? "  (" + detail + ")" : ""));
}

// The data files assign to window.X, so run them with a fake window.
function load(file, globalName) {
  const full = path.join(__dirname, "..", "data", file);
  if (!fs.existsSync(full)) return null;
  const sandbox = { window: {} };
  vm.runInNewContext(fs.readFileSync(full, "utf8"), sandbox, { filename: file });
  return sandbox.window[globalName] || null;
}

function exercise(name, raw) {
  console.log("\n" + name);
  const data = D.normalize(raw);
  const H = data.meta.horizons_h;
  check("has horizons", H.length > 0, H.join(","));
  check("data_kind is synthetic or real", ["synthetic", "real"].includes(data.meta.data_kind), data.meta.data_kind);
  check("has cases", data.cases.length > 0, data.cases.length + " cases");
  check("space-weather arrays match dates",
    ["f107", "f107_81", "ap_avg", "kp_max"].every((k) => data.spaceweather[k].length === data.spaceweather.dates.length));

  // Headline: every split x regime x model returns one entry per horizon.
  const splits = D.availableSplits(data, "summary");
  check("summary has splits", splits.length > 0, splits.join(","));
  let filled = 0, total = 0;
  for (const split of splits) for (const regime of ["quiet", "storm", "all"]) for (const m of ["sgp4", "mean", "gbt", "dragnet"]) {
    const s = D.summarySeries(data, split, regime, m);
    total += s.length; filled += s.filter(Boolean).length;
    if (s.length !== H.length) check("series length " + split + "/" + regime + "/" + m, false);
  }
  check("summary series filled", filled > 0, filled + " of " + total + " cells");
  const a = D.summarySeries(data, splits[0], "storm", "sgp4"), b = D.summarySeries(data, splits[0], "storm", "dragnet");
  const last = H.length - 1;
  if (a[last] && b[last]) console.log("       storm @" + H[last] + "h: sgp4 " + a[last].median + " km, dragnet " + b[last].median +
    " km, n=" + a[last].n + ", change " + (D.percentChange(a[last].median, b[last].median) || 0).toFixed(0) + "%");

  // Calibration
  const cSplits = D.availableSplits(data, "coverage");
  check("coverage has splits", cSplits.length > 0, cSplits.join(","));
  for (const split of cSplits) for (const regime of ["quiet", "storm"]) {
    for (const p of D.coverageSeries(data, split, regime)) {
      if (!p) continue;
      for (const k of ["raw1", "raw2", "adj1", "adj2"]) {
        if (p[k] !== null && (p[k] < 0 || p[k] > 1)) check("coverage in 0..1 " + split + "/" + regime, false, k + "=" + p[k]);
        const w = D.wilsonInterval(p[k], p.n);
        if (w && !(w[0] <= p[k] + 1e-9 && w[1] >= p[k] - 1e-9)) check("wilson brackets value", false);
      }
    }
  }

  // Cases
  let nullPoints = 0, points = 0, withSw = 0;
  const satKeys = [...new Set(data.meta.satellites.map((s) => s.key).concat(data.cases.map((c) => c.satellite)))];
  for (const key of satKeys) {
    const cases = D.casesForSatellite(data, key);
    const sorted = cases.every((c, i) => i === 0 || cases[i - 1].t0_ms <= c.t0_ms);
    check("cases for " + key + " sorted by time", sorted, cases.length + " cases, " +
      cases.filter((c) => c.regime === "storm").length + " storm, " + cases.filter((c) => c.ood).length + " low-confidence");
    for (const c of cases) {
      for (const p of D.caseSeries(c, H)) {
        points++;
        if (p.truth === null || p.pred === null) nullPoints++;
        if (p.truth !== null && p.pred !== null && Math.abs(p.residual.dragnet - (p.truth - p.pred)) > 1e-9) check("residual = truth - pred", false, c.id);
      }
      const sw = D.swWindow(data, c.t0_ms, 168);
      if (sw.length) withSw++;
      if (sw.some((d) => d.x0 < 0 || d.x1 > 168 || d.x1 <= d.x0)) check("sw window clipped", false, c.id);
    }
    if (cases.length) {
      const mid = cases[Math.floor(cases.length / 2)];
      check("nearestCaseIndex finds a case", cases[D.nearestCaseIndex(cases, mid.t0_ms)].t0_ms === mid.t0_ms);
    }
  }
  check("case points computed", points > 0, points + " points, " + nullPoints + " with a null");
  check("cases covered by space weather", withSw > 0, withSw + " of " + data.cases.length);
  const featured = data.cases.filter((c) => c.featured);
  console.log("       featured: " + (featured.map((c) => (c.title || c.id) + " [" + c.satellite + "]").join("; ") || "none"));
  if (data.cases.length) {
    const lo = Math.min(...data.cases.map((c) => c.t0_ms)), hi = Math.max(...data.cases.map((c) => c.t0_ms));
    check("kpRange returns days", D.kpRange(data, lo, hi).length > 0);
  }
}

// --- real inputs ---
const sample = load("sample_data.js", "DRAGNET_SAMPLE");
const real = load("dragnet_data.js", "DRAGNET_DATA");
if (sample) exercise("sample_data.js", sample); else { check("sample_data.js exists", false); }
if (real) exercise("dragnet_data.js", real); else console.log("\ndragnet_data.js not present, skipped");

// --- hostile inputs: none of these may throw ---
console.log("\nbroken inputs");
const broken = [
  undefined, null, {}, { meta: null, cases: "nope", summary: [null], coverage: [undefined] },
  { meta: { horizons_h: [0, 24, 168], satellites: [{ key: "x" }] }, spaceweather: { dates: ["2024-05-10", "bad"], kp_max: [null] },
    summary: [{ split: "test", regime: "storm", model: "sgp4", horizon_h: 24, n: 0, median_abs_km: null }],
    coverage: [{ split: "test", regime: "storm", horizon_h: 24, n: 0, cov_1sigma: null }],
    cases: [{ id: "a", satellite: "x", t0: "2024-05-10T00:00:00" }, { id: "b", satellite: "x", t0: "not a date" },
      { id: "c", satellite: "x", t0: "2024-05-12T00:00:00Z", horizons_h: [0, 24], sgp4_err_km: [null, "3"], pred: { dragnet: { mean: [1] } }, sw: null }] },
];
broken.forEach((raw, i) => {
  try {
    const data = D.normalize(raw);
    D.availableSplits(data, "summary"); D.availableSplits(data, "coverage");
    D.summarySeries(data, "test", "storm", "sgp4"); D.coverageSeries(data, "test", "storm");
    const cases = D.casesForSatellite(data, "x");
    cases.forEach((c) => { D.caseSeries(c, data.meta.horizons_h); D.swWindow(data, c.t0_ms, 168); });
    D.nearestCaseIndex(cases, 0); D.findCase(cases, 0, 1, () => true); D.kpRange(data, 0, 1e13);
    D.wilsonInterval(null, 0); D.percentChange(0, 1);
    check("broken input " + i + " survives", true, cases.length + " usable cases");
  } catch (e) { check("broken input " + i + " survives", false, e.message); }
});
check("zone-less time is read as UTC", D.parseUTC("2024-05-10T00:00:00") === Date.UTC(2024, 4, 10));
check("date-only is read as UTC", D.parseUTC("2024-05-10") === Date.UTC(2024, 4, 10));

console.log(failures ? "\n" + failures + " check(s) FAILED" : "\nall checks passed");
process.exit(failures ? 1 : 0);
