// make_sample.js — generates app/data/sample_data.js (the fallback fixture).
//
// Run from anywhere:   node app/dev/make_sample.js
//
// Everything here is INVENTED (including the space-weather series) so that the
// app has something realistic-looking to draw when data/dragnet_data.js is
// missing. The numbers follow the same schema as the real export, and the
// random generator is seeded, so the output is identical on every run.

const fs = require("fs");
const path = require("path");

// ---------- seeded random numbers (mulberry32) ----------
let seed = 20240510;
function rand() {
  seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
// Normal(0,1) random number (Box–Muller)
function randn() {
  const u = Math.max(rand(), 1e-12), v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
const round = (x, d) => Number(x.toFixed(d));
const DAY = 86400000;
const isoDay = (ms) => new Date(ms).toISOString().slice(0, 10);

// ---------- 1. daily space weather, Oct 2022 – Jan 2025 ----------
const swStart = Date.UTC(2022, 9, 1), swEnd = Date.UTC(2025, 0, 31);
// Storm days: date -> daily max Kp. Loosely modelled on the real 2023–24 storms.
const STORMS = {
  "2023-02-27": 6.7, "2023-03-23": 6.3, "2023-03-24": 8.0, "2023-04-23": 7.3, "2023-04-24": 8.3,
  "2023-09-19": 6.3, "2023-11-05": 7.3, "2023-12-01": 6.7, "2024-03-24": 8.0,
  "2024-05-10": 9.0, "2024-05-11": 9.0, "2024-05-12": 7.0, "2024-06-28": 7.7,
  "2024-08-12": 8.0, "2024-09-17": 7.0, "2024-10-10": 8.7, "2024-10-11": 8.0,
};
// Rough Kp -> daily average Ap conversion (storm days average well below the 3-hour peak)
function apFromKp(kp) {
  const table = [0, 3, 7, 15, 27, 48, 80, 132, 190, 271];
  const i = Math.min(8, Math.floor(kp)), f = kp - i;
  return (table[i] * (1 - f) + table[i + 1] * f) * 0.6;
}
const sw = { dates: [], f107: [], f107_81: [], ap_avg: [], kp_max: [] };
for (let t = swStart, i = 0; t <= swEnd; t += DAY, i++) {
  const d = isoDay(t);
  const trend = 135 + 55 * (i / 850);                       // solar cycle 25 rising
  const rotation = 28 * Math.sin((2 * Math.PI * i) / 27);    // 27-day solar rotation
  const f = Math.max(95, trend + rotation + 12 * randn());
  let kp = Math.min(5.7, Math.max(0.3, 2.2 + 1.1 * randn()));
  if (STORMS[d]) kp = STORMS[d];
  sw.dates.push(d);
  sw.f107.push(round(f, 1));
  sw.kp_max.push(round(kp, 1));
  sw.ap_avg.push(round(apFromKp(kp) * (0.85 + 0.3 * rand()), 0));
}
// 81-day centred average of F10.7
for (let i = 0; i < sw.dates.length; i++) {
  let s = 0, n = 0;
  for (let j = Math.max(0, i - 40); j <= Math.min(sw.dates.length - 1, i + 40); j++) { s += sw.f107[j]; n++; }
  sw.f107_81.push(round(s / n, 1));
}
// A couple of gaps, as real records have — the app must cope with nulls.
sw.f107[200] = null; sw.kp_max[420] = null; sw.ap_avg[420] = null;

const swIndex = {}; sw.dates.forEach((d, i) => (swIndex[d] = i));

// ---------- 2. forecast cases ----------
const HORIZONS = [0, 6, 12, 24, 48, 72, 120, 168];
const SATS = [
  { key: "swarm_a", name: "Swarm A", norad_id: 39452, role: "train" },
  { key: "swarm_c", name: "Swarm C", norad_id: 39453, role: "train" },
  { key: "grace_fo_1", name: "GRACE-FO 1", norad_id: 43476, role: "train" },
  { key: "swarm_b", name: "Swarm B", norad_id: 39451, role: "heldout" },
];
// Lower satellites feel more drag; Swarm B flies higher (~510 km), so less.
const DRAG_SCALE = { swarm_a: 1.0, swarm_c: 1.0, grace_fo_1: 0.8, swarm_b: 0.45 };
const FEATURED = {
  "2024-05-09": "May 2024 superstorm (Kp 9)",
  "2024-10-09": "October 2024 storm",
  "2023-07-12": "A quiet week",
};

function makeCase(sat, t0) {
  const scale = DRAG_SCALE[sat.key];
  const i0 = swIndex[isoDay(t0)];
  // Space weather over the 7-day window
  let apSum = 0, apMax = 0, kpMax = 0, fSum = 0, n = 0;
  const dailyForcing = [];
  for (let d = 0; d < 8; d++) {
    const ap = sw.ap_avg[i0 + d] == null ? 8 : sw.ap_avg[i0 + d];
    const kp = sw.kp_max[i0 + d] == null ? 2 : sw.kp_max[i0 + d];
    const f = sw.f107[i0 + d] == null ? 150 : sw.f107[i0 + d];
    apSum += ap; fSum += f; n++; apMax = Math.max(apMax, ap); kpMax = Math.max(kpMax, kp);
    // Extra (unmodelled) along-track acceleration that day, km/day^2
    dailyForcing.push(scale * (0.034 * Math.max(0, ap - 10) + 0.004 * (f - sw.f107_81[i0 + d])));
  }
  const storm = kpMax >= 7;
  const ood = apMax > 105;                       // beyond anything in the (pretend) training years
  const bias = 0.35 * randn();                   // error already present at epoch
  const curve = 0.2 * randn() * scale + 0.06;    // slow quadratic drift from a mis-fitted B*

  // Integrate the daily forcing twice to get along-track error at each horizon.
  function errorAt(hours) {
    let pos = 0, vel = 0;
    const steps = Math.round(hours / 3);
    for (let s = 0; s < steps; s++) {
      const day = Math.min(7, Math.floor((s * 3) / 24));
      vel += dailyForcing[day] * (3 / 24);
      pos += vel * (3 / 24);
    }
    const dDays = hours / 24;
    return bias + curve * dDays * dDays + pos;
  }
  const truth = HORIZONS.map(errorAt);

  // Model predictions: DragNet captures most of the signal, GBT a bit less,
  // the mean correction only the average drift.
  const skill = storm ? 0.62 + 0.15 * rand() : 0.74 + 0.12 * rand();
  const noiseD = randn(), noiseG = randn();
  const dn = { mean: [], sigma: [] }, gbt = { mean: [] }, mean = { mean: [] };
  HORIZONS.forEach((h, k) => {
    const d = h / 24;
    const spread = 0.25 + (0.09 * d * d + 0.12 * d) * scale * (1 + apMax / 60);
    dn.mean.push(round(truth[k] * skill + spread * 0.75 * noiseD * (0.6 + 0.4 * rand()), 3));
    dn.sigma.push(round(spread * (storm ? 0.5 : 0.6) * (ood ? 1.2 : 1.0), 3));
    gbt.mean.push(round(truth[k] * (skill - 0.2) + spread * 1.1 * noiseG * (0.6 + 0.4 * rand()), 3));
    mean.mean.push(round(0.06 * d * d + 0.05 * d * scale * 3, 3));
  });

  const day = isoDay(t0);
  const title = FEATURED[day] || null;
  return {
    id: sat.key + "_" + day.replace(/-/g, ""),
    satellite: sat.key,
    t0: new Date(t0).toISOString().replace(".000Z", "Z"),
    split: sat.role === "heldout" ? "heldout" : "test",
    regime: storm ? "storm" : "quiet",
    featured: !!title && (sat.key === "swarm_a" || sat.key === "swarm_b"),
    title: title,
    horizons_h: HORIZONS.slice(),
    sgp4_err_km: truth.map((v) => round(v, 3)),
    pred: { dragnet: dn, gbt: gbt, mean: mean },
    sw: { ap_mean: round(apSum / n, 1), ap_max: round(apMax, 0), kp_max: kpMax, f107_mean: round(fSum / n, 1) },
    ood: ood,
  };
}

const cases = [];
for (const sat of SATS) {
  const featuredDays = Object.keys(FEATURED).map((d) => Date.parse(d + "T00:00:00Z"));
  const epochs = new Set(featuredDays);
  for (let t = Date.UTC(2023, 0, 2); t <= Date.UTC(2024, 11, 22); t += 4 * DAY) epochs.add(t);
  [...epochs].sort((a, b) => a - b).forEach((t) => cases.push(makeCase(sat, t)));
}
// One deliberately incomplete case: missing baselines and a null value.
cases[5].pred = { dragnet: cases[5].pred.dragnet };
cases[5].sgp4_err_km[3] = null;

// ---------- 3. summary + coverage tables, computed from the cases ----------
function quantile(sorted, q) {
  if (!sorted.length) return null;
  const pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}
const MODELS = [
  { key: "sgp4", label: "SGP4 alone" }, { key: "mean", label: "Mean correction" },
  { key: "gbt", label: "Gradient-boosted trees" }, { key: "dragnet", label: "SGP4 + DragNet" },
];
const RAW_SIGMA_FACTOR = 0.72;   // pretend the network was over-confident before conformal adjustment
const summary = [], coverage = [];

function tables(split, sourceSplit, fudge) {
  for (const regime of ["all", "quiet", "storm"]) {
    const group = cases.filter((c) => c.split === sourceSplit && (regime === "all" || c.regime === regime));
    HORIZONS.forEach((h, k) => {
      for (const m of MODELS) {
        const res = [];
        for (const c of group) {
          const truth = c.sgp4_err_km[k];
          const p = m.key === "sgp4" ? 0 : c.pred[m.key] ? c.pred[m.key].mean[k] : null;
          if (truth != null && p != null) res.push(Math.abs(truth - p) * fudge);
        }
        res.sort((a, b) => a - b);
        if (!res.length) continue;
        summary.push({
          split, regime, model: m.key, horizon_h: h, n: res.length,
          median_abs_km: round(quantile(res, 0.5), 3), p90_abs_km: round(quantile(res, 0.9), 3),
          rmse_km: round(Math.sqrt(res.reduce((s, v) => s + v * v, 0) / res.length), 3),
        });
      }
      let n = 0, in1 = 0, in2 = 0, raw1 = 0, raw2 = 0;
      for (const c of group) {
        const truth = c.sgp4_err_km[k];
        if (truth == null) continue;
        const z = Math.abs(truth - c.pred.dragnet.mean[k]) / c.pred.dragnet.sigma[k];
        n++; if (z <= 1) in1++; if (z <= 2) in2++;
        if (z <= RAW_SIGMA_FACTOR) raw1++; if (z <= 2 * RAW_SIGMA_FACTOR) raw2++;
      }
      if (n) coverage.push({
        split, regime, horizon_h: h, n,
        cov_1sigma_raw: round(raw1 / n, 4), cov_2sigma_raw: round(raw2 / n, 4),
        cov_1sigma: round(in1 / n, 4), cov_2sigma: round(in2 / n, 4),
      });
    });
  }
}
tables("test", "test", 1);
tables("heldout", "heldout", 1);
tables("val", "test", 0.9);   // no validation cases are exported; reuse test with a nudge

// ---------- 4. write the file ----------
const out = {
  meta: {
    generated_utc: "2026-12-01T00:00:00Z",
    data_kind: "synthetic",
    note: "Built-in sample fixture: every number, including the space-weather series, is invented for layout and testing.",
    satellites: SATS,
    horizons_h: HORIZONS,
    splits: { train: ["2014-01-01", "2021-12-31"], val: ["2022-01-01", "2022-12-31"], test: ["2023-01-01", "2024-12-31"] },
    models: MODELS,
    storm_definition: "Storm: daily Kp max of 7 or more on any day of the 7-day forecast window",
  },
  spaceweather: sw,
  summary, coverage, cases,
};
const file = path.join(__dirname, "..", "data", "sample_data.js");
const header = "// GENERATED by app/dev/make_sample.js — do not edit by hand.\n" +
  "// Invented fixture with the same schema as dragnet_data.js; used only when that file is absent.\n";
fs.writeFileSync(file, header + "window.DRAGNET_SAMPLE = " + JSON.stringify(out) + ";\n");
console.log("wrote", file, (fs.statSync(file).size / 1024).toFixed(0) + " kB,", cases.length, "cases");
