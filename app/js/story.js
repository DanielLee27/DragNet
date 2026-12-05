// story.js — the page's story mode, plus the sentences that open the evidence.
//
// Story mode is one pinned, full-screen scene: the Earth's limb, its upper
// atmosphere, a public forecast (the ring) and the real satellite. On load the
// atmosphere flares and the satellite slips away from its forecast: the whole
// idea in a few seconds. Scrolling then tells it step by step, in plain words,
// and DragNet's prediction appears with a glow for its margin of error.
//
// The scene rides along with the forecast: the ring stays put and the satellite
// moves away from it by SGP4's along-track error. Every number used in the text
// comes from the data file, so the story stays true when the data changes.

(function () {
  "use strict";
  var D = DN.data, C = DN.charts, U = DN.ui, esc = C.esc;
  var MONTHS_FULL = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

  // ---------------------------------------------------------------------
  // small helpers
  // ---------------------------------------------------------------------
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function ramp(p, a, b) { return clamp((p - a) / (b - a), 0, 1); }   // 0 before a, 1 after b
  function smooth(f) { return f * f * (3 - 2 * f); }                    // ease in and out

  // Linear interpolation of ys(xs) at x, skipping missing values.
  function interp(xs, ys, x) {
    var pts = [];
    for (var i = 0; i < xs.length; i++) if (D.isNum(xs[i]) && D.isNum(ys[i])) pts.push([xs[i], ys[i]]);
    if (!pts.length) return null;
    if (x <= pts[0][0]) return pts[0][1];
    for (var k = 1; k < pts.length; k++) {
      if (x <= pts[k][0]) {
        var a = pts[k - 1], b = pts[k];
        return a[1] + ((b[1] - a[1]) * (x - a[0])) / (b[0] - a[0]);
      }
    }
    return pts[pts.length - 1][1];
  }

  // Blend two "#rrggbb" colours; f = 0 gives a, f = 1 gives b.
  function mix(a, b, f) {
    function ch(hex, i) { return parseInt(hex.slice(1 + 2 * i, 3 + 2 * i), 16); }
    var out = "#";
    for (var i = 0; i < 3; i++) out += Math.round(ch(a, i) + (ch(b, i) - ch(a, i)) * f).toString(16).padStart(2, "0");
    return out;
  }

  // 0.52 -> "about half", 0.33 -> "about a third", else "41%"
  function shareWords(f) {
    var pct = Math.round(f * 100);
    if (pct >= 45 && pct <= 55) return "about half";
    if (pct >= 30 && pct <= 37) return "about a third";
    if (pct >= 22 && pct <= 28) return "about a quarter";
    if (pct >= 62 && pct <= 70) return "about two thirds";
    return pct + "%";
  }

  function yearOf(iso, endExclusive) {
    var ms = D.parseUTC(iso);
    if (!isFinite(ms)) return null;
    return new Date(endExclusive ? ms - D.DAY : ms).getUTCFullYear();
  }
  // "2023 and 2024", "2014 to 2021", "2022"
  function yearsText(range) {
    if (!Array.isArray(range)) return null;
    var a = yearOf(range[0]), b = yearOf(range[1], true);
    if (a === null || b === null) return null;
    return a === b ? String(a) : b - a === 1 ? a + " and " + b : a + " to " + b;
  }

  // "1 to 3 days", "12 h", "6 h to 2 days"
  function horizonRange(hs) {
    if (!hs.length) return "";
    if (hs.length === 1) return C.horizonLabel(hs[0]);
    var a = hs[0], b = hs[hs.length - 1];
    if (a >= 24 && b >= 24) return a / 24 + " to " + C.horizonLabel(b);
    return C.horizonLabel(a) + " to " + C.horizonLabel(b);
  }

  // ---------------------------------------------------------------------
  // The case the story tells: the featured storm with the largest 7-day miss
  // ---------------------------------------------------------------------
  function pickCase(data) {
    function usable(c) { return c.pred && c.pred.dragnet && Array.isArray(c.sgp4_err_km) && c.sgp4_err_km.length; }
    var pool = data.cases.filter(function (c) { return c.featured && c.regime === "storm" && usable(c); });
    if (!pool.length) pool = data.cases.filter(usable);
    var best = null, bestMiss = -1;
    pool.forEach(function (c) {
      var e = c.sgp4_err_km, miss = Math.abs(e[e.length - 1]);
      if (D.isNum(miss) && miss > bestMiss) { best = c; bestMiss = miss; }
    });
    return best;
  }

  // ---------------------------------------------------------------------
  // Scene geometry, in a 1600 x 900 design space. The Earth is a large disk
  // rising from the bottom right; the left half stays open sky for the words.
  // The orbit is to scale for about 460 km of altitude, and the action climbs
  // the planet's left shoulder towards its top.
  // ---------------------------------------------------------------------
  var G = { cx: 1400, cy: 1250, earth: 800 };
  G.orbit = G.earth * 1.072;
  var THETA_A = -0.64, THETA_B = -0.04;   // angles (from the top) spanned by the action

  function polar(theta, r) { return { x: G.cx + r * Math.sin(theta), y: G.cy - r * Math.cos(theta) }; }
  // Arc along a circle of radius r between two angles (clockwise on screen).
  function arc(t0, t1, r) {
    if (t1 < t0) { var s = t0; t0 = t1; t1 = s; }
    var a = polar(t0, r), b = polar(t1, r);
    return "M" + a.x.toFixed(1) + " " + a.y.toFixed(1) + "A" + r + " " + r + " 0 0 1 " + b.x.toFixed(1) + " " + b.y.toFixed(1);
  }

  var scene = null;   // everything the per-frame update needs

  function buildScene(data, c) {
    var hs = Array.isArray(c.horizons_h) && c.horizons_h.length ? c.horizons_h : data.meta.horizons_h;
    var err = c.sgp4_err_km, pred = c.pred.dragnet.mean || [], sigma = c.pred.dragnet.sigma || [];
    var T = hs[hs.length - 1] || 168;

    // Offsets along the orbit relative to the forecast (km, positive = ahead):
    //   satellite = -error (error = SGP4 - truth); DragNet's corrected position = -prediction.
    var lo = 0, hi = 0;
    hs.forEach(function (h, i) {
      [err[i], pred[i]].forEach(function (v) { if (D.isNum(v)) { lo = Math.min(lo, -v); hi = Math.max(hi, -v); } });
      if (D.isNum(pred[i]) && D.isNum(sigma[i])) { lo = Math.min(lo, -pred[i] - sigma[i]); hi = Math.max(hi, -pred[i] + sigma[i]); }
    });
    var k = (THETA_B - THETA_A) / Math.max(hi - lo, 1);   // radians per km
    var theta0 = THETA_A - lo * k;                          // angle of the forecast ring
    function angle(offsetKm) { return theta0 + offsetKm * k; }

    var svg = '<defs>' +
      '<radialGradient id="st-earth" cx="0.3" cy="0.12" r="0.9"><stop offset="0" stop-color="#26397a"/><stop offset="0.55" stop-color="#121e47"/><stop offset="1" stop-color="#0a1330"/></radialGradient>' +
      // the orbit fades out towards the words on the left
      '<linearGradient id="st-orbit-fade" gradientUnits="userSpaceOnUse" x1="640" y1="0" x2="860" y2="0">' +
      '<stop offset="0" stop-color="#c9d2e6" stop-opacity="0"/><stop offset="1" stop-color="#c9d2e6" stop-opacity="0.42"/></linearGradient>' +
      '<filter id="st-blur" x="-10%" y="-10%" width="120%" height="120%"><feGaussianBlur stdDeviation="7"/></filter>' +
      '<filter id="st-soft" x="-100%" y="-100%" width="300%" height="300%"><feGaussianBlur stdDeviation="6"/></filter>' +
      "</defs>";
    // the upper atmosphere (its glow follows Kp), the Earth, its limb, the orbit
    svg += '<circle id="st-air" cx="' + G.cx + '" cy="' + G.cy + '" r="' + (G.earth + 8) + '" fill="none" stroke="#4f6bd8" stroke-width="16" filter="url(#st-blur)" opacity="0.6"/>';
    svg += '<circle cx="' + G.cx + '" cy="' + G.cy + '" r="' + G.earth + '" fill="url(#st-earth)"/>';
    svg += '<circle cx="' + G.cx + '" cy="' + G.cy + '" r="' + G.earth + '" fill="none" stroke="#8fa2d4" stroke-opacity="0.45" stroke-width="1.2" vector-effect="non-scaling-stroke"/>';
    svg += '<path d="' + arc(-1.15, 0.6, G.orbit) + '" fill="none" stroke="url(#st-orbit-fade)" stroke-width="1.4" stroke-dasharray="2 8" vector-effect="non-scaling-stroke"/>';

    // Moving parts. Marker groups are drawn in screen pixels and scaled by
    // layout(), so they keep their size on any screen.
    svg += '<path id="st-band" fill="none" stroke="#7d97ff" stroke-opacity="0.32" stroke-width="18" stroke-linecap="round" vector-effect="non-scaling-stroke"/>';
    svg += '<path id="st-gapline" fill="none" stroke="#ffffff" stroke-opacity="0.7" stroke-width="2.5" stroke-linecap="round" vector-effect="non-scaling-stroke"/>';
    svg += '<g id="st-forecast"><circle r="9" fill="#0e1830" stroke="#e8edf8" stroke-width="2.2"/>' +
      '<text class="st-label" x="-18" y="5" text-anchor="end">Forecast</text></g>';
    svg += '<g id="st-dnmark"><circle id="st-dnhalo" r="20" fill="none" stroke="#7d97ff" stroke-opacity="0.6" stroke-width="1.5"/><circle r="7" fill="#7d97ff"/>' +
      '<text class="st-label st-label--dn" id="st-dnlabel" y="-30" text-anchor="middle">DragNet</text></g>';
    svg += '<g id="st-sat"><circle r="16" fill="#ffffff" opacity="0.25" filter="url(#st-soft)"/><circle r="6.5" fill="#ffffff"/>' +
      '<text class="st-label" y="-22" text-anchor="middle">Satellite</text></g>';

    var art = document.getElementById("st-art");
    art.innerHTML = svg;

    scene = {
      c: c, hs: hs, err: err, pred: pred, sigma: sigma, T: T, days: D.swWindow(data, c.t0_ms, T),
      angle: angle, theta0: theta0, px: 1,
      el: {
        art: art, air: document.getElementById("st-air"), band: document.getElementById("st-band"),
        gapline: document.getElementById("st-gapline"), sat: document.getElementById("st-sat"),
        forecast: document.getElementById("st-forecast"), dn: document.getElementById("st-dnmark"),
        dnHalo: document.getElementById("st-dnhalo"), dnLabel: document.getElementById("st-dnlabel"),
        day: document.getElementById("st-day"),
      },
    };
  }

  // Fit the design space to the screen. Wide screens see the whole width with
  // the words on the left; narrow ones zoom in on the action, with the words
  // above it. The bottom of the picture (the Earth) is always anchored.
  function layout() {
    var s = scene, el = s.el;
    var w = el.art.clientWidth || 1, h = el.art.clientHeight || 1;
    var wide = w / h >= 1.15;
    var vw = wide ? 1600 : 940, x0 = wide ? 0 : 660;
    var vh = (vw * h) / w;
    var y0 = Math.min(900 - vh, 320);   // keep the labels above the orbit in view on very wide screens
    el.art.setAttribute("viewBox", x0 + " " + y0.toFixed(1) + " " + vw + " " + vh.toFixed(1));
    s.px = vw / w;                       // design units per screen pixel
    var f = polar(s.theta0, G.orbit);
    el.forecast.setAttribute("transform", "translate(" + f.x.toFixed(1) + " " + f.y.toFixed(1) + ") scale(" + s.px.toFixed(3) + ")");
  }

  // ---------------------------------------------------------------------
  // Draw one moment: t hours after the forecast, DragNet shown by `show`
  // (0..1), and its low-confidence state by `doubt` (0..1).
  // ---------------------------------------------------------------------
  function draw(t, show, doubt) {
    var s = scene, el = s.el, px = s.px.toFixed(3);
    var err = interp(s.hs, s.err, t), pred = interp(s.hs, s.pred, t), sig = interp(s.hs, s.sigma, t);
    var off = D.isNum(err) ? -err : 0;

    var sp = polar(s.angle(off), G.orbit);
    el.sat.setAttribute("transform", "translate(" + sp.x.toFixed(1) + " " + sp.y.toFixed(1) + ") scale(" + px + ")");
    el.gapline.setAttribute("d", Math.abs(off) > 0.05 ? arc(s.theta0, s.angle(off), G.orbit) : "");

    if (D.isNum(pred)) {
      var dp = polar(s.angle(-pred), G.orbit);
      el.dn.setAttribute("transform", "translate(" + dp.x.toFixed(1) + " " + dp.y.toFixed(1) + ") scale(" + px + ")");
      el.band.setAttribute("d", D.isNum(sig) ? arc(s.angle(-pred - sig), s.angle(-pred + sig), G.orbit) : "");
    }
    el.dn.setAttribute("opacity", show.toFixed(3));
    el.band.setAttribute("opacity", show.toFixed(3));
    // low confidence: the margin turns amber and its mark says so
    el.band.setAttribute("stroke", mix("#7d97ff", "#ffc46b", doubt));
    el.dnHalo.setAttribute("stroke", mix("#7d97ff", "#ffc46b", doubt));
    el.dnHalo.setAttribute("stroke-dasharray", doubt > 0.5 ? "4 4" : "none");
    el.dnLabel.textContent = doubt > 0.5 ? "DragNet: low confidence" : "DragNet";
    el.dnLabel.style.fill = mix("#7d97ff", "#ffc46b", doubt);

    // the upper atmosphere swells and turns aurora pink with Kp
    var kp = 2;
    s.days.forEach(function (d) { if (t >= d.x0 && t <= d.x1 && d.kp !== null) kp = d.kp; });
    var f = clamp(kp / 9, 0, 1);
    el.air.setAttribute("stroke-width", (14 + 30 * f).toFixed(1));
    el.air.setAttribute("r", (G.earth + 7 + 14 * f).toFixed(1));
    el.air.setAttribute("stroke", mix("#4f6bd8", "#ff6fb5", f));
    el.air.setAttribute("opacity", (0.5 + 0.45 * f).toFixed(2));

    el.day.textContent = "Day " + Math.min(Math.round(s.T / 24), Math.floor(t / 24) + 1) + " of " + Math.round(s.T / 24);
  }

  // ---------------------------------------------------------------------
  // The words
  // ---------------------------------------------------------------------
  function writeSteps(data, c) {
    var s = scene, last = s.hs.length - 1;
    var sat = U.satellite(data, c.satellite).name;
    var errEnd = s.err[last], predEnd = s.pred[last];
    var ahead = -errEnd >= 0;
    var storm = s.days.filter(function (d) { return d.kp !== null && d.kp >= 5; })[0];
    var may2024 = storm && /^2024-05/.test(storm.date);
    var start = new Date(c.t0_ms);
    var when = MONTHS_FULL[start.getUTCMonth()] + " " + start.getUTCFullYear();

    var steps = [];
    steps.push({ h: "Every satellite has a forecast.",
      p: "A public prediction of where it will be over the coming week. Operators, space agencies and astronomers all rely on it to know what is overhead.",
      small: "Here we follow " + sat + " through one week in " + when + "." });
    steps.push({ h: storm ? "Then the Sun erupts." : "Then the weather turns.",
      p: may2024
        ? "In May 2024 the strongest geomagnetic storm in twenty years reached Earth and lit up auroras far from the poles. High above, the upper atmosphere heated and swelled."
        : "A burst of solar activity reaches Earth. High above, the upper atmosphere heats and swells." });
    steps.push({ h: "The satellite drifts.",
      p: ahead
        ? "Thicker air drags it lower, and a lower orbit is a faster one. Within days it is kilometres ahead of where its forecast says, and the forecast has no way of knowing."
        : "Thicker air slows it down. Within days it is kilometres behind where its forecast says, and the forecast has no way of knowing." });

    var caught = "";
    if (D.isNum(errEnd) && D.isNum(predEnd)) {
      var before = Math.abs(errEnd), after = Math.abs(errEnd - predEnd);
      caught = after < before ? " In this storm it caught " + shareWords(1 - after / before) + " of the drift." : " In this storm it could not.";
    }
    steps.push({ h: "DragNet reads the weather.",
      p: "It has learned how space weather pushes orbits around, so it can predict the drift and correct the forecast." + caught,
      small: "The soft band along the orbit is its margin of error." });
    steps.push(c.ood
      ? { h: "And it tells you when to doubt it.",
          p: "This storm was stronger than anything DragNet had learned from, and its margin came out too tight. It flags weeks like this as low-confidence, so nobody has to take that margin on trust." }
      : { h: "And it says how sure it is.",
          p: "Every prediction comes with a margin of error, so you know how far to trust the corrected position." });

    document.getElementById("st-steps").insertAdjacentHTML("beforeend", steps.map(function (st) {
      return '<div class="step"><div class="step__text"><h2>' + esc(st.h) + "</h2><p>" + esc(st.p) + "</p>" +
        (st.small ? '<p class="step__small">' + esc(st.small) + "</p>" : "") + "</div></div>";
    }).join(""));
    document.getElementById("st-tag").textContent = data.meta.data_kind === "real" ? "Measured orbit errors" : "Real storm, simulated orbit errors";
    return steps.length;
  }

  // ---------------------------------------------------------------------
  // Scroll and the opening moment
  // ---------------------------------------------------------------------
  // Scroll progress through story mode: 0 with the hero on screen, 1 when the
  // last step is centred under the pinned scene.
  function progress(section, stage) {
    var r = section.getBoundingClientRect();
    var travel = r.height - stage.offsetHeight;
    var pinTop = parseFloat(getComputedStyle(stage).top) || 0;
    return travel > 0 ? clamp((pinTop - r.top) / travel, 0, 1) : 0;
  }

  function initScene(data) {
    var section = document.getElementById("story");
    var c = pickCase(data);
    if (!c) {   // nothing to tell: keep the hero words, drop the picture
      section.classList.add("scrolly--empty");
      return;
    }
    buildScene(data, c);
    var n = writeSteps(data, c) + 1;   // + the hero
    var centre = function (i) { return i / (n - 1); };   // progress at which step i is centred
    layout();

    // Opening moment: the atmosphere flares and the satellite slips, once.
    var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    var opening = reduced ? 1 : 0, began = null;

    var stage = section.querySelector(".scrolly__stage"), queued = false;
    var hud = document.getElementById("st-hud-day");
    var stepEls = Array.prototype.slice.call(section.querySelectorAll(".step"));

    // Only the step that is in place is readable: each one fades in as it
    // arrives and out as it leaves, so two never show at once.
    function fadeSteps() {
      var stageTop = stage.getBoundingClientRect().top, H = stage.offsetHeight || 1;
      stepEls.forEach(function (el) {
        var away = Math.abs(el.getBoundingClientRect().top - stageTop) / H;   // 0 = in place, 1 = a full screen away
        var opacity = 1 - ramp(away, 0.16, 0.4);
        var text = el.firstElementChild;
        text.style.opacity = opacity.toFixed(3);
        text.style.pointerEvents = opacity < 0.5 ? "none" : "";
      });
    }

    function frame() {
      queued = false;
      fadeSteps();
      var p = progress(section, stage), s = scene;
      var tOpen = s.T * smooth(opening);
      var t, show, doubt;
      if (p < centre(1)) {
        // from the hero's slipped satellite back to the start of the week
        t = tOpen * (1 - smooth(ramp(p, 0.03, centre(1))));
        show = 0; doubt = 0;
      } else {
        // the week plays out from step 2 to step 3, then DragNet appears and, last, doubts itself
        t = s.T * ramp(p, centre(1) + 0.08, centre(3) + 0.04);
        show = ramp(p, centre(3) + 0.1, centre(4) - 0.02);
        doubt = c.ood ? ramp(p, centre(4) + 0.1, centre(5) - 0.02) : 0;
      }
      draw(t, show, doubt);
      hud.style.opacity = ramp(p, centre(1) - 0.04, centre(1)).toFixed(2);   // the day counter appears once the week starts
    }
    function request() { if (!queued) { queued = true; requestAnimationFrame(frame); } }
    function tick(now) {
      if (began === null) began = now;
      opening = clamp((now - began - 700) / 3600, 0, 1);
      request();
      if (opening < 1) requestAnimationFrame(tick);
    }
    window.addEventListener("scroll", request, { passive: true });
    C.onResize(scene.el.art, function () { layout(); request(); });
    frame();
    if (!reduced) requestAnimationFrame(tick);

    // "See how it works" goes to the first step of the story
    var go = document.getElementById("hero-go");
    if (go) go.addEventListener("click", function (evt) {
      var first = section.querySelectorAll(".step")[1];
      if (!first) return;
      evt.preventDefault();
      var top = section.getBoundingClientRect().top + window.scrollY + (section.offsetHeight - stage.offsetHeight) * centre(1);
      window.scrollTo({ top: top, behavior: reduced ? "auto" : "smooth" });
    });
  }

  // ---------------------------------------------------------------------
  // Evidence: opening sentences computed from the tables (test split, all weather)
  // ---------------------------------------------------------------------
  function row(data, table, split, regime, model, h) {
    return data[table].filter(function (r) {
      return r.split === split && r.regime === regime && r.horizon_h === h && (model === null || r.model === model);
    })[0] || null;
  }

  function writeIntro(data) {
    var el = document.getElementById("ev-years");
    var test = yearsText(data.meta.splits.test), train = yearsText(data.meta.splits.train);
    if (el && test) el.textContent = "Every chart below is computed on forecasts from " + test + "." + (train ? " The model was trained on " + train + " and never saw them." : "");
  }

  function writeResults(data) {
    var hs = data.meta.horizons_h, H = hs[hs.length - 1];
    var testYears = yearsText(data.meta.splits.test);
    var s = row(data, "summary", "test", "all", "sgp4", H), d = row(data, "summary", "test", "all", "dragnet", H);
    var g = row(data, "summary", "test", "all", "gbt", H);
    if (!s || !d || !D.isNum(s.median_abs_km) || !D.isNum(d.median_abs_km)) return;

    var days = Math.round(H / 24), dayWord = days === 7 ? "seven" : String(days);
    document.getElementById("headline-title").textContent = d.median_abs_km < s.median_abs_km
      ? "By day " + dayWord + ", the typical miss is " + shareWords(1 - d.median_abs_km / s.median_abs_km) + " smaller."
      : "By day " + dayWord + ", DragNet does not beat plain SGP4.";
    document.getElementById("hl-story").textContent =
      "Median along-track miss across every " + days + "-day forecast in " + (testYears ? "the " + testYears + " test years" : "the test period") +
      ": " + C.km(s.median_abs_km) + " km with SGP4 alone, " + C.km(d.median_abs_km) + " km after DragNet's correction.";

    var notes = [];
    var worse = hs.filter(function (h) {
      if (h === 0) return false;
      var a = row(data, "summary", "test", "all", "sgp4", h), b = row(data, "summary", "test", "all", "dragnet", h);
      return a && b && D.isNum(a.p90_abs_km) && D.isNum(b.p90_abs_km) && b.p90_abs_km > a.p90_abs_km * 1.005;
    });
    if (worse.length) notes.push("At " + horizonRange(worse) + ", the worst tenth of DragNet's misses are slightly larger than SGP4's own.");
    if (g && D.isNum(g.p90_abs_km) && D.isNum(d.p90_abs_km) && g.p90_abs_km < d.p90_abs_km) {
      notes.push("A simpler baseline, gradient-boosted trees, keeps the worst misses smaller at " + C.horizonLabel(H) + "; tick it in the legend to compare.");
    }
    var aside = document.getElementById("hl-short");
    if (notes.length) aside.innerHTML = "<strong>Where it falls short.</strong> " + esc(notes.join(" "));
    else aside.hidden = true;
  }

  function writeCalibration(data) {
    var hs = data.meta.horizons_h, H = hs[hs.length - 1];
    var early = hs.filter(function (h) { return h >= 24; })[0];
    var a = early != null ? row(data, "coverage", "test", "all", null, early) : null;
    var b = row(data, "coverage", "test", "all", null, H);
    if (!a || !b || !D.isNum(a.cov_1sigma) || !D.isNum(b.cov_1sigma)) return;

    function judge(v) {
      var diff = v - 0.683;
      return Math.abs(diff) <= 0.05 ? "close to the 68% target" : diff > 0 ? "more often than the 68% target, so it is cautious" : "short of the 68% target";
    }
    document.getElementById("cal-story").textContent =
      "Each prediction comes with a 1σ margin, which should contain the true error about 68% of the time. " +
      "At " + C.horizonLabel(early) + " the truth lands inside it " + C.pct(a.cov_1sigma) + " of the time, " + judge(a.cov_1sigma) + ". " +
      "At " + C.horizonLabel(H) + ", only " + C.pct(b.cov_1sigma) + ": the margins are " + (b.cov_1sigma < 0.633 ? "too narrow." : "about right.");

    var test = data.cases.filter(function (c) { return c.split === "test"; });
    var ood = test.filter(function (c) { return c.ood; }).length;
    var why = document.getElementById("cal-why");
    if (test.length && ood) {
      var share = ood / test.length, trainYears = yearsText(data.meta.splits.train), testYears = yearsText(data.meta.splits.test);
      why.innerHTML = "<strong>Why it slips.</strong> " + (share >= 0.5 ? "Most" : "Some") + " of the forecasts in " + esc(testYears || "the test period") +
        " (" + C.pct(share) + ") ran under space weather outside anything seen in " + esc(trainYears ? "the " + trainYears + " training years" : "training") +
        ". A margin can only promise what the model has seen, so DragNet marks those weeks as low-confidence.";
    } else why.hidden = true;
  }

  // The evidence index: highlight the section being read.
  function initIndex() {
    var links = Array.prototype.slice.call(document.querySelectorAll(".ev-index a"));
    if (!links.length || typeof IntersectionObserver === "undefined") return;
    var byId = {};
    links.forEach(function (a) { byId[a.getAttribute("href").slice(1)] = a; });
    var visible = {};
    // a section counts as "being read" while it crosses a band 25–35% down the screen
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) { visible[e.target.id] = e.isIntersecting; });
      var current = Object.keys(byId).filter(function (id) { return visible[id]; })[0];
      links.forEach(function (a) { a.classList.toggle("is-current", a === byId[current]); });
    }, { rootMargin: "-25% 0px -65% 0px" });
    Object.keys(byId).forEach(function (id) { var el = document.getElementById(id); if (el) io.observe(el); });
  }

  function init() {
    var data = DN.app.data;
    initScene(data);
    writeIntro(data);
    writeResults(data);
    writeCalibration(data);
    initIndex();
  }

  DN.story = { init: init };
})();
