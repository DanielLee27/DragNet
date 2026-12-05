// main.js — picks the data source, holds the shared state, starts everything.

(function () {
  "use strict";
  var D = DN.data, C = DN.charts, U = DN.ui, esc = C.esc;

  // ---- 1. choose the data --------------------------------------------------
  // dragnet_data.js (the pipeline's export) wins; sample_data.js is the fallback.
  var usingExport = !!window.DRAGNET_DATA;
  var raw = window.DRAGNET_DATA || window.DRAGNET_SAMPLE;

  if (!raw) {
    document.querySelector("main").innerHTML =
      '<section class="block"><h2>No data file found</h2><p>Put <code>dragnet_data.js</code> (or <code>sample_data.js</code>) ' +
      "in the <code>app/data</code> folder next to this page, then reload.</p></section>";
    document.getElementById("provenance-chip-text").textContent = "No data loaded";
    return;
  }

  var data = D.normalize(raw);
  var synthetic = data.meta.data_kind !== "real";

  DN.app = {
    data: data,
    // Small tag appended to every figure caption so a screenshot of one chart still says what the data is.
    kindTag: synthetic ? '<span class="kind-tag"><span class="provenance__hatch" aria-hidden="true"></span>Synthetic data</span>' : "",
  };

  // ---- 2. shared state: everything the user can change ----------------------
  var horizons = data.meta.horizons_h;
  DN.state = {
    split: "test",                       // test | heldout | val (sections 1 and 2)
    scale: "panel",                      // panel | shared | log (section 1)
    baselines: { mean: false, gbt: false },
    hIdx: Math.max(0, horizons.length - 1),   // forecast length read out in the results and uncertainty charts (starts at the longest)
    calMode: "both",                     // both | raw | adj (section 2)
    sat: null, caseIdx: 0,               // section 3: chosen satellite and forecast
    caseH: null,                         // section 3: horizon index under the pointer (null = last)
    caseBaselines: false,
  };

  // Redraw sections 1 and 2 (they share the split and the selected horizon).
  DN.rerender = function () {
    U.keepFocus(function () { DN.headline.render(); DN.calibration.render(); });
  };

  // ---- 3. provenance: say plainly what the numbers are ----------------------
  function renderProvenance() {
    var chip = document.getElementById("provenance-chip");
    var note = document.getElementById("provenance-note");
    var source = usingExport ? "dragnet_data.js" : "built-in sample";
    document.getElementById("provenance-chip-text").innerHTML =
      (synthetic ? "Synthetic data" : "Real data") + '<span class="provenance__source">' + source + "</span>";
    chip.classList.toggle("provenance--real", !synthetic);
    chip.title = "Loaded from " + (usingExport ? "data/dragnet_data.js" : "data/sample_data.js (dragnet_data.js was not found)");

    // One plain line in the hero; the full note from the data file is in the footer.
    var text;
    if (!usingExport) {
      text = "<strong>These numbers are a built-in sample, not results.</strong> The project's export " +
        "(<code>data/dragnet_data.js</code>) was not found, so the page shows an invented fixture with the same layout.";
    } else if (synthetic) {
      text = "<strong>The space weather is real; the orbit errors are simulated.</strong> They stand in for real precise-orbit data " +
        "while the pipeline is built, so read every chart as a demonstration of the method, not as measured performance.";
    } else {
      text = "Results are computed against precise orbit data for " + data.meta.satellites.length + " satellites.";
    }
    note.innerHTML = (synthetic ? '<span class="provenance__hatch" aria-hidden="true"></span>' : "") + "<span>" + text + "</span>";
    note.classList.toggle("hero__provenance--real", !synthetic);

    // The chip in the rail scrolls up to the full explanation.
    chip.addEventListener("click", function () {
      var smooth = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      note.scrollIntoView({ behavior: smooth ? "smooth" : "auto", block: "center" });
    });
  }

  function renderFooter() {
    var m = data.meta, parts = [];
    if (m.note) parts.push("<p><strong>About the data.</strong> " + esc(m.note) + "</p>");
    var sats = m.satellites.map(function (s) { return esc(s.name) + (s.norad_id ? " (" + esc(s.norad_id) + ")" : "") + (s.role === "heldout" ? ", held out" : ""); });
    if (sats.length) parts.push("<p><strong>Satellites.</strong> " + sats.join("; ") + ".</p>");
    // A split's end date is exclusive. Whole calendar years are written as years
    // ("2014 to 2021"); anything else keeps its exact dates.
    function span(range) {
      var a = String(range[0]).slice(0, 10), b = String(range[1]).slice(0, 10);
      if (/-01-01$/.test(a) && /-01-01$/.test(b)) {
        var y0 = Number(a.slice(0, 4)), y1 = Number(b.slice(0, 4)) - 1;
        return y0 === y1 ? String(y0) : y0 + " to " + y1;
      }
      return esc(a) + " up to " + esc(b);
    }
    var splits = ["train", "val", "test"].filter(function (k) { return Array.isArray(m.splits[k]); }).map(function (k) {
      return { train: "training", val: "validation", test: "test" }[k] + " " + span(m.splits[k]);
    });
    if (splits.length) {
      var list = splits.join("; ");
      parts.push("<p><strong>Split by time.</strong> " + list.charAt(0).toUpperCase() + list.slice(1) + ". Rows are never split at random, because consecutive forecasts overlap.</p>");
    }
    if (m.storm_definition) {
      // start each sentence of the definition with a capital letter
      var def = m.storm_definition.replace(/\.\s*$/, "").replace(/(^|\.\s+)([a-z])/g, function (all, lead, ch) { return lead + ch.toUpperCase(); });
      parts.push("<p><strong>Storm definition.</strong> " + esc(def) + ".</p>");
    }
    var gen = D.parseUTC(m.generated_utc);
    parts.push("<p><strong>Data.</strong> " + (synthetic ? "Synthetic" : "Real") + ", from " + (usingExport ? "data/dragnet_data.js" : "the built-in sample fixture") +
      (isFinite(gen) ? ", generated " + esc(C.dateLabel(gen, true)) : "") + ". " + data.cases.length + " forecasts.</p>");
    document.getElementById("method-facts").innerHTML = parts.join("");
  }

  // ---- 4. go -----------------------------------------------------------------
  renderProvenance();
  renderFooter();
  DN.explorer.init();      // also chooses the starting forecast
  DN.headline.init();
  DN.calibration.init();
  DN.rerender();
  DN.explorer.render();
  DN.explorer.renderHeroRibbon();
  DN.story.init();
})();
