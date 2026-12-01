// ui.js — small reusable controls and the shared colour/label lookups.

(function () {
  "use strict";
  var esc = DN.charts.esc;

  // A row of buttons where exactly one is "on" (like radio buttons).
  //   holder   the element to fill
  //   options  [{ value, label, title? }]
  //   current  the selected value
  //   onPick   called with the new value when the user chooses one
  function segmented(holder, options, current, onPick) {
    if (!holder) return;
    holder.innerHTML = options.map(function (o) {
      var on = o.value === current;
      return '<button type="button" class="seg__btn' + (on ? " is-on" : "") + '" aria-pressed="' + on + '" data-value="' + esc(o.value) + '"' +
        (o.title ? ' title="' + esc(o.title) + '"' : "") + ">" + esc(o.label) + "</button>";
    }).join("");
    Array.prototype.forEach.call(holder.querySelectorAll("button"), function (btn, i) {
      btn.addEventListener("click", function () { onPick(options[i].value); });
    });
  }

  // Re-rendering replaces buttons and checkboxes with fresh copies, which would
  // drop keyboard focus. This runs a render function and then puts focus back
  // on the control with the same data-value inside the same container.
  function keepFocus(renderFn) {
    var active = document.activeElement;
    var holder = active && active.closest ? active.closest(".seg, .chips, .legend") : null;
    var value = holder ? active.getAttribute("data-value") : null;
    renderFn();
    if (holder && value !== null) {
      var again = Array.prototype.filter.call(holder.querySelectorAll("[data-value]"), function (el) {
        return el.getAttribute("data-value") === value;
      })[0];
      if (again) again.focus();
    }
  }

  // Plain-language names for splits and regimes.
  var SPLIT_LABEL = { test: "Test period", heldout: "Held-out satellite", val: "Validation block" };
  var REGIME_LABEL = { quiet: "Quiet periods", storm: "Storm periods", all: "All periods" };

  // Model display info. Colours live in CSS (classes .m-sgp4, .m-dragnet, …);
  // labels come from the data file when it provides them.
  var MODEL_ORDER = ["sgp4", "mean", "gbt", "dragnet"];
  var MODEL_FALLBACK = { sgp4: "SGP4 alone", mean: "Mean correction", gbt: "Gradient-boosted trees", dragnet: "SGP4 + DragNet" };
  function modelLabel(data, key) {
    var found = data.meta.models.filter(function (m) { return m.key === key; })[0];
    return (found && found.label) || MODEL_FALLBACK[key] || key;
  }

  function satellite(data, key) {
    return data.meta.satellites.filter(function (s) { return s.key === key; })[0] || { key: key, name: key || "Unknown satellite", role: "train" };
  }

  DN.ui = {
    segmented: segmented, keepFocus: keepFocus,
    SPLIT_LABEL: SPLIT_LABEL, REGIME_LABEL: REGIME_LABEL,
    MODEL_ORDER: MODEL_ORDER, modelLabel: modelLabel, satellite: satellite,
  };
})();
