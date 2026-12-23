/* PROTEUS project page: interactive layer. Vanilla JS, no dependencies except 3Dmol for the viewer. */
(function () {
  "use strict";
  var D = window.PROTEUS_DATA;
  var NS = "http://www.w3.org/2000/svg";
  var $ = function (id) { return document.getElementById(id); };

  // ── helpers ────────────────────────────────────────────────────────
  function cv(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
  function isDark() { return document.documentElement.getAttribute("data-theme") === "dark"; }
  function S(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function T(parent, x, y, str, attrs) {
    var t = S("text", Object.assign({ x: x, y: y }, attrs || {}), parent);
    t.textContent = str;
    return t;
  }
  function lin(d0, d1, r0, r1) {
    var f = function (v) { return r0 + (v - d0) / (d1 - d0) * (r1 - r0); };
    f.inv = function (p) { return d0 + (p - r0) / (r1 - r0) * (d1 - d0); };
    return f;
  }
  function ticks(lo, hi, n) {
    var span = hi - lo, step = Math.pow(10, Math.floor(Math.log10(span / n)));
    var err = span / n / step;
    if (err >= 7.5) step *= 10; else if (err >= 3.5) step *= 5; else if (err >= 1.5) step *= 2;
    var out = [], v = Math.ceil(lo / step - 1e-9) * step;
    for (; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function quantile(sorted, q) {
    var p = (sorted.length - 1) * q, b = Math.floor(p), r = p - b;
    return sorted[b + 1] !== undefined ? sorted[b] + r * (sorted[b + 1] - sorted[b]) : sorted[b];
  }
  function boxStats(vals) {
    var s = vals.slice().sort(function (a, b) { return a - b; });
    var q1 = quantile(s, 0.25), q2 = quantile(s, 0.5), q3 = quantile(s, 0.75), iqr = q3 - q1;
    var lo = s.find(function (v) { return v >= q1 - 1.5 * iqr; });
    var hi = s.slice().reverse().find(function (v) { return v <= q3 + 1.5 * iqr; });
    return { q1: q1, med: q2, q3: q3, lo: lo, hi: hi };
  }
  function jitter(i) { var x = Math.sin(i * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x) - 0.5; }
  function fmt(v, d) { return v.toFixed(d).replace("-", "−"); }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function hexRgb(h) { h = h.replace("#", ""); return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)]; }
  function rgba(hex, a) { var c = hexRgb(hex); return "rgba(" + c[0] + "," + c[1] + "," + c[2] + "," + a + ")"; }

  var RAMP_LIGHT = ["#e9e6ef", "#c9aeea", "#9a6fd3", "#6a38a8", "#3a1570"];
  var RAMP_DARK = ["#4a4563", "#63429c", "#8a5fcb", "#b896ea", "#efe4ff"];
  function ramp() { return isDark() ? RAMP_DARK : RAMP_LIGHT; }
  function rampRgb(t) {
    var r = ramp(); t = Math.max(0, Math.min(1, t)) * (r.length - 1);
    var i = Math.min(r.length - 2, Math.floor(t)), f = t - i, a = hexRgb(r[i]), b = hexRgb(r[i + 1]);
    return [0, 1, 2].map(function (k) { return Math.round(a[k] + (b[k] - a[k]) * f); });
  }
  function rampInt(t) { var c = rampRgb(t); return (c[0] << 16) | (c[1] << 8) | c[2]; }

  function frame(container, H, m) {
    container.innerHTML = "";
    var W = Math.max(280, container.clientWidth);
    var svg = S("svg", { width: W, height: H, viewBox: "0 0 " + W + " " + H, role: "img" }, container);
    var g = S("g", { transform: "translate(" + m.l + "," + m.t + ")" }, svg);
    return { svg: svg, g: g, W: W, H: H, iw: W - m.l - m.r, ih: H - m.t - m.b, m: m };
  }
  function yAxis(f, y, tk, dec, title) {
    tk.forEach(function (v) {
      S("line", { x1: 0, x2: f.iw, y1: y(v), y2: y(v), "class": "gridline" }, f.g);
      T(f.g, -8, y(v) + 4, fmt(v, dec), { "text-anchor": "end" });
    });
    if (title) T(f.g, 0, 0, title, { "class": "axis-title", "text-anchor": "middle", transform: "translate(" + (-f.m.l + 13) + "," + f.ih / 2 + ") rotate(-90)" });
  }
  function xAxis(f, x, tk, dec, title, labels) {
    S("line", { x1: 0, x2: f.iw, y1: f.ih, y2: f.ih, "class": "axisline" }, f.g);
    tk.forEach(function (v, i) {
      S("line", { x1: x(v), x2: x(v), y1: f.ih, y2: f.ih + 4, "class": "axisline" }, f.g);
      T(f.g, x(v), f.ih + 17, labels ? labels[i] : fmt(v, dec), { "text-anchor": "middle" });
    });
    if (title) T(f.g, f.iw / 2, f.ih + 34, title, { "class": "axis-title", "text-anchor": "middle" });
  }

  // tooltip
  var tip = $("tip");
  function showTip(evt, html) {
    tip.innerHTML = html; tip.classList.add("on");
    var r = tip.getBoundingClientRect(), x = evt.clientX + 14, y = evt.clientY + 14;
    if (x + r.width > innerWidth - 8) x = evt.clientX - r.width - 14;
    if (y + r.height > innerHeight - 8) y = evt.clientY - r.height - 14;
    tip.style.left = Math.max(4, x) + "px"; tip.style.top = Math.max(4, y) + "px";
  }
  function hideTip() { tip.classList.remove("on"); }
  function local(evt, f) {
    var r = f.svg.getBoundingClientRect();
    return [(evt.clientX - r.left) * f.W / r.width - f.m.l, (evt.clientY - r.top) * f.H / r.height - f.m.t];
  }

  // ── 1. protein explorer ────────────────────────────────────────────
  var ex = { i: 0, colour: "proteus", viewer: null, ca: [], shape: null, charts: [] };

  function ssSegments(pdb) {
    var out = [], m;
    pdb.split("\n").forEach(function (l) {
      if ((m = /^HELIX\s+\d+\s+\S+\s+\w{3}\s+\w\s*(-?\d+)\s+\w{3}\s+\w\s*(-?\d+)/.exec(l))) out.push(["H", +m[1], +m[2]]);
      else if ((m = /^SHEET\s+\d+\s+\S+\s*\d+\s+\w{3}\s+\w\s*(-?\d+)\s+\w{3}\s+\w\s*(-?\d+)/.exec(l))) out.push(["E", +m[1], +m[2]]);
    });
    return out;
  }
  function norm01(vals, clipQ) {
    var s = vals.slice().sort(function (a, b) { return a - b; });
    var lo = s[0], hi = clipQ ? quantile(s, clipQ) : s[s.length - 1];
    return vals.map(function (v) { return Math.max(0, Math.min(1, (v - lo) / (hi - lo || 1))); });
  }

  function buildExTabs() {
    var box = $("exTabs");
    D.examples.forEach(function (e, i) {
      var b = document.createElement("button");
      b.className = "tab"; b.type = "button"; b.setAttribute("role", "tab");
      b.innerHTML = esc(e.label) + " <small>ρ " + fmt(e.rho, 2) + "</small>";
      b.addEventListener("click", function () { ex.i = i; renderExplorer(); });
      box.appendChild(b);
    });
    $("colourSeg").querySelectorAll("button").forEach(function (b) {
      b.addEventListener("click", function () {
        ex.colour = b.dataset.v;
        $("colourSeg").querySelectorAll("button").forEach(function (o) { o.setAttribute("aria-pressed", o === b); });
        colourViewer();
      });
    });
  }

  function colourViewer() {
    var e = D.examples[ex.i];
    $("rampWhat").textContent = ex.colour === "proteus" ? "PROTEUS displacement" : "MD RMSF (capped at the 95th percentile)";
    document.querySelector(".rampbar .bar").style.background = "linear-gradient(90deg," + ramp().join(",") + ")";
    if (!ex.viewer) return;
    var vals = ex.colour === "proteus" ? norm01(e.proteus) : norm01(e.rmsf, 0.95);
    var idx = ex.resIndex;
    ex.viewer.setStyle({}, { cartoon: { colorfunc: function (a) { var k = idx[a.resi]; return rampInt(k === undefined ? 0 : vals[k]); }, thickness: 0.45 } });
    ex.viewer.render();
  }

  function initViewer() {
    var e = D.examples[ex.i], host = $("viewer");
    if (!window.$3Dmol) { host.innerHTML = '<p class="muted" style="padding:20px">The 3D viewer could not be loaded.</p>'; return; }
    try {
      if (!ex.viewer) ex.viewer = window.$3Dmol.createViewer(host, { backgroundColor: cv("--surface"), antialias: true });
      var v = ex.viewer;
      v.removeAllModels(); v.removeAllShapes(); ex.shape = null;
      v.setBackgroundColor(cv("--surface"));
      var model = v.addModel(e.pdb, "pdb");
      ex.ca = model.selectedAtoms({ atom: "CA" });
      ex.resIndex = {};
      ex.ca.forEach(function (a, k) { ex.resIndex[a.resi] = k; });
      v.setHoverDuration(40);
      v.setHoverable({}, true, function (atom) { var k = ex.resIndex[atom.resi]; if (k !== undefined) setHover(k, true); }, function () { setHover(null, true); });
      colourViewer();
      v.zoomTo(); v.zoom(1.08); v.render();
    } catch (err) {
      host.innerHTML = '<p class="muted" style="padding:20px">The 3D viewer needs WebGL, which is not available in this browser.</p>';
      ex.viewer = null;
    }
  }

  function profileChart(container, vals, o) {
    var f = frame(container, o.H, { l: 54, r: 10, t: 10, b: o.showX ? 38 : (o.ss ? 16 : 6) });
    var n = vals.length, x = lin(1, n, 0, f.iw);
    var lo = o.zero ? 0 : Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
    var pad = (hi - lo) * 0.08; if (!o.zero) lo -= pad; hi += pad;
    var y = lin(lo, hi, f.ih, 0);
    yAxis(f, y, ticks(lo, hi, 3).filter(function (v) { return v >= lo; }), o.dec, o.title);
    if (o.showX) xAxis(f, x, ticks(1, n, 6).filter(function (v) { return v >= 1; }), 0, "Residue");
    var d = vals.map(function (v, i) { return (i ? "L" : "M") + x(i + 1).toFixed(1) + "," + y(v).toFixed(1); }).join("");
    S("path", { d: d, fill: "none", stroke: o.color, "stroke-width": 2, "stroke-linejoin": "round" }, f.g);
    if (o.ss) {
      o.ss.forEach(function (s) {
        var a = Math.max(1, s[1]), b = Math.min(n, s[2]);
        S("rect", { x: x(a), y: f.ih + 5, width: Math.max(1.5, x(b) - x(a)), height: 6, rx: 2, fill: s[0] === "H" ? cv("--neutral") : cv("--neutral-soft") }, f.g);
      });
    }
    var cross = S("line", { y1: 0, y2: f.ih, stroke: cv("--muted"), "stroke-width": 1, visibility: "hidden" }, f.g);
    var dot = S("circle", { r: 4.5, fill: o.color, stroke: cv("--surface"), "stroke-width": 2, visibility: "hidden" }, f.g);
    var hit = S("rect", { x: 0, y: 0, width: f.iw, height: f.ih + (o.ss ? 12 : 0), fill: "transparent" }, f.g);
    hit.addEventListener("pointermove", function (evt) {
      var p = local(evt, f); setHover(Math.max(0, Math.min(n - 1, Math.round(x.inv(p[0])) - 1)));
    });
    hit.addEventListener("pointerleave", function () { setHover(null); });
    return {
      hover: function (i) {
        var vis = i === null ? "hidden" : "visible";
        cross.setAttribute("visibility", vis); dot.setAttribute("visibility", vis);
        if (i !== null) { cross.setAttribute("x1", x(i + 1)); cross.setAttribute("x2", x(i + 1)); dot.setAttribute("cx", x(i + 1)); dot.setAttribute("cy", y(vals[i])); }
      }
    };
  }

  function setHover(i, fromViewer) {
    var e = D.examples[ex.i];
    ex.charts.forEach(function (c) { c.hover(i); });
    $("exHover").innerHTML = i === null ? "" :
      "residue <b>" + (i + 1) + "</b> (" + esc(e.aa[i] || "") + ") · PROTEUS <b>" + fmt(e.proteus[i], 0) + "</b> · RMSF <b>" + fmt(e.rmsf[i], 2) + " Å</b>";
    if (!ex.viewer) return;
    if (ex.shape) { ex.viewer.removeShape(ex.shape); ex.shape = null; }
    if (i !== null && ex.ca[i]) {
      var a = ex.ca[i];
      ex.shape = ex.viewer.addSphere({ center: { x: a.x, y: a.y, z: a.z }, radius: 1.7, color: cv("--gold"), opacity: 0.95 });
    }
    ex.viewer.render();
  }

  function renderExplorer(keepViewer) {
    var e = D.examples[ex.i];
    $("exTabs").querySelectorAll(".tab").forEach(function (b, i) { b.setAttribute("aria-selected", i === ex.i); });
    $("exRho").textContent = fmt(e.rho, 3);
    $("exWhy").innerHTML = "<b>" + esc(e.label) + "</b>, " + e.n + " residues: " + esc(e.why) + ". Structure from ATLAS, backbone only.";
    $("exHover").textContent = "";
    var ss = ssSegments(e.pdb);
    ex.charts = [
      profileChart($("chProf"), e.proteus, { H: 176, color: cv("--accent2"), title: "PROTEUS", dec: 0, ss: ss }),
      profileChart($("chRmsf"), e.rmsf, { H: 190, color: cv("--c-rmsf"), title: "RMSF (Å)", dec: 1, zero: true, showX: true })
    ];
    if (!keepViewer) initViewer(); else if (ex.viewer) { ex.viewer.setBackgroundColor(cv("--surface")); colourViewer(); }
    renderHist();
  }

  function renderHist() {
    var e = D.examples[ex.i];
    var f = frame($("chHist"), 230, { l: 54, r: 14, t: 26, b: 40 });
    var step = 0.05, lo = -0.4, hi = 0.9, nb = Math.round((hi - lo) / step), bins = new Array(nb).fill(0);
    D.atlasRho.forEach(function (r) { var b = Math.min(nb - 1, Math.max(0, Math.floor((r[1] - lo) / step + 1e-9))); bins[b]++; });
    var x = lin(lo, hi, 0, f.iw), ymax = Math.max.apply(null, bins) * 1.08, y = lin(0, ymax, f.ih, 0);
    yAxis(f, y, ticks(0, ymax, 4), 0, "Proteins");
    xAxis(f, x, ticks(lo, hi, 7), 1, f.iw < 480 ? "Within-protein ρ, PROTEUS against MD RMSF" : "Within-protein Spearman ρ between the PROTEUS profile and MD RMSF");
    var sel = Math.min(nb - 1, Math.max(0, Math.floor((e.rho - lo) / step + 1e-9)));
    bins.forEach(function (c, b) {
      if (!c) return;
      var x0 = x(lo + b * step) + 1, w = x(lo + (b + 1) * step) - x(lo + b * step) - 2, y0 = y(c);
      var r = Math.min(4, w / 2, (f.ih - y0));
      var p = "M" + x0 + "," + f.ih + "V" + (y0 + r) + "Q" + x0 + "," + y0 + " " + (x0 + r) + "," + y0 + "H" + (x0 + w - r) + "Q" + (x0 + w) + "," + y0 + " " + (x0 + w) + "," + (y0 + r) + "V" + f.ih + "Z";
      var bar = S("path", { d: p, fill: b === sel ? cv("--accent2") : cv("--neutral-soft") }, f.g);
      var hit = S("rect", { x: x0 - 1, y: 0, width: w + 2, height: f.ih, fill: "transparent" }, f.g);
      hit.addEventListener("pointermove", function (evt) {
        bar.setAttribute("opacity", 0.75);
        showTip(evt, "<b>ρ " + fmt(lo + b * step, 2) + " to " + fmt(lo + (b + 1) * step, 2) + "</b><br>" + c + " proteins" + (b === sel ? '<br><span class="t2">contains ' + esc(e.label) + "</span>" : ""));
      });
      hit.addEventListener("pointerleave", function () { bar.removeAttribute("opacity"); hideTip(); });
    });
    S("line", { x1: x(0), x2: x(0), y1: 0, y2: f.ih, stroke: cv("--neutral"), "stroke-width": 1 }, f.g);
    S("line", { x1: x(0.396), x2: x(0.396), y1: -4, y2: f.ih, stroke: cv("--ink2"), "stroke-width": 1.5, "stroke-dasharray": "4 3", "pointer-events": "none" }, f.g);
    var sx = x(e.rho), nearMed = Math.abs(e.rho - 0.396) < 0.12;
    T(f.g, x(0.396) + (nearMed && e.rho > 0.396 ? -6 : 6), -10, "median 0.396", { "class": "val", "text-anchor": nearMed && e.rho > 0.396 ? "end" : "start" });
    T(f.g, x(0) - 6, -10, "ρ = 0", { "class": "val", "text-anchor": "end" });
    S("line", { x1: sx, x2: sx, y1: 12, y2: y(bins[sel]) - 4, stroke: cv("--accent2"), "stroke-width": 1.5, "pointer-events": "none" }, f.g);
    S("path", { d: "M" + sx + "," + (y(bins[sel]) - 3) + "l-4.5,-7h9z", fill: cv("--accent2"), "pointer-events": "none" }, f.g);
    var right = sx > f.iw - 110 || (nearMed && e.rho <= 0.396);
    T(f.g, sx + (right ? -7 : 7), 16, e.label + " · " + fmt(e.rho, 2), { "class": "lab", "text-anchor": right ? "end" : "start", "paint-order": "stroke", stroke: cv("--surface"), "stroke-width": 4, "pointer-events": "none" });
  }

  // ── 2. continuum ───────────────────────────────────────────────────
  var CLASS_COL = { denovo: "--c-denovo", natural: "--c-natural", monostate: "--c-mono", foldswitch: "--c-fs", idp: "--c-idp" };
  var CLASS_LAB = { denovo: ["De novo", "designed"], natural: ["Natural", "single-domain"], monostate: ["Monostate", ""], foldswitch: ["Fold-switching", ""], idp: ["IDPs that fold", "upon binding"] };

  var CLASS_SHORT = { denovo: "De novo", natural: "Natural", monostate: "Mono.", foldswitch: "Fold-sw.", idp: "IDP" };

  function renderContinuum() {
    var f = frame($("chCont"), 400, { l: 58, r: 10, t: 14, b: 62 });
    var k = D.classes.length, band = f.iw / k, y = lin(1.0, 1.72, f.ih, 0);
    yAxis(f, y, [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7], 1, "PROTEUS score (max / mean)");
    S("line", { x1: 0, x2: f.iw, y1: f.ih, y2: f.ih, "class": "axisline" }, f.g);
    var pts = [], surface = cv("--surface");
    var leg = $("contLegend"); leg.innerHTML = "";
    D.classes.forEach(function (c, ci) {
      var col = cv(CLASS_COL[c.key]), cx = band * (ci + 0.5), jw = Math.min(band * 0.62, 150);
      var bs = boxStats(c.pts.map(function (p) { return p[1]; }));
      c.pts.forEach(function (p, i) {
        var px = cx + jitter(i + ci * 1000) * jw, py = y(p[1]);
        S("circle", { cx: px.toFixed(1), cy: py.toFixed(1), r: 2.6, fill: col, "fill-opacity": isDark() ? 0.62 : 0.42 }, f.g);
        pts.push([px, py, p, c]);
      });
      var bw = Math.min(band * 0.42, 96);
      S("line", { x1: cx, x2: cx, y1: y(bs.hi), y2: y(bs.q3), stroke: col, "stroke-width": 2 }, f.g);
      S("line", { x1: cx, x2: cx, y1: y(bs.q1), y2: y(bs.lo), stroke: col, "stroke-width": 2 }, f.g);
      S("rect", { x: cx - bw / 2, y: y(bs.q3), width: bw, height: y(bs.q1) - y(bs.q3), rx: 3, fill: surface, "fill-opacity": 0.72, stroke: col, "stroke-width": 2 }, f.g);
      S("line", { x1: cx - bw / 2, x2: cx + bw / 2, y1: y(bs.med), y2: y(bs.med), stroke: col, "stroke-width": 3 }, f.g);
      if (band < 125) {
        T(f.g, cx, f.ih + 19, CLASS_SHORT[c.key], { "class": "lab", "text-anchor": "middle", "font-size": 11.5 });
        T(f.g, cx, f.ih + 35, fmt(bs.med, 2), { "text-anchor": "middle" });
      } else {
        T(f.g, cx, f.ih + 19, CLASS_LAB[c.key][0], { "class": "lab", "text-anchor": "middle" });
        if (CLASS_LAB[c.key][1]) T(f.g, cx, f.ih + 34, CLASS_LAB[c.key][1], { "class": "lab", "text-anchor": "middle" });
        T(f.g, cx, f.ih + (CLASS_LAB[c.key][1] ? 50 : 35), "n = " + c.n + " · median " + fmt(bs.med, 2), { "text-anchor": "middle" });
      }
      var li = document.createElement("span");
      li.innerHTML = '<i style="background:' + col + '"></i>' + esc(c.label) + ' <span class="muted">(' + esc(c.sub) + ")</span>";
      leg.appendChild(li);
    });
    var ring = S("circle", { r: 6, fill: "none", stroke: cv("--ink"), "stroke-width": 2, visibility: "hidden", "pointer-events": "none" }, f.g);
    var hit = S("rect", { x: 0, y: 0, width: f.iw, height: f.ih, fill: "transparent" }, f.g);
    hit.addEventListener("pointermove", function (evt) {
      var p = local(evt, f), best = null, bd = 18 * 18;
      for (var i = 0; i < pts.length; i++) { var dx = pts[i][0] - p[0], dy = pts[i][1] - p[1], d = dx * dx + dy * dy; if (d < bd) { bd = d; best = pts[i]; } }
      if (!best) { ring.setAttribute("visibility", "hidden"); hideTip(); return; }
      ring.setAttribute("cx", best[0]); ring.setAttribute("cy", best[1]); ring.setAttribute("visibility", "visible");
      showTip(evt, "<b>" + esc(best[2][0]) + "</b><br>" + esc(best[3].label) + '<br><span class="t2">score / mean ' + fmt(best[2][1], 3) + " · " + best[2][2] + " residues</span>");
    });
    hit.addEventListener("pointerleave", function () { ring.setAttribute("visibility", "hidden"); hideTip(); });
  }

  // ── 3. benchmarks ──────────────────────────────────────────────────
  var bm = { i: 0, len: false, dist: null };

  function roc(pos, neg) {
    var all = pos.map(function (v) { return [v, 1]; }).concat(neg.map(function (v) { return [v, 0]; })).sort(function (a, b) { return b[0] - a[0]; });
    var P = pos.length, N = neg.length, tp = 0, fp = 0, pts = [[0, 0, Infinity]], i = 0, auc = 0;
    while (i < all.length) {
      var v = all[i][0], px = fp / N, py = tp / P;
      while (i < all.length && all[i][0] === v) { if (all[i][1]) tp++; else fp++; i++; }
      auc += (fp / N - px) * (tp / P + py) / 2;
      pts.push([fp / N, tp / P, v]);
    }
    return { pts: pts, auc: auc };
  }

  function buildBmTabs() {
    var box = $("bmTabs");
    D.benchmarks.forEach(function (b, i) {
      var t = document.createElement("button");
      t.className = "tab"; t.type = "button"; t.setAttribute("role", "tab");
      t.innerHTML = esc(b.title) + " <small>" + fmt(b.auroc, 3) + "</small>";
      t.addEventListener("click", function () { bm.i = i; renderBench(); });
      box.appendChild(t);
    });
    $("lenToggle").addEventListener("change", function (e) { bm.len = e.target.checked; renderBench(); });
  }

  function renderBench() {
    var b = D.benchmarks[bm.i];
    $("bmTabs").querySelectorAll(".tab").forEach(function (t, i) { t.setAttribute("aria-selected", i === bm.i); });
    var sc = function (a) { return a.map(function (r) { return r[1]; }); }, ln = function (a) { return a.map(function (r) { return r[2]; }); };
    var r1 = roc(sc(b.pos), sc(b.neg)), r2 = roc(ln(b.pos), ln(b.neg));
    $("bmStats").innerHTML =
      "<span>AUROC <b>" + fmt(b.auroc, 3) + "</b> [" + fmt(b.ci[0], 3) + ", " + fmt(b.ci[1], 3) + "]</span>" +
      "<span>" + esc(b.posName) + " <b>" + b.pos.length + "</b> · " + esc(b.negName) + " <b>" + b.neg.length + "</b></span>" +
      "<span>length alone <b>" + fmt(b.lenAuroc, 3) + "</b></span>";
    $("bmNote").textContent = b.note;

    // ROC
    var cont = $("chRoc"), side = Math.min(420, Math.max(280, cont.clientWidth));
    var f = frame(cont, side, { l: 50, r: 14, t: 12, b: 42 });
    var x = lin(0, 1, 0, f.iw), y = lin(0, 1, f.ih, 0), tk = [0, 0.25, 0.5, 0.75, 1];
    yAxis(f, y, tk, 2, "True positive rate");
    xAxis(f, x, tk, 2, "False positive rate");
    S("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), stroke: cv("--neutral-soft"), "stroke-width": 1.5, "stroke-dasharray": "4 4" }, f.g);
    var path = function (r) { return r.pts.map(function (p, i) { return (i ? "L" : "M") + x(p[0]).toFixed(1) + "," + y(p[1]).toFixed(1); }).join(""); };
    if (bm.len) S("path", { d: path(r2), fill: "none", stroke: cv("--neutral"), "stroke-width": 2, "stroke-linejoin": "round" }, f.g);
    S("path", { d: path(r1), fill: "none", stroke: cv("--accent2"), "stroke-width": 2.5, "stroke-linejoin": "round" }, f.g);
    var lg = S("g", { transform: "translate(" + (f.iw - 178) + "," + (f.ih - (bm.len ? 62 : 44)) + ")" }, f.g), ly = 0;
    var item = function (col, dash, label) {
      S("line", { x1: 0, x2: 18, y1: ly, y2: ly, stroke: col, "stroke-width": 2.5, "stroke-dasharray": dash || "" }, lg);
      T(lg, 25, ly + 4, label, { "class": "val" }); ly += 18;
    };
    item(cv("--accent2"), "", "PROTEUS, AUROC " + fmt(b.auroc, 3));
    if (bm.len) item(cv("--neutral"), "", "Length alone, " + fmt(b.lenAuroc, 3));
    item(cv("--neutral-soft"), "4 4", "Chance");
    var dot = S("circle", { r: 5, fill: cv("--accent2"), stroke: cv("--surface"), "stroke-width": 2, visibility: "hidden" }, f.g);
    var hit = S("rect", { x: 0, y: 0, width: f.iw, height: f.ih, fill: "transparent" }, f.g);
    hit.addEventListener("pointermove", function (evt) {
      var p = local(evt, f), fx = Math.max(0, Math.min(1, x.inv(p[0]))), best = r1.pts[1], bd = 9;
      for (var i = 1; i < r1.pts.length; i++) { var d = Math.abs(r1.pts[i][0] - fx) + 0.25 * Math.abs(y(r1.pts[i][1]) - p[1]) / f.ih; if (d < bd) { bd = d; best = r1.pts[i]; } }
      dot.setAttribute("cx", x(best[0])); dot.setAttribute("cy", y(best[1])); dot.setAttribute("visibility", "visible");
      if (bm.dist) bm.dist(best[2]);
      showTip(evt, "<b>PROTEUS score ≥ " + fmt(best[2], 0) + "</b><br>sensitivity " + fmt(best[1], 2) + " · specificity " + fmt(1 - best[0], 2) + '<br><span class="t2">threshold shown on the right</span>');
    });
    hit.addEventListener("pointerleave", function () { dot.setAttribute("visibility", "hidden"); if (bm.dist) bm.dist(null); hideTip(); });

    // distributions
    var g = frame($("chDist"), side, { l: 14, r: 14, t: 12, b: 42 });
    var all = sc(b.pos).concat(sc(b.neg)), lo = Math.floor(Math.min.apply(null, all) / 50) * 50, hi = Math.ceil(Math.max.apply(null, all) / 50) * 50;
    var xs = lin(lo, hi, 0, g.iw), rowH = g.ih / 2, pts = [];
    ticks(lo, hi, 5).forEach(function (v) { S("line", { x1: xs(v), x2: xs(v), y1: 0, y2: g.ih, "class": "gridline" }, g.g); });
    xAxis(g, xs, ticks(lo, hi, 5), 0, "PROTEUS score");
    [[b.pos, b.posName, cv("--accent2")], [b.neg, b.negName, cv("--neutral")]].forEach(function (row, ri) {
      var cy = rowH * (ri + 0.5) + 8, bs = boxStats(sc(row[0])), col = row[2], jw = rowH * 0.5;
      T(g.g, 0, rowH * ri + 14, row[1] + " (n = " + row[0].length + ")", { "class": "lab" });
      row[0].forEach(function (p, i) {
        var px = xs(p[1]), py = cy + jitter(i + ri * 500) * jw;
        S("circle", { cx: px.toFixed(1), cy: py.toFixed(1), r: 2.8, fill: col, "fill-opacity": isDark() ? 0.7 : 0.45 }, g.g);
        pts.push([px, py, p, row[1]]);
      });
      var bh = 26;
      S("line", { x1: xs(bs.lo), x2: xs(bs.q1), y1: cy, y2: cy, stroke: col, "stroke-width": 2 }, g.g);
      S("line", { x1: xs(bs.q3), x2: xs(bs.hi), y1: cy, y2: cy, stroke: col, "stroke-width": 2 }, g.g);
      S("rect", { x: xs(bs.q1), y: cy - bh / 2, width: xs(bs.q3) - xs(bs.q1), height: bh, rx: 3, fill: cv("--surface"), "fill-opacity": 0.7, stroke: col, "stroke-width": 2 }, g.g);
      S("line", { x1: xs(bs.med), x2: xs(bs.med), y1: cy - bh / 2, y2: cy + bh / 2, stroke: col, "stroke-width": 3 }, g.g);
    });
    var thr = S("line", { y1: 0, y2: g.ih, stroke: cv("--ink"), "stroke-width": 1.5, "stroke-dasharray": "5 3", visibility: "hidden", "pointer-events": "none" }, g.g);
    bm.dist = function (v) {
      if (v === null || !isFinite(v)) { thr.setAttribute("visibility", "hidden"); return; }
      thr.setAttribute("x1", xs(v)); thr.setAttribute("x2", xs(v)); thr.setAttribute("visibility", "visible");
    };
    var ring = S("circle", { r: 6, fill: "none", stroke: cv("--ink"), "stroke-width": 2, visibility: "hidden", "pointer-events": "none" }, g.g);
    var hit2 = S("rect", { x: 0, y: 0, width: g.iw, height: g.ih, fill: "transparent" }, g.g);
    hit2.addEventListener("pointermove", function (evt) {
      var p = local(evt, g), best = null, bd = 16 * 16;
      for (var i = 0; i < pts.length; i++) { var dx = pts[i][0] - p[0], dy = pts[i][1] - p[1], d = dx * dx + dy * dy; if (d < bd) { bd = d; best = pts[i]; } }
      if (!best) { ring.setAttribute("visibility", "hidden"); hideTip(); return; }
      ring.setAttribute("cx", best[0]); ring.setAttribute("cy", best[1]); ring.setAttribute("visibility", "visible");
      showTip(evt, "<b>" + esc(best[2][0]) + "</b><br>" + esc(best[3]) + '<br><span class="t2">score ' + fmt(best[2][1], 0) + " · " + best[2][2] + " residues</span>");
    });
    hit2.addEventListener("pointerleave", function () { ring.setAttribute("visibility", "hidden"); hideTip(); });
  }

  function renderBaselines() {
    var rows = D.baselines, rh = 32, vals = [];
    var small = $("chBase").clientWidth < 560;
    var f = frame($("chBase"), rows.length * rh + 58, { l: small ? 172 : 196, r: 46, t: 20, b: 38 });
    var x = lin(0.4, 0.85, 0, f.iw);
    [0.4, 0.5, 0.6, 0.7, 0.8].forEach(function (v) {
      S("line", { x1: x(v), x2: x(v), y1: 0, y2: f.ih, "class": "gridline" }, f.g);
      T(f.g, x(v), f.ih + 17, fmt(v, 1), { "text-anchor": "middle" });
    });
    T(f.g, f.iw / 2, f.ih + 34, small ? "AUROC" : "AUROC, fold-switching against monostate", { "class": "axis-title", "text-anchor": "middle" });
    rows.forEach(function (r, i) {
      var cy = i * rh + rh / 2, h = 18, x0 = x(0.5), x1 = x(r[1]), w = Math.abs(x1 - x0);
      var col = r[2] === "ours" ? cv("--accent") : r[2] === "ours2" ? cv("--accent3") : cv("--neutral");
      var rr = Math.min(4, w), dir = x1 >= x0 ? 1 : -1;
      var d = "M" + x0 + "," + (cy - h / 2) + "H" + (x1 - dir * rr) + "Q" + x1 + "," + (cy - h / 2) + " " + x1 + "," + (cy - h / 2 + rr) + "V" + (cy + h / 2 - rr) + "Q" + x1 + "," + (cy + h / 2) + " " + (x1 - dir * rr) + "," + (cy + h / 2) + "H" + x0 + "Z";
      var bar = S("path", { d: d, fill: col }, f.g);
      T(f.g, -10, cy + 4, r[0], { "class": r[2] === "ours" ? "lab" : "val", "text-anchor": "end" });
      vals.push(T(f.g, Math.max(x0, x1) + 7, cy + 4, fmt(r[1], 3), { "class": "val", "pointer-events": "none", "paint-order": "stroke", stroke: cv("--surface"), "stroke-width": 3, "stroke-linejoin": "round" }));
      var hit = S("rect", { x: -f.m.l, y: i * rh, width: f.W, height: rh, fill: "transparent" }, f.g);
      hit.addEventListener("pointermove", function (evt) {
        bar.setAttribute("opacity", 0.8);
        showTip(evt, "<b>" + esc(r[0]) + "</b><br>AUROC " + fmt(r[1], 3) + '<br><span class="t2">' + (r[1] >= 0.689 ? "at or above" : "below") + " the length-only baseline (0.69)</span>");
      });
      hit.addEventListener("pointerleave", function () { bar.removeAttribute("opacity"); hideTip(); });
    });
    S("line", { x1: x(0.5), x2: x(0.5), y1: -4, y2: f.ih, stroke: cv("--neutral"), "stroke-width": 1.5, "pointer-events": "none" }, f.g);
    T(f.g, x(0.5) + (small ? 3 : 0), -8, "chance", { "text-anchor": small ? "end" : "middle" });
    S("line", { x1: x(0.69), x2: x(0.69), y1: -4, y2: f.ih, stroke: cv("--ink2"), "stroke-width": 1.5, "stroke-dasharray": "2 4", "pointer-events": "none" }, f.g);
    T(f.g, x(0.69) - (small ? 3 : 0), -8, "length only", { "text-anchor": small ? "start" : "middle" });    vals.forEach(function (t) { f.g.appendChild(t); });   // value labels sit above the reference lines
  }

  // ── 4. E. coli proteome ────────────────────────────────────────────
  var eco = { y: "norm", ordOnly: false, q: "", sel: null, geom: null };

  function ecoMatcher(q) {
    var terms = q.toLowerCase().split("|").map(function (s) { return s.trim(); }).filter(Boolean);
    if (!terms.length) return null;
    return function (r) {
      var g = r[1].toLowerCase(), n = r[2].toLowerCase(), a = r[0].toLowerCase();
      return terms.some(function (t) { return g.indexOf(t) === 0 || a === t || (t.length >= 4 && n.indexOf(t) >= 0); });
    };
  }

  function renderEco() {
    var cont = $("chEco"), W = Math.max(280, cont.clientWidth), H = 430, m = { l: 58, r: 12, t: 14, b: 42 };
    cont.innerHTML = ""; cont.style.height = H + "px";
    var dpr = window.devicePixelRatio || 1;
    var cvs = document.createElement("canvas");
    cvs.width = W * dpr; cvs.height = H * dpr; cvs.style.cssText = "position:absolute;left:0;top:0;width:" + W + "px;height:" + H + "px";
    cont.appendChild(cvs);
    var svg = S("svg", { width: W, height: H, viewBox: "0 0 " + W + " " + H, style: "position:absolute;left:0;top:0" }, cont);
    var g = S("g", { transform: "translate(" + m.l + "," + m.t + ")" }, svg);
    var f = { svg: svg, g: g, W: W, H: H, iw: W - m.l - m.r, ih: H - m.t - m.b, m: m };
    var norm = eco.y === "norm", vi = norm ? 5 : 4;
    var lx = function (v) { return Math.log10(v); }, xs = lin(lx(45), lx(1150), 0, f.iw), x = function (v) { return xs(lx(v)); };
    var y = norm ? lin(1.0, 1.95, f.ih, 0) : lin(550, 1400, f.ih, 0);
    yAxis(f, y, norm ? [1.0, 1.2, 1.4, 1.6, 1.8] : [600, 800, 1000, 1200, 1400], norm ? 1 : 0, norm ? "PROTEUS score / mean residue displacement" : "PROTEUS score");
    xAxis(f, x, [50, 100, 200, 500, 1000], 0, "Sequence length (residues, log scale)");

    var match = ecoMatcher(eco.q);
    var rows = D.ecoli.filter(function (r) { return !eco.ordOnly || r[6] > 0; });
    var ctx = cvs.getContext("2d"); ctx.scale(dpr, dpr); ctx.translate(m.l, m.t);
    var cOrd = cv("--neutral"), cDis = cv("--neutral"), cHit = cv("--accent2"), surface = cv("--surface");
    var pts = [], hits = [];
    rows.forEach(function (r) {
      var p = [x(r[3]), y(r[vi]), r];
      pts.push(p);
      if (match && match(r)) { hits.push(p); return; }
      ctx.beginPath(); ctx.arc(p[0], p[1], 2.1, 0, 6.2832);
      if (r[6] > 0) { ctx.fillStyle = match ? rgba(cOrd, 0.16) : rgba(cHit, 0.36); ctx.fill(); }
      else { ctx.strokeStyle = rgba(cDis, match ? 0.2 : 0.45); ctx.lineWidth = 0.9; ctx.stroke(); }
    });
    hits.forEach(function (p) {
      ctx.beginPath(); ctx.arc(p[0], p[1], 5, 0, 6.2832); ctx.fillStyle = surface; ctx.fill();
      ctx.beginPath(); ctx.arc(p[0], p[1], 3.8, 0, 6.2832);
      if (p[2][6] > 0) { ctx.fillStyle = cHit; ctx.fill(); } else { ctx.strokeStyle = cHit; ctx.lineWidth = 2; ctx.stroke(); }
    });
    if (norm) {
      S("line", { x1: 0, x2: f.iw, y1: y(D.ecoliMedian), y2: y(D.ecoliMedian), stroke: cv("--ink2"), "stroke-width": 1.5, "stroke-dasharray": "5 4" }, g);
      T(g, f.iw - 4, y(D.ecoliMedian) + 15, "median of ordered proteins, " + fmt(D.ecoliMedian, 3), { "class": "val", "text-anchor": "end", "paint-order": "stroke", stroke: surface, "stroke-width": 4 });
    }
    // legend
    var dotCss = "width:10px;height:10px;border-radius:50%;";
    $("ecoLegend").innerHTML =
      '<span><i style="' + dotCss + "background:" + rgba(match ? cOrd : cHit, 0.6) + '"></i>ordered</span>' +
      (eco.ordOnly ? "" : '<span><i style="' + dotCss + "background:none;border:1.5px solid " + cDis + '"></i>predicted disordered</span>') +
      (match ? '<span><i style="' + dotCss + "background:" + cHit + '"></i>search match</span>' : "");

    // labels for a small number of hits
    if (hits.length && hits.length <= 24) {
      var placed = [];
      hits.slice().sort(function (a, b) { return a[1] - b[1]; }).forEach(function (p) {
        var name = p[2][1] || p[2][0], w = name.length * 6.6 + 4, h = 13;
        var cand = [[7, -6, "start"], [-7, -6, "end"], [7, 14, "start"], [-7, 14, "end"]];
        for (var c = 0; c < cand.length; c++) {
          var x0 = cand[c][2] === "start" ? p[0] + cand[c][0] : p[0] + cand[c][0] - w, y0 = p[1] + cand[c][1] - h + 2;
          if (x0 < 0 || x0 + w > f.iw || y0 < 0) continue;
          var clash = placed.some(function (b) { return x0 < b[0] + b[2] && x0 + w > b[0] && y0 < b[1] + h && y0 + h > b[1]; }) ||
            hits.some(function (q) { return q !== p && q[0] > x0 - 4 && q[0] < x0 + w + 4 && q[1] > y0 - 4 && q[1] < y0 + h + 4; });
          if (clash) continue;
          placed.push([x0, y0, w]);
          T(g, p[0] + cand[c][0], p[1] + cand[c][1], name, { "class": "lab", "font-size": 11.5, "text-anchor": cand[c][2], "paint-order": "stroke", stroke: surface, "stroke-width": 3, "pointer-events": "none" });
          break;
        }
      });
    }
    var ring = S("circle", { r: 7, fill: "none", stroke: cv("--ink"), "stroke-width": 2, visibility: "hidden", "pointer-events": "none" }, g);
    var selRing = S("circle", { r: 8, fill: "none", stroke: cv("--gold"), "stroke-width": 2.5, visibility: "hidden", "pointer-events": "none" }, g);
    eco.geom = { ring: ring, selRing: selRing, x: x, y: y, vi: vi };
    markSel();

    var nearest = function (evt) {
      var p = local(evt, f), best = null, bd = 14 * 14, pool = hits.length ? [hits, pts] : [pts];
      for (var k = 0; k < pool.length && !best; k++) {
        for (var i = 0; i < pool[k].length; i++) { var dx = pool[k][i][0] - p[0], dy = pool[k][i][1] - p[1], d = dx * dx + dy * dy; if (d < bd) { bd = d; best = pool[k][i]; } }
      }
      return best;
    };
    var hit = S("rect", { x: 0, y: 0, width: f.iw, height: f.ih, fill: "transparent" }, g);
    hit.addEventListener("pointermove", function (evt) {
      var b = nearest(evt);
      if (!b) { ring.setAttribute("visibility", "hidden"); hit.style.cursor = "default"; hideTip(); return; }
      hit.style.cursor = "pointer";
      ring.setAttribute("cx", b[0]); ring.setAttribute("cy", b[1]); ring.setAttribute("visibility", "visible");
      var r = b[2];
      showTip(evt, "<b>" + esc(r[1] || r[0]) + "</b> · " + esc(r[0]) + "<br>" + esc(r[2]) + '<br><span class="t2">' + r[3] + " residues · score " + fmt(r[4], 0) + " · score / mean " + fmt(r[5], 2) +
        (r[6] > 0 ? " · rank " + r[6] + " of 3,549 ordered" : " · predicted disordered, not ranked") + "</span>");
    });
    hit.addEventListener("pointerleave", function () { ring.setAttribute("visibility", "hidden"); hideTip(); });
    hit.addEventListener("click", function (evt) { var b = nearest(evt); if (b) window.open("https://www.uniprot.org/uniprotkb/" + b[2][0], "_blank", "noopener"); });

    // match line + table
    var list = match ? hits.map(function (p) { return p[2]; }) : rows;
    var ml = $("ecoMatch");
    if (match) {
      var ord = list.filter(function (r) { return r[6] > 0; }), above = list.filter(function (r) { return r[5] > D.ecoliMedian; });
      ml.innerHTML = "<b>" + list.length + "</b> match" + (list.length === 1 ? "" : "es") + " · <b>" + above.length + "</b> above the median" +
        (eco.ordOnly ? "" : " · " + ord.length + " ordered");
    } else ml.innerHTML = "<b>" + rows.length.toLocaleString("en-GB") + "</b> proteins shown";
    var tb = $("ecoTable").querySelector("tbody"), html = [];
    list.slice().sort(function (a, b) { return b[4] - a[4]; }).slice(0, 250).forEach(function (r) {
      html.push('<tr data-acc="' + esc(r[0]) + '"><td class="r">' + (r[6] > 0 ? r[6] : "–") + '</td><td><a class="gene" href="https://www.uniprot.org/uniprotkb/' + esc(r[0]) +
        '" target="_blank" rel="noopener">' + esc(r[1] || r[0]) + '</a><span class="pname" title="' + esc(r[2]) + '">' + esc(r[2]) + '</span></td><td class="r">' + r[3] +
        '</td><td class="r">' + fmt(r[4], 0) + '</td><td class="r">' + fmt(r[5], 2) + "</td></tr>");
    });
    if (!html.length) html.push('<tr><td colspan="5" class="muted" style="padding:18px">No protein matches this search.</td></tr>');
    tb.innerHTML = html.join("");
  }

  function markSel() {
    var gm = eco.geom; if (!gm) return;
    var r = eco.sel && D.ecoli.find(function (q) { return q[0] === eco.sel; });
    if (!r || (eco.ordOnly && !r[6])) { gm.selRing.setAttribute("visibility", "hidden"); return; }
    gm.selRing.setAttribute("cx", gm.x(r[3])); gm.selRing.setAttribute("cy", gm.y(r[gm.vi])); gm.selRing.setAttribute("visibility", "visible");
    $("ecoTable").querySelectorAll("tr.sel").forEach(function (t) { t.classList.remove("sel"); });
    var tr = $("ecoTable").querySelector('tr[data-acc="' + eco.sel + '"]'); if (tr) tr.classList.add("sel");
  }

  function initEco() {
    var q = $("ecoQ"), timer;
    q.addEventListener("input", function () { clearTimeout(timer); timer = setTimeout(function () { eco.q = q.value; renderEco(); }, 120); });
    document.querySelectorAll(".chip").forEach(function (c) {
      c.addEventListener("click", function () { q.value = c.dataset.q; eco.q = c.dataset.q; renderEco(); });
    });
    $("ecoY").querySelectorAll("button").forEach(function (b) {
      b.addEventListener("click", function () {
        eco.y = b.dataset.v;
        $("ecoY").querySelectorAll("button").forEach(function (o) { o.setAttribute("aria-pressed", o === b); });
        renderEco();
      });
    });
    $("ecoOrd").addEventListener("change", function (e) { eco.ordOnly = e.target.checked; renderEco(); });
    var tb = $("ecoTable").querySelector("tbody");
    tb.addEventListener("click", function (e) {
      var tr = e.target.closest("tr[data-acc]"); if (!tr || e.target.closest("a")) return;
      eco.sel = eco.sel === tr.dataset.acc ? null : tr.dataset.acc;
      if (!eco.sel) tr.classList.remove("sel");
      markSel();
    });
    tb.addEventListener("pointerover", function (e) {
      var tr = e.target.closest("tr[data-acc]"), gm = eco.geom; if (!tr || !gm) return;
      var r = D.ecoli.find(function (p) { return p[0] === tr.dataset.acc; });
      gm.ring.setAttribute("cx", gm.x(r[3])); gm.ring.setAttribute("cy", gm.y(r[gm.vi])); gm.ring.setAttribute("visibility", "visible");
    });
    tb.addEventListener("pointerleave", function () { if (eco.geom) eco.geom.ring.setAttribute("visibility", "hidden"); });
  }

  // ── page chrome ────────────────────────────────────────────────────
  function renderAll(keepViewer) {
    renderExplorer(keepViewer); renderContinuum(); renderBench(); renderBaselines(); renderEco();
  }

  function initChrome() {
    var btn = $("themeBtn");
    var label = function () { btn.textContent = isDark() ? "Light mode" : "Dark mode"; };
    label();
    btn.addEventListener("click", function () {
      var t = isDark() ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", t);
      try { localStorage.setItem("proteus-theme", t); } catch (e) {}
      label(); renderAll(true);
    });
    document.querySelectorAll("pre").forEach(function (pre) {
      var b = document.createElement("button");
      b.className = "ghost copy"; b.type = "button"; b.textContent = "Copy";
      b.addEventListener("click", function () {
        var txt = pre.querySelector("code").textContent;
        var done = function () { b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1400); };
        if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(txt).then(done, function () {});
        else { var ta = document.createElement("textarea"); ta.value = txt; document.body.appendChild(ta); ta.select(); try { document.execCommand("copy"); done(); } catch (e) {} ta.remove(); }
      });
      pre.appendChild(b);
    });
    var lb = $("lightbox"), img = lb.querySelector("img");
    document.querySelectorAll("#figs button").forEach(function (b) {
      b.addEventListener("click", function () { img.src = b.dataset.src; img.alt = b.querySelector("img").alt; lb.classList.add("on"); });
    });
    lb.addEventListener("click", function () { lb.classList.remove("on"); });
    document.addEventListener("keydown", function (e) { if (e.key === "Escape") lb.classList.remove("on"); });

    var links = Array.prototype.slice.call(document.querySelectorAll("#navLinks a"));
    if ("IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (en) {
          if (!en.isIntersecting) return;
          links.forEach(function (a) { a.classList.toggle("on", a.getAttribute("href") === "#" + en.target.id); });
        });
      }, { rootMargin: "-45% 0px -50% 0px" });
      document.querySelectorAll("main section[id]").forEach(function (s) { io.observe(s); });
    }
    var rt, lastW = innerWidth;
    addEventListener("resize", function () {
      if (innerWidth === lastW) return; lastW = innerWidth;
      clearTimeout(rt); rt = setTimeout(function () { renderAll(true); if (ex.viewer) { ex.viewer.resize(); ex.viewer.render(); } }, 150);
    });
    addEventListener("scroll", hideTip, { passive: true });
  }

  function start() {
    initChrome(); buildExTabs(); buildBmTabs(); initEco(); renderAll(false);
    window.__proteusReady = true;
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
