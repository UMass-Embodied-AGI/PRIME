(function () {
  'use strict';
  var box = document.querySelector('[data-bl]'), V = window.RT_BL;
  if (!box || !V) return;
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  var v = $('video', box), card = $('[data-card]', box), tl = $('[data-tl]', box), pp = $('[data-pp]', box), viz = $('[data-viz]', box);
  var P = V.pts, R = V.r, N = V.turns, MOT = V.motion;

  function xy(p) { return p[0].toFixed(1) + ',' + p[1].toFixed(1); }
  function lab(p, t, cls) {
    var w = t.length * 7.4 + 12;
    return '<g class="bl-lab ' + (cls || '') + '"><rect x="' + (p[0] - 4) + '" y="' + (p[1] - 15) + '" width="' + w + '" height="21" rx="4"/><text x="' + (p[0] + 2) + '" y="' + (p[1] + 0.5) + '">' + esc(t) + '</text></g>';
  }
  function off(p, dx, dy) { return [p[0] + dx, p[1] + dy]; }
  function ring(p, r, cls) { return '<circle class="' + cls + '" cx="' + p[0] + '" cy="' + p[1] + '" r="' + r + '"/>'; }
  function line(a, b, cls) { return '<line class="' + cls + '" x1="' + a[0] + '" y1="' + a[1] + '" x2="' + b[0] + '" y2="' + b[1] + '"/>'; }
  function lead(from, to, text, cls) { return line(from, to, 'bl-lead') + lab(off(to, text.length * -7.4 - 10, 6), text, cls); }
  var DEFS = '<defs><marker id="bl-head" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="bl-headp"/></marker></defs>';
  function balls() { return ring(P.red, R.red + 4, 'bl-ball') + ring(P.yel, R.yel + 4, 'bl-ball') + ring(P.wht, R.wht + 3, 'bl-ball') + ring(P.pocket, R.pocket, 'bl-target'); }
  function plan(cls) { return line(P.redm, P.Q, 'bl-plan ' + (cls || '')) + line(P.Q, P.pocket, 'bl-plan ' + (cls || '')); }
  function arrow() { return '<line class="bl-arrow" x1="' + P.appr[0] + '" y1="' + P.appr[1] + '" x2="' + P.G[0] + '" y2="' + P.G[1] + '" marker-end="url(#bl-head)"/>'; }
  function drawViz(kind) {
    var o = DEFS + balls();
    if (kind === 'balls') {
      o += lab(off(P.red, 22, -10), 'red') + lab(off(P.yel, -84, 22), 'yellow') + lab(off(P.wht, 24, 8), 'white') + lab(off(P.pocket, 38, 8), 'target pocket');
    } else if (kind === 'bank') {
      o += '<polygon class="bl-felt" points="' + P.felt.map(xy).join(' ') + '"/>' + line(P.redm, P.pocket, 'bl-bad faint') + plan() +
        line(P.wht, P.G, 'bl-white') + ring(P.G, R.G, 'bl-ghost') + ring(P.Q, 6, 'bl-dot') +
        lab(off(P.Q, -112, -12), 'cushion hit') +
        line(off(P.G, 12, -10), off(P.G, 80, -62), 'bl-lead') + lab(off(P.G, 84, -64), 'ghost ball') +
        lead(off(P.yel, -14, 10), off(P.yel, -120, 70), '≥ 54 mm from yellow', 'good') +
        arrow() + lab(off(P.appr, 18, 26), 'strike · yaw −150.6°');
    } else if (kind === 'aim') {
      o += plan('faint') + ring(P.G, R.G, 'bl-ghost') + arrow() + lab(off(P.appr, 18, 26), 'strike · yaw −150.6°');
    } else if (kind === 'sweep') {
      o += plan('faint') + arrow() + ring(P.red, R.red + 9, 'bl-hit good') + ring(P.yel, R.yel + 9, 'bl-hit good') +
        lab(off(P.red, 26, -14), 'paddle 34 mm away', 'good') + lead(off(P.yel, -14, 10), off(P.yel, -120, 70), 'paddle 15 mm away', 'good');
    }
    viz.innerHTML = o;
    viz.classList.remove('on'); void viz.getBoundingClientRect(); viz.classList.add('on');
  }

  var cols = 'repeat(' + N + ', minmax(0, 1fr))';
  tl.innerHTML = '<div class="tl-ph" style="grid-template-columns:' + cols + '">' + V.phases.map(function (p) { return '<span style="grid-column:' + p[1] + ' / ' + (p[2] + 1) + '" class="' + p[3] + '" title="' + esc(p[0]) + '">' + esc(p[0]) + '</span>'; }).join('') + '</div>' +
    '<div class="tl-cells" style="grid-template-columns:' + cols + '">' + Array.apply(null, Array(N)).map(function (_, i) { var n = i + 1; return '<button type="button" class="tl-c' + (MOT.indexOf(n) > -1 ? ' m' : '') + '" data-n="' + n + '" aria-label="Turn ' + n + '">' + n + '</button>'; }).join('') + '</div>';
  var cells = $$('.tl-c', tl);
  var progEl = $('[data-prog]', box); if (progEl) { tl.insertBefore(progEl, tl.firstChild); progEl.classList.add('in-tl'); }
  function mark(a, b) { cells.forEach(function (c, i) { var n = i + 1; c.classList.toggle('cur', n >= a && n <= (b || a)); c.classList.toggle('past', n < a); }); }
  function turnAt(t) { var n = 1; V.seg.forEach(function (s) { if (t >= s[0]) n = s[1]; }); return n; }

  var holding = false, wantPlay = false, holdT = null, nextHold = 0, sub = 0;
  var ended = false, holdItem = null, holdStart = 0, holdPaused = 0;
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  function cardHtml(c, extra) {
    return '<div class="pv-txt"><p class="pv-k"><span>Turn ' + (c.from ? c.from + '–' + c.to : c.t) + '</span>' + (extra || '') + '</p><p class="pv-h">' + esc(c.h) + '</p><p class="pv-p">' + esc(c.p) + '</p></div>';
  }
  function showCard(html, kind) { card.innerHTML = html; box.classList.add('paused-at'); if (kind) drawViz(kind); else { viz.innerHTML = DEFS + plan('faint'); } }
  function clearCard() { box.classList.remove('paused-at'); viz.innerHTML = DEFS + plan('faint'); viz.classList.add('on'); }
  function setBtn() { pp.textContent = wantPlay ? '❚❚' : '▶'; pp.setAttribute('aria-label', wantPlay ? 'Pause' : 'Play'); }
  function dwell(c) { return 2400 + c.p.length * 10; }
  function hold(i, s) {
    holding = true; ended = false; v.pause(); clearTimeout(holdT); nextHold = i + 1;
    var h = V.holds[i];
    var hs = h.steps ? h.steps[s || 0] : h;
    holdItem = { f: hs.from || hs.t, t: hs.to || hs.t, d: dwell(hs) / 1000 }; holdStart = performance.now(); holdPaused = 0;
    if (h.steps) {
      sub = s || 0; var st = h.steps[sub];
      showCard(cardHtml(st, 'arm still · ' + (sub + 1) + ' / ' + h.steps.length), st.viz);
      mark(st.from, st.to);
      if (wantPlay) holdT = setTimeout(function () { if (sub + 1 < h.steps.length) hold(i, sub + 1); else resume(); }, dwell(st));
    } else {
      showCard(cardHtml(h, 'arm still'), h.viz);
      mark(h.from || h.t, h.to || h.t);
      if (wantPlay) holdT = setTimeout(resume, dwell(h));
    }
  }
  function resume() { holding = false; ended = false; clearCard(); var p = v.play(); if (p && p.catch) p.catch(function () {}); }
  v.addEventListener('timeupdate', function () {
    if (holding) return;
    mark(turnAt(v.currentTime));
    if (nextHold < V.holds.length && v.currentTime >= V.holds[nextHold].at) hold(nextHold);
  });
  v.addEventListener('ended', function () {
    holding = true; ended = true; mark(N);
    showCard('<div class="pv-txt"><p class="pv-k"><span>Turn ' + N + '</span>end</p><p class="pv-h">' + esc(V.end[0]) + '</p><p class="pv-p">' + esc(V.end[1]) + '</p></div>', null);
    clearTimeout(holdT);
    if (wantPlay) holdT = setTimeout(function () { nextHold = 0; v.currentTime = 0; hold(0, 0); }, 5000);
  });
  tl.addEventListener('click', function (e) {
    var c = e.target.closest('.tl-c'); if (!c) return;
    var n = +c.dataset.n; clearTimeout(holdT);
    for (var i = 0; i < V.holds.length; i++) {
      var h = V.holds[i];
      if (h.steps) {
        var k = -1; h.steps.forEach(function (s, j) { if (n >= s.from && n <= s.to) k = j; });
        if (k > -1) { v.currentTime = h.at; hold(i, k); return; }
      } else if (n >= (h.from || h.t) && n <= (h.to || h.t)) { v.currentTime = h.at; hold(i); return; }
    }
    var t = 0; V.seg.forEach(function (s) { if (s[1] <= n) t = s[0]; });
    holding = false; clearCard(); v.currentTime = t + 0.02;
    nextHold = V.holds.findIndex(function (h) { return h.at > t + 0.02; }); if (nextHold < 0) nextHold = V.holds.length;
    mark(n); if (wantPlay) resume();
  });
  pp.addEventListener('click', function () {
    if (wantPlay && holding && holdItem) holdPaused = (performance.now() - holdStart) / 1000;
    wantPlay = !wantPlay; clearTimeout(holdT); setBtn();
    if (wantPlay) {
      var h = V.holds[nextHold - 1];
      if (holding && h && h.steps && sub + 1 < h.steps.length) hold(nextHold - 1, sub + 1);
      else if (holding && v.ended) { nextHold = 0; v.currentTime = 0; hold(0, 0); }
      else resume();
    } else v.pause();
  });
  function holdTurn0(h) { return h.steps ? h.steps[0].from : (h.from || h.t); }
  function uVideo(t) {
    var k = 0; V.seg.forEach(function (s, j) { if (t >= s[0]) k = j; });
    var n = V.seg[k][1], u;
    if (MOT.indexOf(n) > -1) {
      var ts = V.seg[k][0], te = k + 1 < V.seg.length ? V.seg[k + 1][0] : (v.duration || ts + 1);
      u = n - 1 + Math.max(0, Math.min(1, (t - ts) / Math.max(0.01, te - ts)));
    } else u = n;
    if (nextHold < V.holds.length) u = Math.min(u, holdTurn0(V.holds[nextHold]) - 1);
    return u;
  }
  function unow() {
    if (ended) return N;
    if (holding && holdItem) {
      var e = wantPlay ? (performance.now() - holdStart) / 1000 : holdPaused;
      return holdItem.f - 1 + (holdItem.t - holdItem.f + 1) * Math.max(0, Math.min(1, e / holdItem.d));
    }
    return uVideo(v.currentTime);
  }
  var prog = $('[data-prog]', box), fill = prog && $('.pv-fill', prog), knob = prog && $('.pv-knob', prog);
  function paint() { if (!prog) return; var f = Math.min(1, unow() / N) * 100; fill.style.width = f + '%'; knob.style.left = f + '%'; prog.setAttribute('aria-valuenow', Math.round(f)); }
  (function loop() { paint(); requestAnimationFrame(loop); })();
  if (prog) {
    var drag = false, lastN = 0;
    var go = function (e) {
      var r = prog.getBoundingClientRect(), n = Math.max(1, Math.min(N, Math.floor((e.clientX - r.left) / r.width * N) + 1));
      if (n !== lastN) { lastN = n; cells[n - 1].click(); }
    };
    prog.addEventListener('pointerdown', function (e) { drag = true; lastN = 0; prog.setPointerCapture(e.pointerId); go(e); });
    prog.addEventListener('pointermove', function (e) { if (drag) go(e); });
    prog.addEventListener('pointerup', function () { drag = false; });
    prog.addEventListener('keydown', function (e) {
      var d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0; if (!d) return;
      e.preventDefault(); var n = Math.max(1, Math.min(N, Math.floor(unow()) + 1 + d)); cells[n - 1].click();
    });
  }
  mark(1); setBtn();
  hold(0, 0);
  if (reduce) return;
  if ('IntersectionObserver' in window) {
    var started = false;
    new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (e.isIntersecting && !started) { started = true; wantPlay = true; setBtn(); hold(0, 0); }
        else if (!e.isIntersecting && wantPlay) { clearTimeout(holdT); if (!holding) v.pause(); }
        else if (e.isIntersecting && wantPlay && holding && !ended) hold(nextHold - 1, sub);
        else if (e.isIntersecting && wantPlay && !holding && v.paused && !v.ended) resume();
      });
    }, { threshold: 0.35 }).observe(box);
  }
})();
