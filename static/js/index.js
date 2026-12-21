(function () {
  'use strict';
  var D = window.RT || {};
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  var tip = $('#tip');
  function showTip(e, html) { tip.innerHTML = html; tip.classList.add('on'); moveTip(e); }
  function moveTip(e) {
    var x = e.clientX + 14, y = e.clientY + 14, w = tip.offsetWidth, h = tip.offsetHeight;
    if (x + w > window.innerWidth - 8) x = e.clientX - w - 14;
    if (y + h > window.innerHeight - 8) y = e.clientY - h - 14;
    tip.style.left = x + 'px'; tip.style.top = y + 'px';
  }
  function hideTip() { tip.classList.remove('on'); }
  document.addEventListener('pointerover', function (e) { var t = e.target.closest('[data-tip]'); if (t) showTip(e, t.getAttribute('data-tip')); });
  document.addEventListener('pointermove', function (e) { if (tip.classList.contains('on')) moveTip(e); });
  document.addEventListener('pointerout', function (e) { if (e.target.closest('[data-tip]')) hideTip(); });
  document.addEventListener('focusin', function (e) {
    var t = e.target.closest('[data-tip]'); if (!t) return;
    var r = t.getBoundingClientRect(); showTip({ clientX: r.right, clientY: r.top }, t.getAttribute('data-tip'));
  });
  document.addEventListener('focusout', hideTip);

  var nav = $('[data-section-nav]'), hero = $('#top');
  function onScroll() { if (nav && hero) nav.classList.toggle('is-visible', hero.getBoundingClientRect().bottom < 0); }
  window.addEventListener('scroll', onScroll, { passive: true }); onScroll();
  var links = $$('[data-nav-link]');
  if ('IntersectionObserver' in window) {
    var io = new IntersectionObserver(function (ents) {
      ents.forEach(function (en) {
        if (!en.isIntersecting) return;
        var id = en.target.id;
        links.forEach(function (a) { a.classList.toggle('is-active', a.getAttribute('href') === '#' + id); });
      });
    }, { rootMargin: '-30% 0px -60% 0px' });
    $$('.article > section').forEach(function (s) { io.observe(s); });
  }

  var ft = $('#fam-tabs'), fp = $('#fam-panel');
  if (ft && D.families) {
    ft.innerHTML = D.families.map(function (f, i) { return '<button type="button" role="tab" class="fam-tab" data-i="' + i + '" aria-selected="' + (i ? 'false' : 'true') + '">' + esc(f.k) + '<span>' + f.task + '</span></button>'; }).join('');
    var showFam = function (i) {
      var f = D.families[i];
      $$('.fam-tab', ft).forEach(function (b) { b.setAttribute('aria-selected', +b.dataset.i === i ? 'true' : 'false'); });
      var sc = f.success, li = function (t, k) { return '<li class="' + k + '">' + esc(t) + '</li>'; };
      fp.innerHTML = '<div class="fam-sc"><span class="fam-sc-k">Procedural environment ' + f.task + ' · success condition (fixed)</span>' +
        '<div class="fam-sc-cols"><div><b>Succeeds when all of these hold</b><ul>' + sc.pass.map(function (t) { return li(t, 'ok'); }).join('') + '</ul></div>' +
        (sc.fail.length ? '<div><b>Fails at once if</b><ul>' + sc.fail.map(function (t) { return li(t, 'no'); }).join('') + '</ul></div>' : '') + '</div></div>' +
        '<div class="fam-worlds">' + f.w.map(function (w) {
          return '<figure class="fam-w"><div class="fam-img"><img src="static/images/envs/' + w[0] + '.jpg" alt="' + esc(w[4]) + '" loading="lazy" width="1200" height="750"></div>' +
            '<figcaption><b>' + esc(w[1]) + '</b> · ' + esc(w[2]) + ' · seed ' + w[3] + '<span class="fam-var">“' + esc(w[4]) + '”</span></figcaption></figure>';
        }).join('') + '</div>';
    };
    ft.addEventListener('click', function (e) { var b = e.target.closest('.fam-tab'); if (b) showFam(+b.dataset.i); });
    showFam(0);
  }

  function bars(el, items, opt) {
    var max = opt.max, ticks = opt.ticks;
    var ax = '<div class="ch-ax" aria-hidden="true">' + ticks.map(function (t) { return '<i style="bottom:' + (100 * t / max) + '%">' + t + '</i>'; }).join('') + '</div>';
    var gr = ticks.map(function (t) { return '<i class="ch-gr" style="bottom:' + (100 * t / max) + '%"></i>'; }).join('');
    var cols = items.map(function (it) {
      var h = 100 * it.v / max;
      return '<div class="ch-col"><i class="ch-bar" style="height:' + h + '%;--c:' + it.c + '" tabindex="0" data-tip="<b>' + it.v.toFixed(1) + '%</b>' + esc(it.tip) + '"></i>' +
        '<span class="ch-v" style="bottom:calc(' + h + '% + 3px)">' + it.v.toFixed(1) + '</span></div>';
    }).join('');
    var labs = items.map(function (it) { return '<div class="ch-l"><b>' + esc(it.k) + '</b>' + (it.s ? '<span>' + esc(it.s) + '</span>' : '') + '</div>'; }).join('');
    el.innerHTML = '<div class="ch-plot" style="--h:' + (opt.h || 220) + 'px">' + ax + gr + '<div class="ch-bars">' + cols + '</div></div><div class="ch-labs">' + labs + '</div>';
    el.setAttribute('role', 'img');
    el.setAttribute('aria-label', opt.label + ': ' + items.map(function (it) { return it.k + ' ' + it.v + '%'; }).join(', '));
  }

  var dots = $('#dots');
  if (dots) {
    var lo = -7, hi = 6, X = function (v) { return 100 * (v - lo) / (hi - lo); };
    dots.innerHTML = D.general.map(function (g) {
      var t = '<b>' + (g[4] > 0 ? '+' : '') + g[4].toFixed(1) + ' pts</b>' + esc(g[0]) + ': base ' + g[2] + ', ours ' + g[3] + '<br>95% CI ' + g[5] + ' to ' + (g[6] > 0 ? '+' : '') + g[6];
      return '<span class="d-n">' + esc(g[0]) + '<small>n=' + g[1] + '</small></span>' +
        '<div class="d-track"><i class="d-zero" style="left:' + X(0) + '%"></i><i class="d-ci" style="left:' + X(g[5]) + '%;width:' + (X(g[6]) - X(g[5])) + '%"></i>' +
        '<i class="d-pt" style="left:' + X(g[4]) + '%" tabindex="0" data-tip="' + t + '"></i></div>' +
        '<span class="d-v">' + (g[4] > 0 ? '+' : '') + g[4].toFixed(1) + '</span>';
    }).join('') + '<span></span><div class="d-axis" aria-hidden="true">' + [-6, -4, -2, 0, 2, 4, 6].map(function (v) { return '<i style="left:' + X(v) + '%">' + (v > 0 ? '+' : '') + v + '</i>'; }).join('') + '</div><span></span>';
  }

  (function () {
    var box = $('[data-pv]'); if (!box || !D.pv) return;
    var V = D.pv, v = $('video', box), card = $('[data-card]', box), tl = $('[data-tl]', box), pp = $('[data-pp]', box), viz = $('[data-viz]', box);
    var G = V.geo;
    function bp(u, w) { return [G.O[0] + u * G.ex[0] + w * G.ey[0], G.O[1] + u * G.ex[1] + w * G.ey[1]]; }
    function poly(pts) { return pts.map(function (p) { return p[0].toFixed(1) + ',' + p[1].toFixed(1); }).join(' '); }
    function label(x, y, t, cls) { return '<g class="vz-lab ' + (cls || '') + '"><rect x="' + (x - 3) + '" y="' + (y - 13) + '" width="' + (t.length * 7.2 + 8) + '" height="18" rx="4"/><text x="' + (x + 1) + '" y="' + (y + 0.5) + '">' + esc(t) + '</text></g>'; }
    function drawViz(kind) {
      var o = '', i;
      var dim = '<path class="vz-dim" fill-rule="evenodd" d="M0 0H960V540H0Z M' + G.board.map(function (p) { return p.join(' '); }).join(' L') + ' Z"/>';
      if (kind === 'formula') {
        var r = G.insetFormula, s = G.inset;
        o += '<rect class="vz-dimall" x="0" y="0" width="960" height="540"/>';
        o += '<rect class="vz-hole" x="' + s[0] + '" y="' + s[1] + '" width="' + s[2] + '" height="' + s[3] + '" rx="4"/>';
        o += '<rect class="vz-box draw" x="' + r[0] + '" y="' + r[1] + '" width="' + r[2] + '" height="' + r[3] + '" rx="5"/>';
        o += label(s[0], s[1] - 8, 'wrist camera');
      } else if (kind === 'plane') {
        o += dim + '<polygon class="vz-plane" points="' + poly(G.board) + '"/>';
        var c = [400, 400];
        o += '<line class="vz-normal draw" x1="' + c[0] + '" y1="' + c[1] + '" x2="' + (c[0] - 4) + '" y2="' + (c[1] - 92) + '"/><polygon class="vz-head" points="' + (c[0] - 4) + ',' + (c[1] - 102) + ' ' + (c[0] - 11) + ',' + (c[1] - 86) + ' ' + (c[0] + 3) + ',' + (c[1] - 86) + '"/>';
        o += label(c[0] + 10, c[1] - 92, 'normal ≈ [−0.013, 0.005, 1]');
      } else if (kind === 'axes' || kind === 'grid' || kind === 'plan') {
        o += dim;
        if (kind === 'grid') for (i = -3; i <= 3; i++) {
          var a1 = bp(i, -3.4), a2 = bp(i, 3.4), b1 = bp(-3.4, i), b2 = bp(3.4, i);
          o += '<line class="vz-grid" x1="' + a1[0] + '" y1="' + a1[1] + '" x2="' + a2[0] + '" y2="' + a2[1] + '"/><line class="vz-grid" x1="' + b1[0] + '" y1="' + b1[1] + '" x2="' + b2[0] + '" y2="' + b2[1] + '"/>';
        }
        var xa = bp(-3.6, 0), xb = bp(3.6, 0), ya = bp(0, -3.6), yb = bp(0, 3.6);
        o += '<line class="vz-axis draw" x1="' + xa[0] + '" y1="' + xa[1] + '" x2="' + xb[0] + '" y2="' + xb[1] + '"/><line class="vz-axis draw" x1="' + ya[0] + '" y1="' + ya[1] + '" x2="' + yb[0] + '" y2="' + yb[1] + '"/>';
        if (kind !== 'plan') {
          [[3, 0, '+3'], [-3, 0, '−3'], [0, 3, '+3'], [0, -3, '−3']].forEach(function (t) { var p = bp(t[0], t[1]); o += '<circle class="vz-tick" cx="' + p[0] + '" cy="' + p[1] + '" r="5"/>' + label(p[0] + 8, p[1] - 6, t[2], 'sm'); });
          var px = bp(3.9, 0), py = bp(0, 3.9);
          o += label(px[0] - 26, px[1] + 16, '+x', 'sm') + label(py[0] + 6, py[1] + 10, '+y', 'sm');
          o += '<circle class="vz-origin" cx="' + G.O[0] + '" cy="' + G.O[1] + '" r="6"/>' + label(G.O[0] + 10, G.O[1] + 22, kind === 'grid' ? '1 unit = 0.047 m' : 'origin');
        } else {
          var pts = [];
          for (i = 0; i <= 360; i++) { var th = 2 * Math.PI * i / 360, rr = Math.exp(Math.sin(th)) - 2 * Math.cos(4 * th); pts.push(bp(rr * Math.cos(th), rr * Math.sin(th))); }
          o += '<polyline class="vz-plan draw" points="' + poly(pts) + '"/>' + label(G.O[0] + 60, G.O[1] - 80, 'planned curve');
        }
      } else if (kind === 'pen') {
        var p0 = bp(-1, 0);
        o += dim + '<circle class="vz-ring" cx="' + p0[0] + '" cy="' + p0[1] + '" r="18"/>' + label(p0[0] + 24, p0[1] - 20, 'pen down · 723 poses, one call');
      } else if (kind === 'inset2') {
        var s2 = G.inset, r2 = G.insetFormula2;
        o += '<rect class="vz-dimall" x="0" y="0" width="960" height="540"/><rect class="vz-hole" x="' + s2[0] + '" y="' + s2[1] + '" width="' + s2[2] + '" height="' + s2[3] + '" rx="4"/>';
        o += '<rect class="vz-box draw" x="' + r2[0] + '" y="' + r2[1] + '" width="' + r2[2] + '" height="' + r2[3] + '" rx="5"/>' + label(s2[0], s2[1] - 8, 'wrist camera');
      }
      viz.innerHTML = o;
      viz.classList.remove('on'); void viz.getBoundingClientRect(); viz.classList.add('on');
    }
    function clearViz() { viz.classList.remove('on'); }
    var MOT = [14, 15, 18, 21, 22];
    var PH = [['Read', 1, 2], ['Measure the board', 3, 10], ['Check the plan', 11, 13], ['Draw', 14, 16], ['Verify', 17, 17], ['Second formula', 18, 22]];
    var cols = 'repeat(22, minmax(0, 1fr))';
    tl.innerHTML = '<div class="tl-ph" style="grid-template-columns:' + cols + '">' + PH.map(function (p, k) { return '<span style="grid-column:' + p[1] + ' / ' + (p[2] + 1) + '" class="p' + k + '">' + p[0] + '</span>'; }).join('') + '</div>' +
      '<div class="tl-cells" style="grid-template-columns:' + cols + '">' + Array.apply(null, Array(22)).map(function (_, i) { var n = i + 1; return '<button type="button" class="tl-c' + (MOT.indexOf(n) > -1 ? ' m' : '') + '" data-n="' + n + '" aria-label="Turn ' + n + '">' + n + '</button>'; }).join('') + '</div>';
    var cells = $$('.tl-c', tl);
    function mark(a, b) { cells.forEach(function (c, i) { var n = i + 1; c.classList.toggle('cur', n >= a && n <= (b || a)); c.classList.toggle('past', n < a); }); }
    function turnAt(t) { var n = 1; V.seg.forEach(function (s) { if (t >= s[0]) n = s[1]; }); return n; }
    var holding = false, wantPlay = false, holdT = null, nextHold = 0, sub = 0;
    var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    function cardHtml(c, extra) {
      return (c.zoom ? '<img class="pv-zoom" src="' + c.zoom + '" alt="The handwritten formula, enlarged from the wrist camera">' : '') +
        '<div class="pv-txt"><p class="pv-k"><span>Turn ' + (c.from ? c.from + '–' + (c.to || c.t) : c.t) + '</span>' + (extra || '') + '</p><p class="pv-h">' + esc(c.h) + '</p><p class="pv-p">' + esc(c.p) + '</p>' + '</div>';
    }
    function showCard(html, kind) { card.innerHTML = html; box.classList.add('paused-at'); card.classList.toggle('has-zoom', /pv-zoom/.test(html)); if (kind) drawViz(kind); else clearViz(); }
    function clearCard() { box.classList.remove('paused-at'); clearViz(); }
    function setBtn() { pp.textContent = wantPlay ? '❚❚' : '▶'; pp.setAttribute('aria-label', wantPlay ? 'Pause' : 'Play'); }
    function hold(i, s) {
      holding = true; v.pause(); clearTimeout(holdT); nextHold = i + 1;
      var h = V.holds[i];
      if (h.steps) {
        sub = s || 0; var st = h.steps[sub];
        showCard(cardHtml(st, 'arm still · ' + (sub + 1) + ' / ' + h.steps.length), st.viz);
        mark(st.from || st.t, st.to || st.t);
        if (sub === 0) mark(1, st.t);
        if (wantPlay) holdT = setTimeout(function () { if (sub + 1 < h.steps.length) hold(i, sub + 1); else resume(); }, 3600);
      } else {
        showCard(cardHtml(h, MOT.indexOf(h.t) > -1 ? 'robot command' : 'arm still'), h.viz);
        mark(h.t);
        if (wantPlay) holdT = setTimeout(resume, 3600);
      }
    }
    function resume() { holding = false; clearCard(); var p = v.play(); if (p && p.catch) p.catch(function () {}); }
    v.addEventListener('timeupdate', function () {
      if (holding) return;
      mark(turnAt(v.currentTime));
      if (nextHold < V.holds.length && v.currentTime >= V.holds[nextHold].at) hold(nextHold);
    });
    v.addEventListener('ended', function () {
      holding = true; mark(22);
      showCard('<div class="pv-txt"><p class="pv-k"><span>Turn 22</span>end</p><p class="pv-h">22 turns. 5 moved the arm. 2 curves, each in one call.</p><p class="pv-p">The other 17 turns read, measured and checked.</p></div>');
      clearTimeout(holdT);
      if (wantPlay) holdT = setTimeout(function () { nextHold = 0; v.currentTime = 0; resume(); }, 5000);
    });
    tl.addEventListener('click', function (e) {
      var c = e.target.closest('.tl-c'); if (!c) return;
      var n = +c.dataset.n; clearTimeout(holdT);
      if (n <= 13) { var steps = V.holds[0].steps, k = 0; steps.forEach(function (s, j) { if (n >= (s.from || s.t)) k = j; }); v.currentTime = V.holds[0].at; hold(0, k); mark(n); return; }
      for (var i = 1; i < V.holds.length; i++) if (V.holds[i].t === n) { v.currentTime = V.holds[i].at; hold(i); return; }
      var t = 0; V.seg.forEach(function (s) { if (s[1] <= n) t = s[0]; });
      holding = false; clearCard(); v.currentTime = t + 0.05; nextHold = V.holds.findIndex(function (h) { return h.at > t + 0.05; }); if (nextHold < 0) nextHold = V.holds.length;
      mark(n); if (wantPlay) resume();
    });
    pp.addEventListener('click', function () {
      wantPlay = !wantPlay; clearTimeout(holdT); setBtn();
      if (wantPlay) { if (holding && nextHold - 1 >= 0 && V.holds[nextHold - 1] && V.holds[nextHold - 1].steps && sub + 1 < V.holds[nextHold - 1].steps.length) hold(nextHold - 1, sub + 1); else resume(); }
      else v.pause();
    });
    var prog = $('[data-prog]', box), fill = prog && $('.pv-fill', prog), knob = prog && $('.pv-knob', prog);
    function paint() { if (!prog || !v.duration) return; var f = Math.min(1, v.currentTime / v.duration) * 100; fill.style.width = f + '%'; knob.style.left = f + '%'; prog.setAttribute('aria-valuenow', Math.round(f)); }
    ['timeupdate','seeking','loadedmetadata'].forEach(function (evt) { v.addEventListener(evt, paint); });
    function seekTo(t) {
      clearTimeout(holdT); holding = false; clearCard(); v.currentTime = t;
      nextHold = V.holds.findIndex(function (h) { return h.at > t + 0.01; }); if (nextHold < 0) nextHold = V.holds.length;
      mark(turnAt(t)); if (wantPlay) { var p = v.play(); if (p && p.catch) p.catch(function () {}); } else v.pause();
    }
    if (prog) {
      var drag = false;
      var at = function (e) { var r = prog.getBoundingClientRect(); return Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * (v.duration || 0); };
      prog.addEventListener('pointerdown', function (e) { drag = true; prog.setPointerCapture(e.pointerId); seekTo(at(e)); });
      prog.addEventListener('pointermove', function (e) { if (drag) seekTo(at(e)); });
      prog.addEventListener('pointerup', function () { drag = false; });
      prog.addEventListener('keydown', function (e) {
        var d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0; if (!d || !v.duration) return;
        e.preventDefault(); seekTo(Math.max(0, Math.min(v.duration, v.currentTime + d * v.duration / 20)));
      });
    }
    mark(1); setBtn();
    if (reduce) { v.currentTime = V.holds[0].at; hold(0, 0); return; }
    if ('IntersectionObserver' in window) {
      var started = false;
      new IntersectionObserver(function (es) {
        es.forEach(function (e) {
          if (e.isIntersecting && !started) { started = true; wantPlay = true; setBtn(); resume(); }
          else if (!e.isIntersecting && wantPlay && !holding) v.pause();
          else if (e.isIntersecting && wantPlay && !holding && v.paused && !v.ended) resume();
        });
      }, { threshold: 0.35 }).observe(box);
    }
  })();

  var bench = $('#bench');
  if (bench && D.bench) {
    bench.innerHTML = D.bench.map(function (p) {
      return '<div class="bp"><h4>' + esc(p.b) + '</h4>' + (p.s ? '<p class="bp-s">' + esc(p.s) + '</p>' : '') + '<div class="bp-rows">' + p.rows.map(function (r) {
        var tip = '<b>' + r.v.toFixed(1) + '%</b>' + esc(r.k) + (r.note ? '<br>' + esc(r.note) : '') + (r.t === 'tr' ? '<br>trained on this benchmark' : '');
        return '<div class="bp-r ' + r.t + '"><span class="bp-k">' + esc(r.k) + (r.tools ? '<em class="tooltag">+tools</em>' : '') + (r.note ? '<small>' + esc(r.note) + '</small>' : '') + '</span>' +
          '<span class="bp-tr"><i class="bp-b" style="width:' + Math.max(r.v, 0.6) + '%" tabindex="0" data-tip="' + tip + '"></i>' +
          '<span class="bp-v" style="left:calc(' + r.v + '% + 6px)">' + r.v.toFixed(1) + '</span></span></div>';
      }).join('') + '</div><div class="bp-ax" aria-hidden="true"><i style="left:0">0</i><i style="left:50%">50</i><i style="left:100%">100</i></div></div>';
    }).join('');
  }
  var gal = $('#gallery');
  if (gal) {
    gal.innerHTML = D.gallery.map(function (g) {
      var src = 'static/videos/gallery/' + g[2];
      return '<figure class="gal"><video muted loop playsinline preload="none" poster="' + src + '.jpg" src="' + src + '.mp4" aria-label="' + esc(g[0] + ': ' + g[3]) + '"></video><figcaption><span class="lvl">' + esc(g[0] + (g[1] ? ' · ' + g[1] : '')) + '</span>' + esc(g[3]) + '</figcaption></figure>';
    }).join('');
    $$('video', gal).forEach(function (v) {
      var play = function () { var p = v.play(); if (p && p.catch) p.catch(function () {}); };
      if (matchMedia('(hover: hover)').matches) v.addEventListener('mouseenter', play);
      v.addEventListener('mouseleave', function () { v.pause(); });
      v.addEventListener('click', function () { v.paused ? play() : v.pause(); });
    });
  }

  D.bench.forEach(function (panel) {
    if (!panel.pool) return;
    var pool = panel.pool, el = document.getElementById(pool.id);
    if (!el) return;
    var base = panel.rows.find(function (r) { return r.k === 'Base · code'; });
    var prime = panel.rows.find(function (r) { return r.t === 'ours'; });
    var items = [{ k: 'Base', v: base.v, c: 'var(--q0)', tip: 'Base model, no robot training' }];
    function addPool(size, v, color) {
      var label = size + ' procedural environments';
      items.push({ k: String(size), s: 'environments', v: v, c: color, tip: label });
    }
    addPool(32, pool.env32, 'var(--q1)');
    addPool(128, pool.env128, 'var(--q2)');
    addPool(512, prime.v, 'var(--q3)');
    bars(el, items, { max: 60, ticks: [0, 30, 60], h: 150, label: panel.b + ' by number of training procedural environments' });
  });

  var smallClips = $$('.tri-media video');
  function playSmall(v) {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { v.controls = true; return; }
    v.play().catch(function () { v.controls = true; });
  }
  if ('IntersectionObserver' in window) {
    var warm = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        var v = entry.target;
        warm.unobserve(v);
        if (v.readyState === 0 && v.paused) v.preload = 'auto';
      });
    }, { rootMargin:'360px 0px' });
    $$('.pv-stage video').forEach(function (v) { warm.observe(v); });
    var nearby = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) playSmall(entry.target);
        else entry.target.pause();
      });
    });
    smallClips.forEach(function (v) { nearby.observe(v); });
  } else smallClips.forEach(playSmall);

  var cb = $('#copy-bib');
  if (cb) cb.addEventListener('click', function () {
    var txt = $('#bib-text').textContent;
    var done = function () { cb.textContent = 'Copied'; setTimeout(function () { cb.textContent = 'Copy'; }, 1500); };
    if (navigator.clipboard) navigator.clipboard.writeText(txt).then(done, function () { cb.textContent = 'Select and copy'; });
    else cb.textContent = 'Select and copy';
  });
})();
