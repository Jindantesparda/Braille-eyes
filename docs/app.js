/* ==========================================================================
   Sound Vision — page behaviour

   Three things: an animated hero that shows what the device actually does, a
   scroll-reveal for the sections, and a count-up on the headline statistic.

   Everything respects prefers-reduced-motion. The hero is decorative, so with
   reduced motion enabled it settles on a fixed position rather than animating.
   ========================================================================== */

(function () {
  'use strict';

  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ------------------------------------------------------------ hero ---- */
  var source = document.getElementById('source');
  var glow = document.getElementById('sourceGlow');
  var sight = document.getElementById('sightline');
  var barL = document.getElementById('barL');
  var barR = document.getElementById('barR');
  var azOut = document.getElementById('azReadout');
  var distOut = document.getElementById('distReadout');
  var earL = document.getElementById('earL');
  var earR = document.getElementById('earR');

  if (source && barL && barR) {
    var CX = 210;          // head centre in the SVG's coordinate space
    var CY = 212;
    var R_MIN = 58;        // radius used for the nearest distance
    var R_MAX = 150;       // radius at the far end
    var D_MIN = 0.65;      // metres
    var D_MAX = 2.15;

    function place(azDeg, distM) {
      var rad = azDeg * Math.PI / 180;
      var k = (distM - D_MIN) / (D_MAX - D_MIN);
      var r = R_MIN + k * (R_MAX - R_MIN);

      // Azimuth 0 is straight ahead (up the page); + is to the right.
      var x = CX + Math.sin(rad) * r;
      var y = CY - Math.cos(rad) * r;

      source.setAttribute('cx', x.toFixed(1));
      source.setAttribute('cy', y.toFixed(1));
      glow.setAttribute('cx', x.toFixed(1));
      glow.setAttribute('cy', y.toFixed(1));
      glow.setAttribute('r', (34 + (1 - k) * 22).toFixed(1));
      sight.setAttribute('x2', x.toFixed(1));
      sight.setAttribute('y2', y.toFixed(1));

      // Interaural level difference: the near ear gets more, the far ear less.
      var s = Math.sin(rad);
      var rightGain = 0.5 + 0.5 * s;
      var leftGain = 0.5 - 0.5 * s;

      barR.style.width = (rightGain * 100).toFixed(1) + '%';
      barL.style.width = (leftGain * 100).toFixed(1) + '%';

      // The ears themselves brighten as they receive more.
      earR.style.opacity = (0.35 + 0.65 * rightGain).toFixed(2);
      earL.style.opacity = (0.35 + 0.65 * leftGain).toFixed(2);

      azOut.textContent = (azDeg >= 0 ? '+' : '') + azDeg.toFixed(1) + '\u00B0';
      distOut.textContent = distM.toFixed(2) + ' m';
    }

    if (reduced) {
      place(28, 1.2);
    } else {
      var start = performance.now();
      var running = true;
      var step = function (now) {
        if (!running) { return; }
        var t = (now - start) / 1000;
        // Two slow, incommensurate cycles so the motion never looks like a loop.
        var az = Math.sin(t * 0.55) * 72;
        var dist = 1.4 + Math.sin(t * 0.31 + 1.1) * 0.75;
        place(az, dist);
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);

      // Stop the work when the tab is hidden or the hero scrolls away.
      document.addEventListener('visibilitychange', function () {
        if (document.hidden) {
          running = false;
        } else if (!running) {
          running = true;
          start = performance.now() - 1000;
          requestAnimationFrame(step);
        }
      });
    }
  }

  /* ---------------------------------------------------------- reveal ---- */
  var reveals = document.querySelectorAll('.reveal');

  if ('IntersectionObserver' in window && !reduced) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add('in');
          io.unobserve(entry.target);
        }
      });
    }, { threshold: 0.12, rootMargin: '0px 0px -40px 0px' });

    reveals.forEach(function (el, i) {
      // A small stagger so cards arrive in sequence rather than all at once.
      el.style.transitionDelay = ((i % 4) * 70) + 'ms';
      io.observe(el);
    });
  } else {
    reveals.forEach(function (el) { el.classList.add('in'); });
  }

  /* ---------------------------------------------------------- count ----- */
  var counters = document.querySelectorAll('[data-count]');
  var counted = false;

  function runCounters() {
    if (counted) { return; }
    counted = true;
    counters.forEach(function (el) {
      var target = parseFloat(el.getAttribute('data-count'));
      if (!isFinite(target)) { return; }
      if (reduced) { el.textContent = target.toFixed(1); return; }

      var t0 = performance.now();
      var dur = 1100;
      var tick = function (now) {
        var p = Math.min(1, (now - t0) / dur);
        // ease-out cubic
        var eased = 1 - Math.pow(1 - p, 3);
        el.textContent = (target * eased).toFixed(1);
        if (p < 1) { requestAnimationFrame(tick); }
      };
      requestAnimationFrame(tick);
    });
  }

  if ('IntersectionObserver' in window) {
    var statObs = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { runCounters(); statObs.disconnect(); }
      });
    }, { threshold: 0.4 });
    var statsSection = document.querySelector('.stat-grid');
    if (statsSection) { statObs.observe(statsSection); }
  } else {
    runCounters();
  }

  /* ------------------------------------------------------------- nav ---- */
  var nav = document.querySelector('.nav');
  if (nav) {
    var onScroll = function () {
      nav.classList.toggle('scrolled', window.scrollY > 12);
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
  }
})();

/* ========================================================================
   "In use" scene

   The walker follows a smooth path that already veers around both obstacles -
   the veer is a consequence of the cue, drawn as if it had happened. What the
   animation makes visible is the cue arriving first: the target is flagged while
   it is still more than a stride away, and the walker's heading has begun to turn
   before the cane reaches it.
   ======================================================================== */
(function () {
  'use strict';

  var scene = document.getElementById('walkScene');
  if (!scene) { return; }

  var person = document.getElementById('walkPerson');
  var sight = document.getElementById('walkSight');
  var glowDot = document.getElementById('walkGlowDot');
  var readout = document.getElementById('walkReadout');
  var label = document.getElementById('walkLabel');

  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  var X0 = 34;          // off the left edge
  var X1 = 766;         // off the right edge
  var BASE_Y = 252;
  var DETECT_PX = 215;  // how far ahead the system flags something
  var METRES_PER_PX = 1 / 118;

  // Two obstacles, one above the path and one below, so the walker has to veer
  // both ways and the cue changes side.
  var OBSTACLES = [
    { x: 330, y: 174, ring: document.getElementById('walkRingA') },
    { x: 600, y: 300, ring: document.getElementById('walkRingB') }
  ];

  function pathY(x) {
    // Positive bump = move down the page, away from the chair which sits above.
    return BASE_Y
      + 48 * Math.exp(-Math.pow((x - 330) / 82, 2))
      - 44 * Math.exp(-Math.pow((x - 600) / 82, 2));
  }

  function render(x) {
    var y = pathY(x);
    var slope = (pathY(x + 4) - pathY(x - 4)) / 8;
    var angle = Math.atan2(slope, 1);

    var fadeIn = Math.min(1, (x - X0) / 70);
    var fadeOut = Math.min(1, (X1 - x) / 70);
    var fade = Math.max(0, Math.min(fadeIn, fadeOut));

    person.setAttribute('opacity', fade.toFixed(2));
    person.setAttribute('transform',
      'translate(' + x.toFixed(1) + ',' + y.toFixed(1) + ') ' +
      'rotate(' + (angle * 180 / Math.PI).toFixed(2) + ')');

    // Nearest obstacle that is ahead of the walker.
    var best = null;
    var bestDist = Infinity;
    for (var i = 0; i < OBSTACLES.length; i++) {
      var o = OBSTACLES[i];
      if (o.x < x - 10) { continue; }          // already passed
      var d = Math.hypot(o.x - x, o.y - y);
      if (d < bestDist) { bestDist = d; best = o; }
    }

    var active = best && bestDist < DETECT_PX;

    for (var j = 0; j < OBSTACLES.length; j++) {
      OBSTACLES[j].ring.setAttribute('opacity', '0');
    }

    if (active) {
      // Pulse the ring so it reads as "something is being tracked".
      var pulse = 0.6 + 0.4 * Math.sin(performance.now() / 260);
      best.ring.setAttribute('opacity', (fade * pulse).toFixed(2));

      sight.setAttribute('x1', x.toFixed(1));
      sight.setAttribute('y1', y.toFixed(1));
      sight.setAttribute('x2', best.x.toFixed(1));
      sight.setAttribute('y2', best.y.toFixed(1));
      sight.setAttribute('opacity', (0.75 * fade).toFixed(2));

      glowDot.setAttribute('cx', best.x.toFixed(1));
      glowDot.setAttribute('cy', best.y.toFixed(1));
      glowDot.setAttribute('opacity', fade.toFixed(2));

      // Which side of the walker it is on: sign of the 2D cross product.
      var hx = Math.cos(angle), hy = Math.sin(angle);
      var vx = best.x - x, vy = best.y - y;
      var cross = hx * vy - hy * vx;

      var metres = bestDist * METRES_PER_PX;
      label.textContent = metres.toFixed(1) + ' m \u00B7 ' +
                          (cross > 0 ? 'right' : 'left');

      readout.setAttribute('transform',
        'translate(' + x.toFixed(1) + ',' + (y - 34).toFixed(1) + ')');
      readout.setAttribute('opacity', fade.toFixed(2));
    } else {
      sight.setAttribute('opacity', '0');
      glowDot.setAttribute('opacity', '0');
      readout.setAttribute('opacity', '0');
    }
  }

  if (reduced) {
    render(360);            // a representative frozen frame
    return;
  }

  var PERIOD = 13000;       // ms for one walk across the scene
  var t0 = performance.now();
  var running = true;

  function step(now) {
    if (!running) { return; }
    var p = ((now - t0) % PERIOD) / PERIOD;
    render(X0 + p * (X1 - X0));
    requestAnimationFrame(step);
  }
  requestAnimationFrame(step);

  document.addEventListener('visibilitychange', function () {
    if (document.hidden) {
      running = false;
    } else if (!running) {
      running = true;
      t0 = performance.now();
      requestAnimationFrame(step);
    }
  });
})();
