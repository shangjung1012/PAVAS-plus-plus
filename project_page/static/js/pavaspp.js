// PAVAS++ project page: listening clips with onset strips, one clip playing at a time.
// Clip data (onset envelopes, annotated hits) comes from window.CLIPS (static/js/clips.js).
(function () {
  const NS = 'http://www.w3.org/2000/svg';
  const OURS = '#A8423A';
  const BASE = '#8F8984';
  const RULE = '#1E1E1E';
  const PANEL = '#EEE9E3';

  function el(tag, attrs) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    return e;
  }

  // Onset strip: filled onset envelope of the clip's audio, dashed annotated hits, blue playhead.
  function strip(rec, item, ours, useShifted) {
    const W = 400, H = 56;
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: 'none', class: 'strip' });
    svg.appendChild(el('rect', { x: 0, y: 0, width: W, height: H, fill: PANEL }));
    const n = item.env.length;
    const pts = item.env.map((e, i) => `${((i + 0.5) / n) * W},${H - e * (H - 4)}`).join(' ');
    const c = ours ? OURS : BASE;
    svg.appendChild(el('polygon', { points: `0,${H} ${pts} ${W},${H}`, fill: c, stroke: c, 'stroke-width': 1.5, 'stroke-linejoin': 'round', opacity: ours ? 0.9 : 0.8 }));
    const ref = useShifted && rec.shifted ? rec.shifted : rec.hits;
    for (const s of ref) {
      const x = (s / rec.dur) * W;
      svg.appendChild(el('line', { x1: x, x2: x, y1: 0, y2: H, stroke: RULE, 'stroke-width': 1.2, 'stroke-dasharray': '3 3', 'vector-effect': 'non-scaling-stroke' }));
    }
    const head = el('line', { x1: 0, x2: 0, y1: 0, y2: H, stroke: '#1E6FD9', 'stroke-width': 2, 'vector-effect': 'non-scaling-stroke', visibility: 'hidden' });
    svg.appendChild(head);
    return { svg, head, W, dur: rec.dur };
  }

  const videos = [];

  function buildClip(fig) {
    const g = fig.dataset.g, k = fig.dataset.k;
    const rec = (window.CLIPS || {})[g];
    const ours = fig.hasAttribute('data-ours');
    if (ours) fig.classList.add('ours');
    const v = document.createElement('video');
    v.src = `static/videos/${g}_${k}.mp4`;
    v.poster = `static/images/${g}.jpg`;
    v.controls = true;
    v.preload = 'none';
    v.playsInline = true;
    v.setAttribute('aria-label', (fig.dataset.label || '') + ' (' + g + ')');
    fig.appendChild(v);
    videos.push(v);
    if (fig.dataset.label) {
      const cap = document.createElement('figcaption');
      cap.className = 'clip-label';
      cap.textContent = fig.dataset.label;
      fig.appendChild(cap);
    }
    if (rec && rec.items[k] && !fig.hasAttribute('data-nostrip')) {
      const s = strip(rec, rec.items[k], ours, fig.hasAttribute('data-shifted'));
      fig.appendChild(s.svg);
      let raf = 0;
      const tick = () => {
        const x = (v.currentTime / s.dur) * s.W;
        s.head.setAttribute('x1', x);
        s.head.setAttribute('x2', x);
        raf = requestAnimationFrame(tick);
      };
      v.addEventListener('play', () => { s.head.setAttribute('visibility', 'visible'); raf = requestAnimationFrame(tick); });
      v.addEventListener('pause', () => cancelAnimationFrame(raf));
      v.addEventListener('ended', () => { cancelAnimationFrame(raf); s.head.setAttribute('visibility', 'hidden'); });
    }
    if (fig.dataset.sub) {
      const sub = document.createElement('div');
      sub.className = 'clip-sub';
      sub.textContent = fig.dataset.sub;
      fig.appendChild(sub);
    }
  }

  // Detector figure: contact probability over the 8 s clip, annotated hits dashed.
  function buildContactCurve(box) {
    const m = ((window.CLIPS || {}).detector || {}).meta || {};
    const probs = m.probs ? JSON.parse(m.probs) : [];
    const hits = m.hits ? JSON.parse(m.hits) : [];
    const W = 760, H = 200;
    const svg = el('svg', { viewBox: `0 0 ${W} ${H + 34}`, class: 'contact-curve', role: 'img', 'aria-label': 'Detector contact probability for one test clip, with annotated hits' });
    svg.appendChild(el('rect', { x: 0, y: 0, width: W, height: H, fill: PANEL }));
    const n = Math.max(probs.length, 2);
    const pts = probs.map((p, i) => `${(i / (n - 1)) * W},${H - p * (H - 10)}`).join(' ');
    svg.appendChild(el('polygon', { points: `0,${H} ${pts} ${W},${H}`, fill: OURS, opacity: 0.25 }));
    svg.appendChild(el('polyline', { points: pts, fill: 'none', stroke: OURS, 'stroke-width': 2.5 }));
    for (const s of hits) {
      const x = (s / 8) * W;
      svg.appendChild(el('line', { x1: x, x2: x, y1: 0, y2: H, stroke: RULE, 'stroke-width': 1.5, 'stroke-dasharray': '5 5' }));
    }
    for (const s of [0, 2, 4, 6, 8]) {
      const t = el('text', { x: (s / 8) * W, y: H + 26, 'text-anchor': s === 0 ? 'start' : s === 8 ? 'end' : 'middle', 'font-size': 18, fill: '#8B8884' });
      t.textContent = `${s} s`;
      svg.appendChild(t);
    }
    box.appendChild(svg);
  }

  // Horizontal bars: <div class="bars" data-max="1"><div data-v="0.6" data-t="0.607" data-label="Ours" data-ours></div>...
  function buildBars(box) {
    const max = parseFloat(box.dataset.max);
    for (const row of Array.from(box.children)) {
      const v = parseFloat(row.dataset.v);
      row.className = 'bar-row' + (row.hasAttribute('data-ours') ? ' ours' : '') + (row.hasAttribute('data-real') ? ' real' : '');
      row.innerHTML = '';
      const l = document.createElement('span'); l.className = 'bar-label'; l.textContent = row.dataset.label;
      const t = document.createElement('span'); t.className = 'bar-track';
      const f = document.createElement('span'); f.className = 'bar-fill'; f.style.width = `${Math.max(0, Math.min(1, v / max)) * 100}%`;
      t.appendChild(f);
      const n = document.createElement('span'); n.className = 'bar-value'; n.textContent = row.dataset.t;
      row.append(l, t, n);
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('figure.clip').forEach(buildClip);
    document.querySelectorAll('.contact-curve-box').forEach(buildContactCurve);
    document.querySelectorAll('.bars').forEach(buildBars);
    // Only one clip plays at a time.
    for (const v of videos) {
      v.addEventListener('play', () => { for (const o of videos) if (o !== v && !o.paused) o.pause(); });
    }
  });
})();
