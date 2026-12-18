'use strict';
(() => {
  const DATA_URL = 'assets/data/site.json';
  const H36M_URL = 'assets/data/h36m.json';
  const SVGNS = 'http://www.w3.org/2000/svg';
  const COLOR = { deep_linear: '#006bff', endpoint: '#7546a1', sam3d: '#e0475b', vggt: '#9e1f4f', da3: '#b8860b', gt: '#5b6573' };
  const METHODS = [
    { key: 'deep_linear', label: 'Deep linear', legend: 'Deep linear (ours)', shape: 'circle', ours: true },
    { key: 'endpoint', label: 'Endpoint-activated network', legend: 'Endpoint-activated network (ours)', shape: 'ring', ours: true },
    { key: 'sam3d', label: 'SAM 3D', shape: 'square' },
    { key: 'vggt', label: 'VGGT', shape: 'triangle' },
    { key: 'da3', label: 'Depth Anything 3', shape: 'diamond' },
  ];
  const RGB = METHODS.filter((m) => !m.ours);
  const SUB = {
    pascal: { deep_linear: 'ours · 2D points only', endpoint: 'ours · 2D points only', sam3d: 'photo + box around the points', vggt: 'photo, read at the points', da3: 'photo, read at the points' },
    h36m: { deep_linear: 'ours · 2D joints only', endpoint: 'ours · 2D joints only', sam3d: 'photo · *12 of 17 joints', vggt: 'photo, read at the joints', da3: 'photo + calibration, read at the joints' },
  };
  const VIEW_LABEL = { pascal: { sam3d: 'SAM 3D Objects' }, h36m: { sam3d: 'SAM 3D Body*' } };
  // Scores computed on fewer joints than the rest are starred wherever they appear.
  const STAR_H36M = { sam3d: 'SAM 3D Body predicts 12 of the 17 joints and is scored on those 12; every other method on all 17.' };
  const HOME = { yaw: -0.62, pitch: 0.22 };
  const GRAB_PX = 40;
  const reduced = !!(window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches);

  const $ = (sel, root = document) => root.querySelector(sel);
  const fmt = (v, d = 1) => (v == null || !Number.isFinite(v) ? '–' : v.toFixed(d));
  const pad3 = (n) => String(n).padStart(3, '0');
  const int = (v) => (Number.isFinite(v) ? Math.round(v).toLocaleString('en-GB') : '–');
  function h(tag, attrs = {}, ...kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === 'class') n.className = v;
      else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v === true ? '' : v);
    }
    for (const kid of kids.flat()) if (kid != null) n.append(kid.nodeType ? kid : document.createTextNode(kid));
    return n;
  }
  function s(tag, attrs = {}) {
    const n = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v != null) n.setAttribute(k, v);
    return n;
  }
  function marker(shape, x, y, r, fill, ring = '#fff') {
    let n;
    if (shape === 'square') n = s('rect', { x: x - r * 0.86, y: y - r * 0.86, width: r * 1.72, height: r * 1.72, rx: 1.5 });
    else if (shape === 'triangle') n = s('path', { d: `M${x} ${y - r * 1.15}L${x + r * 1.08} ${y + r * 0.78}L${x - r * 1.08} ${y + r * 0.78}Z` });
    else if (shape === 'diamond') n = s('path', { d: `M${x} ${y - r * 1.2}L${x + r * 1.05} ${y}L${x} ${y + r * 1.2}L${x - r * 1.05} ${y}Z` });
    else n = s('circle', { cx: x, cy: y, r: shape === 'ring' ? r * 0.82 : r });
    if (shape === 'ring') {
      // Hollow marker: a thick coloured outline, so it reads apart from the filled deep linear dot.
      n.setAttribute('fill', '#fff');
      n.setAttribute('stroke', fill);
      n.setAttribute('stroke-width', '2.8');
      return n;
    }
    n.setAttribute('fill', fill);
    n.setAttribute('stroke', ring);
    n.setAttribute('stroke-width', '2');
    n.setAttribute('stroke-linejoin', 'round');
    return n;
  }
  function legendKey(m) {
    const k = s('svg', { width: 14, height: 14, viewBox: '0 0 14 14', 'aria-hidden': 'true' });
    k.append(marker(m.shape, 7, 7, 4.6, COLOR[m.key], 'none'));
    return k;
  }
  async function getJSON(url) {
    const r = await fetch(url, { cache: 'no-cache' });
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    return r.json();
  }

  // ------------------------------------------------------------------ geometry
  function mean(P, idx) {
    const m = [0, 0, 0];
    for (const i of idx) for (let k = 0; k < 3; k++) m[k] += P[i][k];
    return m.map((v) => v / idx.length);
  }
  function det3(m) {
    return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  }
  function invT3(m) {
    // Transpose of the inverse (cofactor matrix / determinant).
    const d = det3(m);
    const c = (r0, c0, r1, c1) => m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    return [
      [c(1, 1, 2, 2) / d, -c(1, 0, 2, 2) / d, c(1, 0, 2, 1) / d],
      [-c(0, 1, 2, 2) / d, c(0, 0, 2, 2) / d, -c(0, 0, 2, 1) / d],
      [c(0, 1, 1, 2) / d, -c(0, 0, 1, 2) / d, c(0, 0, 1, 1) / d],
    ];
  }
  const frob3 = (m) => Math.hypot(...m.flat());
  // Orthogonal polar factor U Vᵀ of H (reflections allowed), by scaled Newton iteration.
  function polar(H) {
    let X = H.map((r) => r.slice());
    const n0 = frob3(X) || 1;
    if (Math.abs(det3(X)) < 1e-10 * n0 ** 3) X = X.map((r, i) => r.map((v, j) => v + (i === j ? 1e-6 * n0 : 0)));
    for (let it = 0; it < 60; it++) {
      const Y = invT3(X);
      const g = Math.sqrt(frob3(Y) / frob3(X));
      const N = X.map((r, i) => r.map((v, j) => 0.5 * (g * v + Y[i][j] / g)));
      const delta = frob3(N.map((r, i) => r.map((v, j) => v - X[i][j])));
      X = N;
      if (delta < 1e-13) break;
    }
    return X;
  }
  // The paper's fit: norm-ratio scale and orthogonal alignment on idx;
  // error = mean distance over idx / ‖centred target on idx‖ × 1000.
  function align(P, G, idx) {
    const pm = mean(P, idx), gm = mean(G, idx);
    const A = idx.map((i) => P[i].map((v, k) => v - pm[k]));
    const B = idx.map((i) => G[i].map((v, k) => v - gm[k]));
    const pn = Math.hypot(...A.flat()), gn = Math.hypot(...B.flat());
    const H = [0, 1, 2].map((a) => [0, 1, 2].map((b) => A.reduce((t, row, i) => t + row[a] * B[i][b], 0)));
    const R = polar(H);
    const sc = gn / pn;
    const display = P.map((p) => {
      const q = p.map((v, k) => v - pm[k]);
      return [0, 1, 2].map((b) => sc * (q[0] * R[0][b] + q[1] * R[1][b] + q[2] * R[2][b]) + gm[b]);
    });
    let err = 0;
    for (const i of idx) err += Math.hypot(display[i][0] - G[i][0], display[i][1] - G[i][1], display[i][2] - G[i][2]);
    return { display, error: (err / idx.length / gn) * 1000 };
  }
  // Both lifters see the same input: centre, unit Frobenius norm, sign flip, flattened (x0, y0, x1, y1, …).
  function normInput(xy) {
    const J = xy.length;
    let mx = 0, my = 0;
    for (const [x, y] of xy) { mx += x / J; my += y / J; }
    let n = 0;
    for (const [x, y] of xy) n += (x - mx) ** 2 + (y - my) ** 2;
    n = Math.sqrt(n) || 1;
    const x = new Float64Array(2 * J);
    xy.forEach(([a, b], j) => { x[2 * j] = -(a - mx) / n; x[2 * j + 1] = -(b - my) / n; });
    return x;
  }
  const toPoints = (y) => Array.from({ length: y.length / 3 }, (_, j) => [y[3 * j], y[3 * j + 1], y[3 * j + 2]]);
  // Deep linear, deployed: the trained layers multiplied out into one affine map.
  function lift(affine, xy) {
    const x = normInput(xy);
    const { weight: W, bias: b } = affine;
    const y = new Float64Array(W.length);
    for (let r = 0; r < W.length; r++) {
      const row = W[r];
      let t = b[r];
      for (let i = 0; i < row.length; i++) t += row[i] * x[i];
      y[r] = t;
    }
    return toPoints(y);
  }
  // erf with |error| < 1.5e-7 (Abramowitz and Stegun 7.1.26), for the exact GELU used in training.
  function erf(v) {
    const sgn = v < 0 ? -1 : 1, a = Math.abs(v);
    const t = 1 / (1 + 0.3275911 * a);
    const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
    return sgn * y;
  }
  const gelu = (v) => 0.5 * v * (1 + erf(v / Math.SQRT2));
  function affineMap(W, b, x, rows, cols, act) {
    const out = new Float64Array(rows);
    for (let r = 0; r < rows; r++) {
      let t = b[r];
      const o = r * cols;
      for (let c = 0; c < cols; c++) t += W[o + c] * x[c];
      out[r] = act ? act(t) : t;
    }
    return out;
  }
  // Endpoint-activated network, deployed: first layer, GELU, the linear middle collapsed to one matrix M, GELU, coordinate head.
  function endpointLift(m, xy) {
    const x = normInput(xy);
    const h1 = affineMap(m.W0, m.b0, x, m.w, 2 * m.J, gelu);
    const h2 = affineMap(m.M, m.c, h1, m.w, m.w, gelu);
    return toPoints(affineMap(m.W1, m.b1, h2, 3 * m.J, m.w));
  }
  const endpointCache = new Map();
  function loadEndpoint(meta) {
    if (!meta || !meta.file) return Promise.resolve(null);
    if (!endpointCache.has(meta.file)) {
      const p = fetch(meta.file).then((r) => {
        if (!r.ok) throw new Error(`${meta.file}: HTTP ${r.status}`);
        return r.arrayBuffer();
      }).then((buf) => {
        const f = new Float32Array(buf);
        const J = meta.joints, w = meta.width, I = 2 * J, O = 3 * J;
        if (f.length !== w * I + w + w * w + w + O * w + O) throw new Error(`${meta.file}: unexpected size`);
        let o = 0;
        const take = (n) => { const v = f.subarray(o, o + n); o += n; return v; };
        const m = { J, w, W0: take(w * I), b0: take(w), M: take(w * w), c: take(w), W1: take(O * w), b1: take(O) };
        m.ready = true;
        meta.model = m;
        return m;
      });
      p.catch(() => endpointCache.delete(meta.file));
      endpointCache.set(meta.file, p);
    }
    return endpointCache.get(meta.file);
  }
  function bounds(points) {
    const c = [0, 1, 2].map((k) => points.reduce((t, p) => t + p[k], 0) / points.length);
    const r = Math.max(...points.map((p) => Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2])));
    return { c, r };
  }

  // ------------------------------------------------------------------ fill-ins
  function fill(data) {
    for (const n of document.querySelectorAll('[data-fill]')) {
      const v = data.fill && data.fill[n.dataset.fill];
      if (v != null) n.textContent = v;
    }
  }

  // ------------------------------------------------------------------ results chart
  function resultsChart(data) {
    const host = $('#results-chart');
    const tip = $('#results-tip');
    const card = host.closest('.chart-card');
    const tableHost = $('#results-table');
    const legend = $('#results .legend');
    if (legend) legend.replaceChildren(...METHODS.map((m) => h('span', {}, legendKey(m), m.legend || m.label)));
    let protocol = 'all';
    const buttons = [...document.querySelectorAll('[data-protocol]')];
    for (const b of buttons) {
      b.addEventListener('click', () => {
        protocol = b.dataset.protocol;
        buttons.forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
        draw();
      });
    }
    function niceStep(max) {
      const raw = max / 5, p = 10 ** Math.floor(Math.log10(raw));
      return [1, 2, 2.5, 5, 10].map((m) => m * p).find((v) => v >= raw);
    }
    function draw() {
      const rows = (data.results[protocol] || []).filter((r) => r.scores && Number.isFinite(r.scores.deep_linear));
      host.replaceChildren();
      hideTip();
      if (!rows.length) { host.append(h('p', { class: 'note' }, 'Results are not available.')); return; }
      const W = Math.max(320, host.clientWidth || 900);
      const narrow = W < 600;
      const labelW = narrow ? 96 : 156, ratioW = narrow ? 46 : 112, top = 44, rowH = narrow ? 30 : 32, gap = 14, axisH = 46;
      const ys = [];
      let y = top;
      rows.forEach((r, i) => { if (i && r.group !== rows[i - 1].group) y += gap; ys.push(y + rowH / 2); y += rowH; });
      const H = y + axisH;
      let max = 0;
      for (const r of rows) for (const m of METHODS) if (Number.isFinite(r.scores[m.key])) max = Math.max(max, r.scores[m.key]);
      const step = niceStep(max);
      max = Math.ceil(max / step) * step;
      const x0 = labelW, x1 = W - ratioW - 14;
      const X = (v) => x0 + (v / max) * (x1 - x0);
      const svgEl = s('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img',
        'aria-label': `Dot plot of PA-MPJPE per dataset for deep linear, the endpoint-activated network, SAM 3D, VGGT and Depth Anything 3, ${protocol === 'all' ? 'all landmarks' : 'visible landmarks only'}. The same numbers are in the table below.` });
      const grid = s('g');
      for (let v = 0; v <= max + 1e-9; v += step) {
        grid.append(s('line', { x1: X(v), x2: X(v), y1: top - 4, y2: y + 4, stroke: v === 0 ? '#c9ced6' : '#eceef2', 'stroke-width': 1 }));
        const t = s('text', { x: X(v), y: y + 20, 'text-anchor': 'middle', class: 'tick' });
        t.textContent = Number.isInteger(v) ? v : v.toFixed(1);
        grid.append(t);
      }
      const axisLabel = s('text', { x: (x0 + x1) / 2, y: y + 40, 'text-anchor': 'middle', class: 'tick' });
      axisLabel.textContent = 'PA-MPJPE, lower is better';
      grid.append(axisLabel);
      const rh = s('text', { x: W - 4, y: top - 18, 'text-anchor': 'end', class: 'ratio' });
      rh.textContent = narrow ? '÷ DL' : 'Best photo model ÷ DL';
      grid.append(rh);
      svgEl.append(grid);
      rows.forEach((r, i) => {
        const cy = ys[i];
        const g = s('g');
        if (i % 2 === 0) g.append(s('rect', { x: 0, y: cy - rowH / 2, width: W, height: rowH, fill: '#fafbfc' }));
        const label = s('text', { x: 4, y: cy + 4.5, class: 'rowlabel' + (r.strong ? ' strong' : '') });
        label.textContent = narrow && r.short ? r.short : r.label;
        g.append(label);
        const vals = METHODS.map((m) => r.scores[m.key]).filter(Number.isFinite);
        g.append(s('line', { x1: X(Math.min(...vals)), x2: X(Math.max(...vals)), y1: cy, y2: cy, stroke: '#d3d8df', 'stroke-width': 2, 'stroke-linecap': 'round' }));
        // Photo models first, then deep linear, then the endpoint ring on top. Where the ring overlaps the
        // deep linear dot it is left unfilled, so the dot shows through it instead of hiding it.
        const dl = r.scores[METHODS[0].key];
        for (const m of [...RGB, METHODS[0], METHODS[1]]) {
          const v = r.scores[m.key];
          if (Number.isFinite(v)) {
            const mk = marker(m.shape, X(v), cy, m.ours ? 6 : 5.2, COLOR[m.key]);
            if (m.shape === 'ring' && Number.isFinite(dl) && Math.abs(X(v) - X(dl)) < 13) mk.setAttribute('fill', 'none');
            g.append(mk);
          }
          if (Number.isFinite(v) && starOf(r, m)) {
            const t = s('text', { x: X(v) + 5, y: cy - 4, class: 'star' });
            t.textContent = '*';
            g.append(t);
          }
        }
        const best = Math.min(...RGB.map((m) => r.scores[m.key]).filter(Number.isFinite));
        const bestStar = RGB.some((m) => r.scores[m.key] === best && starOf(r, m));
        const rt = s('text', { x: W - 4, y: cy + 4.5, 'text-anchor': 'end', class: 'rowlabel num' + (r.strong ? ' strong' : '') });
        rt.textContent = Number.isFinite(best) ? `×${(best / r.scores.deep_linear).toFixed(1)}${bestStar ? '*' : ''}` : '–';
        g.append(rt);
        const hit = s('rect', { x: 0, y: cy - rowH / 2, width: W, height: rowH, fill: 'transparent', tabindex: 0, 'aria-label': rowText(r) });
        hit.addEventListener('pointermove', (ev) => showTip(r, ev, cy));
        hit.addEventListener('pointerenter', (ev) => showTip(r, ev, cy));
        hit.addEventListener('focus', () => showTip(r, null, cy));
        hit.addEventListener('pointerleave', hideTip);
        hit.addEventListener('blur', hideTip);
        g.append(hit);
        svgEl.append(g);
      });
      // Direct labels on the first row, spread apart so they never collide.
      const first = rows[0];
      const short = (m) => (narrow ? ({ da3: 'DA3', endpoint: 'Endpoint', deep_linear: 'DL' }[m.key] || m.label) : m.label);
      const items = METHODS.filter((m) => Number.isFinite(first.scores[m.key]))
        .map((m) => ({ m, x: X(first.scores[m.key]), w: short(m).length * 6.6 + 8 }))
        .sort((a, b) => a.x - b.x);
      items.forEach((it) => (it.lx = it.x));
      for (let pass = 0; pass < 4; pass++) {
        for (let i = 1; i < items.length; i++) {
          const need = items[i - 1].lx + items[i - 1].w / 2 + items[i].w / 2 + 4;
          if (items[i].lx < need) items[i].lx = need;
        }
        const last = items[items.length - 1];
        const over = last ? last.lx + last.w / 2 - (W - ratioW - 4) : 0;
        if (over > 0) items.forEach((it) => (it.lx -= over));
        if (items.length && items[0].lx - items[0].w / 2 < 4) {
          const shift = 4 - (items[0].lx - items[0].w / 2);
          items.forEach((it) => (it.lx += shift));
        }
      }
      for (const it of items) {
        const t = s('text', { x: it.lx, y: top - 18, 'text-anchor': 'middle', class: 'ratio', style: 'fill:#3a4252' });
        t.textContent = short(it.m);
        svgEl.append(t);
        svgEl.append(s('path', { d: `M${it.lx} ${top - 13}L${it.x} ${ys[0] - 9}`, stroke: '#b9c0ca', 'stroke-width': 1, fill: 'none' }));
      }
      host.append(svgEl);
      const stars = [...new Set(rows.flatMap((r) => Object.values(r.star || {})))];
      if (stars.length) host.append(h('p', { class: 'chart-footnote' }, ...stars.map((t) => h('span', {}, `* ${t}`))));
      table(rows);
    }
    function starOf(r, m) { return r.star && r.star[m.key]; }
    function val(r, m) { return fmt(r.scores[m.key]) + (starOf(r, m) && Number.isFinite(r.scores[m.key]) ? '*' : ''); }
    function rowText(r) {
      return `${r.label}: ` + METHODS.map((m) => `${m.label} ${val(r, m)}`).join(', ') + (r.n ? `; ${r.n.toLocaleString('en-GB')} ${r.unit || 'images'}` : '') +
        Object.values(r.star || {}).map((t) => `. * ${t}`).join('');
    }
    function showTip(r, ev, cy) {
      const lines = METHODS.map((m) => `<div class="r"><span><i style="background:${COLOR[m.key]}"></i>${m.legend || m.label}</span><span class="num">${val(r, m)}</span></div>`).join('');
      const notes = [r.note, ...Object.values(r.star || {}).map((t) => `* ${t}`)].filter(Boolean);
      tip.innerHTML = `<b>${r.label}</b>${lines}` +
        (r.n ? `<div class="r" style="margin-top:4px;color:var(--muted)"><span>${r.unit || 'images'}</span><span class="num">${r.n.toLocaleString('en-GB')}</span></div>` : '') +
        notes.map((t) => `<div style="margin-top:4px;color:var(--muted);max-width:260px;white-space:normal">${t}</div>`).join('');
      const box = card.getBoundingClientRect();
      const hostBox = host.getBoundingClientRect();
      tip.classList.add('on');
      const tw = tip.offsetWidth;
      let x = ev ? ev.clientX - box.left + 16 : hostBox.left - box.left + 180;
      if (x + tw > box.width - 8) x = Math.max(8, (ev ? ev.clientX - box.left : x) - tw - 16);
      tip.style.left = `${x}px`;
      tip.style.top = `${hostBox.top - box.top + cy + 18}px`;
    }
    function hideTip() { tip.classList.remove('on'); }
    function table(rows) {
      const best = (r) => Math.min(...METHODS.map((m) => r.scores[m.key]).filter(Number.isFinite));
      tableHost.replaceChildren(h('table', {},
        h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, 'Dataset'), ...METHODS.map((m) => h('th', { scope: 'col' }, m.legend || m.label)), h('th', { scope: 'col' }, 'Images or frames'))),
        h('tbody', {}, ...rows.map((r) => h('tr', { class: r.strong ? 'total' : null },
          h('td', {}, r.label),
          ...METHODS.map((m) => h('td', { class: 'num' + (r.scores[m.key] === best(r) ? ' best' : ''), title: starOf(r, m) || null }, val(r, m))),
          h('td', { class: 'num' }, r.n ? r.n.toLocaleString('en-GB') : '–'))))));
    }
    draw();
    let w = host.clientWidth;
    // Redrawing also changes the chart height. Keep that write out of resize delivery.
    new ResizeObserver(() => {
      if (Math.abs(host.clientWidth - w) <= 2) return;
      w = host.clientWidth;
      requestAnimationFrame(draw);
    }).observe(host);
  }

  // ------------------------------------------------------------------ endpoint vs PAUL table (main workbook)
  function endpointTable(data) {
    const t = $('#endpoint-table');
    const rows = data.endpoint && data.endpoint.rows;
    if (!t || !rows) return;
    const cell = (v, extra) => {
      if (!v || !Number.isFinite(v.mean)) return h('td', { class: 'num' }, '–');
      return h('td', { class: 'num' + (extra || '') },
        v.sd != null ? `${fmt(v.mean)} ± ${fmt(v.sd)}` : fmt(v.mean),
        v.arch ? h('small', {}, v.arch) : null);
    };
    const maxGain = Math.max(...rows.map((r) => Math.abs(1 - r.endpoint.mean / r.paul.mean)));
    t.replaceChildren(
      h('thead', {}, h('tr', {},
        h('th', { scope: 'col' }, 'Dataset'),
        h('th', { scope: 'col' }, 'PAUL (tuned)'),
        h('th', { scope: 'col' }, 'Deep linear (ours)'),
        h('th', { scope: 'col' }, 'Endpoint-activated network (ours)'),
        h('th', { scope: 'col', style: 'text-align:left;padding-left:22px' }, 'Endpoint-activated network vs PAUL'),
        h('th', { scope: 'col' }, 'Deployed parameters vs PAUL'))),
      h('tbody', {}, ...rows.map((r) => {
        const lowest = Math.min(r.paul.mean, r.linear.mean, r.endpoint.mean);
        const change = r.endpoint.mean / r.paul.mean - 1;
        const better = change < 0;
        const width = Math.max(2, (Math.abs(change) / maxGain) * 110);
        const share = r.endpoint.params / r.paul.params;
        return h('tr', { class: r.strong ? 'total' : null },
          h('td', {}, r.label),
          cell(r.paul, r.paul.mean === lowest ? ' best' : ''),
          cell(r.linear, r.linear.mean === lowest ? ' best' : ''),
          cell(r.endpoint, r.endpoint.mean === lowest ? ' best' : ''),
          h('td', { class: 'num gain', style: 'text-align:left;padding-left:22px' },
            h('span', { style: 'display:inline-block;width:3.6em;text-align:right' }, `${better ? '−' : '+'}${Math.abs(change * 100).toFixed(0)}%`),
            h('span', { class: 'bar' + (better ? '' : ' neg'), style: `width:${width.toFixed(1)}px`, title: better ? 'Endpoint-activated network error is lower than PAUL' : 'PAUL error is lower' })),
          h('td', { class: 'num' }, int(r.endpoint.params), h('small', {}, `${(share * 100).toFixed(share < 0.1 ? 1 : 0)}% of PAUL’s ${int(r.paul.params)}`)));
      })));
  }

  // ------------------------------------------------------------------ explorer
  function explorer(data) {
    const root = $('#explorer');
    const status = $('#status');
    const chips = $('#categories');
    const picker = $('#category-picker');
    const exControls = $('#example-controls');
    const img = $('#photo-img');
    const photo = $('#photo');
    const overlay = $('#photo-svg');
    const empty = $('#photo-empty');
    const meta = $('#input-meta');
    const caption = $('#input-caption');
    const viewsHost = $('#views');
    const optGT = $('#opt-gt'), optRotate = $('#opt-rotate'), optEdit = $('#opt-edit'), optReset = $('#opt-reset');
    const cats = data.categories || [];
    const byKey = Object.fromEntries(cats.map((c) => [c.key, c]));
    const st = { cat: null, ex: 0, frame: 0, playing: false, yaw: HOME.yaw, pitch: HOME.pitch, showGT: true, rotate: false, editing: false, xy: null, live: null, ui: null, drag: null };
    let human = null, humanLoading = null, dirty = true;
    const frames = [];

    const views = METHODS.map((m) => {
      const canvas = h('canvas', { tabindex: 0, role: 'img' });
      const name = h('span', {}, m.label);
      const sub = h('span', { class: 'sub' });
      const err = h('span', { class: 'err', title: 'PA-MPJPE for this example' });
      const node = h('div', { class: 'view ' + (m.ours ? 'ours' : 'rgb') },
        h('header', {}, h('div', {}, h('h3', {}, h('i', { style: `background:${COLOR[m.key]}` }), name), sub), err), canvas,
        m.ours ? null : h('p', { class: 'stale-note' }, 'Uses the photo, so it does not respond to moved points.'));
      viewsHost.append(node);
      canvas.addEventListener('keydown', (e) => {
        const k = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1] }[e.key];
        if (!k) return;
        e.preventDefault();
        st.yaw += k[0];
        st.pitch = Math.max(-1.5, Math.min(1.5, st.pitch + k[1]));
        dirty = true;
      });
      let orbit = null;
      canvas.addEventListener('pointerdown', (e) => {
        if (!e.isPrimary || e.button !== 0) return;
        orbit = { id: e.pointerId, x: e.clientX, y: e.clientY, pending: e.pointerType === 'touch' };
        canvas.setPointerCapture(e.pointerId);
      });
      canvas.addEventListener('pointermove', (e) => {
        if (!orbit || orbit.id !== e.pointerId) return;
        const dx = e.clientX - orbit.x, dy = e.clientY - orbit.y;
        // Wait for a sideways start so a page swipe never nudges the camera.
        if (orbit.pending) {
          if (Math.max(Math.abs(dx), Math.abs(dy)) < 7) return;
          if (Math.abs(dy) >= Math.abs(dx)) { orbit = null; return; }
          orbit.pending = false;
        }
        st.yaw += dx * 0.011;
        st.pitch = Math.max(-1.5, Math.min(1.5, st.pitch - dy * 0.011));
        orbit.x = e.clientX;
        orbit.y = e.clientY;
        dirty = true;
      });
      const end = (e) => { if (orbit && orbit.id === e.pointerId) orbit = null; };
      canvas.addEventListener('pointerup', end);
      canvas.addEventListener('pointercancel', end);
      canvas.addEventListener('lostpointercapture', end);
      canvas.addEventListener('dblclick', () => { st.yaw = HOME.yaw; st.pitch = HOME.pitch; dirty = true; });
      return { m, node, canvas, ctx: canvas.getContext('2d'), name, sub, err };
    });
    const compare = h('button', { type: 'button', class: 'compare-images', 'aria-expanded': 'false' }, 'Compare 3 image models');
    views.find(v => !v.m.ours).node.before(compare);
    compare.addEventListener('click', () => {
      const open = compare.getAttribute('aria-expanded') === 'true';
      compare.setAttribute('aria-expanded', String(!open));
      compare.textContent = open ? 'Compare 3 image models' : 'Hide image models';
    });
    function sizeCanvases() {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      for (const v of views) {
        const w = v.canvas.clientWidth, hh = v.canvas.clientHeight;
        if (!w || !hh) { v.w = 0; continue; }
        v.headerAbove = v.canvas.offsetTop > 0;
        if (v.canvas.width !== Math.round(w * dpr) || v.canvas.height !== Math.round(hh * dpr)) {
          v.canvas.width = Math.round(w * dpr);
          v.canvas.height = Math.round(hh * dpr);
        }
        v.w = w; v.h = hh; v.dpr = dpr;
      }
      dirty = true;
    }
    const resizeViews = new ResizeObserver(sizeCanvases);
    for (const v of views) resizeViews.observe(v.canvas);

    const chipList = [...cats.map((c) => ({ key: c.key, label: c.label })), ...(data.h36m ? [{ key: 'h36m', label: 'Human3.6M' }] : [])];
    for (const c of chipList) picker.add(new Option(c.label, c.key));
    picker.addEventListener('change', () => select(picker.value));
    for (const c of chipList) chips.append(h('button', { type: 'button', class: 'chip', 'data-key': c.key, 'aria-pressed': 'false', onclick: () => select(c.key) }, c.label));

    function item() {
      if (st.cat === 'h36m') {
        if (!human) return null;
        const f = st.frame, H = human;
        return {
          kind: 'h36m', gt: H.gt[f], xy: H.xy_crop[f], states: null, edges: H.edges17, names: H.landmarks,
          pred: Object.fromEntries(METHODS.map((m) => [m.key, H.pred[m.key] && H.pred[m.key][f]])),
          predEdges: { sam3d: H.edges12 },
          err: Object.fromEntries(METHODS.map((m) => [m.key, H.errors[m.key] && H.errors[m.key][f]])),
          affine: H.affine, endpoint: H.endpoint, bounds: H.bounds,
        };
      }
      const c = byKey[st.cat];
      if (!c) return null;
      const e = c.examples[st.ex];
      e.bounds = e.bounds || bounds(e.gt);
      return {
        kind: 'pascal', gt: e.gt, xy: e.xy_crop, states: e.states, edges: c.edges, names: c.landmarks,
        pred: e.pred, predEdges: {}, err: e.scores, affine: c.affine, endpoint: c.endpoint, image: e.image, ex: e, cat: c, bounds: e.bounds,
      };
    }

    function select(key) {
      if (key === st.cat) return;
      stopEdit(false);
      st.cat = key;
      picker.value = key;
      st.ex = 0;
      st.playing = false;
      st.ui = null;
      for (const b of chips.children) b.setAttribute('aria-pressed', String(b.dataset.key === key));
      exControls.replaceChildren();
      if (key === 'h36m') loadHuman();
      else {
        buildExampleControls();
        showItem();
        loadEndpoint(byKey[key].endpoint).catch(() => {});
      }
    }
    function buildExampleControls() {
      const c = byKey[st.cat];
      const seg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Example' });
      c.examples.forEach((_, i) => seg.append(h('button', { type: 'button', 'aria-pressed': String(i === st.ex), onclick: (ev) => {
        stopEdit(false);
        st.ex = i;
        [...seg.children].forEach((b) => b.setAttribute('aria-pressed', String(b === ev.currentTarget)));
        showItem();
      } }, `Example ${i + 1}`)));
      exControls.replaceChildren(seg);
    }
    async function loadHuman() {
      status.textContent = 'Loading the Human3.6M clip…';
      try {
        if (!human) {
          humanLoading = humanLoading || getJSON(H36M_URL);
          const H = await humanLoading;
          const all = H.gt.flat();
          const c = bounds(all).c;
          H.bounds = { c, r: Math.max(...all.map((p) => Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]))) };
          human = H;
          for (let i = 0; i < H.frames; i++) {
            const im = new Image();
            im.decoding = 'async';
            im.onload = () => { if (i === st.frame && st.cat === 'h36m') setImage(); };
            im.src = H.image_pattern.replace('{i}', pad3(i));
            frames[i] = im;
          }
        }
        if (st.cat !== 'h36m') return;
        loadEndpoint(human.endpoint).catch(() => {});
        st.frame = human.orbit_frame || 0;
        const play = h('button', { type: 'button', class: 'icon-btn', 'aria-pressed': 'false' }, 'Play');
        const slider = h('input', { type: 'range', min: 0, max: human.frames - 1, step: 1, value: st.frame, 'aria-label': 'Frame' });
        const label = h('span', { class: 'num', style: 'min-width:7.5em;color:var(--muted)' });
        play.addEventListener('click', () => { st.playing = !st.playing; if (st.playing) stopEdit(false); syncPlay(); });
        slider.addEventListener('input', () => { st.frame = +slider.value; st.playing = false; if (st.editing) stopEdit(false); syncPlay(); showItem(); });
        exControls.replaceChildren(play, slider, label);
        st.ui = { play, slider, label };
        showItem();
        st.playing = !reduced;
        syncPlay();
      } catch (err) {
        status.textContent = 'Could not load the Human3.6M clip.';
        console.error(err);
      }
    }
    function syncPlay() {
      if (!st.ui || !human) return;
      st.ui.play.textContent = st.playing ? 'Pause' : 'Play';
      st.ui.play.setAttribute('aria-pressed', String(st.playing));
      st.ui.slider.value = st.frame;
      st.ui.label.textContent = `${(st.frame / human.fps).toFixed(1)} s · frame ${st.frame + 1}`;
    }

    // 2D input overlay
    let overlayNodes = null;
    function buildOverlay(it) {
      overlay.replaceChildren();
      overlay.setAttribute('viewBox', '0 0 1000 1000');
      const halo = s('g', { stroke: 'rgba(16,22,32,.55)', 'stroke-width': 8, 'stroke-linecap': 'round', fill: 'none' });
      const lines = s('g', { stroke: '#ffd43b', 'stroke-width': 3.6, 'stroke-linecap': 'round', fill: 'none' });
      const pts = s('g');
      const e = it.edges.map(() => [s('line'), s('line')]);
      e.forEach(([a, b]) => { halo.append(a); lines.append(b); });
      const targets = [];
      const c = it.xy.map((_, j) => {
        const n = s('circle', { r: 11, class: 'pt', 'stroke-width': 3.2, stroke: '#1d2733' });
        n.append(s('title'));
        n.dataset.j = j;
        pts.append(n);
        const target = s('circle', { class: 'grab-target', r: 17, 'vector-effect': 'non-scaling-stroke' });
        targets.push(target);
        pts.append(target);
        return n;
      });
      overlay.append(halo, lines, pts);
      overlayNodes = { e, c, targets, key: `${st.cat}:${it.xy.length}:${it.edges.length}` };
    }
    function updateOverlay(it, xy) {
      if (!overlayNodes || overlayNodes.key !== `${st.cat}:${xy.length}:${it.edges.length}`) buildOverlay(it);
      it.edges.forEach(([a, b], k) => {
        for (const ln of overlayNodes.e[k]) {
          ln.setAttribute('x1', xy[a][0] * 1000); ln.setAttribute('y1', xy[a][1] * 1000);
          ln.setAttribute('x2', xy[b][0] * 1000); ln.setAttribute('y2', xy[b][1] * 1000);
        }
      });
      xy.forEach(([x, y], j) => {
        const n = overlayNodes.c[j];
        const hidden = !!(it.states && it.states[j] !== 1);
        n.setAttribute('cx', x * 1000);
        n.setAttribute('cy', y * 1000);
        overlayNodes.targets[j].setAttribute('cx', x * 1000);
        overlayNodes.targets[j].setAttribute('cy', y * 1000);
        // Bigger handles while editing; the one being dragged is highlighted.
        n.setAttribute('r', st.editing ? (st.drag === j ? 24 : 17) : 11);
        n.setAttribute('fill', st.editing && st.drag === j ? '#ffffff' : hidden ? '#ffffff' : '#ffd43b');
        n.setAttribute('stroke', st.editing && st.drag === j ? COLOR.deep_linear : '#1d2733');
        n.firstChild.textContent = landmarkName(it, j) + (hidden ? ' (hidden in the photo)' : '');
      });
    }
    const landmarkName = (it, j) => (it.names && it.names[j] ? it.names[j].replace(/_/g, ' ') : `landmark ${j + 1}`);
    function setImage() {
      const it = item();
      if (!it) return;
      if (it.kind === 'h36m') {
        const im = frames[st.frame];
        if (im && im.complete && im.naturalWidth) { if (img.src !== im.src) img.src = im.src; img.hidden = false; empty.hidden = true; }
      } else if (it.image) {
        if (img.getAttribute('src') !== it.image) img.src = it.image;
        img.hidden = false;
        empty.hidden = true;
      } else { img.hidden = true; empty.hidden = false; }
    }

    // editing the 2D input: grab the nearest landmark within GRAB_PX of the pointer
    function svgPoint(ev) {
      const r = overlay.getBoundingClientRect();
      return [Math.max(-0.08, Math.min(1.08, (ev.clientX - r.left) / r.width)), Math.max(-0.08, Math.min(1.08, (ev.clientY - r.top) / r.height))];
    }
    function nearest(ev) {
      const r = overlay.getBoundingClientRect();
      let best = -1, bd = Infinity;
      st.xy.forEach(([x, y], j) => {
        const d = Math.hypot(r.left + x * r.width - ev.clientX, r.top + y * r.height - ev.clientY);
        if (d < bd) { bd = d; best = j; }
      });
      return bd <= GRAB_PX ? best : -1;
    }
    overlay.addEventListener('pointerdown', (ev) => {
      if (!st.editing || !st.xy || !ev.isPrimary) return;
      if (ev.pointerType === 'touch' && !ev.target.matches('.pt, .grab-target')) return;
      const j = nearest(ev);
      if (j < 0) return;
      ev.preventDefault();
      st.drag = j;
      try { overlay.setPointerCapture(ev.pointerId); } catch (_) { /* synthetic events */ }
      st.xy[j] = svgPoint(ev);
      relift();
    });
    overlay.addEventListener('pointermove', (ev) => {
      if (!ev.isPrimary) return;
      if (st.drag == null) {
        if (st.editing && st.xy) overlay.style.cursor = nearest(ev) >= 0 ? 'grab' : 'default';
        return;
      }
      overlay.style.cursor = 'grabbing';
      st.xy[st.drag] = svgPoint(ev);
      relift();
    });
    const endDrag = () => { if (st.drag == null) return; st.drag = null; overlay.style.cursor = ''; const it = item(); if (it) updateOverlay(it, st.xy); };
    for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) {
      overlay.addEventListener(event, ev => { if (ev.isPrimary) endDrag(); });
    }
    async function startEdit() {
      const it = item();
      if (!it || !it.affine) return;
      st.playing = false;
      syncPlay();
      st.editing = true;
      st.xy = it.xy.map((p) => p.slice());
      optEdit.setAttribute('aria-pressed', 'true');
      photo.classList.add('editing');
      views.forEach((v) => v.node.classList.toggle('stale', !v.m.ours));
      relift();
      status.textContent = 'Drag any point on the photo. Both of our models re-run on every move.';
      if (it.endpoint && !it.endpoint.model) {
        try { await loadEndpoint(it.endpoint); } catch (err) { console.error(err); }
        if (st.editing) relift();
      }
    }
    function stopEdit(redraw = true) {
      if (!st.editing) return;
      st.editing = false;
      st.xy = null;
      st.live = null;
      st.drag = null;
      optEdit.setAttribute('aria-pressed', 'false');
      photo.classList.remove('editing');
      overlay.style.cursor = '';
      views.forEach((v) => v.node.classList.remove('stale'));
      if (redraw) showItem();
    }
    function relift() {
      const it = item();
      if (!it || !st.xy) return;
      const idx = it.gt.map((_, i) => i);
      const live = {};
      if (it.affine) live.deep_linear = align(lift(it.affine, st.xy), it.gt, idx);
      if (it.endpoint && it.endpoint.model) live.endpoint = align(endpointLift(it.endpoint.model, st.xy), it.gt, idx);
      st.live = live;
      updateOverlay(it, st.xy);
      updateBadges(it);
      if (st.drag != null) {
        const was = it.err && it.err.deep_linear, now = live.deep_linear && live.deep_linear.error;
        status.textContent = `Moving the ${landmarkName(it, st.drag)}. Deep linear error ${fmt(was)} → ${fmt(now)}` +
          (live.endpoint ? `; endpoint-activated network ${fmt(it.err && it.err.endpoint)} → ${fmt(live.endpoint.error)}.` : '.');
      }
      dirty = true;
    }
    optEdit.addEventListener('click', () => (st.editing ? stopEdit() : startEdit()));
    optReset.addEventListener('click', () => {
      st.yaw = HOME.yaw;
      st.pitch = HOME.pitch;
      if (st.editing) { st.xy = item().xy.map((p) => p.slice()); relift(); status.textContent = 'Points reset. Drag any point on the photo.'; }
      dirty = true;
    });
    optGT.addEventListener('change', () => { st.showGT = optGT.checked; dirty = true; });
    optRotate.addEventListener('change', () => { st.rotate = optRotate.checked; });

    function updateBadges(it) {
      for (const v of views) {
        const k = v.m.key;
        let e = it.err && it.err[k];
        const live = st.editing && st.live && st.live[k];
        if (live) e = live.error;
        const star = it.kind === 'h36m' && STAR_H36M[k];
        v.err.innerHTML = Number.isFinite(e) ? `${live ? 'Live' : 'Error'} <b class="num">${fmt(e)}${star ? '*' : ''}</b>` : (k === 'endpoint' && !it.endpoint ? 'Not available' : 'No prediction');
        v.err.title = star || 'PA-MPJPE for this example';
        v.canvas.setAttribute('aria-label', `${v.name.textContent} 3D prediction, error ${fmt(e)}. Drag or use the arrow keys to rotate.`);
      }
    }
    function showItem() {
      const it = item();
      if (!it) return;
      const kind = it.kind;
      for (const v of views) {
        v.name.textContent = (VIEW_LABEL[kind] && VIEW_LABEL[kind][v.m.key]) || v.m.label;
        v.sub.textContent = SUB[kind][v.m.key];
      }
      if (kind === 'pascal') {
        const vis = it.states ? it.states.filter((x) => x === 1).length : it.xy.length;
        meta.textContent = `${it.xy.length} landmarks · ${vis} visible`;
        caption.textContent = vis < it.xy.length
          ? 'Hollow points are hidden in the photo. Our models still receive their positions; the photo models have to infer them.'
          : 'Every landmark is visible in this photo.';
        if (!st.editing) status.textContent = `${it.cat.label}, example ${st.ex + 1} of ${it.cat.examples.length} (held-out image ${it.ex.row}).`;
        img.alt = `Photo of a ${it.cat.label.toLowerCase()} from the PASCAL3D+ validation set`;
      } else {
        meta.textContent = '17 joints';
        caption.textContent = 'Subject 9, held out from training. SAM 3D Body predicts only the 12 limb joints, so its skeleton has no spine or head and it is scored on those 12; every other method is scored on all 17.';
        if (!st.editing) status.textContent = 'Human3.6M: every frame is lifted on its own, with no smoothing.';
        img.alt = 'Video frame from Human3.6M';
        syncPlay();
      }
      setImage();
      updateOverlay(it, st.editing && st.xy ? st.xy : it.xy);
      updateBadges(it);
      dirty = true;
    }

    // 3D drawing
    function rot(yaw, pitch) {
      // R = Rx(pitch) · Ry(yaw); y points down, z away from the camera.
      const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
      return [[cy, 0, sy], [sp * sy, cp, -sp * cy], [-cp * sy, sp, cp * cy]];
    }
    function drawSkeleton(ctx, Q, edges, col, alpha) {
      const segs = edges.map(([a, b]) => ({ a: Q[a], b: Q[b], z: (Q[a][2] + Q[b][2]) / 2 })).sort((x, y) => y.z - x.z);
      ctx.lineCap = 'round';
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.6;
      for (const sg of segs) {
        ctx.globalAlpha = alpha * Math.max(0.45, Math.min(1, 0.78 - 0.3 * sg.z));
        ctx.beginPath(); ctx.moveTo(sg.a[0], sg.a[1]); ctx.lineTo(sg.b[0], sg.b[1]); ctx.stroke();
      }
      const order = Q.map((_, i) => i).sort((a, b) => Q[b][2] - Q[a][2]);
      for (const i of order) {
        const q = Q[i];
        ctx.globalAlpha = alpha * Math.max(0.55, Math.min(1, 0.82 - 0.3 * q[2]));
        ctx.beginPath(); ctx.arc(q[0], q[1], Math.max(3, 4.6 - 0.8 * q[2]), 0, 7);
        ctx.fillStyle = col; ctx.fill();
        ctx.lineWidth = 1.6; ctx.strokeStyle = '#fff'; ctx.stroke();
        ctx.strokeStyle = col;
        ctx.lineWidth = 2.6;
      }
      ctx.globalAlpha = 1;
    }
    function drawView(v, it, R) {
      const { ctx, w, h: hh, dpr } = v;
      if (!w) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, hh);
      const { c, r: radius } = it.bounds;
      const sc = (Math.min(w, hh - (v.headerAbove ? 10 : 52)) * 0.47) / radius;
      const ox = w / 2, oy = hh / 2 + (v.headerAbove ? 0 : 20);
      const P = (p) => {
        const q = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        return [
          ox + sc * (R[0][0] * q[0] + R[0][1] * q[1] + R[0][2] * q[2]),
          oy + sc * (R[1][0] * q[0] + R[1][1] * q[1] + R[1][2] * q[2]),
          (R[2][0] * q[0] + R[2][1] * q[1] + R[2][2] * q[2]) / radius,
        ];
      };
      if (st.showGT) {
        const G = it.gt.map(P);
        ctx.strokeStyle = 'rgba(91,101,115,.7)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        for (const [a, b] of it.edges) { ctx.moveTo(G[a][0], G[a][1]); ctx.lineTo(G[b][0], G[b][1]); }
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = 'rgba(91,101,115,.75)';
        for (const g of G) { ctx.beginPath(); ctx.arc(g[0], g[1], 2.2, 0, 7); ctx.fill(); }
      }
      const k = v.m.key;
      const edges = (it.predEdges && it.predEdges[k]) || it.edges;
      const live = st.editing && st.live && st.live[k];
      let pred = it.pred[k];
      if (live) {
        // The unedited prediction stays faintly behind the live one, so every change is visible.
        if (pred) drawSkeleton(ctx, pred.map(P), edges, COLOR[k], 0.22);
        pred = live.display;
      }
      if (!pred) {
        ctx.fillStyle = '#8a93a2';
        ctx.font = '13px system-ui, sans-serif';
        ctx.textAlign = 'center';
        const missing = k === 'endpoint' && !it.endpoint;
        ctx.fillText(missing ? 'Not available for this category yet' : st.editing && v.m.ours ? 'Loading the model…'
          : it.kind === 'h36m' ? 'No prediction for this frame' : 'No prediction for this example', ox, oy, w - 12);
        return;
      }
      drawSkeleton(ctx, pred.map(P), edges, COLOR[k], 1);
    }

    let lastT = performance.now(), acc = 0, visible = true;
    new IntersectionObserver((es) => { visible = es[0].isIntersecting; dirty = true; }).observe(root);
    function tick(t) {
      const dt = Math.min(0.1, (t - lastT) / 1000);
      lastT = t;
      if (visible) {
        if (st.rotate) { st.yaw += dt * 0.45; dirty = true; }
        if (st.cat === 'h36m' && human && st.playing) {
          acc += dt * human.fps;
          if (acc >= 1) {
            const step = Math.floor(acc);
            acc -= step;
            const next = (st.frame + step) % human.frames;
            if (frames[next] && frames[next].complete) { st.frame = next; showItem(); }
          }
        }
        if (dirty) {
          dirty = false;
          const it = item();
          if (it) { const R = rot(st.yaw, st.pitch); for (const v of views) drawView(v, it, R); }
        }
      }
      requestAnimationFrame(tick);
    }

    if (!chipList.length) { status.textContent = 'No examples available.'; return; }
    sizeCanvases();
    // Deep link: #explore/chair or #explore/h36m
    const wanted = (location.hash.match(/^#explore\/(\w+)/) || [])[1];
    select(chipList.some((c) => c.key === wanted) ? wanted : byKey.bicycle ? 'bicycle' : chipList[0].key);
    requestAnimationFrame(tick);
    root.dataset.ready = 'true';
  }

  // ------------------------------------------------------------------ boot
  async function boot() {
    let data;
    try { data = await getJSON(DATA_URL); }
    catch (err) {
      console.error(err);
      const n = $('#status');
      if (n) n.textContent = 'Could not load the prediction data. If you opened the file directly, serve the folder over HTTP.';
      return;
    }
    fill(data);
    for (const [name, fn] of [['results', resultsChart], ['endpoint', endpointTable], ['explorer', explorer]]) {
      try { fn(data); } catch (err) { console.error(name, err); }
    }
  }
  window.__lwn = { align, lift, polar, endpointLift, loadEndpoint, erf, normInput };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
