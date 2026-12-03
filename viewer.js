'use strict';
(() => {
  const $ = (id) => document.getElementById(id);
  const canvases = [$('left-canvas'), $('right-canvas')];
  const contexts = canvases.map((canvas) => canvas.getContext('2d'));
  const colors = {endpoint: '#7546b8', linear: '#347cb6', target: '#9096a2'};
  let data = [], current = null, yaw = -.62, pitch = -.15, zoom = 1, pointer = null, dirty = true, lastTime = 0;
  const reset = () => {yaw = -.62; pitch = -.15; zoom = 1; dirty = true;};

  function select() {
    const filtered = data.filter((item) => item.category === $('category').value);
    current = filtered[Number($('example').value)] || filtered[0];
    if (!current) return;
    const endpoint = current.variants.find((v) => v.key === 'endpoint');
    const linear = current.variants.find((v) => v.key === 'linear');
    $('left-title').textContent = endpoint.label;
    $('left-architecture').textContent = endpoint.architecture;
    $('right-title').textContent = linear ? linear.label : 'Ground truth';
    $('right-architecture').textContent = linear ? linear.architecture : 'Reference 3D landmarks';
    $('right-title').style.color = linear ? colors.linear : '#707784';
    $('viewer-status').textContent = `${current.label} · held-out example ${current.example} of ${filtered.length} · ${current.mask.filter(Boolean).length} landmarks`;
    dirty = true;
  }

  function categoryChanged() {
    const filtered = data.filter((item) => item.category === $('category').value);
    $('example').replaceChildren(...filtered.map((item, index) => {
      const option = document.createElement('option');
      option.value = index; option.textContent = `Example ${item.example}`;
      return option;
    }));
    reset(); select();
  }

  function render(canvas, context, variant, referenceOnly) {
    if (!context || !current) return;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
    }
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, width, height);
    const visible = current.target.filter((_, index) => current.mask[index]);
    const all = [...visible, ...current.variants.flatMap((v) => v.prediction.filter((_, index) => current.mask[index]))];
    const low = [0, 1, 2].map((i) => Math.min(...all.map((p) => p[i])));
    const high = [0, 1, 2].map((i) => Math.max(...all.map((p) => p[i])));
    const center = low.map((v, i) => (v + high[i]) / 2);
    const size = Math.max(...high.map((v, i) => v - low[i]), 1e-8);
    const scale = Math.min(width, height) * .66 / size * zoom;
    function project(point) {
      const x = point[0] - center[0], y = -(point[1] - center[1]), z = point[2] - center[2];
      const xx = x * Math.cos(yaw) + z * Math.sin(yaw);
      const zz = -x * Math.sin(yaw) + z * Math.cos(yaw);
      return [width / 2 + xx * scale, height / 2 - (y * Math.cos(pitch) - zz * Math.sin(pitch)) * scale, y * Math.sin(pitch) + zz * Math.cos(pitch)];
    }
    // A quiet screen-space reference keeps the landmark geometry legible.
    context.strokeStyle = '#e6e9f0'; context.lineWidth = 1;
    context.beginPath(); context.moveTo(width * .12, height * .84); context.lineTo(width * .88, height * .84); context.stroke();
    function skeleton(points, color, dashed) {
      const projected = points.map(project);
      context.strokeStyle = color; context.lineWidth = dashed ? 1.6 : 2.8;
      context.setLineDash(dashed ? [5, 5] : []);
      for (const [a, b] of current.edges) {
        if (!current.mask[a] || !current.mask[b]) continue;
        context.beginPath(); context.moveTo(projected[a][0], projected[a][1]); context.lineTo(projected[b][0], projected[b][1]); context.stroke();
      }
      context.setLineDash([]);
      projected.map((point, index) => ({point, index})).filter(({index}) => current.mask[index]).sort((a, b) => a.point[2] - b.point[2]).forEach(({point}) => {
        context.beginPath(); context.arc(point[0], point[1], dashed ? 3 : 4.4, 0, Math.PI * 2);
        context.fillStyle = color; context.fill();
        if (!dashed) {context.strokeStyle = '#ffffff'; context.lineWidth = 1.2; context.stroke();}
      });
    }
    if (referenceOnly) skeleton(current.target, colors.target, false);
    else {
      if ($('ground-truth').checked) skeleton(current.target, colors.target, true);
      skeleton(variant.prediction, colors[variant.key], false);
    }
    // Explicit axis triad, transformed with the same camera as the shapes.
    const origin = [width - 55, height - 45];
    const base = project(center);
    for (const [axis, color] of [[0, '#b56269'], [1, '#5a9176'], [2, '#6084b3']]) {
      const p = center.slice(); p[axis] += size * .14;
      const end = project(p), norm = Math.max(zoom, .1);
      const x = origin[0] + (end[0] - base[0]) / norm, y = origin[1] + (end[1] - base[1]) / norm;
      context.strokeStyle = color; context.lineWidth = 1.5; context.beginPath(); context.moveTo(...origin); context.lineTo(x, y); context.stroke();
      context.fillStyle = color; context.font = '12px Segoe UI, sans-serif'; context.fillText('xyz'[axis], x + 3, y - 2);
    }
  }

  function frame(time) {
    if ($('rotate').checked && current && !pointer && !document.hidden) {yaw += Math.min(time - lastTime, 50) * .00025; dirty = true;}
    lastTime = time;
    if (dirty && current) {
      const endpoint = current.variants.find((v) => v.key === 'endpoint');
      const linear = current.variants.find((v) => v.key === 'linear');
      render(canvases[0], contexts[0], endpoint, false);
      render(canvases[1], contexts[1], linear, !linear);
      dirty = false;
    }
    requestAnimationFrame(frame);
  }

  for (const canvas of canvases) {
    canvas.addEventListener('pointerdown', (event) => {pointer = {x: event.clientX, y: event.clientY, id: event.pointerId}; canvas.setPointerCapture(event.pointerId);});
    canvas.addEventListener('pointermove', (event) => {
      if (!pointer || event.pointerId !== pointer.id) return;
      yaw += (event.clientX - pointer.x) * .009;
      pitch = Math.max(-1.4, Math.min(1.4, pitch + (event.clientY - pointer.y) * .009));
      pointer = {...pointer, x: event.clientX, y: event.clientY}; dirty = true;
    });
    const release = () => {pointer = null;};
    canvas.addEventListener('pointerup', release); canvas.addEventListener('pointercancel', release); canvas.addEventListener('lostpointercapture', release);
    canvas.addEventListener('wheel', (event) => {event.preventDefault(); zoom = Math.max(.45, Math.min(3.5, zoom * Math.exp(-event.deltaY * .001))); dirty = true;}, {passive: false});
    canvas.addEventListener('keydown', (event) => {
      if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', '+', '=', '-', 'Home'].includes(event.key)) return;
      event.preventDefault();
      if (event.key === 'ArrowLeft') yaw -= .1;
      if (event.key === 'ArrowRight') yaw += .1;
      if (event.key === 'ArrowUp') pitch = Math.max(-1.4, pitch - .1);
      if (event.key === 'ArrowDown') pitch = Math.min(1.4, pitch + .1);
      if (event.key === '+' || event.key === '=') zoom = Math.min(3.5, zoom * 1.1);
      if (event.key === '-') zoom = Math.max(.45, zoom / 1.1);
      if (event.key === 'Home') reset();
      dirty = true;
    });
  }
  $('category').addEventListener('change', categoryChanged);
  $('example').addEventListener('change', select);
  $('ground-truth').addEventListener('change', () => {dirty = true;});
  $('reset').addEventListener('click', reset);
  new ResizeObserver(() => {dirty = true;}).observe($('reconstructions'));
  fetch('assets/reconstructions.json').then((response) => {
    if (!response.ok) throw new Error('Asset unavailable');
    return response.json();
  }).then((result) => {data = result; categoryChanged(); requestAnimationFrame(frame);}).catch(() => {
    $('viewer-status').textContent = 'The interactive data could not load. Please reload, or watch the reconstruction videos below.';
  });
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) {
    for (const video of document.querySelectorAll('video[autoplay]')) {video.autoplay = false; video.pause();}
  }
})();
