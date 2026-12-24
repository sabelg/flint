// The speed test: visits slow streets at full sharpness and shows one page of numbers to photograph. Nothing is sent anywhere.
const SPOTS = [['East Cooper at Original', 4480, 3634, -1.3], ['East Cooper, middle', 4580, 3660, -1.3], ['East Cooper by the river', 4712, 3698, -1.3], ['Francis at Second', 3600, 2908, 1.84], ['West Francis', 3466, 2875, .2], ['Main Street at Mill', 4110, 3247, -1.3], ['Hyman mall', 3950, 3390, 2.5]];
const PARTS = [['trees far', ['far']], ['trees near', ['near']], ['ground', ['ground']], ['grass', ['grass']], ['shadows', ['shadow']], ['houses', ['build', 'facade']], ['cars, people', ['props']], ['glow', ['glow']], ['sky', ['sky']]];
const TRY = [['tight tree shapes', ['hull'], 1], ['simple far cars', ['lod'], 1], ['shorter tree detail', ['short'], -1], ['no tiny far trees', ['fewer'], -1]];
const wait = ms => new Promise(r => setTimeout(r, ms)), mid = a => a.length ? a.sort((x, y) => x - y)[a.length >> 1] : 0;
export async function speedTest({ E, PLACE }) {
  document.body.classList.add('testing'); let off = 0; const box = document.createElement('dialog'), bar = document.createElement('div'); bar.id = 'sbar'; bar.setAttribute('role', 'status'); document.body.append(box, bar); box.id = 'speedR';
  document.addEventListener('visibilitychange', () => { if (document.hidden) off = 1 }); let wl = null; try { wl = await navigator.wakeLock.request('screen') } catch {}
  // frames for some seconds: frames per second, the slowest twentieth, and the graphics card's own time where the browser tells it
  const run = s => new Promise(ok => { const d = [], g = []; let t0 = 0, a = 0, q = -1; const f = t => { if (a) d.push(t - a); else t0 = t; a = t; if (E.gpu && E.gpu !== q) g.push(q = E.gpu); if (t - t0 < s * 1000) requestAnimationFrame(f); else { const m = d.reduce((x, y) => x + y, 0) / d.length, l = [...d].sort((x, y) => y - x).slice(0, Math.max(1, d.length / 20 | 0)); ok({ fps: 1000 / m, ms: m, low: 1000 / (l.reduce((x, y) => x + y, 0) / l.length), gpu: mid(g) }) } }; requestAnimationFrame(f) });
  const settle = async s => { await wait(s * 1000); for (let i = 0; i < 24 && E.busy; i++) await wait(250) }, N = SPOTS.length + PARTS.length + TRY.length + 2; let k = 0; const step = t => { bar.textContent = `Speed test ${++k} of ${N}: ${t}` };
  const go = ([, x, z, a]) => PLACE.roam('walk', x, z, a), rows = [], parts = [], tries = [];
  for (const q of SPOTS) { step(q[0]); go(q); await settle(rows.length ? 1.8 : 4); rows.push([q[0], await run(3)]) }
  go(SPOTS[1]); step('all parts on'); await settle(2); const all = await run(3);
  for (const [n, l] of PARTS) { step('without ' + n); l.forEach(p => E.skip.add(p)); await wait(500); const r = await run(2); l.forEach(p => E.skip.delete(p)); parts.push([n, r]) }
  for (const [n, l, g] of TRY) { step(n); l.forEach(p => E.skip.add(p)); await wait(500); const r = await run(2); l.forEach(p => E.skip.delete(p)); tries.push([n, r, g]) }
  step('once more'); await wait(500); const end = await run(3); bar.remove(); document.body.classList.remove('testing'); try { wl && wl.release() } catch {}
  const card = all.gpu > 0, cost = r => card ? (all.gpu + end.gpu) / 2 - r.gpu : (all.ms + end.ms) / 2 - r.ms, avg = rows.reduce((s, r) => s + r[1].fps, 0) / rows.length, i = E.info || {}, f = v => v.toFixed(0), h = (t, x) => { const e = document.createElement(t); if (x != null) e.textContent = x; return e }, tab = (H, R) => { const t = h('table'), a = h('tr'); H.forEach(x => a.append(h('th', x))); t.append(a); for (const r of R) { const b = h('tr'); r.forEach(x => b.append(h('td', x))); t.append(b) } return t };
  const out = { avg, rows, all, end, parts: parts.map(([n, r]) => [n, cost(r)]), tries: tries.map(([n, r, g]) => [n, g < 0 ? cost(r) : -cost(r)]), size: E.size, card };
  box.append(h('h2', `${f(avg)} frames per second`), h('p', off ? 'The screen was switched away during the test, so these numbers are not right. Please run it again.' : 'Take a screenshot of the whole page, in two pieces if you have to scroll.'),
    tab(['Street', 'fps', 'low', card ? 'card' : 'frame'], rows.map(([n, r]) => [n, f(r.fps), f(r.low), (card ? r.gpu : r.ms).toFixed(1) + ' ms'])),
    tab(['East Cooper: cost of', 'ms'], out.parts.map(([n, v]) => [n, v.toFixed(1)])),
    tab(['Saved by', 'ms'], out.tries.map(([n, v]) => [n, v.toFixed(1)])),
    h('p', `${E.size.join(' x ')} px, screen x${(devicePixelRatio || 1).toFixed(2)}, ${[i.vendor, i.architecture, i.device].filter(Boolean).join(' ') || 'graphics chip not named'}. Start ${f(all.fps)}, end ${f(end.fps)} fps. ${(navigator.userAgent.match(/Chrome\/\d+/) || ['Another browser'])[0]}. Test 2.`));
  const b = h('button', 'Back to Aspen'), c = h('button', 'Run again'), row = h('div'); row.className = 'two'; b.onclick = () => { const u = new URL(location); ['speed', 'full', 'time'].forEach(p => u.searchParams.delete(p)); location = u }; c.onclick = () => location.reload(); row.append(b, c); box.append(row); box.showModal(); window.SPEED = out; return out;
}
