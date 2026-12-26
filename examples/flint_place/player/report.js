// "This is wrong": tap the flag, tap a thing, say what is wrong. The note goes to the page's owner through Netlify Forms.
// A note that cannot be sent waits on the device (localStorage) and goes out at the next visit.
const KEEP = 'aspen-notes';
export function makeReport({ $, E, V3, cam, street, way, say, busy }) {
  const box = $('wrong'), form = box.querySelector('form'), aim = $('aim'), out = $('wOut'); let hit = null;
  const read = () => { try { return JSON.parse(localStorage.getItem(KEEP) || '[]') } catch { return [] } }, keep = l => { try { localStorage.setItem(KEEP, JSON.stringify(l.slice(-20))) } catch {} };
  const send = async s => { const r = await fetch('/', { method: 'POST', headers: { 'Content-Type': 'application/x-www-form-urlencoded' }, body: s }); if (!r.ok) throw new Error(r.status) };
  const later = async () => { const l = read(); if (!l.length) return; const left = []; for (const s of l) try { await send(s) } catch { left.push(s) } keep(left) };
  // where the line of sight through a point of the screen meets a house or the ground
  const ray = (px, py) => {
    const c = cam(), r = V3.norm(V3.cross(c.f, [0, 1, 0])), u = V3.cross(r, c.f), a = innerWidth / innerHeight, d = V3.norm(V3.mad(V3.mad(c.f, r, (px / innerWidth * 2 - 1) * c.ty * a), u, (1 - py / innerHeight * 2) * c.ty));
    for (let t = .5; t < 1500; t += t < 60 ? .3 : t * .006) { const p = V3.mad(c.e, d, t); if (p[0] < 1 || p[2] < 1 || p[0] > E.W.wide - 1 || p[2] > E.W.deep - 1) return null; const h = p[1] - E.hz(p[0], p[2]); if (h < 0 || h < 9 && E.kind(p[0], p[2]) === 13) return { x: p[0], y: p[1], z: p[2], far: t } }
    return null };
  const stop = () => { aim.hidden = true; document.body.classList.remove('aiming') };
  const start = () => { aim.hidden = false; document.body.classList.add('aiming') };
  $('bWrong').onclick = e => { e.currentTarget.blur(); if (aim.hidden) start(); else stop() };
  $('aimX').onclick = e => { e.stopPropagation(); stop() };
  aim.addEventListener('pointerup', e => {
    if (e.target.id === 'aimX') return; hit = ray(e.clientX, e.clientY); stop();
    if (!hit) return say('That is only sky. Tap the flag again, then a building or the street.', 4);
    form.reset(); out.textContent = ''; const c = cam(); form.place.value = `${hit.x.toFixed(1)}, ${hit.z.toFixed(1)}, ${(hit.y - E.hz(hit.x, hit.z)).toFixed(1)} up`; form.view.value = `${way()} ${c.e.map(v => v.toFixed(1)).join(', ')} looking ${c.f.map(v => v.toFixed(3)).join(', ')}`; form.street.value = street();
    $('wAt').textContent = street() ? 'Near ' + street() : 'At the place you tapped'; box.showModal() });
  box.addEventListener('keydown', e => e.stopPropagation()); box.addEventListener('keyup', e => e.stopPropagation());
  $('wX').onclick = () => box.close();
  form.addEventListener('submit', async e => {
    e.preventDefault(); const f = new FormData(form); if (!f.get('kind') && !String(f.get('note')).trim()) { out.textContent = 'Choose what is wrong, or write a few words.'; return }
    const s = new URLSearchParams([...f].filter(([k]) => k !== 'form-name')); s.set('form-name', 'wrong-place'); $('wSend').disabled = true;
    try { await send(s.toString()); box.close(); say('Thank you. The note is sent.', 4) } catch { keep([...read(), s.toString()]); box.close(); say('No connection. The note is kept here and sent next time.', 5) }
    $('wSend').disabled = false });
  setTimeout(() => later().catch(() => {}), 9000);
  return { ray, get waiting() { return read().length } }
}
