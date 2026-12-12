const $ = id => document.getElementById(id);
const api = async (path, body, method) => {
  const r = await fetch('/api' + path, body !== undefined ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)} : {method: method || 'GET'});
  if (!r.ok) {
    const msg = (await r.json().catch(() => ({}))).detail || r.statusText;
    if (r.status === 404 && /unknown session/i.test(msg)) resetSession();
    throw new Error(msg);
  }
  return r.json();
};
function resetSession() {
  localStorage.removeItem('sid'); sid = null;
  ['btnMon', 'btnSOS'].forEach(i => $(i).disabled = true);
  $('sid').textContent = 'The server was restarted - please save your profile again.';
  if (window.show) show('contacts');
}
let sid = localStorage.getItem('sid'), monitoring = false, timers = [], streams = [], lastLoc = null;

// ---------------------------------------------------------------- profile
async function startProfile() {
  const s = await api('/session', {name: $('name').value, safe_pin: $('pin').value || null, duress_pin: $('duress').value || null});
  sid = s.session_id; localStorage.setItem('sid', sid); ready();
}
async function ready() {
  $('sid').textContent = 'Profile saved'; const cf = $('contactForm'); cf.style.opacity = 1; cf.style.pointerEvents = 'auto';
  $('btnMon').disabled = false; $('btnSOS').disabled = false; loadContacts(); poll();
}
async function loadContacts() {
  const cs = await api('/contacts/' + sid);
  $('ctable').innerHTML = cs.length ? '<tr><th>Name</th><th>Phone</th><th>Email</th><th></th></tr>' + cs.map(c =>
    `<tr><td>${c.name}</td><td>${c.phone || '-'}</td><td>${c.email || '-'}</td><td><a href="#" onclick="delC(${c.id});return false">Remove</a></td></tr>`).join('') : '<tr><td class="empty">No contacts yet.</td></tr>';
}
window.delC = async id => { await api(`/contacts/${sid}/${id}`, undefined, 'DELETE'); loadContacts(); };
$('btnStart').onclick = startProfile;
$('btnAddC').onclick = async () => { await api('/contacts', {session_id: sid, name: $('cname').value, phone: $('cphone').value, email: $('cemail').value}); ['cname','cphone','cemail'].forEach(i => $(i).value = ''); loadContacts(); };

// ---------------------------------------------------------------- sensors
const sent = {motion: 0, audio: 0, frame: 0, location: 0}, lastErr = {};
function post(path, body) {
  const k = path.split('/').pop();
  return api(path, body).then(r => { if (k in sent) sent[k]++; delete lastErr[k]; return r; }).catch(e => { lastErr[k] = e.message; console.warn(path, e.message); });
}
setInterval(() => {
  if (!monitoring) return;
  const names = {location: 'GPS', motion: 'motion', audio: 'microphone', frame: 'camera'};
  const parts = Object.keys(sent).map(k => `${names[k]}: ${sent[k]} sent${lastErr[k] ? ' (error: ' + lastErr[k] + ')' : ''}`);
  $('sensorMsg').textContent = 'Monitoring is on. ' + parts.join(' | ');
}, 1000);
async function startMonitoring() {
  monitoring = true; Object.keys(sent).forEach(k => sent[k] = 0); $('btnMon').textContent = 'Stop monitoring'; $('monDot').className = 'dot on'; $('monState').textContent = 'Monitoring';
  const msgs = [];
  if ($('cbLoc').checked && navigator.geolocation) {
    const id = navigator.geolocation.watchPosition(p => {
      lastLoc = [p.coords.latitude, p.coords.longitude];
      post('/location', {session_id: sid, lat: p.coords.latitude, lon: p.coords.longitude, accuracy: p.coords.accuracy, speed: p.coords.speed});
    }, e => msgs.push('GPS: ' + e.message), {enableHighAccuracy: true, maximumAge: 2000});
    streams.push(() => navigator.geolocation.clearWatch(id));
  }
  if ($('cbMot').checked && window.DeviceMotionEvent) {
    if (DeviceMotionEvent.requestPermission) { try { await DeviceMotionEvent.requestPermission(); } catch (e) {} }
    let buf = [], t0 = performance.now();
    const h = e => {
      const a = e.accelerationIncludingGravity, r = e.rotationRate; if (!a) return;
      const d = Math.PI / 180;
      buf.push([a.x || 0, a.y || 0, a.z || 0, (r?.alpha || 0) * d, (r?.beta || 0) * d, (r?.gamma || 0) * d]);
    };
    window.addEventListener('devicemotion', h);
    const iv = setInterval(() => {
      if (buf.length > 20) post('/sensors/motion', {session_id: sid, samples: buf, duration_s: (performance.now() - t0) / 1000});
      buf = []; t0 = performance.now();
    }, 2000);
    streams.push(() => { window.removeEventListener('devicemotion', h); clearInterval(iv); });
  } else if ($('cbMot').checked) msgs.push('Motion sensors unavailable on this device');
  if ($('cbMic').checked) {
    try {
      const st = await navigator.mediaDevices.getUserMedia({audio: true});
      const ctx = new AudioContext({sampleRate: 16000}), src = ctx.createMediaStreamSource(st);
      const proc = ctx.createScriptProcessor(4096, 1, 1); let chunks = [], n = 0;
      proc.onaudioprocess = e => {
        chunks.push(new Float32Array(e.inputBuffer.getChannelData(0))); n += 4096;
        if (n >= ctx.sampleRate * 2) {
          const all = new Float32Array(n); let o = 0; chunks.forEach(c => { all.set(c, o); o += c.length; });
          const pcm = new Int16Array(n); for (let i = 0; i < n; i++) pcm[i] = Math.max(-1, Math.min(1, all[i])) * 32767;
          let bin = ''; const u8 = new Uint8Array(pcm.buffer); for (let i = 0; i < u8.length; i += 8192) bin += String.fromCharCode.apply(null, u8.subarray(i, i + 8192));
          post('/sensors/audio', {session_id: sid, sample_rate: ctx.sampleRate, pcm16_b64: btoa(bin)}); chunks = []; n = 0;
        }
      };
      if (ctx.state === 'suspended') await ctx.resume();
      src.connect(proc); proc.connect(ctx.destination);
      streams.push(() => { proc.disconnect(); src.disconnect(); st.getTracks().forEach(t => t.stop()); ctx.close(); });
    } catch (e) { msgs.push('Mic: ' + e.message); }
  }
  if ($('cbCam').checked) {
    try {
      const st = await navigator.mediaDevices.getUserMedia({video: {facingMode: 'environment', width: 320, height: 240}});
      const v = $('cam'); v.srcObject = st; v.style.display = 'block';
      const cv = document.createElement('canvas'); cv.width = 160; cv.height = 120;
      const iv = setInterval(() => {
        cv.getContext('2d').drawImage(v, 0, 0, 160, 120);
        post('/sensors/frame', {session_id: sid, jpeg_b64: cv.toDataURL('image/jpeg', 0.6).split(',')[1]});
      }, 250);
      streams.push(() => { clearInterval(iv); st.getTracks().forEach(t => t.stop()); v.style.display = 'none'; });
    } catch (e) { msgs.push('Camera: ' + e.message); }
  }
  $('sensorMsg').textContent = msgs.length ? msgs.join(' | ') : 'Monitoring is on.';
}
function stopMonitoring() { monitoring = false; streams.forEach(f => f()); streams = []; $('btnMon').textContent = 'Start monitoring'; $('monDot').className = 'dot'; $('monState').textContent = 'Not monitoring'; }
$('btnMon').onclick = () => monitoring ? stopMonitoring() : startMonitoring();
['cbLoc', 'cbMot', 'cbMic', 'cbCam'].forEach(i => $(i).onchange = () => { if (monitoring) { stopMonitoring(); startMonitoring(); } });

// ---------------------------------------------------------------- SOS (hold 2 s)
let sosT = null;
const sosDown = () => { $('btnSOS').textContent = 'Keep holding…'; sosT = setTimeout(async () => { await post('/sos', {session_id: sid}); $('btnSOS').textContent = 'SOS sent'; }, 2000); };
const sosUp = () => { clearTimeout(sosT); setTimeout(() => $('btnSOS').textContent = 'Hold 2 s for SOS', 1500); };
['mousedown', 'touchstart'].forEach(e => $('btnSOS').addEventListener(e, sosDown));
['mouseup', 'mouseleave', 'touchend'].forEach(e => $('btnSOS').addEventListener(e, sosUp));

// ---------------------------------------------------------------- status polling
async function poll() {
  if (!sid) return;
  try {
    const s = await api('/status/' + sid), r = s.risk, p = r.probability || 0;
    $('score').textContent = Math.round(p * 100) + '%';
    $('level').textContent = r.level.toLowerCase(); $('level').className = r.level;
    $('gbar').style.width = (p * 100) + '%'; $('gbar').style.background = p >= s.thresholds.alert ? 'var(--bad)' : p >= .35 ? 'var(--warn)' : 'var(--ok)';
    $('gth').style.left = (s.thresholds.alert * 100) + '%'; $('thlabel').textContent = 'alert threshold ' + Math.round(s.thresholds.alert * 100) + '%';
    const names = {motion: 'Motion (accelerometer, gyroscope)', audio: 'Microphone', vision: 'Camera'};
    $('mods').innerHTML = Object.entries(s.modules).map(([k, m]) => {
      const v = m ? m.score : 0, c = !m || !m.active ? '#b9b3a6' : v > .6 ? 'var(--bad)' : v > .35 ? 'var(--warn)' : 'var(--ok)';
      const lab = !m ? 'no data' : m.label.replace(/_/g, ' ') + (m.active ? '' : ' (old)');
      return `<tr><td>${names[k]}</td><td class="bar"><div class="gauge"><div style="width:${v * 100}%;background:${c}"></div></div></td><td class="tag">${lab}</td></tr>`;
    }).join('');
    $('ctx').textContent = `Street risk here: ${(r.context_risk * 100 | 0)}%  |  sensors in use: ${r.n_modalities || 0}  |  smoothed score: ${((r.smoothed || 0) * 100 | 0)}%`;
    const inc = s.incident, bar = $('alertbar');
    if (inc && inc.status === 'PENDING_CONFIRMATION') {
      $('modal').style.display = 'flex'; $('mreason').textContent = inc.trigger; $('mcount').textContent = Math.ceil(s.confirm_remaining_s ?? 0);
      if (navigator.vibrate) navigator.vibrate([300, 150, 300]);
    } else $('modal').style.display = 'none';
    if (inc && inc.status === 'ALERT_SENT') {
      bar.style.display = 'block';
      const n = inc.alert.deliveries.filter(d => d.channel === 'sms' || d.channel === 'email').length;
      bar.innerHTML = `<b>Emergency alert sent.</b> ${n} message(s) went to your trusted contacts, with your live location.
        Tracking page: <a href="/track/${inc.id}" target="_blank">/track/${inc.id}</a>
        <div class="row"><input id="rpin" type="password" placeholder="PIN"><button class="good" onclick="safe($('rpin').value)">I am safe now</button></div>`;
    } else bar.style.display = 'none';
  } catch (e) { console.warn(e); }
}
setInterval(poll, 1000);
async function safe(pin) { try { await api('/confirm-safe', {session_id: sid, pin: pin || null}); } catch (e) { alert(e.message); } poll(); }
$('btnSafe').onclick = () => safe($('mpin').value);
$('btnNow').onclick = async () => { await api('/sos', {session_id: sid}); poll(); };

// ---------------------------------------------------------------- simulator
const SIM = {
  normal: ['Normal walk', 'Walking, ordinary conversation. No alert expected.'],
  false_alarm: ['Single loud noise', 'One stumble and a clap. Should be ignored.'],
  fall: ['Fall', 'Free-fall then impact, then lying still.'],
  scream: ['Scream', 'Distress sound picked up by the microphone.'],
  violence: ['Violent attack', 'Struggle, screaming and aggressive movement on camera.']
};
(async () => {
  const sc = await api('/simulate/scenarios');
  $('sims').innerHTML = sc.map(k => `<button onclick="sim('${k}')"><b>${(SIM[k] || [k])[0]}</b><span>${(SIM[k] || ['', ''])[1]}</span></button>`).join('');
})();
window.sim = async name => {
  if (!sid) { show('contacts'); return alert('Save your profile first.'); }
  if (!lastLoc && map) { const c = map.getCenter(); await api('/location', {session_id: sid, lat: c.lat, lon: c.lng}); }
  let r; try { r = await api('/simulate', {session_id: sid, scenario: name}); } catch (e) { $('simlog').textContent = 'Error: ' + e.message; return; }
  $('simlog').textContent = `Scenario: ${(SIM[name] || [name])[0]}\n\n` + r.steps.map(s => `second ${s.t}   threat ${String((s.probability * 100).toFixed(0)).padStart(3)}%   smoothed ${String((s.smoothed * 100).toFixed(0)).padStart(3)}%   ${s.trigger ? '-> alert condition met' : ''}`).join('\n') + (r.status.incident ? '\n\nStatus: ' + r.status.incident.status.replace(/_/g, ' ').toLowerCase() : '\n\nNo alert raised.');
  show('monitor');
  poll();
};

// ---------------------------------------------------------------- map + routes
let map, startM, endM, lines = [], heat = [], heatOn = false, pts = [];
(async () => {
  const b = await api('/route/bounds');
  map = L.map('map').setView(b.center, 13);
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {attribution: '© OpenStreetMap'}).addTo(map);
  L.rectangle([b.min, b.max], {color: '#7b2340', weight: 1, fill: false, dashArray: '4'}).addTo(map);
  $('hour').value = new Date().getHours();
  map.on('click', e => {
    if (pts.length >= 2) { pts = []; [startM, endM].forEach(m => m && map.removeLayer(m)); }
    pts.push([e.latlng.lat, e.latlng.lng]);
    const m = L.marker(e.latlng).addTo(map).bindTooltip(pts.length === 1 ? 'Start' : 'Destination').openTooltip();
    pts.length === 1 ? startM = m : endM = m;
  });
})();
$('btnMe').onclick = () => { if (!lastLoc) return alert('No GPS fix yet. Start monitoring with GPS on, or click the map.'); pts = [lastLoc]; startM = L.marker(lastLoc).addTo(map); };
$('btnRoute').onclick = async () => {
  if (pts.length < 2) return alert('Click the map to choose a start and a destination.');
  try {
    const r = await api('/route', {start: pts[0], end: pts[1], hour: parseFloat($('hour').value)});
    lines.forEach(l => map.removeLayer(l));
    lines = [L.polyline(r.fastest.coords, {color: '#3b6ea5', weight: 5, dashArray: '8 8'}).addTo(map), L.polyline(r.safest.coords, {color: '#2f6b4f', weight: 6}).addTo(map)];
    map.fitBounds(lines[1].getBounds().pad(.2));
    const f = r.fastest, s = r.safest;
    $('routeInfo').innerHTML = `<table><tr><th></th><th>Fastest</th><th>Safest</th></tr>
      <tr><td>Distance</td><td>${f.distance_m} m</td><td>${s.distance_m} m</td></tr>
      <tr><td>Walking time</td><td>${f.duration_min} min</td><td>${s.duration_min} min</td></tr>
      <tr><td>Average risk</td><td>${f.avg_risk}</td><td>${s.avg_risk}</td></tr>
      <tr><td>Poorly lit</td><td>${f.poorly_lit_pct}%</td><td>${s.poorly_lit_pct}%</td></tr></table>
      <p>The safest route has <b>${r.risk_reduction_pct}% lower risk</b> and takes ${r.extra_time_min} minutes longer. Nearest help near the destination: ${r.services_near_destination.map(x => x.name + ' (' + x.distance_m + ' m)').join(', ')}.</p>`;
  } catch (e) { alert(e.message); }
};
$('btnHeat').onclick = async () => {
  heat.forEach(l => map.removeLayer(l)); heat = []; heatOn = !heatOn; if (!heatOn) return;
  const r = await api('/route/risk-map?hour=' + $('hour').value);
  heat = r.edges.map(e => L.polyline([e.a, e.b], {color: `hsl(${110 - 110 * Math.min(1, e.risk / .6)},60%,40%)`, weight: 4, opacity: .8}).addTo(map));
  r.services.forEach(s => heat.push(L.circleMarker([s.lat, s.lon], {radius: 7, color: s.type === 'police' ? '#3b6ea5' : '#7b2340', fillOpacity: .9}).addTo(map).bindTooltip(s.name)));
};
function show(v) {
  document.querySelectorAll('.view').forEach(e => e.classList.toggle('active', e.id === 'v-' + v));
  document.querySelectorAll('#nav button').forEach(b => b.classList.toggle('active', b.dataset.v === v));
  if (v === 'route' && map) setTimeout(() => map.invalidateSize(), 50);
}
window.show = show;
document.querySelectorAll('#nav button').forEach(b => b.onclick = () => show(b.dataset.v));
if (sid) api('/status/' + sid).then(ready).catch(() => {});
