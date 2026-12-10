"""Client side of quantforge.tools.dashboard: the stylesheet and the script that draw the page from window.QF (the collected data).

No external scripts or fonts, so the page works offline and from a file. Charts are plain SVG: line / area / step charts with an
average line and a hover read-out, heatmaps with a diverging colour scale and the best cell of each column framed, horizontal bars.
"""

CSS = r"""
:root{--bg:#0f1012;--side:#141518;--card:#17181b;--card2:#1d1e22;--fg:#e8e8ea;--mut:#9b9ca3;--dim:#6c6d74;--line:#2a2b30;--grid:#26272c;
--acc:#10b981;--acc2:#818cf8;--good:#22c55e;--warn:#f59e0b;--bad:#ef4444;--chip:#1f2024;--shadow:0 1px 0 rgba(255,255,255,.03) inset}
html[data-theme=light]{--bg:#f6f7f9;--side:#ffffff;--card:#ffffff;--card2:#f7f8fa;--fg:#17181b;--mut:#5d5f66;--dim:#8b8d94;--line:#e4e5e9;
--grid:#eef0f3;--acc:#059669;--acc2:#6366f1;--chip:#f1f2f5;--shadow:none}
*{box-sizing:border-box}html,body{margin:0;height:100%}
body{font:14px/1.45 Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--fg);-webkit-font-smoothing:antialiased}
#app{display:grid;grid-template-columns:232px 1fr;min-height:100vh}
aside{background:var(--side);border-right:1px solid var(--line);display:flex;flex-direction:column;position:sticky;top:0;height:100vh}
.brand{display:flex;align-items:center;gap:10px;padding:16px 18px 14px;font-weight:700;font-size:17px;letter-spacing:.2px}
.brand svg{color:var(--acc)}
.ctx{margin:0 12px 10px;padding:9px 12px;border:1px solid var(--line);border-radius:10px;background:var(--card2);font-size:12px;color:var(--mut)}
.ctx b{display:block;color:var(--fg);font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
nav{flex:1;overflow:auto;padding:4px 8px}
.ni{display:flex;align-items:center;gap:11px;padding:8px 10px;border-radius:8px;color:var(--mut);cursor:pointer;user-select:none;font-size:14px}
.ni:hover{background:var(--chip);color:var(--fg)}.ni.on{background:color-mix(in srgb,var(--acc) 14%,transparent);color:var(--fg)}
.ni svg{flex:none;width:18px;height:18px}.ni .car{margin-left:auto;transition:transform .15s}.grp.open .car{transform:rotate(180deg)}
.sub{display:none;padding-left:29px}.grp.open .sub{display:block}.sub .ni{padding:6px 10px;font-size:13.5px}
.foot{padding:10px 12px 14px;border-top:1px solid var(--line)}
.seg{display:flex;background:var(--chip);border-radius:9px;padding:3px}.seg button{flex:1;border:0;background:none;color:var(--mut);padding:5px 0;
border-radius:7px;cursor:pointer}.seg button.on{background:var(--card);color:var(--fg);box-shadow:0 1px 2px rgba(0,0,0,.25)}
.seg svg{width:15px;height:15px;vertical-align:-3px}.built{font-size:11.5px;color:var(--dim);margin-top:10px;line-height:1.5}
main{min-width:0}
.top{position:sticky;top:0;z-index:5;display:flex;align-items:center;gap:12px;padding:12px 24px;background:color-mix(in srgb,var(--bg) 88%,transparent);
backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
.top h1{font-size:19px;margin:0;font-weight:650}.top .sp{flex:1}
.btn{display:inline-flex;align-items:center;gap:7px;border:1px solid var(--line);background:var(--card);color:var(--fg);padding:7px 12px;border-radius:8px;
cursor:pointer;font:inherit;font-size:13px}.btn:hover{border-color:var(--dim)}.btn svg{width:15px;height:15px}
.live{display:inline-flex;align-items:center;gap:6px;font-size:12px;color:var(--mut)}.dot{width:8px;height:8px;border-radius:50%;background:var(--dim)}
.live.on .dot{background:var(--acc);box-shadow:0 0 0 0 var(--acc);animation:pulse 2s infinite}
@keyframes pulse{0%{box-shadow:0 0 0 0 color-mix(in srgb,var(--acc) 60%,transparent)}70%{box-shadow:0 0 0 7px transparent}100%{box-shadow:0 0 0 0 transparent}}
.page{padding:18px 24px 40px;max-width:1680px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 16px}
.chip{display:inline-flex;align-items:center;gap:7px;padding:6px 11px;border:1px solid var(--line);border-radius:8px;background:var(--card);font-size:12.5px;color:var(--mut)}
.chip b{color:var(--fg);font-weight:600}.chip svg{width:14px;height:14px;color:var(--acc)}
.bar-ctl{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin:0 0 16px}
.sel{display:inline-flex;align-items:center;border:1px solid var(--line);border-radius:8px;background:var(--card);overflow:hidden;font-size:13px}
.sel span{padding:7px 10px;color:var(--mut);border-right:1px solid var(--line);background:var(--card2)}
.sel select{border:0;background:var(--card);color:var(--fg);padding:7px 28px 7px 10px;font:inherit;outline:none;cursor:pointer;max-width:420px}
.kpis{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:12px;margin-bottom:16px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:13px 15px;box-shadow:var(--shadow)}
.kpi .l{font-size:12px;color:var(--mut);display:flex;align-items:center;gap:6px}.kpi .v{font-size:23px;font-weight:680;margin:3px 0 1px;letter-spacing:-.3px}
.kpi .s{font-size:12px;color:var(--dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.kpi.warn{border-color:color-mix(in srgb,var(--warn) 60%,var(--line))}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
@media (max-width:1100px){.grid{grid-template-columns:1fr}#app{grid-template-columns:64px 1fr}.brand span,.ctx,.ni span,.sub,.ni .car,.built{display:none}}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow);min-width:0;display:flex;flex-direction:column}
.card.wide{grid-column:1/-1}
.ch{display:flex;align-items:center;gap:8px;padding:13px 16px;border-bottom:1px solid var(--line)}
.ch h3{margin:0;font-size:15px;font-weight:620}.ch .q{width:16px;height:16px;color:var(--dim);cursor:help}.ch .sp{flex:1}
.ch .x{border:0;background:none;color:var(--dim);cursor:pointer;padding:2px;border-radius:5px}.ch .x:hover{color:var(--fg);background:var(--chip)}
.ch .x svg{width:16px;height:16px;display:block}.ch .note{font-size:12px;color:var(--dim)}
.cb{padding:12px 14px 14px;min-height:60px;flex:1}.cb.flush{padding:0}
svg.chart{display:block;overflow:visible}svg.chart text{font-size:11px;fill:var(--mut);font-family:inherit}
svg.chart .grid{stroke:var(--grid);stroke-width:1}svg.chart .axis{stroke:var(--line)}
svg.chart .avg{stroke-dasharray:4 4;stroke-width:1.2}svg.chart .xh{stroke:var(--dim);stroke-width:1;stroke-dasharray:3 3}
.legend{display:flex;flex-wrap:wrap;justify-content:center;gap:6px 16px;margin-top:8px;font-size:12px;color:var(--mut)}
.legend span{display:inline-flex;align-items:center;gap:6px;cursor:pointer}.legend span.off{opacity:.35}.legend i{width:10px;height:10px;border-radius:2px;display:inline-block}
.tip{position:fixed;z-index:50;pointer-events:none;background:var(--card2);border:1px solid var(--line);border-radius:9px;padding:9px 11px;font-size:12.5px;
box-shadow:0 8px 24px rgba(0,0,0,.35);display:none;max-width:440px}.tip .t{color:var(--mut);margin-bottom:5px;font-size:12px}
.tip .r{display:flex;align-items:center;gap:8px;white-space:nowrap}.tip .r i{width:9px;height:9px;border-radius:2px}.tip .r b{margin-left:auto;padding-left:14px;font-variant-numeric:tabular-nums}
.empty{color:var(--dim);font-size:13px;padding:18px 4px;text-align:center}
.hm{overflow-x:auto}
.big{display:flex;align-items:baseline;gap:8px;padding:22px 6px 6px}.big b{font-size:34px;font-weight:700;letter-spacing:-.5px}.big span{color:var(--mut)}
.tw{overflow:auto;max-height:520px}table{border-collapse:collapse;width:100%;font-size:13px}
th{position:sticky;top:0;background:var(--card);text-align:left;color:var(--mut);font-weight:600;font-size:12px;z-index:1}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}tr:hover td{background:color-mix(in srgb,var(--chip) 60%,transparent)}
td.n{text-align:right;font-variant-numeric:tabular-nums}
code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px;overflow-wrap:anywhere}
.mut{color:var(--mut)}.dim{color:var(--dim)}
.filter{width:100%;max-width:320px;padding:7px 11px;margin:0 0 10px;border:1px solid var(--line);border-radius:8px;background:var(--card2);color:var(--fg);font:inherit;font-size:13px}
.b{display:inline-block;padding:1px 8px;border-radius:99px;font-size:11.5px;font-weight:600;white-space:nowrap}
.b.ok{background:color-mix(in srgb,var(--good) 16%,transparent);color:var(--good)}.b.bad{background:color-mix(in srgb,var(--bad) 16%,transparent);color:var(--bad)}
.b.warn{background:color-mix(in srgb,var(--warn) 16%,transparent);color:var(--warn)}.b.n{background:var(--chip);color:var(--mut)}
.pos{color:var(--good);font-weight:600}.neg{color:var(--warn);font-weight:600}
.flow{display:flex;flex-wrap:wrap;gap:6px 4px;align-items:center}
.step{padding:5px 10px;border:1px solid var(--line);border-radius:7px;font-size:12px;color:var(--mut);background:var(--card2);cursor:default}
.step.own{border-color:color-mix(in srgb,var(--acc) 55%,transparent);background:color-mix(in srgb,var(--acc) 12%,transparent);color:var(--fg);font-weight:560}
.arrow{color:var(--dim);font-size:11px}
.hb{display:flex;flex-direction:column;gap:7px}.hbr{display:grid;grid-template-columns:minmax(110px,34%) 1fr 64px;gap:10px;align-items:center;font-size:12.5px}
.hbr .l{color:var(--mut);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.hbr .t{height:12px;background:var(--chip);border-radius:3px;position:relative}
.hbr .f{display:block;height:100%;border-radius:3px}.hbr .v{text-align:right;font-variant-numeric:tabular-nums}
ul.cols{columns:2 260px;margin:0;padding-left:18px;font-size:12.5px;line-height:1.7}
.cfg{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:12px;color:var(--mut);margin-top:10px}.cfg span{display:inline-flex;align-items:center;gap:6px}
.cfg i{width:11px;height:11px;border-radius:2px;display:inline-block}
.ni .cnt{margin-left:auto;font-size:11px;font-weight:650;padding:0 7px;border-radius:99px;background:color-mix(in srgb,var(--bad) 22%,transparent);color:var(--bad)}
.heads{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:12px;margin-bottom:16px}
.head{background:linear-gradient(135deg,color-mix(in srgb,var(--acc) 10%,var(--card)),var(--card));border:1px solid var(--line);border-radius:12px;padding:15px 17px;cursor:pointer}
.head:hover{border-color:var(--dim)}.head .v{font-size:30px;font-weight:720;letter-spacing:-.6px;line-height:1.1}.head .v.neg{color:var(--warn)}.head .v.pos{color:var(--good)}
.head .l{font-size:13px;color:var(--fg);margin-top:4px;font-weight:560}.head .s{font-size:12px;color:var(--dim);margin-top:3px}
.tabs{display:flex;gap:4px;flex-wrap:wrap;margin:0 0 14px}.tabs button{border:1px solid var(--line);background:var(--card);color:var(--mut);padding:6px 12px;border-radius:99px;
cursor:pointer;font:inherit;font-size:12.5px}.tabs button.on{background:var(--fg);color:var(--bg);border-color:var(--fg)}.tabs button b{font-weight:650;margin-left:4px}
.rec{background:var(--card);border:1px solid var(--line);border-left:3px solid var(--sev);border-radius:12px;margin-bottom:12px;overflow:hidden}
.rec .rh{display:flex;align-items:center;gap:10px;padding:13px 16px;cursor:pointer}.rec .rh h4{margin:0;font-size:14.5px;font-weight:620;flex:1}
.rec .sev{font-size:10.5px;font-weight:700;letter-spacing:.6px;padding:2px 8px;border-radius:5px;color:var(--sev);background:color-mix(in srgb,var(--sev) 15%,transparent)}
.rec .area{font-size:12px;color:var(--mut)}.rec .est{font-size:12.5px;color:var(--fg);font-weight:600;white-space:nowrap}
.rec .rb{display:none;padding:0 16px 15px 16px;font-size:13px}.rec.open .rb{display:block}.rec .why{color:var(--mut);line-height:1.6;margin:0 0 10px}
.rec ul{margin:0 0 10px;padding-left:18px;font-size:12.5px;line-height:1.7}.rec .acts{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
.cmd{display:flex;align-items:center;gap:8px;background:var(--card2);border:1px solid var(--line);border-radius:8px;padding:8px 10px}
.cmd code{flex:1;white-space:pre-wrap}.cmd button{border:0;background:none;color:var(--dim);cursor:pointer;padding:2px}.cmd button:hover{color:var(--fg)}.cmd svg{width:15px;height:15px;display:block}
.rec .rh>svg{width:16px;height:16px;flex:none;color:var(--dim);transition:transform .15s}.rec.open .rh>svg{transform:rotate(180deg)}.rec.dis{opacity:.5}.mini{display:flex;flex-direction:column;gap:2px}.mini .it{display:flex;align-items:center;gap:10px;padding:9px 6px;border-bottom:1px solid var(--line);cursor:pointer;font-size:13px}
.mini .it:last-child{border-bottom:0}.mini .it:hover{background:var(--chip)}.mini .it .d{width:8px;height:8px;border-radius:50%;background:var(--sev);flex:none}.mini .it span{flex:1}
.pop{position:fixed;z-index:60;background:var(--card2);border:1px solid var(--line);border-radius:11px;padding:12px 14px;font-size:12.5px;box-shadow:0 12px 32px rgba(0,0,0,.45);width:380px;display:none}
.pop .t{font-weight:620;margin-bottom:8px;display:flex;gap:8px}.pop .t span{flex:1}.pop .x{border:0;background:none;color:var(--dim);cursor:pointer;font-size:16px;line-height:1}
.pop table{font-size:12px;margin-bottom:10px}.pop td,.pop th{padding:4px 6px}
.win{display:inline-flex;gap:2px;background:var(--chip);border-radius:7px;padding:2px}.win button{border:0;background:none;color:var(--mut);font:inherit;font-size:11.5px;padding:2px 8px;border-radius:5px;cursor:pointer}
.win button.on{background:var(--card);color:var(--fg)}
"""

JS = r"""
(function () {
'use strict';
let D = window.QF;
const app = document.getElementById('app');
const LIVE = app.dataset.live === '1';
const PAL = ['#10b981', '#818cf8', '#f59e0b', '#22d3ee', '#a78bfa', '#a3e635', '#38bdf8', '#facc15', '#34d399', '#e879f9', '#fb923c', '#2dd4bf'];
const MARLIN = '#f472b6';
const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const size = n => { const u = ['B', 'KiB', 'MiB', 'GiB', 'TiB']; let i = 0; n = +n || 0; while (n >= 1024 && i < 4) { n /= 1024; i++; } return (i ? n.toFixed(1) : n.toFixed(0)) + ' ' + u[i]; };
const age = t => { if (!t) return '—'; const d = Date.now() / 1000 - t; for (const [s, u] of [[86400, 'd'], [3600, 'h'], [60, 'min']]) if (d >= s) return Math.round(d / s) + ' ' + u + ' ago'; return 'just now'; };
const si = v => { const a = Math.abs(v); if (Number.isInteger(v) && a < 1000) return String(v); if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e7 ? 0 : 1) + 'M'; if (a >= 1e3) return (v / 1e3).toFixed(a >= 1e4 ? 0 : 1) + 'K'; if (a >= 100 || a === 0) return v.toFixed(0); if (a >= 10) return v.toFixed(1); return v.toFixed(2); };
const median = a => { const s = a.slice().sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const uniq = a => [...new Set(a)];
let UID = 0;

// ------------------------------------------------------------------ icons
const P = {
    logo: '<path d="M4 7l8-4 8 4-8 4-8-4z"/><path d="M4 12l8 4 8-4"/><path d="M4 17l8 4 8-4"/>',
    overview: '<rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/>',
    compiler: '<path d="M8 6l-5 6 5 6"/><path d="M16 6l5 6-5 6"/><path d="M14 4l-4 16"/>',
    optimizer: '<path d="M4 21v-7"/><path d="M4 10V3"/><path d="M12 21v-9"/><path d="M12 8V3"/><path d="M20 21v-5"/><path d="M20 12V3"/><path d="M1 14h6"/><path d="M9 8h6"/><path d="M17 16h6"/>',
    runtime: '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    profiler: '<path d="M3 3v18h18"/><path d="M7 15l4-5 4 3 5-7"/>',
    car: '<path d="M6 9l6 6 6-6"/>', q: '<circle cx="12" cy="12" r="9"/><path d="M9.5 9a2.5 2.5 0 015 .5c0 1.7-2.5 2-2.5 3.5"/><circle cx="12" cy="17" r=".6"/>',
    exp: '<path d="M15 3h6v6"/><path d="M9 21H3v-6"/><path d="M21 3l-7 7"/><path d="M3 21l7-7"/>',
    ref: '<path d="M21 12a9 9 0 11-2.6-6.4"/><path d="M21 3v6h-6"/>', sys: '<rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/>',
    sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
    moon: '<path d="M21 12.8A9 9 0 1111.2 3a7 7 0 009.8 9.8z"/>', chip: '<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 1v4M15 1v4M9 19v4M15 19v4M19 9h4M19 15h4M1 9h4M1 15h4"/>',
    bulb: '<path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 00-3.6 10.8c.8.6 1.1 1.3 1.1 2.2h5c0-.9.3-1.6 1.1-2.2A6 6 0 0012 3z"/>',
    copy: '<rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 012-2h10"/>', ok: '<path d="M5 12l5 5 9-10"/>',
    mem: '<rect x="2" y="7" width="20" height="10" rx="1.5"/><path d="M6 17v3M10 17v3M14 17v3M18 17v3"/>', git: '<circle cx="6" cy="6" r="2.5"/><circle cx="6" cy="18" r="2.5"/><circle cx="18" cy="9" r="2.5"/><path d="M6 8.5v7M18 11.5c0 3-4 3-9.5 4.5"/>',
};
const ic = (k, cls) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"${cls ? ` class="${cls}"` : ''}>${P[k] || ''}</svg>`;

// ------------------------------------------------------------------ tooltip
const tip = document.createElement('div'); tip.className = 'tip'; document.body.appendChild(tip);
function showTip(html, ev) {
    tip.innerHTML = html; tip.style.display = 'block';
    const w = tip.offsetWidth, h = tip.offsetHeight; let x = ev.clientX + 14, y = ev.clientY + 14;
    if (x + w > innerWidth - 8) x = ev.clientX - w - 14; if (y + h > innerHeight - 8) y = ev.clientY - h - 14;
    tip.style.left = Math.max(4, x) + 'px'; tip.style.top = Math.max(4, y) + 'px';
}
const hideTip = () => { tip.style.display = 'none'; };

// ------------------------------------------------------------------ chart registry (redrawn on resize / expand)
let charts = [];
function mount(id, draw) {
    const el = document.getElementById(id); if (!el) return;
    const f = () => { el.innerHTML = ''; try { draw(el); } catch (e) { el.innerHTML = `<div class="empty">chart error: ${esc(e.message)}</div>`; console.error(e); } };
    charts.push({el, f}); f();
}
let rt; addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(() => charts.forEach(c => document.body.contains(c.el) && c.f()), 120); });

function ticks(a, b, n) {
    if (!(b > a)) return [a];
    const raw = (b - a) / n, p = Math.pow(10, Math.floor(Math.log10(raw))), r = raw / p;
    const st = (r >= 5 ? 10 : r >= 2 ? 5 : r >= 1 ? 2 : 1) * p, out = [];
    for (let v = Math.floor(a / st) * st; v <= b + st * 1e-9; v += st) out.push(+v.toFixed(10));
    return out;
}

// line / area / step chart. o: {series:[{name,color,pts:[[x,y]]}], logx, xfmt, yfmt, area, step, avg, ref, refLabel, height, yMin, unit}
function lineChart(el, o) {
    const hidden = o._hidden || (o._hidden = new Set());
    const all = o.series.filter(s => s.pts && s.pts.length);
    if (!all.length) { el.innerHTML = '<div class="empty">no data</div>'; return; }
    all.forEach((s, i) => { s.color = s.color || PAL[i % PAL.length]; });
    const series = all.filter(s => !hidden.has(s.name));
    const W = Math.max(260, el.clientWidth), H = o.height || 230, m = {l: 54, r: (o.avg || o.ref != null) ? 46 : 18, t: 12, b: 28};
    const xs = uniq(all.flatMap(s => s.pts.map(p => p[0]))).sort((a, b) => a - b);
    const ys = (series.length ? series : all).flatMap(s => s.pts.map(p => p[1])).filter(v => v != null && isFinite(v));
    if (o.ref != null) ys.push(o.ref);
    let y0 = o.yMin != null ? o.yMin : Math.min(0, ...ys), y1 = Math.max(...ys) * 1.08; if (!(y1 > y0)) y1 = y0 + 1;
    const yt = ticks(y0, y1, 4); y1 = Math.max(y1, yt[yt.length - 1]);
    const lx = v => o.logx ? Math.log2(Math.max(v, 1e-9)) : v;
    const xa = lx(xs[0]), xb = xs.length > 1 ? lx(xs[xs.length - 1]) : xa + 1;
    const X = v => m.l + (xs.length > 1 ? (lx(v) - xa) / (xb - xa) : .5) * (W - m.l - m.r);
    const Y = v => m.t + (1 - (v - y0) / (y1 - y0)) * (H - m.t - m.b);
    const yf = o.yfmt || si, xf = o.xfmt || (v => si(v)), id = 'c' + (++UID);
    let s = `<svg class="chart" width="${W}" height="${H}"><defs>`;
    all.forEach((se, i) => { s += `<linearGradient id="${id}g${i}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${se.color}" stop-opacity=".38"/><stop offset="1" stop-color="${se.color}" stop-opacity=".02"/></linearGradient>`; });
    s += '</defs>';
    yt.forEach(t => { if (t > y1 + 1e-9) return; s += `<line class="grid" x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}"/><text x="${m.l - 8}" y="${Y(t) + 4}" text-anchor="end">${esc(yf(t))}</text>`; });
    let xt = xs; if (xs.length > 10) { const k = Math.ceil(xs.length / 8); xt = xs.filter((_, i) => i % k === 0 || i === xs.length - 1); }
    let lastX = -1e9; xt.forEach((v, i) => { const x = X(v), lab = xf(v), w = 6.2 * String(lab).length; if (x - lastX < w + 6 && i !== xt.length - 1) return; if (i === xt.length - 1 && x - lastX < w + 6) return; lastX = x; s += `<text x="${x}" y="${H - 8}" text-anchor="middle">${esc(lab)}</text>`; });
    s += `<line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${Y(y0)}" y2="${Y(y0)}"/>`;
    all.forEach((se, i) => {
        if (hidden.has(se.name)) return;
        const pts = se.pts.filter(p => p[1] != null).slice().sort((a, b) => a[0] - b[0]); if (!pts.length) return;
        let d = ''; pts.forEach((p, j) => { const x = X(p[0]).toFixed(1), y = Y(p[1]).toFixed(1); d += j === 0 ? `M${x},${y}` : o.step ? `H${x}V${y}` : `L${x},${y}`; });
        if (o.area) s += `<path d="${d}V${Y(y0)}H${X(pts[0][0])}Z" fill="url(#${id}g${i})"/>`;
        s += `<path d="${d}" fill="none" stroke="${se.color}" stroke-width="${o.width || 2}" stroke-linejoin="round"/>`;
        if (pts.length <= 30 && o.dots !== false) pts.forEach(p => { s += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="2.6" fill="${se.color}"/>`; });
    });
    if (o.avg && series.length === 1) {
        const a = series[0].pts.reduce((t, p) => t + p[1], 0) / series[0].pts.length;
        s += `<line class="avg" stroke="${series[0].color}" x1="${m.l}" x2="${W - m.r}" y1="${Y(a)}" y2="${Y(a)}"/><text x="${W - m.r + 6}" y="${Y(a) + 4}" style="fill:${series[0].color}">Avg</text>`;
    }
    if (o.ref != null) s += `<line class="avg" stroke="var(--fg)" opacity=".55" x1="${m.l}" x2="${W - m.r}" y1="${Y(o.ref)}" y2="${Y(o.ref)}"/><text x="${W - m.r + 6}" y="${Y(o.ref) + 4}">${esc(o.refLabel || '')}</text>`;
    s += `<line class="xh" id="${id}x" y1="${m.t}" y2="${H - m.b}" x1="-10" x2="-10"/><rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent" id="${id}r"/></svg>`;
    el.innerHTML = s;
    if (all.length > 1) {
        const lg = document.createElement('div'); lg.className = 'legend';
        lg.innerHTML = all.map(se => `<span data-n="${esc(se.name)}" class="${hidden.has(se.name) ? 'off' : ''}"><i style="background:${se.color}"></i>${esc(se.name)}</span>`).join('');
        lg.onclick = ev => { const sp = ev.target.closest('span'); if (!sp) return; const n = sp.dataset.n; hidden.has(n) ? hidden.delete(n) : hidden.add(n); el.innerHTML = ''; lineChart(el, o); };
        el.appendChild(lg);
    }
    const rect = el.querySelector('#' + id + 'r'), xh = el.querySelector('#' + id + 'x');
    rect.addEventListener('mousemove', ev => {
        const bx = rect.getBoundingClientRect(), px = ev.clientX - bx.left + m.l;
        let best = xs[0]; xs.forEach(v => { if (Math.abs(X(v) - px) < Math.abs(X(best) - px)) best = v; });
        xh.setAttribute('x1', X(best)); xh.setAttribute('x2', X(best));
        const rows = series.map(se => { const p = se.pts.find(q => q[0] === best); return p && p[1] != null ? `<div class="r"><i style="background:${se.color}"></i>${esc(se.name)}<b>${esc((o.tfmt || yf)(p[1]))}${esc(o.unit || '')}</b></div>` : ''; }).join('');
        showTip(`<div class="t">${esc((o.txfmt || xf)(best))}</div>${rows}`, ev);
    });
    rect.addEventListener('mouseleave', () => { hideTip(); xh.setAttribute('x1', -10); xh.setAttribute('x2', -10); });
}

// colour scales
const STOPS = [[-1, [215, 48, 39]], [-.5, [252, 141, 89]], [0, [254, 224, 139]], [.5, [145, 207, 96]], [1, [26, 152, 80]]];
function diverge(v, lo, hi) {   // v as a ratio: lo..1..hi mapped red..yellow..green on a log scale
    if (v == null || !isFinite(v)) return null;
    const t = v >= 1 ? Math.min(1, Math.log(v) / Math.log(hi)) : -Math.min(1, Math.log(v) / Math.log(lo));
    for (let i = 1; i < STOPS.length; i++) if (t <= STOPS[i][0]) {
        const [a, ca] = STOPS[i - 1], [b, cb] = STOPS[i], f = (t - a) / (b - a);
        return 'rgb(' + ca.map((c, k) => Math.round(c + (cb[k] - c) * f)).join(',') + ')';
    }
    return 'rgb(26,152,80)';
}
const ink = col => { const m = /rgb\((\d+),(\d+),(\d+)\)/.exec(col || ''); if (!m) return '#fff'; const L = (.299 * m[1] + .587 * m[2] + .114 * m[3]) / 255; return L > .58 ? '#16171a' : '#ffffff'; };

// heatmap. o: {rows, cols, val(r,c), color(v), text(v), tip(r,c,v), best:'col'|null, legend:{lo,hi,label}|null, cell, rowW}
function heatmap(el, o) {
    if (!o.rows.length || !o.cols.length) { el.innerHTML = '<div class="empty">no data</div>'; return; }
    const lw = o.rowW || Math.min(300, 16 + 6.6 * Math.max(...o.rows.map(r => String(r.label || r).length)));
    const legW = o.legend ? 74 : 8, avail = Math.max(260, el.clientWidth) - lw - legW;
    const lines = c => String(c.label != null ? c.label : c).split('\n'), nl = Math.max(...o.cols.map(c => lines(c).length));
    const onTop = o.rows.length > 12, lab = 14 * nl + 8;
    const cw = Math.max(o.minCell || 46, avail / o.cols.length), ch = o.cell || 30, top = onTop ? lab : 6, bot = onTop ? 8 : lab + 4;
    const fit = t => { const n = Math.max(3, Math.floor((cw - 8) / 6.1)); t = String(t); return t.length > n ? t.slice(0, n - 1) + '…' : t; };
    const W = lw + cw * o.cols.length + legW, H = top + ch * o.rows.length + bot;
    let best = [];
    if (o.best === 'col') best = o.cols.map((c, j) => { let bi = -1, bv = -Infinity; o.rows.forEach((r, i) => { const v = o.val(i, j); if (v != null && v > bv) { bv = v; bi = i; } }); return bi; });
    let s = `<svg class="chart" width="${W}" height="${H}">`;
    o.rows.forEach((r, i) => { s += `<text x="${lw - 10}" y="${top + i * ch + ch / 2 + 4}" text-anchor="end">${esc(r.label || r)}</text>`; });
    o.cols.forEach((c, j) => { const y0 = onTop ? 14 : top + ch * o.rows.length + 18; s += `<text x="${lw + j * cw + cw / 2}" y="${y0}" text-anchor="middle">${lines(c).map((t, k) => `<tspan x="${lw + j * cw + cw / 2}" dy="${k ? 14 : 0}">${esc(fit(t))}</tspan>`).join('')}</text>`; });
    o.rows.forEach((r, i) => o.cols.forEach((c, j) => {
        const v = o.val(i, j), x = lw + j * cw, y = top + i * ch;
        if (v == null) { s += `<rect x="${x + 1}" y="${y + 1}" width="${cw - 2}" height="${ch - 2}" fill="var(--chip)" opacity=".5"/>`; return; }
        const col = o.color(v);
        s += `<rect class="hc" data-i="${i}" data-j="${j}" x="${x + 1}" y="${y + 1}" width="${cw - 2}" height="${ch - 2}" rx="2" fill="${col}"/>`;
        if (cw >= 34) s += `<text x="${x + cw / 2}" y="${y + ch / 2 + 4}" text-anchor="middle" style="fill:${ink(col)};font-weight:${best[j] === i ? 700 : 500};pointer-events:none">${esc(fit(o.text(v)))}</text>`;
    }));
    best.forEach((i, j) => { if (i >= 0) s += `<rect x="${lw + j * cw + 2}" y="${top + i * ch + 2}" width="${cw - 4}" height="${ch - 4}" fill="none" stroke="var(--fg)" stroke-width="2.4" rx="2" pointer-events="none"/>`; });
    if (o.legend) {
        const lx = W - legW + 22, lh = Math.min(220, ch * o.rows.length), gid = 'h' + (++UID);
        s += `<defs><linearGradient id="${gid}" x1="0" y1="1" x2="0" y2="0">` + [0, .25, .5, .75, 1].map(f => { const t = -1 + 2 * f; const v = t >= 0 ? Math.pow(o.legend.hi, t) : Math.pow(o.legend.lo, -t); return `<stop offset="${f}" stop-color="${o.color(v)}"/>`; }).join('') + '</linearGradient></defs>';
        s += `<rect x="${lx}" y="${top}" width="14" height="${lh}" fill="url(#${gid})" rx="2"/>`;
        [[o.legend.hi, 0], [1, .5], [o.legend.lo, 1]].forEach(([v, f]) => { s += `<text x="${lx + 20}" y="${top + f * lh + 4}">${esc(v + '×')}</text>`; });
        s += `<text x="${lx - 4}" y="${top + lh + 22}">${esc(o.legend.label || '')}</text>`;
    }
    s += '</svg>';
    el.innerHTML = `<div class="hm">${s}</div>`;
    el.querySelectorAll('rect.hc').forEach(rc => {
        rc.addEventListener('mousemove', ev => { const i = +rc.dataset.i, j = +rc.dataset.j; showTip(o.tip(i, j, o.val(i, j)), ev); });
        rc.addEventListener('mouseleave', hideTip);
        if (o.click) { rc.style.cursor = 'pointer'; rc.addEventListener('click', ev => { hideTip(); o.click(+rc.dataset.i, +rc.dataset.j, ev); }); }
    });
}

// pinned popover (drill-down from a chart cell): title, html body, commands with a copy button
const pop = document.createElement('div'); pop.className = 'pop'; document.body.appendChild(pop);
function popover(ev, title, body) {
    pop.innerHTML = `<div class="t"><span>${title}</span><button class="x" onclick="this.closest('.pop').style.display='none'">×</button></div>${body}`;
    pop.style.display = 'block';
    const w = pop.offsetWidth, h = pop.offsetHeight; let x = ev.clientX + 10, y = ev.clientY + 10;
    if (x + w > innerWidth - 8) x = ev.clientX - w - 10; if (y + h > innerHeight - 8) y = Math.max(8, innerHeight - h - 8);
    pop.style.left = Math.max(8, x) + 'px'; pop.style.top = y + 'px';
}
addEventListener('keydown', e => { if (e.key === 'Escape') pop.style.display = 'none'; });
addEventListener('mousedown', e => { if (pop.style.display === 'block' && !pop.contains(e.target) && !e.target.closest('rect.hc')) pop.style.display = 'none'; });
const cmd = c => c ? `<div class="cmd"><code>${esc(c)}</code><button title="Copy" onclick="QFcopy(this)">${ic('copy')}</button></div>` : '';
window.QFcopy = b => {
    const t = b.parentNode.querySelector('code').textContent;
    const done = () => { b.innerHTML = ic('ok'); setTimeout(() => { b.innerHTML = ic('copy'); }, 1200); };
    if (navigator.clipboard && isSecureContext) navigator.clipboard.writeText(t).then(done, () => {});
    else { const a = document.createElement('textarea'); a.value = t; document.body.appendChild(a); a.select(); document.execCommand('copy'); a.remove(); done(); }
};

function hbars(items, o) {
    o = o || {}; if (!items.length) return '<div class="empty">no data</div>';
    const top = Math.max(...items.map(x => x[1]), o.ref || 0) * 1.05 || 1;
    return '<div class="hb">' + items.map(([l, v, c], i) => `<div class="hbr" title="${esc(l)}: ${esc(v)}"><span class="l">${esc(l)}</span><span class="t"><span class="f" style="width:${(100 * v / top).toFixed(1)}%;background:${c || o.color || PAL[0]}"></span></span><span class="v">${esc((o.fmt || si)(v))}</span></div>`).join('') + '</div>';
}

function table(cols, rows, opt) {
    opt = opt || {}; if (!rows.length) return `<div class="empty">${esc(opt.empty || 'nothing here')}</div>`;
    const id = 't' + (++UID);
    const f = opt.filter ? `<input class="filter" placeholder="Filter ${rows.length} rows…" oninput="QFfilter(this,'${id}')">` : '';
    return `${f}<div class="tw" style="${opt.maxh ? 'max-height:' + opt.maxh + 'px' : ''}"><table id="${id}"><thead><tr>${cols.map(c => `<th${c.n ? ' style="text-align:right"' : ''}>${esc(c.h || c)}</th>`).join('')}</tr></thead><tbody>${rows.map(r => '<tr>' + r.map((v, k) => `<td${cols[k].n ? ' class="n"' : ''}>${v == null ? '' : v}</td>`).join('') + '</tr>').join('')}</tbody></table></div>`;
}
window.QFfilter = (inp, id) => { const q = inp.value.toLowerCase(); document.querySelectorAll('#' + id + ' tbody tr').forEach(r => { r.style.display = r.textContent.toLowerCase().includes(q) ? '' : 'none'; }); };

function card(title, body, o) {
    o = o || {};
    return `<section class="card${o.wide ? ' wide' : ''}"><div class="ch"><h3>${esc(title)}</h3>${o.help ? `<span title="${esc(o.help)}">${ic('q', 'q')}</span>` : ''}<span class="sp"></span>${o.note ? `<span class="note">${o.note}</span>` : ''}${o.expand !== false ? `<button class="x" title="Expand" onclick="QFexpand(this)">${ic('exp')}</button>` : ''}</div><div class="cb${o.flush ? ' flush' : ''}">${body}</div></section>`;
}
window.QFexpand = b => { b.closest('.card').classList.toggle('wide'); charts.forEach(c => document.body.contains(c.el) && c.f()); };
const kpi = (l, v, s, warn) => `<div class="kpi${warn ? ' warn' : ''}"><div class="l">${esc(l)}</div><div class="v">${v}</div><div class="s" title="${esc(s || '')}">${s || ''}</div></div>`;
const chip = (icon, l, v) => `<span class="chip">${ic(icon)}${esc(l)} <b>${esc(v)}</b></span>`;
function select(label, key, opts, cur) {
    return `<label class="sel"><span>${esc(label)}</span><select data-k="${esc(key)}" onchange="QFset(this)">${opts.map(o => { const [v, t] = Array.isArray(o) ? o : [o, o]; return `<option value="${esc(v)}"${String(v) === String(cur) ? ' selected' : ''}>${esc(t)}</option>`; }).join('')}</select></label>`;
}
const S = JSON.parse(localStorage.getItem('qf-state') || '{}');
window.QFset = el => { S[el.dataset.k] = el.value; localStorage.setItem('qf-state', JSON.stringify(S)); if (document.getElementById('pg')) draw(); };

// ------------------------------------------------------------------ GPU history (live when served)
const HIST = [];
function pushGpu(sample) { if (sample && sample.length && !(HIST.length && HIST[HIST.length - 1].t >= sample[0].t)) { HIST.push(sample[0]); if (HIST.length > 900) HIST.shift(); } }
const WINS = [[60, '1m'], [300, '5m'], [900, '15m'], [1800, '30m']];
const winSel = () => `<span class="win">${WINS.map(([s, l]) => `<button class="${(+S.gpuWin || 300) === s ? 'on' : ''}" onclick="QFwin(${s})">${l}</button>`).join('')}</span>`;
window.QFwin = s => { S.gpuWin = s; localStorage.setItem('qf-state', JSON.stringify(S)); draw(); };
pushGpu((D.environment || {}).gpus);
const hms = t => new Date(t * 1000).toTimeString().slice(0, 8);

// ------------------------------------------------------------------ pages
const shapeKey = r => `${r.K}×${r.N}`;
function shortCfg(dec) {
    if (dec == null || dec === '' || dec === '(default)') return 'default';
    let pre = ''; let d = String(dec);
    const bar = d.indexOf('|'); if (bar > 0 && /^\d+$/.test(d.slice(0, bar))) { pre = 'S' + d.slice(0, bar) + ' '; d = d.slice(bar + 1); }
    if (/^\d+$/.test(d)) return 'fold ' + d;
    const kv = {}; d.split(/\s+/).forEach(t => { const [k, v] = t.split('='); if (k) kv[k] = v; });
    const out = [];
    if (kv['decode'] === 'true') out.push('dec');
    const dims = (pre, keys) => { const v = keys.map(k => kv[k]); if (v.every(x => x)) return pre + v.join('×'); return keys.filter(k => kv[k]).map(k => pre + k.split('-').pop()[0] + kv[k]).join(' '); };
    if (kv['block-tile-m'] || kv['block-tile-n'] || kv['block-tile-k']) out.push(dims('', ['block-tile-m', 'block-tile-n', 'block-tile-k']));
    if (kv['warp-tile-m'] || kv['warp-tile-n']) out.push(dims('w', ['warp-tile-m', 'warp-tile-n']));
    if (kv['smem-stages']) out.push('s' + kv['smem-stages']); if (kv['prefetch-distance']) out.push('p' + kv['prefetch-distance']);
    return (pre + out.join(' ')) || d.slice(0, 24);
}

function pageOverview() {
    const env = D.environment || {}, comp = D.compiler || {}, opt = D.optimizer || {}, rt = D.runtime || {}, prof = D.profiler || {};
    const g = (env.gpus || [])[0] || {}, git = env.git || {}, pk = env.packages || {};
    let h = '<div class="chips">';
    if (g.name) h += chip('chip', 'GPU', `${g.name} · sm_${String(g.cc || '').replace('.', '')}`) + chip('mem', 'GPU memory', `${si(g.mem_total_mib / 1024)} GiB`) + chip('chip', 'Driver', g.driver || '?');
    h += chip('runtime', 'torch', pk.torch || '—') + chip('runtime', 'vLLM', pk.vllm || '—') + chip('compiler', 'nvcc', env.nvcc_version || '—');
    const pw = env.power || {};
    if (pw.platform_profile || pw.cpu_governor) h += chip('sys', 'Power', [pw.platform_profile, pw.cpu_governor, pw.on_ac === false ? 'battery' : pw.on_ac ? 'AC' : ''].filter(Boolean).join(' · '));
    if (git.branch) h += chip('git', git.branch, `${(git.dirty || []).length} changed` + (git.unpushed ? ` · ${git.unpushed} unpushed` : ''));
    h += '</div>' + headlines();
    h += '<div class="kpis">';
    const kc = comp.kernel_cache || {}, nm = Object.values(prof.ops || {}).reduce((t, d) => t + d.rows.length, 0);
    h += kpi('QuantForge', esc(env.quantforge || '?'), esc((git.head || '').split(' ').slice(0, 2).join(' · ')));
    h += kpi('Compiler', comp.opt ? `${(comp.own_passes || []).length} passes` : 'not built', `${(comp.pipeline || []).length}-step GPU pipeline · ${(comp.lit_tests || []).length} lit tests`, !comp.opt);
    h += kpi('Planner decisions', si((opt.entries || []).length), `${Object.keys(opt.by_planner || {}).length} caches · ${Object.keys(opt.by_gpu || {}).length} GPU`);
    h += kpi('Runtime ops', (rt.ops || []).length, `${(rt.extensions || []).filter(x => x.current).length ? 'C++ runtime built' : 'C++ runtime not built'}${(rt.extensions || []).some(x => x.stale) ? ' · stale' : ''}`, (rt.extensions || []).some(x => x.stale));
    h += kpi('Compiled kernels', si(kc.kernels || 0), size(kc.bytes || 0));
    h += kpi('Measurements', si(nm), `${(prof.vllm || []).length} vLLM runs · ${Object.keys(prof.ops || {}).length} op sets`);
    h += '</div><div class="grid">';
    const note = LIVE ? winSel() : '<span class="live"><span class="dot"></span>snapshot · --serve for live</span>';
    const recs = (D.recommendations || []).filter(r => !DIS.has(r.id));
    h += card(`Insights · ${recs.length} open`, recs.length ? '<div class="mini">' + recs.slice(0, 6).map(r => `<div class="it" style="--sev:${SEV[r.severity][1]}" onclick="location.hash='insights';QFopen='${esc(r.id)}'"><i class="d"></i><span>${esc(r.title)}</span><b class="dim" style="font-weight:500;font-size:12px">${esc(r.area)}</b></div>`).join('') + '</div>' : '<div class="empty">nothing to act on</div>',
        {wide: true, help: 'ranked findings from the collected data; the Insights page has the evidence and the exact change', note: `<a style="color:var(--acc);cursor:pointer" onclick="location.hash='insights'">all insights →</a>`});
    h += card('GPU memory used', '<div id="g-mem"></div>', {note, help: 'nvidia-smi memory.used'});
    h += card('SM utilisation', '<div id="g-util"></div>', {note, help: 'nvidia-smi utilization.gpu: share of time a kernel ran'});
    h += card('SM clock', '<div id="g-clk"></div>', {note, help: 'nvidia-smi clocks.sm against clocks.max.sm'});
    h += card('Power draw', '<div id="g-pow"></div>', {note, help: 'nvidia-smi power.draw against power.limit'});
    h += card('Kernel speed vs Marlin by batch rows', '<div id="o-marlin"></div>', {help: 'Marlin time / QuantForge time per shape (benchmarks/baselines): above 1 is faster than Marlin'});
    h += card('Kernels compiled per day', '<div id="o-kday"></div>', {help: 'entries of the compiled-kernel cache by the day they were built'});
    h += card('Recent commits', table(['commit', 'date', 'subject'], (git.recent || []).map(c => { const [a, b, ...r] = c.split('|'); return [`<code>${esc(a)}</code>`, esc(b), esc(r.join('|'))]; }), {empty: 'not a git checkout', maxh: 360}), {wide: true, flush: false});
    h += card('Processes on the GPU', table(['pid', 'process', {h: 'MiB', n: 1}], (env.gpu_processes || []).map(p => p.map(esc))), {empty: 'no compute process'});
    h += card('Software stack', table(['component', 'version'], [['python', esc(env.python) + ` <span class="dim">${esc(env.executable)}</span>`], ...Object.entries(pk).map(([k, v]) => [esc(k), v ? esc(v) : '<span class="dim">not installed</span>']), ['nvcc', esc((env.nvcc_version || '') + ' ' + (env.nvcc || 'not found'))], ['LLVM / MLIR', esc(comp.llvm_bin || 'not found')]]));
    h += '</div>';
    return [h, () => {
        const gch = (id, key, o) => mount(id, el => {
            const t1 = HIST.length ? HIST[HIST.length - 1].t : 0, w = +S.gpuWin || 300;
            const pts = HIST.filter(s => s[key] != null && s.t >= t1 - w).map(s => [s.t, s[key]]);
            if (pts.length < 2) { const v = pts.length ? pts[0][1] : null; el.innerHTML = `<div class="big"><b>${v == null ? '—' : esc(si(v))}</b><span>${esc(o.unit || '')}${o.of ? ' of ' + esc(si(o.of)) + (o.unit || '') : ''}</span></div><div class="dim" style="font-size:12px;padding:0 6px">${LIVE ? 'collecting…' : 'one reading; run quantforge-dashboard --serve for a live chart'}</div>`; return; }
            lineChart(el, {series: [{name: o.name, pts, color: o.color}], area: true, avg: true, height: 200, xfmt: hms, yMin: 0, ref: o.of, refLabel: o.of ? 'max' : '', unit: o.unit, dots: false, tfmt: v => si(v)});
        });
        gch('g-mem', 'mem_used_mib', {name: 'memory', unit: ' MiB', of: g.mem_total_mib, color: PAL[0]});
        gch('g-util', 'util', {name: 'SM busy', unit: ' %', color: PAL[1]});
        gch('g-clk', 'clock', {name: 'SM clock', unit: ' MHz', of: g.clock_max, color: PAL[4]});
        gch('g-pow', 'power', {name: 'power', unit: ' W', of: g.power_limit, color: MARLIN});
        mount('o-marlin', el => {
            const ds = (prof.ops || {})['baselines/marlin_rtx4050_sm89'] || Object.values(prof.ops || {})[0];
            if (!ds) { el.innerHTML = '<div class="empty">no Marlin comparison yet</div>'; return; }
            const v = ds.rows[0].us.QuantForge != null ? 'QuantForge' : Object.keys(ds.rows[0].us).find(k => k !== 'Marlin');
            const by = {}; ds.rows.forEach(r => { if (r.us[v]) (by[shapeKey(r)] = by[shapeKey(r)] || []).push([r.M, r.us.Marlin / r.us[v]]); });
            lineChart(el, {series: Object.entries(by).map(([n, pts]) => ({name: n, pts})), logx: true, ref: 1, refLabel: 'Marlin', yMin: 0, height: 230, yfmt: v => v.toFixed(2), tfmt: v => v.toFixed(2) + '×', txfmt: v => v + ' rows'});
        });
        mount('o-kday', el => kernelsPerDay(el, kc));
    }];
}

function kernelsPerDay(el, kc) {
    const days = Object.entries(kc.per_day || {}); if (!days.length) { el.innerHTML = '<div class="empty">empty kernel cache</div>'; return; }
    const t0 = Date.parse(days[0][0]), pts = days.map(([d, n]) => [(Date.parse(d) - t0) / 864e5, n]);
    lineChart(el, {series: [{name: 'kernels', pts, color: PAL[0]}], step: true, area: true, avg: true, yMin: 0, height: 210, dots: false,
        xfmt: v => new Date(t0 + v * 864e5).toISOString().slice(5, 10), txfmt: v => new Date(t0 + v * 864e5).toISOString().slice(0, 10), tfmt: v => si(v) + ' built'});
}

function pageCompiler() {
    const c = D.compiler || {}; if (c.error) return [`<div class="empty">${esc(c.error)}</div>`];
    const kc = c.kernel_cache || {}, e2e = c.e2e_tests || {};
    let h = '<div class="kpis">';
    h += kpi('quantforge-opt', c.opt ? '<span class="b ok">built</span>' : '<span class="b bad">not found</span>', esc(c.opt || 'set QUANTFORGE_BUILD_DIR'), !c.opt);
    h += kpi('Built', c.opt_built ? age(c.opt_built) : '—', size(c.opt_size || 0));
    h += kpi('QuantForge passes', (c.own_passes || []).length, `${(c.pipeline || []).length} steps in the GPU pipeline`);
    h += kpi('lit tests', (c.lit_tests || []).length, 'test/**/*.mlir');
    h += kpi('E2E test functions', Object.values(e2e).reduce((a, b) => a + b, 0), `${Object.keys(e2e).length} files, before parametrize`);
    h += kpi('Compiled kernels', si(kc.kernels || 0), `${size(kc.bytes || 0)} · newest ${age(kc.newest)}`);
    h += '</div><div class="grid">';
    const pipe = c.pipeline || [];
    const flow = pipe.length ? '<div class="flow">' + pipe.map((p, i) => `<span class="step ${p.own ? 'own' : ''}" title="${esc(p.options || 'no options')}">${esc(p.name)}</span>${i < pipe.length - 1 ? '<span class="arrow">→</span>' : ''}`).join('') + '</div>' : '<div class="empty">quantforge-opt not found</div>';
    h += card('Lowering pipeline · W4A16 GEMM → PTX', flow + `<div class="dim" style="font-size:12px;margin-top:10px">${pipe.length} passes in the order <code>quantforge-opt --quantforge-gpu-pipeline</code> runs them (canonicalize / cse left out). Green: QuantForge passes; grey: upstream MLIR. Hover a step for its options.</div>`, {wide: true, help: 'expanded by the driver itself (--dump-pass-pipeline) with the default options'});
    h += card('Kernels compiled per day', '<div id="c-kday"></div>', {help: kc.dir});
    h += card('E2E tests per file', hbars(Object.entries(e2e).sort((a, b) => b[1] - a[1]).map(([k, v]) => [k, v])), {help: 'test functions per file in test/E2E (each may be parametrized)'});
    h += card('QuantForge passes', table(['pass', 'what it does', 'options'], (c.passes || []).map(p => [`<code>--${esc(p.name)}</code>`, esc(p.doc), p.options.map(o => `<code>${esc(o.name)}</code> <span class="mut">${esc(o.doc)}</span>`).join('<br>')]), {filter: true, maxh: 560}), {wide: true});
    h += card('lit tests', `<ul class="cols">${(c.lit_tests || []).map(t => `<li><code>${esc(t)}</code></li>`).join('')}</ul>`, {wide: true});
    h += '</div>';
    return [h, () => mount('c-kday', el => kernelsPerDay(el, kc))];
}

function pageOptimizer() {
    const o = D.optimizer || {}; const ents = o.entries || [];
    if (o.error && !ents.length) return [`<div class="empty">could not read the plan cache: ${esc(o.error)}</div>`];
    const keys = uniq(ents.map(x => x.key)), gpus = uniq(ents.map(x => x.gpu));
    const key = keys.includes(S.optKey) ? S.optKey : (keys.includes('tile1') ? 'tile1' : keys[0]);
    const gpu = gpus.includes(S.optGpu) ? S.optGpu : gpus[0];
    let h = '<div class="kpis">';
    h += kpi('Decisions', si(ents.length), esc(o.path || ''));
    h += kpi('Updated', age(o.mtime), 'QUANTFORGE_TUNE_CACHE relocates it');
    h += kpi('GPUs', gpus.length, esc(gpus.join(', ')));
    h += kpi('Kept the default', si(ents.filter(x => x.decision === '(default)').length), 'measured; nothing beat the default');
    h += '</div>';
    h += `<div class="bar-ctl">${select('Planner', 'optKey', keys.map(k => [k, `${k} · ${(ents.find(x => x.key === k) || {}).planner}`]), key)}${select('GPU', 'optGpu', gpus, gpu)}</div><div class="grid">`;
    h += card(`Configuration map · ${key}`, '<div id="p-map"></div><div id="p-leg" class="cfg"></div>', {wide: true, help: 'which schedule the planner chose per layer shape (rows) and batch-row bucket (columns); colour = configuration. Hover a cell for the full option string.'});
    h += card('Decisions per planner', hbars(Object.entries(o.by_planner || {}).map(([k, v], i) => [k, v, PAL[i % PAL.length]]), {fmt: v => v.toFixed(0)}));
    h += card('What each planner decides', table(['planner / key', 'decides'], Object.entries(o.explain || {}).map(([k, v]) => [esc(k), esc(v)])));
    h += card('All decisions', table(['planner', 'key', 'GPU', {h: 'rows', n: 1}, {h: 'K', n: 1}, {h: 'N', n: 1}, 'tags', 'decision', {h: 'µs', n: 1}, {h: 'tried', n: 1}],
        ents.slice().sort((a, b) => (a.planner + a.key).localeCompare(b.planner + b.key) || (a.K || 0) - (b.K || 0) || (a.N || 0) - (b.N || 0) || (a.M || 0) - (b.M || 0)).map(x => [esc(x.planner), esc(x.key), esc(String(x.gpu).replace('NVIDIA GeForce ', '')), x.M == null ? '' : x.M, x.K, x.N, `<span class="dim">${esc(x.tags)}</span>`, `<code>${esc(x.decision)}</code>`, x.us ? x.us.toFixed(1) : '', x.tried || '']), {filter: true, maxh: 600}), {wide: true});
    h += '</div>';
    return [h, () => mount('p-map', el => {
        const sel = ents.filter(x => x.key === key && x.gpu === gpu);
        const withM = sel.some(x => x.M != null);
        const shapes = uniq(sel.map(shapeKey)).sort((a, b) => { const [k1, n1] = a.split('×').map(Number), [k2, n2] = b.split('×').map(Number); return k1 - k2 || n1 - n2; });
        const cols = withM ? uniq(sel.map(x => x.M)).sort((a, b) => a - b) : ['plan'];
        const cfgs = uniq(sel.map(x => shortCfg(x.decision))).sort((a, b) => (a === 'default') - (b === 'default') || sel.filter(x => shortCfg(x.decision) === b).length - sel.filter(x => shortCfg(x.decision) === a).length);
        const colOf = c => c === 'default' ? 'var(--chip)' : PAL[cfgs.indexOf(c) % PAL.length];
        const cell = {}; sel.forEach(x => { cell[shapeKey(x) + '|' + (withM ? x.M : 'plan')] = x; });
        heatmap(el, {rows: shapes, cols: cols.map(c => withM ? {label: c + ' rows', v: c} : {label: 'decision', v: c}), minCell: 74,
            val: (i, j) => cell[shapes[i] + '|' + cols[j]] || null, color: x => colOf(shortCfg(x.decision)), text: x => shortCfg(x.decision),
            tip: (i, j, x) => x ? `<div class="t">${esc(shapes[i])} · ${withM ? esc(cols[j]) + ' rows' : ''}</div><div class="mono">${esc(x.decision)}</div>${x.us ? `<div class="r">time<b>${x.us.toFixed(1)} µs</b></div>` : ''}` : ''});
        document.getElementById('p-leg').innerHTML = cfgs.map(c => `<span><i style="background:${colOf(c)}"></i>${esc(c)} <span class="dim">${sel.filter(x => shortCfg(x.decision) === c).length}</span></span>`).join('');
    })];
}

function pageRuntime() {
    const r = D.runtime || {}; if (r.error) return [`<div class="empty">${esc(r.error)}</div>`];
    const ext = r.extensions || [], set = (r.knobs || []).filter(k => k.value != null).length;
    let h = '<div class="kpis">';
    h += kpi('Torch ops', (r.ops || []).length, 'torch.ops.quantforge');
    h += kpi('C++ runtime', ext.some(x => x.current) ? (ext.some(x => x.stale) ? '<span class="b warn">stale</span>' : '<span class="b ok">built</span>') : '<span class="b n">not built</span>', esc(r.torch_tag || ''), ext.some(x => x.stale));
    h += kpi('Kernel packs', (r.packs || []).length, (r.packs || []).length ? '' : 'none installed');
    h += kpi('Environment knobs', (r.knobs || []).length, `${set} set in this shell`);
    h += kpi('Runtime sources', (r.sources || []).length, `${si((r.sources || []).reduce((a, s) => a + s.lines, 0))} lines`);
    h += '</div><div class="grid">';
    h += card('Ops', table(['torch.ops.quantforge schema'], (r.ops || []).map(s => [`<code>${esc(s)}</code>`]), {maxh: 460}));
    h += card('C++ / CUDA runtime builds', table(['build', 'torch', {h: 'size', n: 1}, 'built', 'state'], ext.map(x => [esc(x.name), esc(x.tag), size(x.bytes), age(x.built), x.stale ? '<span class="b warn">older than sources</span>' : x.current ? '<span class="b ok">up to date</span>' : '<span class="b n">other torch</span>']), {empty: 'builds on first use'}) +
        '<div style="height:14px"></div>' + hbars((r.sources || []).map(s => [s.name + ' · ' + age(s.mtime), s.lines]), {fmt: v => v + ' lines'}));
    h += card('Kernel packs', table(['pack', {h: 'kernels', n: 1}, {h: 'plans', n: 1}, 'C++ runtime builds'], (r.packs || []).map(p => [esc(p.path), p.kernels, p.plans, esc(p.ext.join(', ') || 'none')]), {empty: r.packs_error || 'no kernel pack installed (QUANTFORGE_PACK / quantforge-pack install)'}), {wide: true});
    h += card('Environment knobs · QUANTFORGE_*', table(['variable', 'value now', 'read in'], (r.knobs || []).map(k => [`<code>${esc(k.name)}</code>`, k.value != null ? `<b>${esc(k.value)}</b>` : '<span class="dim">unset</span>', k.used_in.map(u => `<code>${esc(u)}</code>`).join('<br>')]), {filter: true, maxh: 600}), {wide: true});
    h += '</div>';
    return [h];
}

function opsData() {
    const ops = (D.profiler || {}).ops || {}; const names = Object.keys(ops).sort();
    const ds = names.includes(S.opsSet) ? S.opsSet : (names.find(n => n.includes('marlin_rtx4050')) || names[0]);
    return [ops, names, ds];
}

function pageKernels() {
    const [ops, names, dsn] = opsData();
    if (!dsn) return ['<div class="empty">no op timings with Marlin under benchmarks/baselines or benchmarks/results</div>'];
    const ds = ops[dsn], rows = ds.rows, variants = uniq(rows.flatMap(r => Object.keys(r.us))).filter(v => v !== 'Marlin');
    const vsel = variants.includes(S.opsVar) ? S.opsVar : (variants.includes('QuantForge') ? 'QuantForge' : variants.includes('pipe') ? 'pipe' : variants[0]);
    const shapes = uniq(rows.map(shapeKey)), shape = shapes.includes(S.opsShape) ? S.opsShape : shapes[0];
    const best = r => Math.max(...variants.filter(v => r.us[v]).map(v => r.us.Marlin / r.us[v]));
    const sp = rows.filter(r => r.us[vsel]).map(r => r.us.Marlin / r.us[vsel]);
    let h = `<div class="bar-ctl">${select('Data set', 'opsSet', names.map(n => [n, `${n} (${ops[n].rows.length})`]), dsn)}${select('Kernel', 'opsVar', variants, vsel)}${select('Shape', 'opsShape', shapes, shape)}</div>`;
    h += '<div class="kpis">';
    h += kpi('Problems', rows.length, `${shapes.length} shapes · ${uniq(rows.map(r => r.M)).length} row counts`);
    h += kpi(`${vsel} vs Marlin (median)`, sp.length ? `<span class="${median(sp) >= 1 ? 'pos' : 'neg'}">${median(sp).toFixed(2)}×</span>` : '—', 'Marlin time / this kernel’s time');
    h += kpi('Faster than Marlin', `${sp.filter(v => v >= 1).length} / ${sp.length}`, vsel);
    h += kpi('Best / worst', sp.length ? `${Math.max(...sp).toFixed(2)}× / ${Math.min(...sp).toFixed(2)}×` : '—', ds.gpu || '');
    h += '</div><div class="grid">';
    h += card('Speedup vs Marlin · every kernel × problem', '<div id="k-heat"></div>', {wide: true, help: 'Marlin time / kernel time (above 1 = faster than Marlin); the framed cell is the best kernel of each problem'});
    h += card(`Throughput · ${shape}`, '<div id="k-tf"></div>', {help: 'TFLOP/s = 2·M·N·K / time, Marlin included'});
    h += card(`Speedup vs Marlin by rows · ${vsel}`, '<div id="k-sp"></div>', {help: 'one line per shape; the dashed line is Marlin'});
    h += card('All timings (µs)', table(['rows', 'K', 'N', ...['Marlin', ...variants].map(v => ({h: v, n: 1})), {h: 'best vs Marlin', n: 1}, 'file'],
        rows.slice().sort((a, b) => a.K - b.K || a.N - b.N || a.M - b.M).map(r => [r.M, r.K, r.N, ...['Marlin', ...variants].map(v => r.us[v] ? r.us[v].toFixed(1) : ''), (() => { const b = best(r); return `<span class="${b >= 1 ? 'pos' : 'neg'}">${b.toFixed(2)}×</span>`; })(), `<span class="dim">${esc(r.src)}</span>`]), {filter: true, maxh: 520}), {wide: true});
    h += '</div>';
    return [h, () => {
        mount('k-heat', el => {
            const probs = rows.slice().sort((a, b) => a.K - b.K || a.N - b.N || a.M - b.M);
            heatmap(el, {rows: variants, cols: probs.map(r => ({label: `${r.M} rows\n${r.K}×${r.N}`})), best: 'col', legend: {lo: .5, hi: 2, label: 'vs Marlin'}, minCell: 64,
                val: (i, j) => probs[j].us[variants[i]] ? probs[j].us.Marlin / probs[j].us[variants[i]] : null, color: v => diverge(v, .5, 2), text: v => v.toFixed(2) + '×',
                tip: (i, j, v) => `<div class="t">${esc(variants[i])} · ${probs[j].M} rows · ${probs[j].K}×${probs[j].N}</div><div class="r">time<b>${probs[j].us[variants[i]].toFixed(1)} µs</b></div><div class="r">Marlin<b>${probs[j].us.Marlin.toFixed(1)} µs</b></div><div class="r">speedup<b>${v.toFixed(3)}×</b></div><div class="dim" style="margin-top:5px">click for every kernel and the command</div>`,
                click: (i, j, ev) => {
                    const r = probs[j], fl = 2 * r.M * r.N * r.K, ks = Object.entries(r.us).sort((a, b) => a[1] - b[1]);
                    popover(ev, `${r.M} rows · ${r.K}×${r.N} <span class="dim" style="font-weight:400">· ${esc(ds.gpu || '')}</span>`,
                        `<table><thead><tr><th>kernel</th><th style="text-align:right">µs</th><th style="text-align:right">TFLOP/s</th><th style="text-align:right">vs Marlin</th></tr></thead><tbody>${ks.map(([k, us]) => `<tr><td>${k === variants[i] ? '<b>' + esc(k) + '</b>' : esc(k)}</td><td class="n">${us.toFixed(1)}</td><td class="n">${(fl / us / 1e6).toFixed(1)}</td><td class="n"><span class="${r.us.Marlin / us >= 1 ? 'pos' : 'neg'}">${(r.us.Marlin / us).toFixed(2)}×</span></td></tr>`).join('')}</tbody></table>`
                        + `<div class="dim" style="margin-bottom:5px">Measure again (cold weights, interleaved with Marlin):</div>` + cmd(`python benchmarks/ops/compare_marlin.py --shape ${r.M}x${r.K}x${r.N}`)
                        + `<div class="dim" style="margin:8px 0 5px">Source: <code>${esc(dsn)}/${esc(r.src)}</code></div>`);
                }});
        });
        mount('k-tf', el => {
            const rs = rows.filter(r => shapeKey(r) === shape), fl = r => 2 * r.M * r.N * r.K;
            lineChart(el, {series: ['Marlin', ...variants].map((v, i) => ({name: v, color: v === 'Marlin' ? MARLIN : PAL[(i - 1) % PAL.length], pts: rs.filter(r => r.us[v]).map(r => [r.M, fl(r) / r.us[v] / 1e6])})),
                logx: true, yMin: 0, height: 250, yfmt: v => v.toFixed(v < 10 ? 1 : 0), tfmt: v => v.toFixed(2) + ' TFLOP/s', txfmt: v => v + ' rows'});
        });
        mount('k-sp', el => {
            const by = {}; rows.forEach(r => { if (r.us[vsel]) (by[shapeKey(r)] = by[shapeKey(r)] || []).push([r.M, r.us.Marlin / r.us[vsel]]); });
            lineChart(el, {series: Object.entries(by).map(([n, pts]) => ({name: n, pts})), logx: true, ref: 1, refLabel: 'Marlin', yMin: 0, height: 250, yfmt: v => v.toFixed(2), tfmt: v => v.toFixed(2) + '×', txfmt: v => v + ' rows'});
        });
    }];
}

function vllmSets() {
    const runs = (D.profiler || {}).vllm || [], by = {};
    runs.forEach(r => { const s = by[r.set] = by[r.set] || {}; const b = s[r.backend] = s[r.backend] || {}; Object.entries(r.points).forEach(([k, v]) => { (b[k] = b[k] || []).push(v); }); });
    return [runs, by];
}
const isMarlin = b => /marlin/i.test(b);

function pageVllm() {
    const [runs, by] = vllmSets(); const sets = Object.keys(by).sort();
    if (!sets.length) return ['<div class="empty">no RESULT lines under benchmarks/results</div>'];
    const withM = sets.filter(s => Object.keys(by[s]).some(isMarlin));
    const set = sets.includes(S.vSet) ? S.vSet : (withM.find(s => /final/.test(s)) || withM[withM.length - 1] || sets[0]);
    const bk = by[set];
    let h = `<div class="bar-ctl">${select('Run set', 'vSet', sets.map(s => [s, `${s} (${Object.keys(by[s]).join(', ')})`]), set)}</div><div class="grid">`;
    h += card('Generated tokens / s', '<div id="v-tok"></div>', {help: 'median over the repeated runs of the set; x = concurrent requests'});
    h += card('Throughput vs Marlin', '<div id="v-rat"></div>', {help: 'backend tokens/s ÷ Marlin tokens/s of the same set; above 1 = faster'});
    h += card('QuantForge vs Marlin · every run set × concurrency', '<div id="v-heat"></div>', {wide: true, help: 'one row per (run set, backend) that has a Marlin run beside it; the framed cell is the best of each column'});
    const reqs = uniq(runs.flatMap(r => Object.keys(r.points).map(Number))).sort((a, b) => a - b);
    h += card('RESULT lines', table(['file', 'backend', ...reqs.map(r => ({h: r + ' req', n: 1}))], runs.map(x => [`<code>${esc(x.file)}</code>`, esc(x.backend), ...reqs.map(r => x.points[r] != null ? Math.round(x.points[r]).toLocaleString() : '')]), {filter: true, maxh: 520}), {wide: true});
    h += '</div>';
    return [h, () => {
        let ci = 0; const ser = Object.entries(bk).map(([b, pts]) => ({name: b, color: isMarlin(b) ? MARLIN : PAL[ci++ % PAL.length], pts: Object.entries(pts).map(([k, v]) => [+k, median(v)])}));
        mount('v-tok', el => lineChart(el, {series: ser, logx: true, yMin: 0, area: ser.length === 1, height: 250, tfmt: v => Math.round(v).toLocaleString() + ' tok/s', txfmt: v => v + ' requests'}));
        mount('v-rat', el => {
            const mk = Object.keys(bk).find(isMarlin); if (!mk) { el.innerHTML = '<div class="empty">no Marlin run in this set</div>'; return; }
            const ref = bk[mk];
            lineChart(el, {series: Object.entries(bk).filter(([b]) => b !== mk).map(([b, pts]) => ({name: b, pts: Object.entries(pts).filter(([k]) => ref[k]).map(([k, v]) => [+k, median(v) / median(ref[k])])})),
                logx: true, ref: 1, refLabel: 'Marlin', yMin: 0, height: 250, yfmt: v => v.toFixed(2), tfmt: v => v.toFixed(3) + '×', txfmt: v => v + ' requests'});
        });
        mount('v-heat', el => {
            const rowsH = []; withM.forEach(s => { const mk = Object.keys(by[s]).find(isMarlin); Object.keys(by[s]).filter(b => b !== mk).forEach(b => rowsH.push({s, b, mk, label: `${s} · ${b}`})); });
            const cols = uniq(rowsH.flatMap(r => Object.keys(by[r.s][r.b]).filter(k => by[r.s][r.mk][k]).map(Number))).sort((a, b) => a - b);
            const val = (i, j) => { const r = rowsH[i], k = cols[j], a = by[r.s][r.b][k], m = by[r.s][r.mk][k]; return a && m ? median(a) / median(m) : null; };
            heatmap(el, {rows: rowsH, cols: cols.map(c => ({label: c + ' req'})), best: 'col', legend: {lo: .5, hi: 2, label: 'vs Marlin'}, val, color: v => diverge(v, .5, 2), text: v => v.toFixed(2) + '×', minCell: 52, cell: 26,
                tip: (i, j, v) => `<div class="t">${esc(rowsH[i].label)} · ${cols[j]} requests</div><div class="r">${esc(rowsH[i].b)}<b>${Math.round(median(by[rowsH[i].s][rowsH[i].b][cols[j]])).toLocaleString()} tok/s</b></div><div class="r">${esc(rowsH[i].mk)}<b>${Math.round(median(by[rowsH[i].s][rowsH[i].mk][cols[j]])).toLocaleString()} tok/s</b></div><div class="r">ratio<b>${v.toFixed(3)}×</b></div>`});
        });
    }];
}

function pageResults() {
    const p = D.profiler || {}, dirs = p.result_dirs || [];
    let h = '<div class="grid">';
    h += card('Files per result set', hbars(dirs.map((d, i) => [d.name, d.files, /3090/.test(d.name) ? PAL[1] : PAL[0]]), {fmt: v => v + ' files'}), {help: 'benchmarks/results: green RTX 4050, violet RTX 3090'});
    h += card('Result sets', table(['set', 'GPU', {h: 'files', n: 1}, {h: 'size', n: 1}, 'newest'], dirs.map(d => [`<code>${esc(d.name)}</code>`, esc(d.gpu), d.files, size(d.bytes), age(d.newest)])));
    h += card('How these numbers are made', `<div class="mut" style="font-size:13px;line-height:1.7">Op level: <code>benchmarks/ops/compare_marlin.py</code>, <code>bir_vs_marlin.py</code> (cold and warm weights, first timing discarded, sides interleaved). Serving: <code>benchmarks/vllm/vllm_batch_sweep.py</code> (RESULT lines). Profiles: nsys with <code>--cuda-graph-trace=node</code>; ncu with <code>--cache-control none</code> for weights kept in L2. See benchmarks/README.md.</div>`, {wide: true, expand: false});
    h += '</div>';
    return [h];
}

const SEV = {high: ['HIGH', 'var(--bad)'], medium: ['MEDIUM', 'var(--warn)'], low: ['LOW', 'var(--acc2)'], info: ['INFO', 'var(--acc)']};
const DIS = new Set(JSON.parse(localStorage.getItem('qf-dismissed') || '[]'));
window.QFopen = null;
window.QFdismiss = (id, ev) => { ev.stopPropagation(); DIS.has(id) ? DIS.delete(id) : DIS.add(id); localStorage.setItem('qf-dismissed', JSON.stringify([...DIS])); shellCount(); draw(); };

// headline numbers: the best and worst place against Marlin, per GPU, from the data (kernel level and serving)
function headlines() {
    const out = [], prof = D.profiler || {};
    const byGpu = {};
    Object.entries(prof.ops || {}).forEach(([n, ds]) => { const g = ds.gpu || '?'; if (!byGpu[g] || n.startsWith('baselines/')) byGpu[g] = [n, ds]; });
    Object.entries(byGpu).forEach(([g, [n, ds]]) => {
        let best = null;
        ds.rows.forEach(r => Object.entries(r.us).forEach(([v, us]) => { if (v === 'Marlin' || /cublas|gemlite|bitsandbytes/i.test(v)) return; const x = r.us.Marlin / us; if (!best || x > best.x) best = {x, v, r}; }));
        if (best) out.push({v: best.x, l: `best kernel vs Marlin · ${g}`, s: `${best.v} · ${best.r.M} rows · ${best.r.K}×${best.r.N}`, go: 'kernels', set: n});
    });
    const [runs, by] = vllmSets();
    const gs = {};
    Object.entries(by).forEach(([s, bk]) => {
        const mk = Object.keys(bk).find(isMarlin); if (!mk) return; const g = /3090/.test(s) ? 'RTX 3090' : /4050/.test(s) ? 'RTX 4050' : '?';
        Object.entries(bk).forEach(([b, pts]) => { if (b === mk) return; Object.entries(pts).forEach(([k, v]) => { if (!bk[mk][k]) return; const x = median(v) / median(bk[mk][k]); if (!gs[g] || x > gs[g].x) gs[g] = {x, b, k, s}; }); });
    });
    Object.entries(gs).forEach(([g, e]) => out.push({v: e.x, l: `best serving vs Marlin · ${g}`, s: `${e.b} · ${e.k} requests · ${e.s}`, go: 'vllm', vset: e.s}));
    if (!out.length) return '';
    return '<div class="heads">' + out.map(o => `<div class="head" onclick="${o.set ? `QFset({dataset:{k:'opsSet'},value:'${esc(o.set)}'});` : ''}${o.vset ? `QFset({dataset:{k:'vSet'},value:'${esc(o.vset)}'});` : ''}location.hash='${o.go}'"><div class="v ${o.v >= 1 ? 'pos' : 'neg'}">${o.v >= 1 ? '+' + ((o.v - 1) * 100).toFixed(0) + '%' : o.v.toFixed(2) + '×'}</div><div class="l">${esc(o.l)}</div><div class="s">${esc(o.s)}</div></div>`).join('') + '</div>';
}

function pageInsights() {
    const all = D.recommendations || [];
    if (!all.length) return ['<div class="empty">nothing to act on: no finding in the collected data</div>'];
    const f = S.recSev || 'open', areas = uniq(all.map(r => r.area));
    const open = all.filter(r => !DIS.has(r.id));
    const pick = f === 'open' ? open : f === 'dismissed' ? all.filter(r => DIS.has(r.id)) : f.startsWith('a:') ? open.filter(r => r.area === f.slice(2)) : open.filter(r => r.severity === f);
    const tb = (k, l, n) => `<button class="${f === k ? 'on' : ''}" onclick="QFset({dataset:{k:'recSev'},value:'${esc(k)}'})">${esc(l)}<b>${n}</b></button>`;
    let h = '<div class="tabs">' + tb('open', 'Open', open.length) + ['high', 'medium', 'low', 'info'].filter(s => open.some(r => r.severity === s)).map(s => tb(s, SEV[s][0][0] + SEV[s][0].slice(1).toLowerCase(), open.filter(r => r.severity === s).length)).join('')
        + areas.map(a => tb('a:' + a, a, open.filter(r => r.area === a).length)).join('') + (DIS.size ? tb('dismissed', 'Dismissed', all.filter(r => DIS.has(r.id)).length) : '') + '</div>';
    h += `<div class="mut" style="font-size:12.5px;margin:-4px 0 14px">${pick.length} of ${all.length} · ranked by severity · built from this machine's data when the page was made (Refresh rebuilds them)</div>`;
    h += pick.map((r, i) => `<div class="rec${QFopen === r.id || (!QFopen && i === 0) ? ' open' : ''}${DIS.has(r.id) ? ' dis' : ''}" style="--sev:${SEV[r.severity][1]}" id="rec-${esc(r.id)}">
<div class="rh" onclick="this.parentNode.classList.toggle('open')"><span class="sev">${SEV[r.severity][0]}</span><h4>${esc(r.title)}</h4>${r.estimate ? `<span class="est" title="estimate">${esc(r.estimate)}</span>` : ''}<span class="area">${esc(r.area)}</span>${ic('car', 'q')}</div>
<div class="rb"><p class="why">${esc(r.why)}</p>${r.evidence.length ? `<div class="dim" style="font-size:11.5px;font-weight:600;letter-spacing:.4px;margin-bottom:4px">EVIDENCE</div><ul>${r.evidence.map(e => `<li><code>${esc(e)}</code></li>`).join('')}</ul>` : ''}
${r.action ? `<div class="dim" style="font-size:11.5px;font-weight:600;letter-spacing:.4px;margin-bottom:4px">CHANGE</div>${cmd(r.action)}` : ''}
<div class="acts">${r.page ? `<button class="btn" onclick="location.hash='${esc(r.page)}'">${ic(PAGEICON[r.page] || 'profiler')}Open ${esc((PAGES[r.page] || [r.page])[0])}</button>` : ''}<button class="btn" onclick="QFdismiss('${esc(r.id)}',event)">${DIS.has(r.id) ? 'Restore' : 'Dismiss'}</button></div></div></div>`).join('') || '<div class="empty">none in this view</div>';
    return [h, () => { if (QFopen) { const e = document.getElementById('rec-' + QFopen); if (e) e.scrollIntoView({block: 'center'}); QFopen = null; } }];
}
const PAGEICON = {overview: 'overview', compiler: 'compiler', optimizer: 'optimizer', runtime: 'runtime', kernels: 'profiler', vllm: 'profiler', results: 'profiler', insights: 'bulb'};

const PAGES = {overview: ['Overview', pageOverview], insights: ['Insights', pageInsights], compiler: ['Compiler', pageCompiler], optimizer: ['Optimizer', pageOptimizer], runtime: ['Runtime', pageRuntime],
    kernels: ['Profiler · Kernels vs Marlin', pageKernels], vllm: ['Profiler · vLLM serving', pageVllm], results: ['Profiler · Result sets', pageResults]};

// ------------------------------------------------------------------ shell
function theme(t) {
    localStorage.setItem('qf-theme', t);
    const dark = t === 'dark' || (t === 'system' && matchMedia('(prefers-color-scheme: dark)').matches);
    document.documentElement.dataset.theme = dark ? 'dark' : 'light';
    document.querySelectorAll('.seg button').forEach(b => b.classList.toggle('on', b.dataset.t === t));
}
window.QFtheme = theme;
function shell() {
    const env = D.environment || {}, g = (env.gpus || [])[0] || {};
    const ni = (id, icon, label) => `<div class="ni" data-p="${id}" onclick="location.hash='${id}'">${ic(icon)}<span>${esc(label)}</span></div>`;
    app.innerHTML = `<aside><div class="brand">${ic('logo')}<span>QuantForge</span></div>
<div class="ctx"><b>${esc(g.name || 'no GPU visible')}</b>${esc(env.quantforge ? 'v' + env.quantforge : '')}${g.cc ? ' · sm_' + esc(String(g.cc).replace('.', '')) : ''}</div>
<nav>${ni('overview', 'overview', 'Overview')}${ni('insights', 'bulb', 'Insights')}${ni('compiler', 'compiler', 'Compiler')}${ni('optimizer', 'optimizer', 'Optimizer')}${ni('runtime', 'runtime', 'Runtime')}
<div class="grp open"><div class="ni" onclick="this.parentNode.classList.toggle('open')">${ic('profiler')}<span>Profiler</span>${ic('car', 'car')}</div>
<div class="sub">${['kernels', 'vllm', 'results'].map(k => `<div class="ni" data-p="${k}" onclick="location.hash='${k}'"><span>${esc({kernels: 'Kernels vs Marlin', vllm: 'vLLM serving', results: 'Result sets'}[k])}</span></div>`).join('')}</div></div></nav>
<div class="foot"><div class="seg">${[['system', 'sys'], ['light', 'sun'], ['dark', 'moon']].map(([t, i]) => `<button data-t="${t}" title="${t}" onclick="QFtheme('${t}')">${ic(i)}</button>`).join('')}</div>
<div class="built">Built ${esc(app.dataset.built)}<br><code>quantforge-dashboard</code></div></div></aside>
<main><div class="top"><h1 id="ttl"></h1><span class="sp"></span><span class="live${LIVE ? ' on' : ''}"><span class="dot"></span>${LIVE ? 'live' : 'static file'}</span>
<button class="btn" onclick="QFrefresh(this)">${ic('ref')}Refresh</button></div><div class="page" id="pg"></div></main>`;
    theme(localStorage.getItem('qf-theme') || 'dark');
    shellCount();
}
function shellCount() {
    const n = (D.recommendations || []).filter(r => !DIS.has(r.id) && (r.severity === 'high' || r.severity === 'medium')).length;
    const it = document.querySelector('nav .ni[data-p=insights]'); if (!it) return;
    let c = it.querySelector('.cnt'); if (!c) { c = document.createElement('b'); c.className = 'cnt'; it.appendChild(c); }
    c.textContent = n; c.style.display = n ? '' : 'none'; c.title = n + ' high / medium';
}
function draw() {
    const id = PAGES[location.hash.slice(1)] ? location.hash.slice(1) : 'overview';
    document.querySelectorAll('nav .ni[data-p]').forEach(n => n.classList.toggle('on', n.dataset.p === id));
    document.getElementById('ttl').textContent = PAGES[id][0];
    charts = []; hideTip();
    const [html, after] = PAGES[id][1]();
    document.getElementById('pg').innerHTML = html;
    if (after) after();
}
window.QFrefresh = async b => {
    if (!LIVE) { location.reload(); return; }
    b.disabled = true; try { D = await (await fetch('/api/data', {cache: 'no-store'})).json(); app.dataset.built = new Date().toTimeString().slice(0, 8); shellCount(); draw(); } finally { b.disabled = false; }
};
shell(); draw();
addEventListener('hashchange', draw);
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (localStorage.getItem('qf-theme') === 'system') theme('system'); });
if (LIVE) fetch('/api/gpu/history', {cache: 'no-store'}).then(r => r.json()).then(h => {
    const seen = new Set(HIST.map(x => x.t)); h.forEach(x => { if (x && x.length && !seen.has(x[0].t)) HIST.push(x[0]); });
    HIST.sort((a, b) => a.t - b.t); while (HIST.length > 900) HIST.shift(); if (!location.hash || location.hash === '#overview') draw(); }).catch(() => {});
if (LIVE) setInterval(async () => {
    try { pushGpu(await (await fetch('/api/gpu', {cache: 'no-store'})).json()); } catch (e) { return; }
    if (!location.hash || location.hash === '#overview') charts.filter(c => /^g-/.test(c.el.id) && document.body.contains(c.el)).forEach(c => c.f());
}, 2000);
})();
"""
