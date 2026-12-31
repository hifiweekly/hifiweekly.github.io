#!/usr/bin/env node
/* Cross-links between the classical 2-CD mini-sites.
 *
 * Reads each <site>/albums.js and writes:
 *   cross_data.js   — window.CROSS: site list + per album [id, thumb file, title, composers, year, works]
 *                     where works = [[key, label], ...]; key = "<composer>|<catalogue>" e.g. "beethoven|op67"
 *   cross_search.js — window.CROSS_S: per site, the same lowercase search text each page builds itself
 *                     (loaded lazily by cross.js on the first search, so match counts agree with the target site)
 *
 * Re-run after any albums.js changes:  node classical/build_cross.js
 */
const fs = require('fs'), path = require('path');
const HERE = __dirname;
const ALL_SITES = [
  // grouped by record label (A–Z), then by series name; my own collection last
  { k: 'bbcl', dir: 'bbc_legends_series', name: 'BBC Legends' },
  { k: 'legends', dir: 'decca_legends_series', name: 'Decca Legends' },
  { k: 'decca', dir: 'double_decca_series', name: 'Double Decca' },
  { k: 'dg', dir: 'dg_double_duo_series', name: 'DG Double & Duo' },
  { k: 'galleria', dir: 'dg_galleria_series', name: 'DG Galleria' },
  { k: 'originals', dir: 'dg_originals_series', name: 'DG The Originals' },
  { k: 'forte', dir: 'double_forte_series', name: 'EMI Double Forte' },
  { k: 'gemini', dir: 'emi_gemini_series', name: 'EMI Gemini' },
  { k: 'ultima', dir: 'erato_ultima_series', name: 'Erato Ultima' },
  { k: 'dyad', dir: 'hyperion_dyad_series', name: 'Hyperion Dyad' },
  { k: 'p50', dir: 'philips_greatest_50', name: 'Philips 50 Great Recordings' },
  { k: 'philips', dir: 'philips_duo_series', name: 'Philips Duo' },
  { k: 'rca100', dir: 'rca_red_seal_top100_series', name: 'RCA Red Seal Top100' },
  { k: 'newspaper', dir: 'sony_newspaper_series', name: 'CBS Great Performances' },
  { k: 'masters', dir: 'sony_masters_series', name: 'Sony Classical Masters' },
  { k: 'sony', dir: 'sony_sb2k_series', name: 'Sony SB2K & SB3K' },
  { k: 'virtuoso', dir: 'dgg_virtuoso_series', name: 'DG & Decca Virtuoso' },
  { k: 'eloq', dir: 'eloquence_series', name: 'Eloquence' },
  { k: 'trio', dir: 'universal_trio_series', name: 'Universal Trio' },
  { k: 'veritas', dir: 'virgin_veritas_x2_series', name: 'Virgin Veritas x2' },
  { k: 'mine', dir: 'personal_collection', name: 'My CD Collection' },
];
// skip series whose albums.js is not built yet
const SITES = ALL_SITES.filter(s => fs.existsSync(path.join(HERE, s.dir, 'albums.js')));

const nf = s => String(s).normalize('NFD').replace(/[̀-ͯ]/g, '');
const load = dir => {
  const src = fs.readFileSync(path.join(HERE, dir, 'albums.js'), 'utf8');
  return JSON.parse(src.slice(src.indexOf('['), src.lastIndexOf(']') + 1));
};

// ---- composer keys: surname, plus initials when the surname is shared by several composers (Bach, Strauss, …)
const PARTICLES = new Set(['da', 'de', 'di', 'del', 'della', 'van', 'von', 'der', 'le', 'la', 'du', 'des']);
const SUFFIX = /^(i|ii|iii|jr|sr)$/i;
function nameParts(name) {
  const t = nf(name.replace(/\s*\(.*\)$/, '')).replace(/\./g, '. ').split(/\s+/).filter(Boolean);
  let last = t.pop(), sfx = '';
  if (SUFFIX.test(last.replace('.', '')) && t.length) { sfx = ' ' + last.toLowerCase(); last = t.pop(); }
  const initials = t.filter(w => !PARTICLES.has(w.toLowerCase())).map(w => w[0].toLowerCase()).join('');
  return { last: last.toLowerCase() + sfx, initials };
}
const albumsBySite = SITES.map(s => load(s.dir));
// Penguin Guide Rosette ids per site (rosettes.js), so the shared search text matches each page's own
const rosettesBySite = SITES.map(s => {
  const f = path.join(HERE, s.dir, 'rosettes.js');
  if (!fs.existsSync(f)) return {};
  const t = fs.readFileSync(f, 'utf8');
  return JSON.parse(t.slice(t.indexOf('{'), t.lastIndexOf('}') + 1));
});
// Penguin Guide 1000 Finest ids per site (penguin1000.js, from ../penguin1000.py)
const penguin1000BySite = SITES.map(s => {
  const f = path.join(HERE, s.dir, 'penguin1000.js');
  if (!fs.existsSync(f)) return {};
  const t = fs.readFileSync(f, 'utf8');
  return JSON.parse(t.slice(t.indexOf('{'), t.lastIndexOf('}') + 1));
});
// Diapason d'Or ids per site (diapason.js, from ../diapason.py)
const diapasonBySite = SITES.map(s => {
  const f = path.join(HERE, s.dir, 'diapason.js');
  if (!fs.existsSync(f)) return {};
  const t = fs.readFileSync(f, 'utf8');
  return JSON.parse(t.slice(t.indexOf('{'), t.lastIndexOf('}') + 1));
});
// Wiener Philharmoniker 175th Anniversary Edition ids per site (wph175.js, from ../wph175.py)
const wph175BySite = SITES.map(s => {
  const f = path.join(HERE, s.dir, 'wph175.js');
  if (!fs.existsSync(f)) return {};
  const t = fs.readFileSync(f, 'utf8');
  return JSON.parse(t.slice(t.indexOf('{'), t.lastIndexOf('}') + 1));
});
// Esoteric SACD ids per site (esoteric.js, from ../esoteric.py)
const esotericBySite = SITES.map(s => {
  const f = path.join(HERE, s.dir, 'esoteric.js');
  if (!fs.existsSync(f)) return {};
  const t = fs.readFileSync(f, 'utf8');
  return JSON.parse(t.slice(t.indexOf('{'), t.lastIndexOf('}') + 1));
});
// Gramophone Award ids per site (gramophones.js)
const gramophonesBySite = SITES.map(s => {
  const f = path.join(HERE, s.dir, 'gramophones.js');
  if (!fs.existsSync(f)) return {};
  const t = fs.readFileSync(f, 'utf8');
  return JSON.parse(t.slice(t.indexOf('{'), t.lastIndexOf('}') + 1));
});
// Grammy Award ids per site (grammys.js), same idea
const grammysBySite = SITES.map(s => {
  const f = path.join(HERE, s.dir, 'grammys.js');
  if (!fs.existsSync(f)) return {};
  const t = fs.readFileSync(f, 'utf8');
  return JSON.parse(t.slice(t.indexOf('{'), t.lastIndexOf('}') + 1));
});
// streaming ids per site (streaming.js): albums playable on a service get a token like "⟨apple⟩" in their search text
const streamingBySite = SITES.map(s => {
  const f = path.join(HERE, s.dir, 'streaming.js');
  if (!fs.existsSync(f)) return {};
  const t = fs.readFileSync(f, 'utf8');
  return JSON.parse(t.slice(t.indexOf('{'), t.lastIndexOf('}') + 1));
});
const svcTokens = (st, a) => Object.keys(st[a.id] || {}).filter(k => ['spotify', 'apple', 'ytm', 'amazon'].includes(k)).map(k => '⟨' + k + '⟩');
const initialsBySurname = new Map();
for (const A of albumsBySite) for (const a of A) for (const c of a.composers) {
  const { last, initials } = nameParts(c);
  if (!initialsBySurname.has(last)) initialsBySurname.set(last, new Set());
  initialsBySurname.get(last).add(initials);
}
const composerKey = name => {
  const { last, initials } = nameParts(name);
  return initialsBySurname.get(last).size > 1 ? `${initials} ${last}` : last;
};
const surname = name => nameParts(name).last.split(' ')[0];

// ---- catalogue designations
// [type, regex (group 1 = number, or group 1+2 for Hob), display, composers it is restricted to (surname) or null]
const NUMS = String.raw`(\d+)((?:\s*(?:[-–,&]|and)\s*\d+)*)`;
const CATS = [
  ['op', new RegExp(String.raw`\b(?:op(?:us)?)\.?\s*` + NUMS, 'gi'), n => `Op. ${n}`, null],
  ['bwv', new RegExp(String.raw`\bBWV\.?\s*` + NUMS, 'gi'), n => `BWV ${n}`, ['bach']],
  ['k', new RegExp(String.raw`\b(?:KV|Kv|Kk|K)\.?\s*` + NUMS, 'g'), n => `K. ${n}`, ['mozart', 'scarlatti']],
  ['hob', /\bHob\.?\s*([IVXL]+[a-z]?)\s*[:/.]\s*(\d+)/gi, n => `Hob. ${n}`, ['haydn']],
  ['d', new RegExp(String.raw`\bD\.?\s*` + NUMS, 'g'), n => `D. ${n}`, ['schubert']],
  ['rv', new RegExp(String.raw`\bRV\.?\s*` + NUMS, 'gi'), n => `RV ${n}`, ['vivaldi']],
  ['hwv', new RegExp(String.raw`\bHWV\.?\s*` + NUMS, 'gi'), n => `HWV ${n}`, ['handel']],
  ['woo', new RegExp(String.raw`\bWoO\.?\s*` + NUMS, 'gi'), n => `WoO ${n}`, null],
  ['sz', new RegExp(String.raw`\bSz\.?\s*` + NUMS, 'g'), n => `Sz. ${n}`, ['bartok']],
  ['bb', new RegExp(String.raw`\bBB\.?\s*` + NUMS, 'g'), n => `BB ${n}`, ['bartok']],
  ['trv', new RegExp(String.raw`\bTrV\.?\s*` + NUMS, 'gi'), n => `TrV ${n}`, ['strauss']],
  ['fs', new RegExp(String.raw`\bFS\.?\s*` + NUMS, 'g'), n => `FS ${n}`, ['nielsen']],
  ['wq', new RegExp(String.raw`\bWq\.?\s*` + NUMS, 'gi'), n => `Wq. ${n}`, ['bach']],
  ['z', new RegExp(String.raw`\bZ\.?\s*` + NUMS, 'g'), n => `Z. ${n}`, ['purcell']],
  ['s', new RegExp(String.raw`\bS\.?\s*` + NUMS, 'g'), n => `S. ${n}`, ['liszt']],
  ['l', new RegExp(String.raw`\bL\.?\s*` + NUMS, 'g'), n => `L. ${n}`, ['scarlatti']],
];
const SYM = /\b(?:symphony|symphonie|sinfonie|sinfonia|symfonie)\s*(?:no|nr|n°|nº|n)\.?\s*(\d+)/gi;

// "1046-1051" -> 1046..1051 (short spans only); "1, 2 & 3" -> 1, 2, 3
function expand(first, rest) {
  const out = [+first];
  if (!rest) return out;
  let prev = +first;
  for (const m of rest.matchAll(/([-–]|,|&|and)\s*(\d+)/g)) {
    const n = +m[2];
    if (m[1] === '-' || m[1] === '–') { if (n > prev && n - prev <= 30) for (let i = prev + 1; i <= n; i++) out.push(i); }
    else out.push(n);
    prev = n;
  }
  return out;
}

// catalogue entries in one work title: [{type, num, label}]
function catalogues(title, surnames) {
  const t = nf(title), out = [];
  for (const [type, re, label, only] of CATS) {
    if (only && surnames && !surnames.some(s => only.includes(s))) continue;
    for (const m of t.matchAll(re)) {
      if (type === 'hob') { const n = `${m[1].toUpperCase()}:${m[2]}`; out.push({ type, num: n, label: label(n), only }); continue; }
      for (const n of expand(m[1], m[2])) out.push({ type, num: String(n), label: label(n), only });
    }
  }
  for (const m of t.matchAll(SYM)) out.push({ type: 'sym', num: m[1], label: `Symphony No. ${m[1]}`, only: null });
  return out;
}

// which album composer a work belongs to
function attribute(title, composers) {
  if (!composers.length) return null;
  const m = nf(title).match(/^([^:]{2,40}):\s/);
  if (m) {
    const pre = m[1].toLowerCase().replace(/\(.*?\)/g, ' ');
    const hit = composers.filter(c => new RegExp(`\\b${surname(c)}\\b`).test(pre));
    if (hit.length === 1) return hit[0];
    if (hit.length > 1) {   // "J.S. Bach:" with several Bachs: compare initials
      const ini = pre.replace(/[^a-z ]/g, ' ').split(/\s+/).filter(w => w.length === 1).join('');
      return hit.find(c => nameParts(c).initials === ini) || null;
    }
  }
  if (composers.length === 1) return composers[0];
  // several composers, no prefix: a composer-specific catalogue (BWV, K., D., …) settles it
  const cats = catalogues(title, null).filter(c => c.only);
  for (const c of cats) {
    const hit = composers.filter(x => c.only.includes(surname(x)));
    if (hit.length === 1) return hit[0];
  }
  return null;
}

function works(a) {
  const seen = new Map();
  for (const d of a.tracks || []) for (const it of d.items || []) {
    if (!it.title) continue;
    const comp = attribute(it.title, a.composers);
    if (!comp) continue;
    for (const c of catalogues(it.title, [surname(comp)])) {
      const key = `${composerKey(comp)}|${c.type}${c.num.toLowerCase()}`;
      if (!seen.has(key)) seen.set(key, c.label);
    }
  }
  return [...seen];
}

// the exact search text each page builds (see the "_s" line in series.js and personal_collection/index.html)
const blob = (site, a, ro = {}, gr = {}, gm = {}, st = {}, p1 = {}, di = {}, wp = {}, es = {}) => [a.id, ro[a.id] ? 'rosette penguin guide' : '', gr[a.id] ? 'grammy award' : '', gm[a.id] ? 'gramophone award' : '', p1[a.id] ? 'penguin 1000 finest' : '', di[a.id] ? 'diapason d\'or d\u2019or golden tuning fork' : '', wp[a.id] ? 'wiener philharmoniker 175 175th anniversary edition vienna philharmonic' : '', es[a.id] ? 'esoteric sacd super audio cd' : '', a.title, a.composers, a.performers, a.instruments, a.genre, a.year, a.desc,
  site === 'philips' ? (a.pg ? 'PG ' + a.pg + ' PG' + a.pg : '') : a.catalog, a.tracktext, a.credits, a.ocr, svcTokens(st, a)]
  .flat().map(x => x == null ? '' : x).join(' ').toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '');

const data = { sites: [], albums: {} }, search = {};

// albums in my own collection, per series: owned[dir][series id] = [[collection id, shelf name], ...]
// (from the "series" link on each personal_collection album; shown as the green "My collection" marks)
const owned = {};
{
  const mi = SITES.findIndex(s => s.k === 'mine');
  if (mi >= 0) for (const a of albumsBySite[mi]) {
    const se = a.series;
    if (!se || !se.dir || !se.id) continue;
    const si = SITES.findIndex(s => s.dir === se.dir);
    if (si < 0 || !albumsBySite[si].some(x => x.id === se.id)) { console.warn(`series link not found: ${a.id} -> ${se.dir} ${se.id}`); continue; }
    const od = owned[se.dir] = owned[se.dir] || {};
    (od[se.id] = od[se.id] || []).push([a.id, a.shelfName || '']);
  }
  // series albums whose recordings I own complete on another release, hand-checked: { dir: { series id: [[collection id, which discs], ...] } }
  const same = JSON.parse(fs.readFileSync(path.join(HERE, 'same_recordings.json'), 'utf8'));
  if (mi >= 0) for (const [dir, m] of Object.entries(same)) for (const [id, copies] of Object.entries(m)) {
    const si = SITES.findIndex(s => s.dir === dir);
    if (si < 0 || !albumsBySite[si].some(x => x.id === id)) { console.warn(`same_recordings.json: no ${dir} ${id}`); continue; }
    for (const [cid, discs] of copies) {
      const a = albumsBySite[mi].find(x => x.id === cid);
      if (!a) { console.warn(`same_recordings.json: not in my collection: ${cid}`); continue; }
      const od = owned[dir] = owned[dir] || {}, l = od[id] = od[id] || [];
      if (!l.some(x => x[0] === cid)) l.push([cid, discs || a.shelfName || '', 1]);   // 1 = same recordings on another release
    }
  }
}

let nWorks = 0;
SITES.forEach((s, i) => {
  const A = albumsBySite[i].slice().sort((x, y) => x.id.localeCompare(y.id));
  data.sites.push({ ...s, n: A.length });
  data.albums[s.k] = A.map(a => {
    const w = works(a); nWorks += w.length;
    return [a.id, a.file || a.id, a.title, a.composers, a.year || null, w];
  });
  const mine = a => s.k === 'mine' || (owned[s.dir] || {})[a.id] ? ' ⟨owned⟩' : '';   // the "owned" search term
  search[s.k] = A.map(a => blob(s.k, a, rosettesBySite[i], grammysBySite[i], gramophonesBySite[i], streamingBySite[i], penguin1000BySite[i], diapasonBySite[i], wph175BySite[i], esotericBySite[i]) + mine(a));
});

// keep only works that occur on at least two sites (the rest can never produce a cross-link)
const sitesOf = new Map();
for (const s of data.sites) for (const al of data.albums[s.k]) for (const [key] of al[5]) {
  if (!sitesOf.has(key)) sitesOf.set(key, new Set());
  sitesOf.get(key).add(s.k);
}
let kept = 0;
for (const s of data.sites) for (const al of data.albums[s.k]) { al[5] = al[5].filter(([key]) => sitesOf.get(key).size > 1); kept += al[5].length; }

data.owned = owned;

const hdr = '// generated by classical/build_cross.js — do not edit\n';
fs.writeFileSync(path.join(HERE, 'cross_data.js'), hdr + 'window.CROSS = ' + JSON.stringify(data) + ';\n');
fs.writeFileSync(path.join(HERE, 'cross_search.js'), hdr + 'window.CROSS_S = ' + JSON.stringify(search) + ';\n');
console.log(`works with catalogue numbers: ${nWorks}; shared across sites: ${kept}`);
for (const f of ['cross_data.js', 'cross_search.js']) console.log(f, fs.statSync(path.join(HERE, f)).size, 'bytes');
