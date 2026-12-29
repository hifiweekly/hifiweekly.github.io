/* Cross-links between the classical mini-sites (data: cross_data.js, built by build_cross.js).
 * Cross.summary(q)  — fills #xsites in the sidebar: the other series, with match counts for the current search.
 * Cross.owns(id)    — is this page's album in my own collection (for the "owned" search term)?
 * Cross.related(id) — HTML for the album popup: albums in the other series sharing a work (same composer + catalogue no.).
 */
(() => {
  const C = window.CROSS;
  if (!C) return;
  const here = C.sites.find(s => decodeURIComponent(location.pathname).includes('/' + s.dir + '/'));
  const others = C.sites.filter(s => s !== here);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const norm = s => s.toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '').trim();
  const lastName = n => { const p = n.replace(/\s*\(.*\)$/, '').split(' '); return p[p.length - 1]; };
  // "youtube" / "apple" / "amazon" / "spotify" mean "playable there", "owned" / "my collection" mean "in my own collection" (tokens added by build_cross.js)
  const SVC_TERM = { youtube: '⟨ytm⟩', ytm: '⟨ytm⟩', apple: '⟨apple⟩', amazon: '⟨amazon⟩', spotify: '⟨spotify⟩', owned: '⟨owned⟩', mycollection: '⟨owned⟩' };
  const termsOf = q => { const n = norm(q).replace(/\b(?:in )?my (?:cd )?collection\b/g, 'owned'); return n ? n.split(/\s+/).map(t => SVC_TERM[t] || t) : []; };
  // is this page's album in my own collection?
  const ownedHere = (here && (C.owned || {})[here.dir]) || {};
  const owns = id => !!here && (here.k === 'mine' || !!ownedHere[id]);
  const link = (s, hash) => `../${s.dir}/index.html${hash ? '#' + hash : ''}`;
  const thumb = (s, a) => `../${s.dir}/thumbs/${a[1]}_front.jpg`;

  // work key -> [[site key, album index]]
  const pos = {}, idx = new Map();
  for (const s of C.sites) {
    pos[s.k] = new Map(C.albums[s.k].map((a, i) => [a[0], i]));
    C.albums[s.k].forEach((a, i) => { for (const [key] of a[5]) { if (!idx.has(key)) idx.set(key, []); idx.get(key).push([s.k, i]); } });
  }
  const site = k => C.sites.find(s => s.k === k);

  function related(id) {
    if (!here) return '';
    const i = pos[here.k].get(id);
    if (i == null) return '';
    const mine = C.albums[here.k][i], multi = mine[3].length > 1;
    const hits = new Map();
    for (const [key, label] of mine[5]) {
      const lab = multi ? `${key.split('|')[0].split(' ').pop().replace(/^./, c => c.toUpperCase())} ${label}` : label;
      for (const [k, j] of idx.get(key) || []) {
        if (k === here.k) continue;
        const h = hits.get(k + j) || { s: site(k), a: C.albums[k][j], w: [] };
        if (!h.w.includes(lab)) h.w.push(lab);
        hits.set(k + j, h);
      }
    }
    if (!hits.size) return '';
    const list = [...hits.values()].sort((x, y) => y.w.length - x.w.length || C.sites.indexOf(x.s) - C.sites.indexOf(y.s) || x.a[0].localeCompare(y.a[0]));
    return `<div class="xrel"><h6>Same works in other series <small>${list.length}</small></h6><div class="xrel-list">${list.map(({ s, a, w }) =>
      `<a class="xrel-c" href="${link(s, 'a=' + encodeURIComponent(a[0]))}" title="${esc(s.name)} ${esc(a[0])}${a[4] ? ' (' + a[4] + ')' : ''}&#10;${esc(a[2])}${a[3].length ? ' — ' + esc(a[3].map(lastName).join(', ')) : ''}&#10;Shared: ${esc(w.join(', '))}">
        <img loading="lazy" src="${thumb(s, a)}" onerror="this.style.visibility='hidden'" alt="">
        <span class="xrel-t"><span class="xl">${esc(s.name)}</span><span class="xn">${esc(a[0])}</span><span class="xw">${esc(w.slice(0, 3).join(' · '))}${w.length > 3 ? ` +${w.length - 3}` : ''}</span></span></a>`).join('')}</div></div>`;
  }

  // full search text of every site, loaded on first use (≈1.5 MB, shared cache across the four sites)
  let lastQ = '', loading = false;
  function loadSearch() {
    if (window.CROSS_S || loading) return;
    loading = true;
    const sc = document.createElement('script');
    sc.src = '../cross_search.js';
    sc.onload = () => summary(lastQ);
    document.head.appendChild(sc);
  }
  document.addEventListener('focusin', e => { if (e.target.matches && e.target.matches('input.q')) loadSearch(); });

  function summary(q) {
    lastQ = q || '';
    const el = document.getElementById('xsites');
    if (!el) return;
    const terms = termsOf(lastQ);
    if (terms.length) loadSearch();
    const ready = !!window.CROSS_S;
    const rows = others.map(s => {
      let count = `${s.n} albums`, thumbs = '', n = -1;
      if (terms.length) {
        if (!ready) count = '…';
        else {
          const B = window.CROSS_S[s.k], m = [];
          B.forEach((b, i) => { if (terms.every(t => b.includes(t))) m.push(i); });
          n = m.length;
          count = `${n} match${n === 1 ? '' : 'es'}`;
          thumbs = m.slice(0, 5).map(i => { const a = C.albums[s.k][i]; return `<a href="${link(s, 'a=' + encodeURIComponent(a[0]))}" title="${esc(a[2])} · ${esc(a[0])}"><img loading="lazy" src="${thumb(s, a)}" onerror="this.style.visibility='hidden'" alt=""></a>`; }).join('')
            + (n > 5 ? `<a class="more" href="${link(s, 'q=' + encodeURIComponent(lastQ))}">+${n - 5}</a>` : '');
        }
      }
      return `<div class="xs${n === 0 ? ' none' : ''}"><a class="xs-h" href="${link(s, terms.length ? 'q=' + encodeURIComponent(lastQ) : '')}"><b>${esc(s.name)}</b><span>${count}</span></a>${thumbs ? `<div class="xs-th">${thumbs}</div>` : ''}</div>`;
    }).join('');
    el.innerHTML = `<h6>${terms.length ? `“${esc(lastQ.trim())}” in other series` : 'Other series'}</h6>${rows}`;
  }

  window.Cross = { summary, related, owns };
})();
