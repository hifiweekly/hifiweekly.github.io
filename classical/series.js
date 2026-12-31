/* Shared engine of the classical series pages (styles: series.css, series_fonts.css).
 *
 * A page holds only its own parts: the <head>, an intro inside <main><header class="head">, and
 *   <script>window.SERIES = { name, key, about, ... };</script>
 *   <script src="../series.js"></script>      right after </main>
 *   <script src="albums.js"></script> ...     the data files, then ../cross_data.js and ../cross.js
 *
 *   name        series name in the sidebar
 *   key         short id, used to name the player window
 *   about       line under the name in the sidebar
 * and, where the defaults don't fit:
 *   heading     capitals line above the title in the popup: text or album => text (default: the album's label, else name)
 *   tracksFrom  source named beside "Track list": text (" and MusicBrainz" is added for albums that have it)
 *               or album => text (default: Discogs or MusicBrainz, whichever the album has)
 *   recorded    name of the "recorded" row in the details (default "Original ℗")
 *   released    name of the "year" row in the details (default "Released")
 *   yearMark    true: the popup's heading shows the year as "℗ 1994", or "c. 1994" when estimated
 *   notes       name of the fold-out text at the end of the popup (default "Release notes (Discogs)")
 *   byLabel     true: adds "By label", makes the label clickable in the details and searchable
 *
 * Everything else follows from the album data: discs, barcode, PG mark, Apple Music country (sf in streaming.js)...
 * Fonts: series_fonts.css, used by most of the pages. A page's own colours go in a <style> after these files.
 *
 * The page frame is built straight away; the albums are drawn once the data files have loaded.
 * Plain scripts only (no modules, no fetch), so the pages also work opened from disk.
 */
(() => {
  const CFG = window.SERIES;
  const $ = s => document.querySelector(s);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  // addresses inside CSS variables would otherwise be looked up from series.css's folder
  const abs = u => new URL(u, document.baseURI).href;

  // ---- page frame: sidebar, floating search, results area and popups around the page's own intro
  function frame() {
    const main = $('main'), app = document.createElement('div');
    app.className = 'app';
    main.before(app);
    app.append(main);
    main.insertAdjacentHTML('beforebegin', `<aside class="side" aria-label="Browse controls">
  <div class="side-top">
    <div class="brand">
      <a href="../../index.html">← Hifiweekly</a>
      <b>${esc(CFG.name)}</b>
      <span>${esc(CFG.about)}</span>
    </div>
    <label class="search">
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>
      <input id="q" class="q" type="search" placeholder="Search" aria-label="Search albums" autocomplete="off">
    </label>
    <div>
      <h6>Browse</h6>
      <nav class="views" id="group">
        <button data-g="none"><svg viewBox="0 0 24 24"><rect x="3.5" y="3.5" width="7" height="7" rx="1.5"/><rect x="13.5" y="3.5" width="7" height="7" rx="1.5"/><rect x="3.5" y="13.5" width="7" height="7" rx="1.5"/><rect x="13.5" y="13.5" width="7" height="7" rx="1.5"/></svg>All albums</button>
        <button data-g="year"><svg viewBox="0 0 24 24"><rect x="3.5" y="5" width="17" height="15.5" rx="2"/><path d="M3.5 10h17M8 3v4M16 3v4"/></svg>By year</button>
        <button data-g="composer"><svg viewBox="0 0 24 24"><path d="M9 18V5l11-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="17" cy="16" r="3"/></svg>By composer</button>
        <button data-g="performer"><svg viewBox="0 0 24 24"><circle cx="12" cy="8" r="4"/><path d="M4 21c0-4.4 3.6-7 8-7s8 2.6 8 7"/></svg>By performer</button>${CFG.byLabel ? `
        <button data-g="label"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="2.5"/></svg>By label</button>` : ''}
        <button data-g="instrument"><svg viewBox="0 0 24 24"><path d="M14.5 3.5l6 6M17.5 6.5 9 15M7 13l4 4-3.5 3.5a2.8 2.8 0 0 1-4-4z"/></svg>By instrument</button>
      </nav>
    </div>
    <div class="jump-wrap" id="jumpWrap" hidden>
      <h6 id="jumpH"></h6>
      <nav class="jump" id="jump"></nav>
    </div>
  </div>
  <div class="xsites" id="xsites" aria-label="Other series"></div>
</aside>`);
    main.insertAdjacentHTML('afterbegin', `<div class="float">
    <label class="search">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>
      <input id="q2" class="q" type="search" placeholder="Search title, composer, performer, catalog no., cover text…  ( / )" aria-label="Search albums" autocomplete="off">
    </label>
  </div>`);
    $('.head').insertAdjacentHTML('beforeend', `<div class="meta-r"><span id="filter"></span><span class="count" id="count"></span></div>`);
    main.insertAdjacentHTML('beforeend', `<div id="out"></div>`);
    app.insertAdjacentHTML('afterend', `<dialog id="dlg" aria-label="Album details">
  <button class="x" id="close" aria-label="Close">×</button>
  <div class="dlg">
    <div class="art">
      <div style="position:relative;display:flex;align-items:center;justify-content:center;width:100%;min-height:0">
        <button class="nav prev" id="prev" aria-label="Previous album">‹</button>
        <a id="full" target="_blank" rel="noopener"><img id="dimg" alt=""></a>
        <button class="nav next" id="next" aria-label="Next album">›</button>
      </div>
      <div class="seg" id="side">
        <button data-s="front" aria-pressed="true">Front</button>
        <button data-s="back">Back</button>
      </div>
      <div id="rel"></div>
    </div>
    <div class="info" id="info"></div>
  </div>
</dialog>


<dialog id="player" aria-label="Play album">
  <button class="x" id="pclose" aria-label="Close player">×</button>
  <div class="pl-head"><img id="pimg" alt=""><div class="pl-t"><b id="ptitle"></b><span id="psub"></span></div></div>
  <div class="pl-tabs" id="ptabs"></div>
  <div class="pl-frame"><iframe id="pframe" title="Album player" allow="autoplay; encrypted-media; clipboard-write; fullscreen; picture-in-picture" loading="lazy"></iframe>
    <div class="pl-launch" id="plaunch" hidden></div></div>
</dialog>
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <symbol id="i-spotify" viewBox="0 0 24 24"><path d="M12 0C5.4 0 0 5.4 0 12s5.4 12 12 12 12-5.4 12-12S18.66 0 12 0zm5.521 17.34c-.24.359-.66.48-1.021.24-2.82-1.74-6.36-2.101-10.561-1.141-.418.122-.779-.179-.899-.539-.12-.421.18-.78.54-.9 4.56-1.021 8.52-.6 11.64 1.32.42.18.479.659.301 1.02zm1.44-3.3c-.301.42-.841.6-1.262.3-3.239-1.98-8.159-2.58-11.939-1.38-.479.12-1.02-.12-1.14-.6-.12-.48.12-1.021.6-1.141C9.6 9.9 15 10.561 18.72 12.84c.361.181.54.78.241 1.2zm.12-3.36C15.24 8.4 8.82 8.16 5.16 9.301c-.6.179-1.2-.181-1.38-.721-.18-.601.18-1.2.72-1.381 4.26-1.26 11.28-1.02 15.721 1.621.539.3.719 1.02.419 1.56-.299.421-1.02.599-1.559.3z"/></symbol>
  <symbol id="i-apple" viewBox="0 0 24 24"><path d="M23.994 6.124a9.23 9.23 0 00-.24-2.19c-.317-1.31-1.062-2.31-2.18-3.043a5.022 5.022 0 00-1.877-.726 10.496 10.496 0 00-1.564-.15c-.04-.003-.083-.01-.124-.013H5.986c-.152.01-.303.017-.455.026-.747.043-1.49.123-2.193.4-1.336.53-2.3 1.452-2.865 2.78-.192.448-.292.925-.363 1.408-.056.392-.088.785-.1 1.18 0 .032-.007.062-.01.093v12.223c.01.14.017.283.027.424.05.815.154 1.624.497 2.373.65 1.42 1.738 2.353 3.234 2.801.42.127.856.187 1.293.228.555.053 1.11.06 1.667.06h11.03a12.5 12.5 0 001.57-.1c.822-.106 1.596-.35 2.295-.81a5.046 5.046 0 001.88-2.207c.186-.42.293-.87.37-1.324.113-.675.138-1.358.137-2.04-.002-3.8 0-7.595-.003-11.393zm-6.423 3.99v5.712c0 .417-.058.827-.244 1.206-.29.59-.76.962-1.388 1.14-.35.1-.706.157-1.07.173-.95.045-1.773-.6-1.943-1.536a1.88 1.88 0 011.038-2.022c.323-.16.67-.25 1.018-.324.378-.082.758-.153 1.134-.24.274-.063.457-.23.51-.516a.904.904 0 00.02-.193c0-1.815 0-3.63-.002-5.443a.725.725 0 00-.026-.185c-.04-.15-.15-.243-.304-.234-.16.01-.318.035-.475.066-.76.15-1.52.303-2.28.456l-2.325.47-1.374.278c-.016.003-.032.01-.048.013-.277.077-.377.203-.39.49-.002.042 0 .086 0 .13-.002 2.602 0 5.204-.003 7.805 0 .42-.047.836-.215 1.227-.278.64-.77 1.04-1.434 1.233-.35.1-.71.16-1.075.172-.96.036-1.755-.6-1.92-1.544-.14-.812.23-1.685 1.154-2.075.357-.15.73-.232 1.108-.31.287-.06.575-.116.86-.177.383-.083.583-.323.6-.714v-.15c0-2.96 0-5.922.002-8.882 0-.123.013-.25.042-.37.07-.285.273-.448.546-.518.255-.066.515-.112.774-.165.733-.15 1.466-.296 2.2-.444l2.27-.46c.67-.134 1.34-.27 2.01-.403.22-.043.442-.088.663-.106.31-.025.523.17.554.482.008.073.012.148.012.223.002 1.91.002 3.822 0 5.732z"/></symbol>
  <symbol id="i-ytm" viewBox="0 0 24 24"><path d="M12 0C5.376 0 0 5.376 0 12s5.376 12 12 12 12-5.376 12-12S18.624 0 12 0zm0 19.104c-3.924 0-7.104-3.18-7.104-7.104S8.076 4.896 12 4.896s7.104 3.18 7.104 7.104-3.18 7.104-7.104 7.104zm0-13.332c-3.432 0-6.228 2.796-6.228 6.228S8.568 18.228 12 18.228s6.228-2.796 6.228-6.228S15.432 5.772 12 5.772zM9.684 15.54V8.46L15.816 12l-6.132 3.54z"/></symbol>
  <symbol id="i-amazon" viewBox="0 0 24 24"><path d="M.045 18.02c.072-.116.187-.124.348-.022 3.636 2.11 7.594 3.166 11.87 3.166 2.852 0 5.668-.533 8.447-1.595l.315-.14c.138-.06.234-.1.293-.13.226-.088.39-.046.525.13.12.174.09.336-.12.48-.256.19-.6.41-1.006.654-1.244.743-2.64 1.316-4.185 1.726a17.617 17.617 0 01-10.951-.577 17.88 17.88 0 01-5.43-3.35c-.1-.074-.151-.15-.151-.22 0-.047.021-.09.051-.13zm6.565-6.218c0-1.005.247-1.863.743-2.577.495-.71 1.17-1.25 2.04-1.615.796-.335 1.756-.575 2.912-.72.39-.046 1.033-.103 1.92-.174v-.37c0-.93-.105-1.558-.3-1.875-.302-.43-.78-.65-1.44-.65h-.182c-.48.046-.896.196-1.246.46-.35.27-.575.63-.675 1.096-.06.3-.206.465-.435.51l-2.52-.315c-.248-.06-.372-.18-.372-.39 0-.046.007-.09.022-.15.247-1.29.855-2.25 1.82-2.88.976-.616 2.1-.975 3.39-1.05h.54c1.65 0 2.957.434 3.888 1.29.135.15.27.3.405.48.12.165.224.314.283.45.075.134.15.33.195.57.06.254.105.42.135.51.03.104.062.3.076.615.01.313.02.493.02.553v5.28c0 .376.06.72.165 1.036.105.313.21.54.315.674l.51.674c.09.136.136.256.136.36 0 .12-.06.226-.18.314-1.2 1.05-1.86 1.62-1.963 1.71-.165.135-.375.15-.63.045a6.062 6.062 0 01-.526-.496l-.31-.347a9.391 9.391 0 01-.317-.42l-.3-.435c-.81.886-1.603 1.44-2.4 1.665-.494.15-1.093.227-1.83.227-1.11 0-2.04-.343-2.76-1.034-.72-.69-1.08-1.665-1.08-2.94l-.05-.076zm3.753-.438c0 .566.14 1.02.425 1.364.285.34.675.512 1.155.512.045 0 .106-.007.195-.02.09-.016.134-.023.166-.023.614-.16 1.08-.553 1.424-1.178.165-.28.285-.58.36-.91.09-.32.12-.59.135-.8.015-.195.015-.54.015-1.005v-.54c-.84 0-1.484.06-1.92.18-1.275.36-1.92 1.17-1.92 2.43l-.035-.02zm9.162 7.027c.03-.06.075-.11.132-.17.362-.243.714-.41 1.05-.5a8.094 8.094 0 011.612-.24c.14-.012.28 0 .41.03.65.06 1.05.168 1.172.33.063.09.099.228.099.39v.15c0 .51-.149 1.11-.424 1.8-.278.69-.664 1.248-1.156 1.68-.073.06-.14.09-.197.09-.03 0-.06 0-.09-.012-.09-.044-.107-.12-.064-.24.54-1.26.806-2.143.806-2.64 0-.15-.03-.27-.087-.344-.145-.166-.55-.257-1.224-.257-.243 0-.533.016-.87.046-.363.045-.7.09-1 .135-.09 0-.148-.014-.18-.044-.03-.03-.036-.047-.02-.077 0-.017.006-.03.02-.063v-.06z"/></symbol>
</svg>`);
  }

  // ---- everything that needs the album data
  function start() {
  const A = window.ALBUMS.slice().sort((a, b) => a.id.localeCompare(b.id));
  const slug = s => 'g-' + String(s).toLowerCase().replace(/[^a-z0-9]+/g, '-');
  const fileOf = a => a.file || a.id;   // image file name
  const lastName = n => { const p = n.replace(/\s*\(.*\)$/, '').split(' '); return p[p.length - 1]; };

  // Precompute a lowercase search blob per album.
  // Streaming availability is searchable: "youtube", "apple", "amazon" (or "spotify") match only albums
  // playable there, via tokens that ordinary text can't contain; "owned" or "my collection" match albums I own. Keep in sync with ../cross.js and ../build_cross.js.
  const SVC_TERM = { youtube: '⟨ytm⟩', ytm: '⟨ytm⟩', apple: '⟨apple⟩', amazon: '⟨amazon⟩', spotify: '⟨spotify⟩', owned: '⟨owned⟩', mycollection: '⟨owned⟩' };
  const svcTokens = a => Object.keys((window.STREAMING || {})[a.id] || {}).filter(k => ['spotify', 'apple', 'ytm', 'amazon'].includes(k)).map(k => '⟨' + k + '⟩');
  for (const a of A) {
    a._s = [a.id, (window.ROSETTES || {})[a.id] ? 'rosette penguin guide' : '', (window.GRAMMYS || {})[a.id] ? 'grammy award' : '', (window.GRAMOPHONES || {})[a.id] ? 'gramophone award' : '', (window.PENGUIN1000 || {})[a.id] ? 'penguin 1000 finest' : '', (window.DIAPASON || {})[a.id] ? 'diapason d\'or d\u2019or golden tuning fork' : '', (window.WPH175 || {})[a.id] ? 'wiener philharmoniker 175 175th anniversary edition vienna philharmonic' : '', (window.ESOTERIC || {})[a.id] ? 'esoteric sacd super audio cd' : '', a.title, a.composers, a.performers, a.instruments, CFG.byLabel ? a.label : '', a.genre, a.year, a.desc, a.catalog, a.pg ? 'PG ' + a.pg + ' PG' + a.pg : '', a.tracktext, a.credits, a.ocr, svcTokens(a), window.Cross && Cross.owns(a.id) ? '⟨owned⟩' : '']
      .flat().join(' ').toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '');
  }

  const st = new URLSearchParams(location.hash.slice(1));
  const state = { g: st.get('g') || 'none', q: st.get('q') || '', f: st.get('f') ? JSON.parse(st.get('f')) : null };
  const qs = [...document.querySelectorAll('input.q')];
  qs.forEach(i => i.value = state.q);

  const keyFor = {
    year: a => [a.year ? String(a.year) : 'Unknown'],
    composer: a => a.composers.length ? a.composers : ['Various'],
    performer: a => a.performers.length ? a.performers : ['Various'],
    instrument: a => a.instruments.length ? a.instruments : ['Other'],
    label: a => [a.label || 'Other'],
  };
  const sortKeys = {
    year: (x, y) => x.localeCompare(y),
    composer: (x, y) => lastName(x).localeCompare(lastName(y)) || x.localeCompare(y),
    performer: (x, y) => x.localeCompare(y),
    instrument: (x, y) => x.localeCompare(y),
    label: (x, y) => x.localeCompare(y),
  };

  function filtered() {
    const q = state.q.toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '').trim().replace(/\b(?:in )?my (?:cd )?collection\b/g, 'owned');
    const terms = q ? q.split(/\s+/).map(t => SVC_TERM[t] || t) : [];
    return A.filter(a => terms.every(t => a._s.includes(t)) &&
      (!state.f || keyFor[state.f.k](a).includes(state.f.v)));
  }


  // streaming services
  const S = window.STREAMING || {};
  // Penguin Guide Rosettes
  const RO = window.ROSETTES || {};
  const rose = a => RO[a.id] ? '<span class="rose" title="Contains a Penguin Guide Rosette recording"></span>' : '';
  // Gramophone Awards
  const GM = window.GRAMOPHONES || {};
  const gmo = a => GM[a.id] ? '<span class="gmo" title="Contains a Gramophone Award-winning recording"></span>' : '';
  function gmoBlock(a) {
    const L = GM[a.id];
    if (!L) return '';
    return `<div class="gramo"><img src="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Ccircle cx='12' cy='12' r='10' fill='%23222'/%3E%3Ccircle cx='12' cy='12' r='7.4' fill='none' stroke='%23555' stroke-width='.6'/%3E%3Ccircle cx='12' cy='12' r='5.6' fill='none' stroke='%23555' stroke-width='.6'/%3E%3Ccircle cx='12' cy='12' r='3.6' fill='%23c8102e'/%3E%3Ccircle cx='12' cy='12' r='.9' fill='%23fff'/%3E%3C/svg%3E" alt="Gramophone Award" width="30" height="30"><div><b>Gramophone Award</b>${L.map(g => `
      <p><span class="r-cat">${g.year} · ${esc(g.cat)}</span><br>${esc(g.text)}</p>`).join('')}
      <p class="r-src">This set contains the award-winning recording${L.length > 1 ? 's' : ''}. <a href="https://en.wikipedia.org/wiki/Gramophone_Classical_Music_Awards" target="_blank" rel="noopener">Award list ↗</a></p></div></div>`;
  }

  // Penguin Guide to the 1000 Finest Classical Recordings
  const P1 = window.PENGUIN1000 || {};
  const p1k = a => P1[a.id] ? '<span class="p1k" title="Recommended in The Penguin Guide to the 1000 Finest Classical Recordings"></span>' : '';
  function p1kBlock(a) {
    const L = P1[a.id];
    if (!L) return '';
    return `<div class="p1000"><img src="../penguin.gif" alt="Penguin Guide 1000 Finest" width="30" height="40"><div><b>Penguin Guide · 1000 Finest Recordings</b>${L.map(r => `
      <p><span class="r-cat">${esc(r.disc)}${r.part ? ' · partly on this set' : ''}</span><br>${esc(r.comp)}${r.works ? ': ' + esc(r.works) : ''}${r.perf ? ' — ' + esc(r.perf) : ''}${r.quote ? `<br><q>${esc(r.quote)}</q>` : ''}</p>`).join('')}
      <p class="r-src">${L.some(r => r.part) && L.every(r => r.part) ? 'This set includes part of the recommended recording.' : `This set contains the recommended recording${L.length > 1 ? 's' : ''}.`} Quoted from <i>The Penguin Guide to the 1000 Finest Classical Recordings</i> (2011).</p></div></div>`;
  }

  // Diapason d'Or (Golden Tuning Fork)
  const DI = window.DIAPASON || {};
  const dia = a => DI[a.id] ? `<span class="dia" title="Contains a Diapason d'Or award-winning recording"></span>` : '';
  function diaBlock(a) {
    const L = DI[a.id];
    if (!L) return '';
    return `<div class="diapason"><img src="../diapason.svg" alt="Diapason d'Or" width="30" height="40"><div><b>Diapason d'Or · Golden Tuning Fork</b>${L.map(r => `
      <p><span class="r-cat">${esc(r.award)}${r.date ? ', ' + esc(r.date) : ''}${r.part ? ' · partly on this set' : ''}</span><br>${esc(r.rec)}${!r.date && r.ed ? `<br><span class="r-cat">Awarded edition: ${esc(r.ed)}</span>` : ''}</p>`).join('')}
      <p class="r-src">${L.every(r => r.part) ? 'This set includes part of the award-winning release.' : `This set contains the award-winning recording${L.length > 1 ? 's' : ''}.`} Awarded by the French magazine <i>Diapason</i>.</p></div></div>`;
  }
  // Wiener Philharmoniker 175th Anniversary Edition
  const WP = window.WPH175 || {};
  const wph = a => WP[a.id] ? `<span class="wph" title="Recording also in the Wiener Philharmoniker 175th Anniversary Edition"></span>` : '';
  function wphBlock(a) {
    const L = WP[a.id];
    if (!L) return '';
    return `<div class="wph175"><img src="../wph175.svg" alt="Wiener Philharmoniker 175" width="30" height="40"><div><b>Wiener Philharmoniker · 175th Anniversary Edition</b>${L.map(r => `
      <p><span class="r-cat">${esc(r.cd)} of the box${r.part ? ' · partly on this set' : ''}</span><br>${esc(r.rec)}</p>`).join('')}
      <p class="r-src">${L.every(r => r.part) ? 'This set includes a recording' : 'This set holds the recordings'} chosen for the orchestra’s 175th-anniversary box (Deutsche Grammophon 479 7090, 2017; 44 CDs and a DVD).</p></div></div>`;
  }
  // Esoteric SACD reissues
  const ES = window.ESOTERIC || {};
  const eso = a => ES[a.id] ? `<span class="eso" title="Recording also released by Esoteric on Super Audio CD"></span>` : '';
  function esoBlock(a) {
    const L = ES[a.id];
    if (!L) return '';
    return `<div class="esoteric"><img src="../esoteric.svg" alt="Esoteric Super Audio CD" width="34" height="71"><div><b>Esoteric · Super Audio CD</b>${L.map(r => `
      <p><span class="r-cat">${esc(r.no)}${r.part ? ' · partly on this set' : ''}${r.likely ? ' · likely the same recording, not confirmed' : ''}</span><br>${esc(r.rec)}</p>`).join('')}
      <p class="r-src">Remastered and released on hybrid Super Audio CD by the Japanese hi-fi maker <a href="https://www.esoteric.jp/en/category/super_audio_cd" target="_blank" rel="noopener">Esoteric</a>.</p></div></div>`;
  }
  // Grammy Awards
  const GR = window.GRAMMYS || {};
  const gram = a => GR[a.id] ? '<span class="gram" title="Contains a Grammy Award-winning recording"></span>' : '';
  const badges = a => (RO[a.id] || GR[a.id] || GM[a.id] || P1[a.id] || DI[a.id] || WP[a.id] || ES[a.id]) ? `<span class="badges">${rose(a)}${p1k(a)}${dia(a)}${wph(a)}${eso(a)}${gram(a)}${gmo(a)}</span>` : '';
  function gramBlock(a) {
    const L = GR[a.id];
    if (!L) return '';
    return `<div class="grammy"><img src="data:image/svg+xml,%3Csvg xmlns=\'http://www.w3.org/2000/svg\' viewBox=\'0 0 24 24\'%3E%3Cpath fill=\'%23b8860b\' d=\'M3 3.5 13.2 9a4 4 0 0 1-1.4 5.6L10.6 15.3 9 12.2c1-.6 1.4-1.9.8-2.9zM11.3 15.6l1.2 2.4H9.6l.6-1.6zM6 19h12v2H6z\'/%3E%3Ccircle cx=\'15\' cy=\'16\' r=\'4.2\' fill=\'none\' stroke=\'%23b8860b\' stroke-width=\'1.6\'/%3E%3C/svg%3E" alt="Grammy Award" width="30" height="30"><div><b>Grammy Award</b>${L.map(g => `
      <p><span class="r-cat">${g.year} · ${esc(g.cat)}</span><br>${esc(g.work)} — ${esc(g.rec)}</p>`).join('')}
      <p class="r-src">This set contains the Grammy-winning recording${L.length > 1 ? 's' : ''}.</p></div></div>`;
  }
  function roseBlock(a) {
    const L = RO[a.id];
    if (!L) return '';
    return `<div class="rosette"><img src="../penguin.gif" alt="Penguin Guide Rosette" width="30" height="40"><div><b>Penguin Guide Rosette</b>${L.map(r => `
      <p><span class="r-cat">${esc(r.label)} ${esc(r.cat)}${r.ed ? ' · ' + esc(r.ed) : ''}</span><br>${esc(r.works.join(' '))}${r.perf ? ' — ' + esc(r.perf) : ''}${r.note ? `<br><i>“${esc(r.note)}”</i>` : ''}</p>`).join('')}
      <p class="r-src">This set contains the Rosette-winning recording${L.length > 1 ? 's' : ''}. <a href="https://users.ece.utexas.edu/~perry/fun/music/pgr-label.html" target="_blank" rel="noopener">Rosette list ↗</a></p></div></div>`;
  }
  const SVC = {
    spotify: { name: 'Spotify', h: 552, embed: id => `https://open.spotify.com/embed/album/${id}`, open: id => `https://open.spotify.com/album/${id}` },
    apple:   { name: 'Apple Music', h: 450, embed: (id, sf) => `https://embed.music.apple.com/${sf || 'us'}/album/${id}`, open: (id, sf) => `https://music.apple.com/${sf || 'us'}/album/${id}` },
    ytm:     { name: 'YouTube Music', popup: true, open: id => `https://music.youtube.com/playlist?list=${id}` },
    amazon:  { name: 'Amazon Music', h: 552, embed: id => `https://music.amazon.com/embed/${id}`, open: id => `https://music.amazon.com/albums/${id}` },
  };
  const svcOf = a => Object.keys(SVC).filter(k => S[a.id] && S[a.id][k]);
  const ico = k => `<svg aria-hidden="true"><use href="#i-${k}"/></svg>`;
  function svcRow(a) {
    const ks = svcOf(a);
    return ks.length ? `<div class="svc">${ks.map(k => `<button class="svc-b" data-svc="${k}" data-id="${a.id}" title="Play on ${SVC[k].name}" aria-label="Play on ${SVC[k].name}">${ico(k)}</button>`).join('')}</div>` : '';
  }

  const COL = window.ALBUM_COLORS || {};
  // composer portraits (../portraits, public domain) shown on the card when that composer leads the album
  const PORTRAIT = { 'Ludwig van Beethoven': 'beethoven', 'J. S. Bach': 'bach', 'Johann Sebastian Bach': 'bach', 'Wolfgang Amadeus Mozart': 'mozart', 'Carl Philipp Emanuel Bach': 'cpe-bach', 'Johann Christian Bach': 'jc-bach', 'Johannes Brahms': 'brahms', 'Frédéric Chopin': 'chopin',
    'Claude Debussy': 'debussy', 'Béla Bartók': 'bartok', 'Sergei Rachmaninoff': 'rachmaninoff', 'Gustav Mahler': 'mahler',
    'Antonín Dvořák': 'dvorak', 'Franz Schubert': 'schubert', 'Robert Schumann': 'schumann', 'Richard Wagner': 'wagner',
    'Giuseppe Verdi': 'verdi', 'Giacomo Puccini': 'puccini', 'W. A. Mozart': 'mozart',
    'Franz Liszt': 'liszt', 'Felix Mendelssohn': 'mendelssohn', 'Alexander Scriabin': 'scriabin', 'Hector Berlioz': 'berlioz',
    'Jean Sibelius': 'sibelius', 'Antonio Vivaldi': 'vivaldi', 'Pyotr Ilyich Tchaikovsky': 'tchaikovsky', 'Maurice Ravel': 'ravel',
    'Joseph Haydn': 'haydn', 'Edvard Grieg': 'grieg', 'Camille Saint-Saëns': 'saintsaens', 'Anton Bruckner': 'bruckner',
    'Georg Philipp Telemann': 'telemann', 'G. P. Telemann': 'telemann', 'Igor Stravinsky': 'stravinsky', 'Nikolai Rimsky-Korsakov': 'rimsky-korsakov',
    'George Frideric Handel': 'handel', 'G. F. Handel': 'handel', 'Sergei Prokofiev': 'prokofiev', 'Gioachino Rossini': 'rossini',
    'Gaetano Donizetti': 'donizetti', 'Pietro Mascagni': 'mascagni',
    'Erik Satie': 'satie', 'Georges Bizet': 'bizet', 'Niccolò Paganini': 'paganini', 'Carl Maria von Weber': 'weber',
    'Bedřich Smetana': 'smetana', 'Alexander Borodin': 'borodin', 'Ottorino Respighi': 'respighi', 'Charles Ives': 'ives',
    'Henry Purcell': 'purcell',
    'Adolphe C. Adam': 'adam', 'Isaac Albéniz': 'albeniz', 'Tomaso Albinoni': 'albinoni', 'Charles-Valentin Alkan': 'alkan',
    'Charles Avison': 'avison', 'Samuel Barber': 'barber', 'Luciano Berio': 'berio', 'Franz Berwald': 'berwald',
    'Heinrich Ignaz Franz Biber': 'biber', 'Luigi Boccherini': 'boccherini', 'Benjamin Britten': 'britten', 'Max Bruch': 'bruch',
    'Ferruccio Busoni': 'busoni', 'William Byrd': 'byrd', 'Marc-Antoine Charpentier': 'charpentier', 'Aaron Copland': 'copland',
    'Arcangelo Corelli': 'corelli', 'François Couperin': 'couperin', 'C. P. E. Bach': 'cpe-bach', 'Léo Delibes': 'delibes',
    'Frederick Delius': 'delius', 'Edward Elgar': 'elgar', 'Manuel de Falla': 'falla', 'Gabriel Fauré': 'faure',
    'César Franck': 'franck', 'Frank Martin': 'frank-martin', 'George Gershwin': 'gershwin', 'Christoph Willibald Gluck': 'gluck',
    'Enrique Granados': 'granados', 'Paul Hindemith': 'hindemith', 'Gustav Holst': 'holst', 'Arthur Honegger': 'honegger',
    'Engelbert Humperdinck': 'humperdinck', 'J. C. Bach': 'jc-bach', 'Johann Strauss II': 'johann-strauss', 'Zoltán Kodály': 'kodaly',
    'Roland de Lassus': 'lassus', 'Pietro Antonio Locatelli': 'locatelli', 'Witold Lutosławski': 'lutoslawski', 'Marin Marais': 'marais',
    'Bohuslav Martinů': 'martinu', 'Jules Massenet': 'massenet', 'Olivier Messiaen': 'messiaen', 'Claudio Monteverdi': 'monteverdi',
    'Modest Mussorgsky': 'mussorgsky', 'Carl Nielsen': 'nielsen', 'Giovanni Pierluigi da Palestrina': 'palestrina', 'Krzysztof Penderecki': 'penderecki',
    'Giovanni Battista Pergolesi': 'pergolesi', 'Amilcare Ponchielli': 'ponchielli', 'Francis Poulenc': 'poulenc', 'Jean-Philippe Rameau': 'rameau',
    'Ravi Shankar': 'ravi-shankar', 'Max Reger': 'reger', 'Richard Strauss': 'richard-strauss', 'Albert Roussel': 'roussel',
    'Anton Rubinstein': 'rubinstein', 'Arnold Schoenberg': 'schoenberg', 'Heinrich Schütz': 'schutz', 'Dmitri Shostakovich': 'shostakovich',
    'John Philip Sousa': 'sousa', 'Arthur Sullivan': 'sullivan', 'Karol Szymanowski': 'szymanowski', 'Thomas Tallis': 'tallis',
    'Giuseppe Tartini': 'tartini', 'Ralph Vaughan Williams': 'vaughan-williams', 'Heitor Villa-Lobos': 'villa-lobos', 'William Walton': 'walton',
    'Kurt Weill': 'weill', 'Adrian Willaert': 'willaert' };
  const portrait = a => { const f = PORTRAIT[a.composers[0]]; return f ? `<span class="por" aria-hidden="true" style="--por:url('${abs(`../portraits/${f}.jpg`)}')"></span>` : ''; };
  const tint = a => { const c = COL[a.id]; return c ? ` style="--ac-bg:${c.bg};--ac-fg:${c.fg};--art:url('${abs(`thumbs/${encodeURIComponent(fileOf(a))}_front.jpg`)}')"` : ''; };
  // my own copies of this series' albums: { id: [[collection id, shelf name], ...] } (built by ../build_cross.js)
  const OWNED = (() => { const o = (window.CROSS || {}).owned || {}, p = decodeURIComponent(location.pathname);
    const k = Object.keys(o).find(dir => p.includes('/' + dir + '/')); return k ? o[k] : {}; })();
  const OWN_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>';
  function card(a) {
    const who = a.composers.length ? a.composers.map(lastName).join(', ') : 'Various composers';
    const perf = a.performers.slice(0, 2).join(', ');
    const own = OWNED[a.id];
    return `<div class="card${tint(a) ? ' tinted' : ''}${own ? ' owned' : ''}" role="button" tabindex="0" data-id="${a.id}"${tint(a)}>
      ${tint(a) && a.year ? `<span class="yr" aria-hidden="true">${String(a.year).slice(-2)}</span>` : ''}
      ${tint(a) ? portrait(a) : ''}
      <div class="cover">${badges(a)}${own ? `<span class="own-stamp" title="In my collection">${OWN_SVG}</span>` : ''}<img loading="lazy" src="thumbs/${fileOf(a)}_front.jpg" alt="${esc(a.title)} — front cover">${a.back ? `<img class="back" loading="lazy" src="thumbs/${fileOf(a)}_back.jpg" alt="">` : ''}</div>
      ${svcRow(a)}
      <div class="k">${esc(who)}</div>
      <div class="t">${esc(a.title)}</div>
      <div class="c">${esc(perf)}</div>
      <div class="n">${a.id}${a.year ? ' · ' + a.year : ''}${a.discs > 1 ? ' · ' + a.discs + ' CDs' : ''}${a.pg ? ` <span class="pg" title="Back cover carries a PG ${a.pg} mark">PG ${a.pg}</span>` : ''}</div>${own ? `<div class="own"><span class="own-pill" title="In my collection: ${own.map(o => o[0]).join(', ')}">${OWN_SVG} My collection · ${own[0][0]}${own.length > 1 ? ' +' + (own.length - 1) : ''}</span></div>` : ''}</div>`;
  }

  let order = [];
  function render() {
    const list = filtered();
    document.querySelectorAll('#group button').forEach(b => b.setAttribute('aria-pressed', b.dataset.g === state.g));
    $('#filter').innerHTML = state.f ? `<span class="chip-active">${esc(state.f.k)}: ${esc(state.f.v)}<button aria-label="Clear filter">×</button></span>` : '';
    $('#count').textContent = `${list.length} of ${A.length} albums`;
    if (window.Cross) Cross.summary(state.q);
    let html = '', jump = '';
    order = [];
    if (state.g === 'none') {
      html = list.length ? `<div class="grid">${list.map(card).join('')}</div>` : '';
      order = list;
    } else {
      const groups = new Map();
      for (const a of list) for (const k of keyFor[state.g](a)) {
        if (!groups.has(k)) groups.set(k, []);
        groups.get(k).push(a);
      }
      const keys = [...groups.keys()].sort(sortKeys[state.g]);
      for (const k of keys) {
        const items = groups.get(k);
        jump += `<a href="#${slug(k)}">${esc(k)}<span>${items.length}</span></a>`;
        html += `<section class="group" id="${slug(k)}"><h2>${esc(k)} <small>${items.length} album${items.length > 1 ? 's' : ''}</small></h2><div class="grid">${items.map(card).join('')}</div></section>`;
        order.push(...items);
      }
    }
    $('#jump').innerHTML = jump;
    $('#jumpWrap').hidden = !jump;
    $('#jumpH').textContent = { year: 'Years', composer: 'Composers', performer: 'Performers', instrument: 'Instruments', label: 'Labels' }[state.g] || '';
    spy();
    $('#out').innerHTML = html || `<p class="empty">No albums match.</p>`;
    const h = new URLSearchParams();
    if (state.g !== 'none') h.set('g', state.g);
    if (state.q) h.set('q', state.q);
    if (state.f) h.set('f', JSON.stringify(state.f));
    history.replaceState(null, '', h.toString() ? '#' + h : location.pathname);
  }

  // dialog
  const dlg = $('#dlg');
  let cur = null, side = 'front';
  function showSide(s) {
    side = s;
    const src = `${fileOf(cur)}_${s}.jpg`;
    $('#dimg').src = src; $('#dimg').alt = `${cur.title} — ${s} cover`;
    $('#full').href = src;
    document.querySelectorAll('#side button').forEach(b => b.setAttribute('aria-pressed', b.dataset.s === s));
  }
  function trackList(a) {
    if (!a.tracks || !a.tracks.length) {
      return `<p class="tl-none">${a.back ? 'The scanned back cover is a booklet back and has no track list.' : 'No back cover was scanned, so the track list isn’t available.'}</p>`;
    }
    return `<div class="tl">${a.tracks.map(d => `
      <section class="tl-disc">
        ${d.disc ? `<h4>CD ${d.disc}</h4>` : ''}
        ${d.items.map(it => it.note !== undefined
          ? `<p class="tl-note">${esc(it.note)}</p>`
          : `<div class="tl-work"><div class="tl-head"><span>${esc(it.title)}</span>${it.range ? `<span class="tl-n">${it.range}</span>` : ''}</div>
             ${it.tracks.length ? `<ol>${it.tracks.map(([n, t]) => `<li><span class="tl-n">${n}</span>${esc(t)}</li>`).join('')}</ol>` : ''}</div>`).join('')}
      </section>`).join('')}</div>`;
  }
  const tags = (k, arr) => arr.map(v => `<button class="tag" data-k="${k}" data-v="${esc(v)}">${esc(v)}</button>`).join('');
  const heading = a => typeof CFG.heading === 'function' ? CFG.heading(a) : CFG.heading || a.label || CFG.name;
  const tracksFrom = a => {
    const f = CFG.tracksFrom, mb = a.musicbrainz && a.musicbrainz.length;
    return !f ? (a.discogs && a.discogs.length ? 'Discogs' : 'MusicBrainz') : typeof f === 'function' ? f(a) : f + (mb ? ' and MusicBrainz' : '');
  };
  function open(id) {
    cur = A.find(a => a.id === id);
    $('#side').hidden = !cur.back;
    showSide('front');
    const col = COL[cur.id];
    dlg.classList.toggle('tinted', !!col);
    if (col) { dlg.style.setProperty('--ac-bg', col.bg); dlg.style.setProperty('--ac-fg', col.fg); }
    $('#info').scrollTop = 0; dlg.querySelector('.dlg').scrollTop = 0;
    $('#info').innerHTML = `
      <div class="cat">${esc(heading(cur).toUpperCase())} · ${cur.id}${cur.year ? ' · ' + (CFG.yearMark ? (cur.yearInferred ? 'c. ' : '℗ ') : '') + cur.year : ''}${cur.discs ? ' · ' + cur.discs + (cur.discs > 1 ? ' CDs' : ' CD') : ''}${cur.sound ? ' · ' + esc(cur.sound) : ''}</div>
      <h3>${esc(cur.title)}</h3>
      <p class="comp">${esc(cur.composers.join(', ') || 'Various composers')}</p>
      ${svcRow(cur)}
      ${OWNED[cur.id] ? `<div class="mine-box"><span class="ic">${OWN_SVG}</span><div><b>In my collection</b>${OWNED[cur.id].every(o => o[2]) ? '<br>The same recordings, on another release:' : ''}${OWNED[cur.id].map(([id, shelf]) => `<br><a href="../personal_collection/index.html#a=${encodeURIComponent(id)}">${esc(id)}${shelf ? ' · ' + esc(shelf) : ''} →</a>`).join('')}</div></div>` : ''}
      ${roseBlock(cur)}
      ${gramBlock(cur)}
      ${gmoBlock(cur)}
      ${p1kBlock(cur)}
      ${diaBlock(cur)}
      ${wphBlock(cur)}
      ${esoBlock(cur)}
      <p class="desc">${cur.pg ? `<span class="pg" title="Back cover carries a PG ${cur.pg} mark">PG ${cur.pg}</span> ` : ''}${esc(cur.desc)}</p>
      <h5 class="sec">Track list <small>from ${esc(tracksFrom(cur))}</small></h5>
      ${trackList(cur)}
      ${cur.credits && cur.credits.length ? `<h5 class="sec">Credits</h5><p class="credits">${cur.credits.map(esc).join(' · ')}</p>` : ''}
      <h5 class="sec">Details</h5>
      <dl class="meta">
        ${cur.performers.length ? `<dt>Performers</dt><dd>${tags('performer', cur.performers)}</dd>` : ''}
        ${cur.instruments.length ? `<dt>Instrument</dt><dd>${tags('instrument', cur.instruments)}</dd>` : ''}
        ${cur.composers.length ? `<dt>Composer</dt><dd>${tags('composer', cur.composers)}</dd>` : ''}
        ${cur.year ? `<dt>${CFG.released || 'Released'}</dt><dd>${tags('year', [String(cur.year)])}${cur.yearInferred ? '<span class="hint" title="Not legible on the scans; estimated from neighbouring catalogue numbers">estimated</span>' : ''}</dd>` : ''}
        ${cur.genre ? `<dt>Genre</dt><dd>${esc(cur.genre)}</dd>` : ''}
        ${cur.label && !CFG.byLabel ? `<dt>Label</dt><dd>${esc(cur.label)}</dd>` : ''}
        ${cur.discs ? `<dt>Discs</dt><dd>${cur.discs}</dd>` : ''}
        ${cur.barcode ? `<dt>Barcode</dt><dd>${esc(cur.barcode)}</dd>` : ''}
        ${cur.recorded ? `<dt>${CFG.recorded || 'Original ℗'}</dt><dd>${esc(cur.recorded)}</dd>` : ''}
        ${cur.sound ? `<dt>Sound</dt><dd>${esc(cur.sound)}</dd>` : ''}
        ${cur.catalog && cur.catalog.length ? `<dt>Catalogue</dt><dd>${cur.catalog.map(esc).join('<br>')}</dd>` : ''}
        ${cur.label && CFG.byLabel ? `<dt>Label</dt><dd>${tags('label', [cur.label])}</dd>` : ''}
        ${cur.dg ? `<dt>Source</dt><dd><a href="${cur.dg}" target="_blank" rel="noopener">Deutsche Grammophon catalogue</a></dd>` : ''}
        ${cur.discogs && cur.discogs.length ? `<dt>Discogs</dt><dd>${cur.discogs.map((u, i) => `<a href="${u}" target="_blank" rel="noopener">release ${i + 1}</a>`).join(' · ')}</dd>` : ''}
        ${cur.musicbrainz && cur.musicbrainz.length ? `<dt>MusicBrainz</dt><dd>${cur.musicbrainz.map((u, i) => `<a href="${u}" target="_blank" rel="noopener">release ${i + 1}</a>`).join(' · ')}</dd>` : ''}
        ${cur.series && cur.series.length ? `<dt>Issued as</dt><dd>${esc(cur.series.join(' · '))}</dd>` : ''}
        ${cur.pg ? `<dt>PG mark</dt><dd>PG ${esc(cur.pg)} <span class="hint" title="Printed in a box beside the catalogue number on the back cover">on back cover</span></dd>` : ''}
      </dl>
      ${cur.ocr ? `<details class="ocr"><summary>${CFG.notes || 'Release notes (Discogs)'}</summary><pre>${esc(cur.ocr)}</pre></details>` : ''}`;
    const rel = window.Cross ? Cross.related(cur.id) : '';
    $('#rel').innerHTML = rel;
    $('#rel').closest('.art').classList.toggle('has-rel', !!rel);
    if (!dlg.open) dlg.showModal();
    history.replaceState(null, '', '#a=' + cur.id);
  }
  dlg.addEventListener('close', () => render());
  function step(d) {
    const i = order.findIndex(a => a.id === cur.id);
    if (i < 0) return;
    open(order[(i + d + order.length) % order.length].id);
  }


  // player dialog
  const pdlg = $('#player');
  let pAlbum = null;
  function play(id, k) {
    pAlbum = A.find(a => a.id === id);
    const ks = svcOf(pAlbum);
    if (!ks.includes(k)) k = ks[0];
    const sid = S[id][k], sv = SVC[k];
    $('#pimg').src = `thumbs/${fileOf(pAlbum)}_front.jpg`;
    $('#ptitle').textContent = pAlbum.title;
    $('#psub').textContent = `${pAlbum.composers.map(lastName).join(', ')} · ${pAlbum.performers.slice(0, 2).join(', ')} · ${id}`;
    $('#ptabs').innerHTML = ks.map(x => `<button data-svc="${x}" aria-pressed="${x === k}">${ico(x)}${SVC[x].name}</button>`).join('') +
      `<a href="${sv.open(sid, S[id].sf)}" target="_blank" rel="noopener">Open in ${sv.name} ↗</a>`;
    const f = $('#pframe');
    f.hidden = !!sv.popup; $('#plaunch').hidden = !sv.popup;
    if (sv.popup) {
      f.src = 'about:blank';
      $('#plaunch').innerHTML = `<img src="thumbs/${fileOf(pAlbum)}_front.jpg" alt=""><div><p>${sv.name} doesn’t allow its album player inside other sites, so it opens in its own window.</p>
        <button data-svc="${k}">${ico(k)}Play in ${sv.name}</button></div>`;
    } else {
      f.style.height = `min(${sv.h}px, 70vh)`;
      f.src = sv.embed(sid, S[id].sf);
    }
    if (!pdlg.open) pdlg.showModal();
  }
  // services that refuse to be framed open in a real popup window
  function popup(id, k) {
    const w = 520, h = Math.min(820, screen.availHeight - 60);
    const win = window.open(SVC[k].open(S[id][k], S[id].sf), CFG.key + '-' + k,
      `popup,width=${w},height=${h},left=${Math.round(screen.availWidth - w - 40)},top=40`);
    if (win) win.focus();
  }
  $('#plaunch').addEventListener('click', e => { const b = e.target.closest('button'); if (b) popup(pAlbum.id, b.dataset.svc); });
  pdlg.addEventListener('close', () => { $('#pframe').src = 'about:blank'; });
  $('#pclose').onclick = () => pdlg.close();
  pdlg.addEventListener('click', e => { if (e.target === pdlg) pdlg.close(); });
  $('#ptabs').addEventListener('click', e => { const b = e.target.closest('button'); if (b) play(pAlbum.id, b.dataset.svc); });
  document.addEventListener('click', e => {
    const b = e.target.closest('.svc-b'); if (!b) return;
    e.stopPropagation();
    if (SVC[b.dataset.svc].popup) popup(b.dataset.id, b.dataset.svc); else play(b.dataset.id, b.dataset.svc);
  }, true);
  $('#out').addEventListener('click', e => { const c = e.target.closest('.card'); if (c) open(c.dataset.id); });
  $('#out').addEventListener('keydown', e => { const c = e.target.closest('.card'); if (c && e.target === c && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); open(c.dataset.id); } });
  $('#group').addEventListener('click', e => { const b = e.target.closest('button'); if (b) { state.g = b.dataset.g; render(); scrollTo({ top: 0 }); } });
  $('#filter').addEventListener('click', e => { if (e.target.closest('button')) { state.f = null; render(); } });
  let t; qs.forEach(inp => inp.addEventListener('input', e => {
    qs.forEach(o => { if (o !== e.target) o.value = e.target.value; });
    clearTimeout(t); t = setTimeout(() => { state.q = e.target.value; render(); }, 120);
  }));
  // sidebar index: highlight the group currently at the top of the main panel
  let spyRaf = 0;
  function spy() {
    const secs = document.querySelectorAll('section.group'); let on = null;
    for (const s of secs) { if (s.getBoundingClientRect().top <= 90) on = s.id; else break; }
    if (!on && secs.length) on = secs[0].id;
    document.querySelectorAll('#jump a').forEach(a => {
      const hit = a.getAttribute('href') === '#' + on;
      if (hit && !a.classList.contains('on')) {
        const sd = $('.side'), r = a.getBoundingClientRect(), sr = sd.getBoundingClientRect();
        if (r.top < sr.top + 40 || r.bottom > sr.bottom - 20) sd.scrollTop += r.top - sr.top - sr.height / 2;
      }
      a.classList.toggle('on', hit);
    });
  }
  addEventListener('scroll', () => { cancelAnimationFrame(spyRaf); spyRaf = requestAnimationFrame(spy); }, { passive: true });
  $('#side').addEventListener('click', e => { const b = e.target.closest('button'); if (b) showSide(b.dataset.s); });
  $('#info').addEventListener('click', e => {
    const b = e.target.closest('.tag'); if (!b) return;
    state.f = { k: b.dataset.k, v: b.dataset.v }; dlg.close(); render(); scrollTo({ top: 0 });
  });
  $('#close').onclick = () => dlg.close();
  $('#prev').onclick = () => step(-1);
  $('#next').onclick = () => step(1);
  dlg.addEventListener('click', e => { if (e.target === dlg) dlg.close(); });
  document.addEventListener('keydown', e => {
    if (pdlg.open) return;
    if (dlg.open) {
      if (e.key === 'ArrowLeft') step(-1);
      else if (e.key === 'ArrowRight') step(1);
      else if ((e.key === 'f' || e.key === ' ') && cur.back) { e.preventDefault(); showSide(side === 'front' ? 'back' : 'front'); }
    } else if (e.key === '/' && !qs.includes(document.activeElement)) { e.preventDefault(); $('#q2').focus(); }
  });
  render();
  if (st.get('a') && A.some(a => a.id === st.get('a'))) open(st.get('a'));
  }

  frame();
  document.addEventListener('DOMContentLoaded', start);
})();
