"""Build albums.js + image download list for the Decca Double Decca series from Discogs release JSON."""
import json, re, sys, os, collections, unicodedata
sys.path.insert(0, os.path.dirname(__file__))
from key import key, display

S = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(f'{S}/all.json'))
groups = collections.defaultdict(list)
for r in R:
    groups[key(r['catno'])].append(r['id'])

def rel(i):
    try:
        d = json.load(open(f'{S}/rel/{i}.json'))
        return d if 'tracklist' in d else None
    except Exception:
        return None

clean = lambda n: re.sub(r'\s*\(\d+\)$', '', n or '').strip()

# Known composers: from the Philips DUO data plus common extras.
KNOWN = set()
try:
    src = open(sys.argv[1]).read()
    for a in json.loads(src[src.index('['):src.rindex(']') + 1]):
        KNOWN.update(a['composers'])
except Exception:
    pass
KNOWN |= set('''Sergei Prokofiev|Dmitri Shostakovich|Krzysztof Penderecki|Modest Mussorgsky|Gustav Holst|Benjamin Britten|Ralph Vaughan Williams|
Frederick Delius|William Walton|Carl Nielsen|Leoš Janáček|Bedřich Smetana|Zoltán Kodály|Aram Khachaturian|Alexander Borodin|Mily Balakirev|
Christoph Willibald Gluck|Henry Purcell|Georges Bizet|Jules Massenet|Gabriel Fauré|Francis Poulenc|Olivier Messiaen|Paul Hindemith|Kurt Weill|
Alban Berg|Anton Webern|Ottorino Respighi|Manuel de Falla|Isaac Albéniz|Enrique Granados|Ernest Chausson|César Franck|Vincent d'Indy|Albert Roussel|
Darius Milhaud|Arthur Honegger|Jacques Ibert|Emmanuel Chabrier|Paul Dukas|Édouard Lalo|Henri Vieuxtemps|Henryk Wieniawski|Pablo de Sarasate|
Luigi Cherubini|Gaspare Spontini|Vincenzo Bellini|Giovanni Battista Pergolesi|Alessandro Scarlatti|Henry Litolff|Ravi Shankar|Samuel Barber|
Aaron Copland|George Gershwin|Leonard Bernstein|Charles Ives|Erich Wolfgang Korngold|Hans Pfitzner|Max Reger|Engelbert Humperdinck|Carl Orff|
Johann Strauss I|Josef Strauss|Franz von Suppé|Franz Lehár|Jacques Offenbach|Adolphe Adam|Alexander Glazunov|Anatoly Lyadov|Reinhold Glière|
Nikolai Medtner|Sergei Lyapunov|Mikhail Glinka|Alexander Dargomyzhsky|Anton Rubinstein|Christian Sinding|Johan Svendsen|Hugo Alfvén|
Ferruccio Busoni|Ernő Dohnányi|Antonio Salieri|Carl Philipp Emanuel Bach|Georg Philipp Telemann|Jean-Philippe Rameau|François Couperin|
Marc-Antoine Charpentier|Jean-Baptiste Lully|Giovanni Gabrieli|Claudio Monteverdi|Heinrich Schütz|Dieterich Buxtehude|Michael Tippett|
Arnold Bax|Hubert Parry|Charles Villiers Stanford|Gerald Finzi|George Butterworth|Peter Warlock|John Ireland|Frank Bridge|Malcolm Arnold|
Hector Berlioz|Camille Saint-Saëns|Johann Sebastian Bach|Wolfgang Amadeus Mozart|Ludwig van Beethoven|Joseph Haydn|George Frideric Handel|
Pyotr Ilyich Tchaikovsky|Sergei Rachmaninoff|Igor Stravinsky|Antonín Dvořák|Edvard Grieg|Jean Sibelius|Richard Strauss|Gustav Mahler|
Anton Bruckner|Johannes Brahms|Robert Schumann|Franz Schubert|Felix Mendelssohn|Frédéric Chopin|Franz Liszt|Claude Debussy|Maurice Ravel|
Erik Satie|Giuseppe Verdi|Giacomo Puccini|Gioachino Rossini|Gaetano Donizetti|Richard Wagner|Carl Maria von Weber|Antonio Vivaldi|
Tomaso Albinoni|Arcangelo Corelli|Johann Pachelbel|Niccolò Paganini|Max Bruch|Edward Elgar|Béla Bartók|Arnold Schoenberg|Witold Lutosławski|
Heitor Villa-Lobos|Joaquín Rodrigo|Nikolai Rimsky-Korsakov|Alexander Scriabin|Mauro Giuliani|Luigi Boccherini|Johann Strauss II|Gustav Holst|Samuel Scheidt|Thomas Tallis|William Byrd|Orlande de Lassus|Josquin des Prez|Guillaume de Machaut|Hildegard von Bingen|John Dowland|Thomas Morley|Orlando Gibbons|Gregorio Allegri|Giovanni Pierluigi da Palestrina|Tomás Luis de Victoria|John Rutter|Morten Lauridsen|Arvo Pärt|Henryk Górecki|John Tavener|Michael Praetorius|Johann Hermann Schein|Girolamo Frescobaldi|Jan Pieterszoon Sweelinck|Domenico Scarlatti|Giuseppe Tartini|Pietro Locatelli|Francesco Geminiani|Giovanni Battista Sammartini|Johann Joachim Quantz|Carl Stamitz|Johann Nepomuk Hummel|Ignaz Pleyel|Muzio Clementi|Carl Czerny|John Field|Louis Spohr|Ferdinand Ries|Otto Nicolai|Albert Lortzing|Friedrich von Flotow|Ruggero Leoncavallo|Pietro Mascagni|Umberto Giordano|Francesco Cilea|Amilcare Ponchielli|Arrigo Boito|Charles Gounod|Ambroise Thomas|Léo Delibes|Giacomo Meyerbeer|Daniel Auber|Fromental Halévy|Gustave Charpentier|Reynaldo Hahn|Henri Duparc|Joseph Canteloube|Maurice Duruflé|Charles-Marie Widor|Louis Vierne|Alexandre Guilmant|Marcel Dupré|Jehan Alain|Jean Langlais|Joseph Rheinberger|Sigfrid Karg-Elert|Leopold Godowsky|Moritz Moszkowski|Ignacy Jan Paderewski|Karol Szymanowski|Fryderyk Chopin|Ernest Bloch|Gian Carlo Menotti|Samuel Coleridge-Taylor|Edward German|Eric Coates|Percy Grainger|Lord Berners|Constant Lambert|Gordon Jacob|Peter Maxwell Davies|Harrison Birtwistle|Oliver Knussen|Thomas Adès|Iannis Xenakis|Pierre Boulez|Karlheinz Stockhausen|György Ligeti|Luciano Berio|Luigi Nono|Bruno Maderna|Toru Takemitsu|Sofia Gubaidulina|Alfred Schnittke|Galina Ustvolskaya|Rodion Shchedrin|Dmitry Kabalevsky|Georgy Sviridov|Nikolai Myaskovsky|Alexander Mosolov|Gavriil Popov'''.replace('\n', '').split('|'))
KNOWN = {k.strip() for k in KNOWN if k.strip()}
def fold(s): return ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c)).lower()
ALIAS = {'Felix Mendelssohn-Bartholdy': 'Felix Mendelssohn', 'Georg Friedrich Händel': 'George Frideric Handel', 'Georg Friedrich Handel': 'George Frideric Handel',
 'Gioacchino Rossini': 'Gioachino Rossini', 'Johann Strauss Jr.': 'Johann Strauss II', 'Josef Strauß': 'Josef Strauss', 'Sir Edward Elgar': 'Edward Elgar',
 'Sir Arthur Sullivan': 'Arthur Sullivan', 'Witold Lutoslawski': 'Witold Lutosławski', 'Manuel De Falla': 'Manuel de Falla', 'Marc Antoine Charpentier': 'Marc-Antoine Charpentier',
 'Anton Stepanovich Arensky': 'Anton Arensky', 'Sergei Rachmaninov': 'Sergei Rachmaninoff', 'Sergej Rachmaninov': 'Sergei Rachmaninoff', 'Ludwig Van Beethoven': 'Ludwig van Beethoven',
 'Sir William Walton': 'William Walton', 'Peter Iljitsch Tschaikowsky': 'Pyotr Ilyich Tchaikovsky', "Pyotr Il'yich Tchaikovsky": 'Pyotr Ilyich Tchaikovsky',
 'Johann Sebastian Bach': 'J. S. Bach', 'Wolfgang Amadeus Mozart': 'W. A. Mozart', 'Carl Philipp Emanuel Bach': 'C. P. E. Bach', 'George & Ira Gershwin': 'George Gershwin'}
def canon(n):
    if n in ALIAS: return ALIAS[n]
    for k, v in ALIAS.items():
        if fold(k) == fold(n): return v
    return n
KNOWN = {canon(k) for k in KNOWN}
KNOWNC = KNOWN
KNOWN_LAST = {fold(k.split()[-1]): k for k in KNOWN}
KNOWN_LAST.update({'rachmaninov': 'Sergei Rachmaninoff', 'handel': 'George Frideric Handel', 'tchaikovsky': 'Pyotr Ilyich Tchaikovsky', 'bach': 'J. S. Bach', 'mozart': 'W. A. Mozart', 'strauss': 'Richard Strauss', 'haydn': 'Joseph Haydn'})

NONPERF = re.compile(r'Producer|Engineer|Liner Notes|Remaster|Photograph|Design|Artwork|Painting|Illustration|Edited|Translat|Score Editor|'
                     r'Orchestrated|Arranged|Lyrics|Libretto|Written|Mastered|Recorded By|Composed|Text By|Words By|Art Direction|Coordinat|'
                     r'Executive|Supervis|Compiled|Notes|Layout|Cover|Mixed|Transfer|Restor|Directed By|Producer|Booklet|Copyright|Programmed', re.I)
INST = [(r'Piano', 'Piano'), (r'Fortepiano', 'Fortepiano'), (r'Harpsichord', 'Harpsichord'), (r'Organ', 'Organ'), (r'Violin', 'Violin'),
        (r'Viola(?! da)', 'Viola'), (r'Cello|Violoncello', 'Cello'), (r'Double Bass|Contrabass', 'Double bass'), (r'Flute', 'Flute'),
        (r'Oboe', 'Oboe'), (r'Clarinet', 'Clarinet'), (r'Bassoon', 'Bassoon'), (r'Horn', 'Horn'), (r'Trumpet', 'Trumpet'),
        (r'Trombone', 'Trombone'), (r'Harp\b', 'Harp'), (r'Guitar', 'Guitar'), (r'Lute', 'Lute'), (r'Sitar', 'Sitar'),
        (r'Vocals|Soprano|Mezzo|Alto|Tenor|Baritone|Bass-Baritone|Countertenor|Voice', 'Voice'), (r'Chorus|Choir', 'Choir'),
        (r'Orchestra|Conductor|Ensemble', 'Orchestra'), (r'Ondes', 'Ondes Martenot'), (r'Recorder', 'Recorder')]

def disc_split(tl):
    """Yield (disc, track_no, track_dict, work_title_or_None) for every playable track."""
    disc, last, cur_head = 1, 0, None
    out = []
    def pos(p):
        m = re.match(r'^(?:CD\s*)?(\d+)[-.](\d+)', p or '')
        if m: return int(m.group(1)), int(m.group(2))
        m = re.match(r'^(\d+)$', p or '')
        if m: return None, int(m.group(1))
        return None, None
    for t in tl:
        if t['type_'] == 'heading':
            h = t['title'].strip()
            m = re.match(r'^(?:CD|Disc|Compact Disc)\s*(\d)', h, re.I)
            if m:
                disc = int(m.group(1)); last = 0; cur_head = None
            else:
                cur_head = h
            continue
        subs = t.get('sub_tracks') if t['type_'] == 'index' else [t]
        for s in subs or []:
            d, n = pos(s.get('position'))
            if n is None:
                continue
            if d is None:
                if n <= last and n == 1: disc += 1
                d = disc
            disc, last = d, n
            work = t['title'] if t['type_'] == 'index' else cur_head
            out.append((d, n, s, work, t))
    return out

def build_tracks(d, multi):
    rows = disc_split(d['tracklist'])
    discs = collections.OrderedDict()
    for dn, n, s, work, parent in rows:
        title = s['title'].strip()
        comp = [clean(e['name']) for e in (parent.get('extraartists') or []) + (s.get('extraartists') or []) if 'Composed' in e['role']]
        if work is None:
            m = re.match(r'^(.{4,}?)\s*[:–]\s+(.+)$', title)
            if m: work, title = m.group(1), m.group(2)
        items = discs.setdefault(dn, [])
        wt = work or title
        if multi and comp:
            wt = f"{comp[0].split()[-1]}: {wt}" if not wt.lower().startswith(fold(comp[0].split()[-1])) else wt
        if work and items and items[-1]['_w'] == wt:
            items[-1]['tracks'].append([n, title])
        elif work:
            items.append({'_w': wt, 'title': wt, 'tracks': [[n, title]]})
        else:
            items.append({'_w': wt, 'title': wt, 'tracks': [], '_n': n})
    res = []
    for dn, items in discs.items():
        for it in items:
            if it['tracks']:
                a, b = it['tracks'][0][0], it['tracks'][-1][0]
                if len(it['tracks']) == 1 and it['tracks'][0][1] == it['title']:
                    it['tracks'] = []
            else:
                a = b = it['_n']
            it['range'] = f'{a}–{b}' if b > a else f'{a}'
            it.pop('_w'); it.pop('_n', None)
        res.append({'disc': dn, 'items': items})
    return res

def classify_artists(d):
    comps, perfs = [], []
    composed = set()
    for e in d.get('extraartists', []):
        if 'Composed' in e['role']: composed.add(canon(clean(e['name'])))
    for t in d['tracklist']:
        for s in [t] + (t.get('sub_tracks') or []):
            for e in s.get('extraartists') or []:
                if 'Composed' in e['role']: composed.add(canon(clean(e['name'])))
    performing = set()
    for e in d.get('extraartists', []) + [x for t in d['tracklist'] for s_ in [t] + (t.get('sub_tracks') or []) for x in (s_.get('extraartists') or [])]:
        if e['role'].strip() and not NONPERF.search(e['role']) or re.search('Conductor', e['role']):
            performing.add(canon(clean(e['name'])))
    for a in d['artists']:
        n = canon(clean(a['name']))
        if n in ('Various',): continue
        known = n in KNOWNC or fold(n) in KNOWN_LAST
        if n in composed or (known and n not in performing):
            comps.append(KNOWN_LAST.get(fold(n), n) if ' ' not in n else n)
        else:
            perfs.append(n)
    # composer named at the start of the title ("Rachmaninov: ...", "Schubert, Piano Trios")
    for w in re.findall(r"[A-ZÀ-Ý][\w'\-ÀÿĀ-ž]+", re.split(r'[:;/]', d['title'])[0])[:8]:
        k = fold(w)
        if k in KNOWN_LAST and KNOWN_LAST[k] not in comps and (d['title'].lstrip().startswith(w) or ':' in d['title'] or ',' in d['title']):
            comps.append(KNOWN_LAST[k])
    perfs = [p_ for p_ in perfs if p_ not in comps]
    for c in sorted(composed):
        c = canon(c)
        if c not in comps: comps.append(c)
    credits, insts = [], []
    def add_credit(e):
        n, role = clean(e['name']), e['role'].strip()
        if not role or NONPERF.search(role) and not re.search(r'Conductor', role): return
        if n not in perfs and n not in comps: perfs.append(n)
        c = f'{n} ({role.lower()})' if role.lower() not in ('orchestra', 'chorus', 'choir', 'ensemble') else n
        if c not in credits: credits.append(c)
        for rx, lab in INST:
            if re.search(rx, role, re.I) and lab not in insts: insts.append(lab)
    for e in d.get('extraartists', []): add_credit(e)
    for t in d['tracklist']:
        for s in [t] + (t.get('sub_tracks') or []):
            for e in s.get('extraartists') or []: add_credit(e)
    for p in perfs:
        if re.search(r'Orchest|Philharm|Symphon|Sinfonia|Kapelle|Staatskapelle|Academy|Ensemble|Camerata|Consort', p) and 'Orchestra' not in insts: insts.append('Orchestra')
        if re.search(r'Choir|Chorus|Chor\b|Singers|Voices', p) and 'Choir' not in insts: insts.append('Choir')
        if re.search(r'Quartet', p) and 'String quartet' not in insts: insts.append('String quartet')
    return comps, perfs, credits, insts

def genre(d, comps, insts, text):
    g = _genre(d['title'], comps, insts, strict=True)
    return g or _genre(d['title'] + ' ' + text, comps, insts, strict=False)
def _genre(t, comps, insts, strict):
    if len(comps) >= 3 and not strict: return 'Anthology'
    if re.search(r'\bAct (I|1|One)\b|Akt|Acte|Opera\b', t) and 'Voice' in insts: return 'Opera'
    if re.search(r'Requiem(?! Canticles)|Mass\b|Masses|Messe|Missa|Stabat|Magnificat|Vespers|Vespro|Te Deum|Cantata|Oratori|Passion|Liturgy', t) and (strict or 'Choir' in insts):
        if not re.search(r'Sinfonia Da Requiem', t) or re.search(r'Mass|Messe', t): return 'Sacred choral'
    if re.search(r'Ballet|Swan Lake|Nutcracker|Sleeping Beauty|Giselle|Coppélia|Firebird|Petrushka|Rite Of Spring', t, re.I): return 'Ballet'
    c = len(re.findall(r'Concert', t)); s = len(re.findall(r'Symphon', t))
    if c and c >= s: return 'Concerto'
    if s: return 'Symphony'
    if re.search(r'Quartet|Quintet|Trio|Sextet|Octet|Sonata[s]? For (Violin|Cello|Flute|Clarinet)', t, re.I): return 'Chamber'
    if re.search(r'Lieder|Songs|Mélodies|Song\b', t): return 'Song'
    if strict: return None
    if insts == ['Piano'] or (insts and set(insts) <= {'Piano'}): return 'Solo piano'
    if 'Orchestra' in insts: return 'Orchestral'
    return 'Chamber' if insts else 'Orchestral'

def notes_info(n):
    rec = sorted({int(y) for y in re.findall(r'(?:Recorded|Recording)[^\n]*?((?:19|20)\d\d)', n)} |
                 {int(y) for line in n.splitlines() if re.match(r'\s*Recorded', line) for y in re.findall(r'(?:19|20)\d\d', line)} |
                 {int(m.group(1)) for m in re.finditer(r'℗\s*((?:19|20)\d\d)', n)
                  if not re.search(r'compil|remaster|digital', n[max(0, m.start() - 40):m.start()], re.I)})
    rec = [y for y in rec if 1900 < y < 2010]
    recorded = '' if not rec else (str(rec[0]) if rec[0] == rec[-1] else f'{rec[0]}–{rec[-1]}')
    sound = ', '.join(x for x in ['ADD', 'AAD', 'DDD'] if x in n)
    if not sound:
        sound = 'Mono' if re.search(r'\bMono\b', n) else ''
    return recorded, sound

def eid(cats, k):
    if k.startswith('X'): return cats[0]
    return display(k)

try:
    OVERRIDES = json.load(open(f'{S}/back_overrides.json'))
except Exception:
    OVERRIDES = {}
def _norm(r): return fold(re.sub(r'\W', '', (r.get('artist', '') + r['title']).replace(' ', '')))
_byt = {}
for r in R:
    k = key(r['catno'])
    if not k.startswith('X'): _byt.setdefault(_norm(r), k)
for r in R:
    k = key(r['catno'])
    if k.startswith('X') and _norm(r) in _byt and k in groups:
        groups[_byt[_norm(r)]] += groups.pop(k)
MERGE = {'X4605026702554': '455703', 'X4605026717534': '460299', 'XUCCD30889': '443482', 'XUCCD32289': '452970',
         'XPOCL36445': '452970', 'XUCCD33801': '440606', 'XPOCL36001': '448921', 'XPOCL37112': '443841', 'X4664832': '466483'}
for a_, b_ in MERGE.items():
    if a_ in groups: groups[b_] += groups.pop(a_)
CAT = {r['id']: r['catno'] for r in R}
albums, images = [], {}
for k, ids in sorted(groups.items()):
    ds = [d for d in (rel(i) for i in ids) if d]
    if not ds:
        print('no data', k, ids, file=sys.stderr); continue
    best = max(ds, key=lambda d: (not key(CAT.get(d['id'], 'X')).startswith('X'), len(d.get('images') or []), len(d['tracklist']), d.get('data_quality') == 'Correct'))
    comps, perfs, credits, insts = classify_artists(best)
    tracks = build_tracks(best, len(comps) > 1)
    tt = ' '.join(it['title'] + ' ' + ' '.join(x[1] for x in it['tracks']) for dsc in tracks for it in dsc['items'])
    notes = (best.get('notes') or '').strip()
    recorded, sound = notes_info(notes)
    fmt = ' '.join(' '.join(f.get('descriptions') or []) for f in best.get('formats', []))
    if not sound and 'Mono' in fmt: sound = 'Mono'
    years = [d['year'] for d in ds if d.get('year')]
    year = min(years) if years else None
    cats = [r['catno'] for r in R if r['id'] in ids]
    # images: front = primary of best; back = most tray-card-shaped secondary across group
    front = next((im for im in best.get('images') or [] if im['type'] == 'primary'), None) or (best.get('images') or [None])[0]
    cand = []
    for d in sorted(ds, key=lambda d: d is not best):
        for im in d.get('images') or []:
            if im is front or not im.get('width'): continue
            r_ = im['width'] / im['height']
            if 1.08 <= r_ <= 1.45: cand.append((abs(r_ - 1.2), d is not best, im))
    cand.sort(key=lambda x: (x[1], x[0]))
    back = cand[0][2] if cand else None
    file = (k + '-2' if len(k) == 6 else k) if not k.startswith('X') else re.sub(r'\W', '', cats[0])
    if file in OVERRIDES:
        back = {'uri': f'manual:{OVERRIDES[file]}'} if OVERRIDES[file] is not None else None
    images[file] = {'front': front and front['uri'], 'back': back and back['uri'],
                    'others': [im['uri'] for d in ds for im in d.get('images') or [] if im is not front and im is not back]}
    who = ', '.join(perfs[:3])
    title = best['title'].strip()
    shown = re.sub(r'^[^:]{2,25}:\s*', '', title) if comps and title.split(':')[0].strip().split()[-1] in [c.split()[-1] for c in comps] else title
    desc = (f"{' / '.join(c.split()[-1] for c in comps) or 'Various composers'}: {shown}" +
            (f", performed by {who}" if who else '') + (f" (recorded {recorded})" if recorded else '') + '.')
    albums.append(dict(id=eid(cats, k), file=file, title=title, composers=comps, performers=perfs, instruments=insts,
                       genre=genre(best, comps, insts, title + ' ' + tt), tracks=tracks, credits=credits, tracktext=tt,
                       year=year, yearInferred=False, recorded=recorded, sound=sound, desc=desc, back=bool(back),
                       ocr=notes, catalog=sorted(set(cats)), discogs=[f'https://www.discogs.com/release/{d["id"]}' for d in ds],
                       country=best.get('country', '')))
json.dump(albums, open(f'{S}/albums.json', 'w'), ensure_ascii=False, indent=1)
json.dump(images, open(f'{S}/images.json', 'w'), ensure_ascii=False, indent=1)
print(len(albums), 'albums;', sum(a['back'] for a in albums), 'with back;', sum(1 for v in images.values() if v['front']), 'with front', file=sys.stderr)
