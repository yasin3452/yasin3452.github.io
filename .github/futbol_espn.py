"""Atlas Sinyal - ESPN'den futbol fikstürü ve sonuçları (ikinci kaynak).

football-data.co.uk sonuçları ve fikstürü birkaç gün gecikmeli yayımlayabiliyor.
Bu betik ESPN'in herkese açık skor tablosundan son 21 günün sonuçlarını ve
önümüzdeki 8 günün maçlarını alır, takım adlarını football-data adlarına çevirir
ve uygulamanın okuduğu biçimde yazar:
  futbol/espn_fixtures.csv : oynanacak maçlar (+ varsa 2.5 Alt/Üst oranı)
  futbol/espn_results.csv  : football-data'da henüz olmayan sonuçlar (+ isabetli şut)
  futbol/espn_map.json     : ESPN adı -> football-data adı eşlemesi (kontrol için)
Eşleme: iki kaynakta da olan maçlar tarih ve skordan bulunur; kalanlar ad
benzerliğiyle eşlenir. Eşlenemeyen takımın maçı yazılmaz.
"""
import csv, difflib, json, math, os, re, sys, time, unicodedata, urllib.request
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

LEAGUES = {
    'E0': 'eng.1', 'E1': 'eng.2', 'E2': 'eng.3', 'E3': 'eng.4', 'EC': 'eng.5',
    'SC0': 'sco.1', 'SC1': 'sco.2', 'SC2': 'sco.3', 'D1': 'ger.1', 'D2': 'ger.2',
    'I1': 'ita.1', 'I2': 'ita.2', 'SP1': 'esp.1', 'SP2': 'esp.2', 'F1': 'fra.1',
    'F2': 'fra.2', 'N1': 'ned.1', 'P1': 'por.1', 'B1': 'bel.1', 'T1': 'tur.1', 'G1': 'gre.1',
}
URL = 'https://site.api.espn.com/apis/site/v2/sports/soccer/{}/scoreboard?dates={}&limit=200'
UK = ZoneInfo('Europe/London')


def get(slug, d):
    for i in range(3):
        try:
            req = urllib.request.Request(URL.format(slug, d.strftime('%Y%m%d')), headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.load(r)
        except Exception as e:
            print('tekrar', slug, d, e, file=sys.stderr)
            time.sleep(2 + 2 * i)
    return None


def norm(s):
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower()
    s = re.sub(r'\b(fc|afc|cf|sc|ac|as|sv|fk|sk|club|de|the|cd|ud|rc|vfb|vfl|tsg|bsc|1\.|calcio)\b', ' ', s)
    return re.sub(r'[^a-z0-9]+', '', s)


def american_to_prob(a):
    try:
        a = float(str(a).replace('+', ''))
    except Exception:
        return None
    return 100 / (a + 100) if a > 0 else -a / (-a + 100)


def pois_over(lam, line):
    k = int(math.floor(line))
    return 1 - sum(math.exp(-lam) * lam ** i / math.factorial(i) for i in range(k + 1))


def over25_from_line(line, p_over):
    """Baraj L'deki üst olasılığından (Poisson) 2.5 üst olasılığını türetir."""
    lo, hi = 0.05, 8.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if pois_over(mid, line) < p_over:
            lo = mid
        else:
            hi = mid
    return pois_over((lo + hi) / 2, 2.5)


def market(od):
    tot = (od or {}).get('total') or {}
    line = od.get('overUnder') if od else None
    def side(k):
        s = tot.get(k) or {}
        return american_to_prob(((s.get('close') or {}).get('odds')) or ((s.get('open') or {}).get('odds')))
    po, pu = side('over'), side('under')
    if line is None or po is None or pu is None:
        return None
    p = po / (po + pu)
    return p if float(line) == 2.5 else over25_from_line(float(line), p)


def parse(js):
    out = []
    for ev in (js or {}).get('events', []):
        try:
            c = ev['competitions'][0]
            h = next(t for t in c['competitors'] if t['homeAway'] == 'home')
            a = next(t for t in c['competitors'] if t['homeAway'] == 'away')
            done = bool(c.get('status', {}).get('type', {}).get('completed'))
            def stat(t, n):
                for s in t.get('statistics') or []:
                    if s.get('name') == n:
                        try:
                            return int(float(s.get('displayValue')))
                        except Exception:
                            return None
                return None
            out.append(dict(id=ev['id'], date=datetime.fromisoformat(ev['date'].replace('Z', '+00:00')),
                            h=h['team']['displayName'], a=a['team']['displayName'],
                            hs=h['team'].get('shortDisplayName', ''), as_=a['team'].get('shortDisplayName', ''),
                            hg=int(h['score']) if done else None, ag=int(a['score']) if done else None,
                            hst=stat(h, 'shotsOnTarget') if done else None, ast=stat(a, 'shotsOnTarget') if done else None,
                            done=done, pm=None if done else market((c.get('odds') or [None])[0])))
        except Exception as e:
            print('ayrıştırılamadı', ev.get('id'), e, file=sys.stderr)
    return out


def fd_matches(root, code, season):
    path = f'{root}/{code}_{season}.csv'
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding='utf-8-sig', errors='replace') as f:
        for r in csv.DictReader(f):
            try:
                dd, mm, yy = r['Date'].split('/')
                yy = int(yy); yy = yy + 2000 if yy < 100 else yy
                out.append(dict(d=datetime(yy, int(mm), int(dd)).date(), h=r['HomeTeam'].strip(), a=r['AwayTeam'].strip(),
                                hg=int(r['FTHG']), ag=int(r['FTAG'])))
            except Exception:
                pass
    return out


def build_map(espn_done, fd, teams):
    votes = defaultdict(Counter)
    by = defaultdict(list)
    for m in fd:
        by[(m['hg'], m['ag'])].append(m)
    for e in espn_done:
        for m in by[(e['hg'], e['ag'])]:
            if abs((m['d'] - e['date'].date()).days) <= 1:
                votes[e['h']][m['h']] += 1
                votes[e['a']][m['a']] += 1
    mp = {}
    for name, c in votes.items():
        best, n = c.most_common(1)[0]
        if n >= 2 and (len(c) == 1 or n >= 2 * c.most_common(2)[1][1]):
            mp[name] = best
    return mp


def fuzzy(name, short, teams, used):
    cands = [t for t in teams if t not in used] or list(teams)
    keyed = {norm(t): t for t in cands}
    for q in (norm(name), norm(short)):
        if q in keyed:
            return keyed[q]
    best, score = None, 0.0
    for q in (norm(name), norm(short)):
        for k, t in keyed.items():
            s = difflib.SequenceMatcher(None, q, k).ratio()
            if k and (k in q or q in k):
                s = max(s, 0.9)
            if s > score:
                best, score = t, s
    return best if score >= 0.72 else None


def main(root):
    now = datetime.now(timezone.utc)
    season = f'{(now.year if now.month >= 7 else now.year - 1) % 100:02d}{(now.year + 1 if now.month >= 7 else now.year) % 100:02d}'
    prev = f'{int(season[:2]) - 1:02d}{int(season[:2]):02d}'
    days = [(now + timedelta(days=i)).date() for i in range(-21, 9)]
    fixtures, results, maps = [], [], {}
    for code, slug in LEAGUES.items():
        evs = {}
        with ThreadPoolExecutor(8) as ex:
            for js in ex.map(lambda d: get(slug, d), days):
                for e in parse(js):
                    evs[e['id']] = e
        evs = sorted(evs.values(), key=lambda e: e['date'])
        fd = fd_matches(root, code, season)
        teams = {m['h'] for m in fd} | {m['a'] for m in fd} or ({m['h'] for m in fd_matches(root, code, prev)})
        mp = build_map([e for e in evs if e['done']], fd, teams)
        used = set(mp.values())
        for e in evs:
            for name, short in ((e['h'], e['hs']), (e['a'], e['as_'])):
                if name not in mp:
                    t = fuzzy(name, short, teams, used)
                    if t:
                        mp[name] = t; used.add(t)
        maps[code] = mp
        have = {(m['d'], m['h'], m['a']) for m in fd}
        for e in evs:
            h, a = mp.get(e['h']), mp.get(e['a'])
            if not h or not a or h == a:
                continue
            uk = e['date'].astimezone(UK)
            row = {'Div': code, 'Date': uk.strftime('%d/%m/%Y'), 'Time': uk.strftime('%H:%M'), 'HomeTeam': h, 'AwayTeam': a}
            if e['done']:
                if (uk.date(), h, a) in have:  # football-data'da zaten var
                    continue
                row.update(FTHG=e['hg'], FTAG=e['ag'], HST='' if e['hst'] is None else e['hst'],
                           AST='' if e['ast'] is None else e['ast'])
                results.append(row)
            elif e['date'] > now - timedelta(hours=2):
                if e['pm'] is not None:
                    p = min(max(e['pm'], 0.02), 0.98)
                    row['Avg>2.5'] = f'{1 / p:.3f}'; row['Avg<2.5'] = f'{1 / (1 - p):.3f}'
                fixtures.append(row)
        print(code, slug, 'ESPN maç:', len(evs), 'eşlenen takım:', len(mp), 'yeni sonuç:',
              sum(1 for r in results if r['Div'] == code), 'fikstür:', sum(1 for r in fixtures if r['Div'] == code))
    fcols = ['Div', 'Date', 'Time', 'HomeTeam', 'AwayTeam', 'Avg>2.5', 'Avg<2.5']
    rcols = ['Div', 'Date', 'Time', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'HST', 'AST']
    with open(f'{root}/espn_fixtures.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fcols); w.writeheader(); w.writerows(fixtures)
    with open(f'{root}/espn_results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, rcols); w.writeheader(); w.writerows(results)
    with open(f'{root}/espn_map.json', 'w') as f:
        json.dump(maps, f, indent=1, ensure_ascii=False)
    print('fikstür:', len(fixtures), 'sonuç:', len(results))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'futbol')
