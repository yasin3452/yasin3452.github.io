"""NBA maçlarını ve bahis barajlarını ESPN'in herkese açık skor tablosundan
indirir; Atlas Sinyal'in basketbol yapay zekası için GitHub'da aynalar.

İlk çalıştırmada 2019-20 sezonundan bugüne her günü indirir; sonrasında son
5 günü ve önümüzdeki 8 günü günceller (maç id'sine göre birleştirir).
Çıktılar: basketbol/nba.csv (tümü) ve basketbol/nba_guncel.csv (son 420 gün
+ yaklaşan maçlar; uygulama bunu indirir)."""
import csv, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

URL = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={}&limit=100'
COLS = ['id', 'date', 'stype', 'home', 'away', 'hp', 'ap', 'done', 'ou', 'hspread', 'hml', 'aml', 'neutral']


def get(d):
    for i in range(4):
        try:
            req = urllib.request.Request(URL.format(d.strftime('%Y%m%d')), headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.load(r)
        except Exception as e:
            print('tekrar', d, e, file=sys.stderr)
            time.sleep(2 + 3 * i)
    return None


def num(x):
    try:
        if isinstance(x, str):
            x = x.replace('+', '').strip()
            if x.upper() in ('EVEN', 'PK'):
                return 0.0
        v = float(x)
        return v if v == v else None
    except Exception:
        return None


def ml(team_odds, block, side):
    v = num((team_odds or {}).get('moneyLine'))
    if v is None and block:
        s = (block.get(side) or {})
        v = num(((s.get('close') or {}).get('odds'))) or num(((s.get('open') or {}).get('odds')))
    return v


def parse(js):
    out = []
    for ev in (js or {}).get('events', []):
        try:
            c = ev['competitions'][0]
            h = next(t for t in c['competitors'] if t['homeAway'] == 'home')
            a = next(t for t in c['competitors'] if t['homeAway'] == 'away')
            ha, aa = h['team']['abbreviation'], a['team']['abbreviation']
            done = bool(c.get('status', ev.get('status', {})).get('type', {}).get('completed'))
            od = (c.get('odds') or [{}])[0]
            ou = num(od.get('overUnder'))
            hs = None
            det = (od.get('details') or '').strip()
            if det:
                parts = det.split()
                if parts and parts[0].upper() in ('EVEN', 'PK'):
                    hs = 0.0
                elif len(parts) >= 2 and num(parts[-1]) is not None:
                    v = abs(num(parts[-1]))
                    if parts[0] == ha:
                        hs = -v
                    elif parts[0] == aa:
                        hs = v
            if hs is None and num(od.get('spread')) is not None:
                hs = num(od.get('spread'))
            mlb = od.get('moneyline')
            out.append(dict(
                id=ev['id'], date=ev['date'], stype=(ev.get('season') or {}).get('type', ''),
                home=ha, away=aa,
                hp=h.get('score', '') if done else '', ap=a.get('score', '') if done else '',
                done=int(done), ou='' if ou is None else ou, hspread='' if hs is None else hs,
                hml=ml(od.get('homeTeamOdds'), mlb, 'home') or '', aml=ml(od.get('awayTeamOdds'), mlb, 'away') or '',
                neutral=int(bool(c.get('neutralSite'))),
            ))
        except Exception as e:
            print('ayrıştırılamadı', ev.get('id'), e, file=sys.stderr)
    return out


def main(root):
    os.makedirs(root, exist_ok=True)
    path = f'{root}/nba.csv'
    rows = {}
    if os.path.exists(path):
        with open(path) as f:
            rows = {r['id']: r for r in csv.DictReader(f)}
    today = datetime.now(timezone.utc).date()
    if len(rows) < 1000:
        days = [date(2019, 10, 1) + timedelta(days=i) for i in range((today - date(2019, 10, 1)).days + 9)]
        days = [d for d in days if d.month not in (7, 8, 9) or d.year == 2020]  # 2020 balonu yazın oynandı
    else:
        days = [today + timedelta(days=i) for i in range(-5, 9)]
    n = 0
    with ThreadPoolExecutor(8) as ex:
        for js in ex.map(get, days):
            for r in parse(js):
                old = rows.get(r['id'])
                # ESPN biten maçların barajlarını siler; önceden kaydedileni koru.
                if old:
                    for k in ('ou', 'hspread', 'hml', 'aml'):
                        if r[k] in ('', None) and old.get(k) not in ('', None):
                            r[k] = old[k]
                rows[r['id']] = r
                n += 1
    allr = sorted(rows.values(), key=lambda r: r['date'])
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(allr)
    cut = (today - timedelta(days=420)).isoformat()
    with open(f'{root}/nba_guncel.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows([r for r in allr if r['date'] >= cut])
    done = sum(1 for r in allr if str(r['done']) == '1')
    print('gün:', len(days), 'okunan:', n, 'toplam maç:', len(allr), 'biten:', done,
          'baraj olan:', sum(1 for r in allr if r['ou'] not in ('', None)))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'basketbol')
