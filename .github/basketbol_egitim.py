"""Atlas Sinyal - NBA yapay zekası haftalık eğitimi.

basketbol/nba.csv'deki maçlardan (2019-20'den bugüne) her maç için yalnızca
o maçtan önceki maçlarla takım güçlerini hesaplar ve şunları öğrenir:
  * beklenen toplam sayı ve beklenen fark (doğrusal düzeltme: takım güçleri,
    arka arkaya maç yorgunluğu, dinlenme farkı) ve bunların hata payı (σ);
  * ev sahibinin kazanma olasılığı (lojistik regresyon).
Uygulama Alt/Üst ve handikap olasılığını o günkü bahis barajıyla
P(toplam > baraj) = 1 - Φ((baraj - μ) / σ) olarak hesaplar.
Son 12 ay modele gösterilmeden test edilir; test geçilirse
basketbol/model.json yazılır.

Takım gücü (uygulamadaki basketball.dart ile aynı):
  ev sayısı  = μ + ev avantajı + hücum_ev - savunma_dep
  dep sayısı = μ + hücum_dep - savunma_ev
  maçlar zamanla ağırlıklandırılır (yarı ömür), sırt (ridge) ile büzülür.

Kullanım: python basketbol_egitim.py <basketbol klasörü> <çıktı model.json>
"""
import csv, json, math, sys
from datetime import datetime, timedelta, timezone

import numpy as np

WINDOW = 400


def load(path):
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if str(r['done']) != '1' or str(r['stype']) not in ('2', '3', '5') or not r['hp']:
                continue
            try:
                out.append(dict(d=datetime.fromisoformat(r['date'].replace('Z', '+00:00')), h=r['home'], a=r['away'],
                                hp=float(r['hp']), ap=float(r['ap']), neutral=r['neutral'] == '1',
                                ou=float(r['ou']) if r.get('ou') else None,
                                hs=float(r['hspread']) if r.get('hspread') else None))
            except Exception:
                pass
    out.sort(key=lambda m: m['d'])
    return out


def ratings(ms, at, teams, half, ridge):
    ix = {t: i for i, t in enumerate(teams)}; n = len(teams); k = 2 + 2 * n
    sel = [m for m in ms if 0 <= (at - m['d']).total_seconds() / 86400 <= WINDOW]
    X = np.zeros((2 * len(sel), k)); y = np.zeros(2 * len(sel)); w = np.zeros(2 * len(sel))
    for r, m in enumerate(sel):
        wt = math.exp(-math.log(2) * (at - m['d']).total_seconds() / 86400 / half)
        i, j = ix[m['h']], ix[m['a']]
        X[2 * r, 0] = 1; X[2 * r, 1] = 0.0 if m['neutral'] else 1.0; X[2 * r, 2 + i] = 1; X[2 * r, 2 + n + j] = -1
        X[2 * r + 1, 0] = 1; X[2 * r + 1, 2 + j] = 1; X[2 * r + 1, 2 + n + i] = -1
        y[2 * r], y[2 * r + 1] = m['hp'], m['ap']; w[2 * r] = w[2 * r + 1] = wt
    reg = np.full(k, ridge); reg[:2] = 1e-6
    return np.linalg.solve(X.T @ (X * w[:, None]) + np.diag(reg), X.T @ (w * y)), ix


def build(games, half, ridge):
    teams = sorted({m['h'] for m in games} | {m['a'] for m in games})
    last, rows = {}, []
    day, sol = None, None
    for idx, m in enumerate(games):
        if m['d'].date() != day:
            day = m['d'].date()
            at = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
            sol = ratings(games[:idx], at, teams, half, ridge) if idx > 300 else None
        rh = min((m['d'] - last[m['h']]).total_seconds() / 86400, 7) if m['h'] in last else 7
        ra = min((m['d'] - last[m['a']]).total_seconds() / 86400, 7) if m['a'] in last else 7
        last[m['h']] = m['d']; last[m['a']] = m['d']
        if sol is None:
            continue
        s, ix = sol; n = len(teams); i, j = ix[m['h']], ix[m['a']]
        ph = s[0] + (0 if m['neutral'] else s[1]) + s[2 + i] - s[2 + n + j]
        pa = s[0] + s[2 + j] - s[2 + n + i]
        rows.append(dict(d=m['d'], ph=ph, pa=pa, hp=m['hp'], ap=m['ap'], ou=m['ou'], hs=m['hs'],
                         bh=float(rh < 1.5), ba=float(ra < 1.5), rest=min(rh, 4) - min(ra, 4)))
    return rows


def XT(r):
    return [r['ph'] + r['pa'], r['bh'] + r['ba']]


def XM(r):
    return [r['ph'] - r['pa'], r['bh'] - r['ba'], r['rest']]


def XW(r):
    return [(r['ph'] - r['pa']) / 10, r['bh'] - r['ba'], r['rest'] / 4]


def lin(X, y, l2=1.0):
    X = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    reg = np.full(X.shape[1], l2); reg[0] = 0
    return [float(v) for v in np.linalg.solve(X.T @ X + np.diag(reg), X.T @ np.asarray(y, float))]


def lin_pred(c, X):
    return c[0] + np.asarray(X, float) @ np.array(c[1:])


def logit_fit(X, y, l2=1.0):
    X = np.asarray(X, float); y = np.asarray(y, float)
    Z = np.column_stack([np.ones(len(X)), X]); b = np.zeros(Z.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-Z @ b))
        H = (Z * (p * (1 - p))[:, None]).T @ Z + l2 * np.diag(np.r_[0, np.ones(len(b) - 1)])
        b -= np.linalg.solve(H, Z.T @ (p - y) + l2 * np.r_[0, b[1:]])
    return [float(v) for v in b]


def logit_pred(c, X):
    return 1 / (1 + np.exp(-(c[0] + np.asarray(X, float) @ np.array(c[1:]))))


def phi(z):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(z, float) / math.sqrt(2)))


def tot(r):
    return r['hp'] + r['ap']


def mar(r):
    return r['hp'] - r['ap']


def fit_all(tr):
    ct = lin([XT(r) for r in tr], [tot(r) for r in tr])
    cm = lin([XM(r) for r in tr], [mar(r) for r in tr])
    cw = logit_fit([XW(r) for r in tr], [float(mar(r) > 0) for r in tr])
    sdt = float(np.std(np.array([tot(r) for r in tr]) - lin_pred(ct, [XT(r) for r in tr])))
    sdm = float(np.std(np.array([mar(r) for r in tr]) - lin_pred(cm, [XM(r) for r in tr])))
    return ct, cm, cw, sdt, sdm


def evaluate(rows, cut):
    tr = [r for r in rows if r['d'] < cut]; te = [r for r in rows if r['d'] >= cut]
    ct, cm, cw, sdt, sdm = fit_all(tr)
    yt = np.array([tot(r) for r in te]); ym = np.array([mar(r) for r in te]); yw = (ym > 0).astype(float)
    pt = lin_pred(ct, [XT(r) for r in te]); pm = lin_pred(cm, [XM(r) for r in te])
    pw = logit_pred(cw, [XW(r) for r in te])
    base_w = float(np.mean([mar(r) > 0 for r in tr]))
    res = {
        'n': len(te), 'from': cut.strftime('%Y-%m-%d'),
        'total_rmse': float(np.sqrt(np.mean((yt - pt) ** 2))),
        'total_rmse_avg': float(np.sqrt(np.mean((yt - np.mean([tot(r) for r in tr])) ** 2))),
        'margin_rmse': float(np.sqrt(np.mean((ym - pm) ** 2))),
        'margin_rmse_avg': float(np.sqrt(np.mean((ym - np.mean([mar(r) for r in tr])) ** 2))),
        'win': {'n': len(te), 'ai': float(np.mean((pw - yw) ** 2)), 'avg': float(np.mean((base_w - yw) ** 2)),
                'hit': float(np.mean((pw > 0.5) == (yw > 0.5)))},
    }
    # Barajı olan test maçlarında Alt/Üst ve handikap isabeti (veri biriktikçe dolar).
    tl = [(r, p) for r, p in zip(te, pt) if r['ou'] is not None and tot(r) != r['ou']]
    if len(tl) >= 30:
        po = 1 - phi([(r['ou'] - p) / sdt for r, p in tl]); yo = np.array([float(tot(r) > r['ou']) for r, _ in tl])
        res['total'] = {'n': len(tl), 'ai': float(np.mean((po - yo) ** 2)), 'hit': float(np.mean((po > .5) == (yo > .5)))}
    cl = [(r, p) for r, p in zip(te, pm) if r['hs'] is not None and mar(r) + r['hs'] != 0]
    if len(cl) >= 30:
        pc = phi([(p + r['hs']) / sdm for r, p in cl]); yc = np.array([float(mar(r) + r['hs'] > 0) for r, _ in cl])
        res['cover'] = {'n': len(cl), 'ai': float(np.mean((pc - yc) ** 2)), 'hit': float(np.mean((pc > .5) == (yc > .5)))}
    return res


def main(root, out_path):
    games = load(f'{root}/nba.csv')
    print('maç:', len(games))
    best = None
    # Yarı ömür ve sırt, son 12 aydan önceki yılda seçilir (test verisi sızmasın).
    for half in (45.0, 75.0, 120.0):
        for ridge in (3.0, 6.0, 12.0):
            rows = build(games, half, ridge)
            cut = rows[-1]['d'] - timedelta(days=365)
            tr = [r for r in rows if r['d'] < cut - timedelta(days=365)]
            val = [r for r in rows if cut - timedelta(days=365) <= r['d'] < cut]
            ct, cm, *_ = fit_all(tr)
            score = float(np.mean((np.array([mar(r) for r in val]) - lin_pred(cm, [XM(r) for r in val])) ** 2)
                          + np.mean((np.array([tot(r) for r in val]) - lin_pred(ct, [XT(r) for r in val])) ** 2))
            print(f'yarı ömür {half:.0f} sırt {ridge:.0f}: doğrulama hatası {score:.1f}')
            if best is None or score < best[0]:
                best = (score, half, ridge, rows)
    _, half, ridge, rows = best
    test = evaluate(rows, rows[-1]['d'] - timedelta(days=365))
    print('seçilen yarı ömür', half, 'sırt', ridge, json.dumps(test, indent=1))
    if not (test['total_rmse'] < test['total_rmse_avg'] and test['margin_rmse'] < test['margin_rmse_avg']
            and test['win']['ai'] < test['win']['avg']):
        print('TEST GEÇİLEMEDİ - model yayımlanmadı')
        return 1
    ct, cm, cw, sdt, sdm = fit_all(rows)
    model = {'version': 1, 'trained': datetime.now(timezone.utc).strftime('%Y-%m-%d'), 'games': len(games),
             'half': half, 'ridge': ridge, 'window': WINDOW, 'sd_total': round(sdt, 3), 'sd_margin': round(sdm, 3),
             'total': [round(v, 6) for v in ct], 'margin': [round(v, 6) for v in cm], 'win': [round(v, 6) for v in cw],
             'test': test}
    with open(out_path, 'w') as f:
        json.dump(model, f, indent=1)
    print('yazıldı:', out_path)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2]))
