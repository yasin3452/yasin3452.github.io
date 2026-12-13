"""Atlas Sinyal - Maç yapay zekası haftalık eğitimi.

GitHub Actions her hafta çalıştırır: futbol/ ve futbol/gecmis/ altındaki tüm
maçlardan (10 sezon, 21 lig) özellik çıkarır, lojistik regresyon modellerini
eğitir, son 12 ayı modele göstermeden test eder ve yalnızca test geçilirse
futbol/model.json dosyasını yazar. Uygulama bu dosyayı indirip kullanır.

Özellikler (uygulamadaki football.dart ile birebir aynı tanımlar):
  pois : logit(Poisson üst olasılığı)   (gol modeli, yarı ömür 120 gün)
  mkt  : logit(marjsız piyasa 2.5 üst)  (yalnızca "mkt" modellerinde)
  sot  : log(beklenen isabetli şut toplamı / lig ortalaması)
  lg   : log(lig maç başı gol ortalaması)
  gm   : log(min(iki takımın az olanının maç sayısı, 40) + 1)
KG var modeli pois yerine logit(P(ev>=1)·P(dep>=1)) ve sot yerine ev/dep
şut oranlarını ayrı kullanır.

Kullanım: python futbol_egitim.py <futbol klasörü> <çıktı model.json>
"""
import glob, json, math, os, sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

PRIOR = 4.0
WINDOW = 730
HALF = 120.0


def num(r, *ks):
    for k in ks:
        v = r.get(k)
        try:
            v = float(v)
            if v == v:
                return v
        except Exception:
            pass
    return None


def market(r):
    o = num(r, 'Avg>2.5', 'BbAv>2.5'); u = num(r, 'Avg<2.5', 'BbAv<2.5')
    if not o or not u or o <= 1 or u <= 1:
        return None
    return (1 / o) / (1 / o + 1 / u)


def load(files):
    seen = {}
    for f in files:
        try:
            d = pd.read_csv(f, encoding='utf-8-sig', on_bad_lines='skip')
        except UnicodeDecodeError:
            d = pd.read_csv(f, encoding='latin1', on_bad_lines='skip')
        except Exception:
            continue
        for r in d.to_dict('records'):
            try:
                dd, mm, yy = str(r['Date']).split('/')
                yy = int(yy); yy = yy + 2000 if yy < 100 else yy
                dt = datetime(yy, int(mm), int(dd))
                m = dict(d=dt, h=str(r['HomeTeam']).strip(), a=str(r['AwayTeam']).strip(),
                         hg=int(r['FTHG']), ag=int(r['FTAG']),
                         hst=num(r, 'HST'), ast=num(r, 'AST'), pm=market(r))
            except Exception:
                continue
            seen[(m['d'], m['h'], m['a'])] = m
    return sorted(seen.values(), key=lambda m: m['d'])


def maher(H, A, yh, ya, age, n):
    if len(H) < 20:
        return None
    w = np.exp(-math.log(2) * age / HALF)
    sw = w.sum(); mh = (w * yh).sum() / sw; ma = (w * ya).sum() / sw
    if mh <= 0 or ma <= 0:
        return None
    att = np.ones(n); dfn = np.ones(n); mean = (mh + ma) / 2
    for _ in range(60):
        nu = np.bincount(H, w * yh, n) + np.bincount(A, w * ya, n)
        de = np.bincount(H, w * mh * dfn[A], n) + np.bincount(A, w * ma * dfn[H], n)
        na = (nu + PRIOR * mean) / (de + PRIOR * mean)
        nu = np.bincount(A, w * yh, n) + np.bincount(H, w * ya, n)
        de = np.bincount(A, w * mh * na[H], n) + np.bincount(H, w * ma * na[A], n)
        nd = (nu + PRIOR * mean) / (de + PRIOR * mean)
        att = na / math.exp(np.log(na).mean()); dfn = nd / math.exp(np.log(nd).mean())
    return mh, ma, att, dfn


def league_rows(code, ms):
    teams = sorted({m['h'] for m in ms} | {m['a'] for m in ms})
    ix = {t: i for i, t in enumerate(teams)}; n = len(teams)
    D = np.array([m['d'].toordinal() for m in ms])
    H = np.array([ix[m['h']] for m in ms]); A = np.array([ix[m['a']] for m in ms])
    HG = np.array([m['hg'] for m in ms], float); AG = np.array([m['ag'] for m in ms], float)
    HS = np.array([np.nan if m['hst'] is None else m['hst'] for m in ms], float)
    AS = np.array([np.nan if m['ast'] is None else m['ast'] for m in ms], float)
    out = []
    wk = ms[0]['d'] + timedelta(days=150); wk -= timedelta(days=wk.weekday())
    while wk <= ms[-1]['d']:
        o = wk.toordinal()
        test = np.where((D >= o) & (D < o + 7))[0]
        sel = (D < o) & (D >= o - WINDOW)
        if len(test) and sel.sum() >= 60:
            age = (o - D[sel]).astype(float)
            g = maher(H[sel], A[sel], HG[sel], AG[sel], age, n)
            ok = ~np.isnan(HS[sel]) & ~np.isnan(AS[sel])
            s = maher(H[sel][ok], A[sel][ok], HS[sel][ok], AS[sel][ok], age[ok], n)
            games = np.bincount(H[sel], minlength=n) + np.bincount(A[sel], minlength=n)
            for j in test:
                i, k = H[j], A[j]
                if g is None or games[i] == 0 or games[k] == 0:
                    continue
                mh, ma, at, df = g
                r = dict(code=code, d=ms[j]['d'], hg=int(HG[j]), ag=int(AG[j]),
                         lh=mh * at[i] * df[k], la=ma * at[k] * df[i], lg=math.log(mh + ma),
                         gm=math.log(min(games[i], games[k], 40) + 1), pm=ms[j]['pm'],
                         sot=0.0, soth=0.0, sota=0.0)
                if s is not None:
                    sh, sa = s[0] * s[2][i] * s[3][k], s[1] * s[2][k] * s[3][i]
                    r['sot'] = math.log((sh + sa) / (s[0] + s[1]))
                    r['soth'] = math.log(sh / s[0]); r['sota'] = math.log(sa / s[1])
                out.append(r)
        wk += timedelta(days=7)
    return out


def lgt(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def pover(lt, k):
    return 1 - sum(np.exp(-lt) * lt ** i / math.factorial(i) for i in range(k + 1))


def design(df, kind, with_mkt):
    lt = df.lh + df.la
    if kind == 'btts':
        base = lgt((1 - np.exp(-df.lh)) * (1 - np.exp(-df.la)))
        shot = [df.soth, df.sota]
    else:
        base = lgt(pover(lt, 2 if kind == 'o25' else 3))
        shot = [df.sot]
    cols = [base] + ([lgt(df.pm)] if with_mkt else []) + shot + [df.lg, df.gm]
    return np.column_stack(cols)


def target(df, kind):
    tot = df.hg + df.ag
    if kind == 'o25':
        return (tot > 2).astype(float).values
    if kind == 'o35':
        return (tot > 3).astype(float).values
    return ((df.hg > 0) & (df.ag > 0)).astype(float).values


def fit(X, y, l2=1.0):
    mu = X.mean(0); sd = X.std(0); sd[sd == 0] = 1
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    b = np.zeros(Z.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-Z @ b))
        g = Z.T @ (p - y) + l2 * np.r_[0, b[1:]]
        Hs = (Z * (p * (1 - p))[:, None]).T @ Z + l2 * np.diag(np.r_[0, np.ones(len(b) - 1)])
        b -= np.linalg.solve(Hs, g)
    w = b[1:] / sd
    return [float(b[0] - (mu * w).sum())] + [float(v) for v in w]


def predict(c, X):
    return 1 / (1 + np.exp(-(c[0] + X @ np.array(c[1:]))))


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def main(root, out_path):
    files = {}
    for f in glob.glob(f'{root}/gecmis/*_*.csv') + glob.glob(f'{root}/*_*.csv'):
        files.setdefault(os.path.basename(f).split('_')[0], []).append(f)
    rows = []
    for code, fs in sorted(files.items()):
        ms = load(fs)
        if len(ms) >= 200:
            rows += league_rows(code, ms)
    df = pd.DataFrame(rows)
    hm = df.pm.notna().values
    print('maç:', len(df), 'lig:', df.code.nunique(), 'piyasa:', int(hm.sum()))

    # Test: son 365 günü modele göstermeden tahmin et.
    cut = df.d.max() - timedelta(days=365)
    tr = (df.d < cut).values; te = ~tr
    test = {'n': int((te & hm).sum()), 'from': cut.strftime('%Y-%m-%d')}
    for kind in ('o25', 'o35', 'btts'):
        y = target(df, kind)
        X = design(df, kind, True)
        c = fit(X[tr & hm], y[tr & hm])
        p = predict(c, X[te & hm])
        yt = y[te & hm]
        lt = (df.lh + df.la).values[te & hm]
        if kind == 'btts':
            base = ((1 - np.exp(-df.lh)) * (1 - np.exp(-df.la))).values[te & hm]
        else:
            base = pover(lt, 2 if kind == 'o25' else 3)
        test[kind] = {'ai': brier(p, yt), 'poisson': brier(base, yt), 'avg': brier(np.full(len(yt), y[tr].mean()), yt)}
        if kind == 'o25':
            test[kind]['market'] = brier(df.pm.values[te & hm], yt)
    print(json.dumps(test, indent=1))

    # Kapı: yapay zeka her hedefte gol modelinden ve "hep ortalama"dan iyi olmalı.
    for kind in ('o25', 'o35', 'btts'):
        t = test[kind]
        if not (t['ai'] < t['poisson'] and t['ai'] < t['avg']):
            print('TEST GEÇİLEMEDİ:', kind, '- model yayımlanmadı')
            return 1

    model = {'version': 1, 'trained': datetime.now(timezone.utc).strftime('%Y-%m-%d'),
             'matches': int(len(df)), 'leagues': int(df.code.nunique()), 'test': test}
    for kind in ('o25', 'o35', 'btts'):
        y = target(df, kind)
        model[kind + '_mkt'] = [round(v, 6) for v in fit(design(df, kind, True)[hm], y[hm])]
        model[kind] = [round(v, 6) for v in fit(design(df, kind, False), y)]
    with open(out_path, 'w') as f:
        json.dump(model, f, indent=1)
    print('yazıldı:', out_path)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2]))
