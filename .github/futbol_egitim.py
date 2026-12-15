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


def market12(r):
    """Marjsız 1X2 piyasa olasılıkları (ev, beraberlik, deplasman)."""
    for pre in ('Avg', 'B365', 'BbAv', 'PS'):
        h, d, a = num(r, pre + 'H'), num(r, pre + 'D'), num(r, pre + 'A')
        if h and d and a and h > 1 and d > 1 and a > 1:
            s = 1 / h + 1 / d + 1 / a
            return (1 / h / s, 1 / d / s, 1 / a / s)
    return None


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
                         hst=num(r, 'HST'), ast=num(r, 'AST'), pm=market(r), m12=market12(r))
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
                         gm=math.log(min(games[i], games[k], 40) + 1), pm=ms[j]['pm'], m12=ms[j].get('m12'),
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


def pois12(lh, la, top=10):
    """Bağımsız Poisson'dan ev / beraberlik / deplasman olasılıkları (0-10 gol)."""
    g = np.arange(top + 1)
    f = np.array([math.factorial(int(i)) for i in g], float)
    PH = np.exp(-lh[:, None]) * lh[:, None] ** g / f
    PA = np.exp(-la[:, None]) * la[:, None] ** g / f
    M = PH[:, :, None] * PA[:, None, :]
    ph = (M * np.tril(np.ones((top + 1, top + 1)), -1)[None]).sum((1, 2))
    pd_ = (M * np.eye(top + 1)[None]).sum((1, 2))
    return np.column_stack([ph, pd_, np.clip(1 - ph - pd_, 1e-6, 1)])


def m12_arr(df):
    return np.array([m if isinstance(m, tuple) else (np.nan, np.nan, np.nan) for m in df.m12], float)


def design12(df, with_mkt):
    """1X2 özellikleri (uygulamadaki football.dart ile birebir aynı)."""
    P = pois12(df.lh.values, df.la.values)
    cols = [np.log(P[:, 0] / P[:, 1]), np.log(P[:, 2] / P[:, 1]), np.log(df.lh.values / df.la.values)]
    if with_mkt:
        M = np.clip(m12_arr(df), 1e-4, 1)
        cols += [np.log(M[:, 0] / M[:, 1]), np.log(M[:, 2] / M[:, 1])]
    cols += [df.lg.values, df.gm.values, df.sot.values, df.soth.values - df.sota.values]
    return np.column_stack(cols)


def design_bx(df):
    """KG var + 1X2 piyasası: beraberlik olasılığı ve iki takım arasındaki fark."""
    M = np.clip(m12_arr(df), 1e-4, 1)
    return np.column_stack([design(df, 'btts', True), lgt(M[:, 1]), np.abs(M[:, 0] - M[:, 2])])


def target12(df):
    return np.where(df.hg > df.ag, 0, np.where(df.hg == df.ag, 1, 2))


def fit12(X, y, l2=1.0, iters=40):
    """Çok sınıflı lojistik (beraberlik referans), Newton yöntemi.
    Dönüş: [[ev katsayıları], [deplasman katsayıları]]; her biri sabit + özellikler."""
    mu = X.mean(0); sd = X.std(0); sd[sd == 0] = 1
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd]); Y = np.eye(3)[y][:, [0, 2]]
    k = Z.shape[1]; W = np.zeros((k, 2))
    R = l2 * np.diag(np.r_[0, np.ones(k - 1)])
    for _ in range(iters):
        S = np.column_stack([Z @ W[:, 0], np.zeros(len(Z)), Z @ W[:, 1]])
        S -= S.max(1, keepdims=True); E = np.exp(S); P = (E / E.sum(1, keepdims=True))[:, [0, 2]]
        G = np.concatenate([Z.T @ (P[:, c] - Y[:, c]) + R @ W[:, c] for c in (0, 1)])
        Hm = np.zeros((2 * k, 2 * k))
        for a_ in (0, 1):
            for b_ in (0, 1):
                w = P[:, a_] * ((1.0 if a_ == b_ else 0.0) - P[:, b_])
                Hm[a_ * k:(a_ + 1) * k, b_ * k:(b_ + 1) * k] = (Z * w[:, None]).T @ Z + (R if a_ == b_ else 0)
        step = np.linalg.solve(Hm, G)
        W -= step.reshape(2, k).T
        if np.abs(step).max() < 1e-8:
            break
    Wr = W[1:] / sd[:, None]; b = W[0] - (mu[:, None] * Wr).sum(0)
    return [[float(b[c])] + [float(v) for v in Wr[:, c]] for c in (0, 1)]


def predict12(c, X):
    S = np.column_stack([c[0][0] + X @ np.array(c[0][1:]), np.zeros(len(X)), c[1][0] + X @ np.array(c[1][1:])])
    S -= S.max(1, keepdims=True); E = np.exp(S)
    return E / E.sum(1, keepdims=True)


def brier12(P, y):
    return float(np.mean(np.sum((P - np.eye(3)[y]) ** 2, 1)))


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
    # 1X2 (maç sonucu) ve KG var + 1X2 piyasası
    y12 = target12(df)
    h12 = hm & np.isfinite(m12_arr(df)).all(1)
    X12m, X12 = design12(df, True), design12(df, False)
    P0 = pois12(df.lh.values, df.la.values)
    c = fit12(X12m[tr & h12], y12[tr & h12])
    test['x12_mkt'] = {'n': int((te & h12).sum()), 'ai': brier12(predict12(c, X12m[te & h12]), y12[te & h12]),
                       'market': brier12(m12_arr(df)[te & h12], y12[te & h12]),
                       'poisson': brier12(P0[te & h12], y12[te & h12])}
    c = fit12(X12[tr], y12[tr])
    test['x12'] = {'n': int(te.sum()), 'ai': brier12(predict12(c, X12[te]), y12[te]), 'poisson': brier12(P0[te], y12[te])}
    yb = target(df, 'btts'); Xb = design_bx(df)
    cb = fit(Xb[tr & h12], yb[tr & h12])
    test['btts_x'] = {'n': int((te & h12).sum()), 'ai': brier(predict(cb, Xb[te & h12]), yb[te & h12]),
                      'onceki': brier(predict(fit(design(df, 'btts', True)[tr & h12], yb[tr & h12]),
                                              design(df, 'btts', True)[te & h12]), yb[te & h12])}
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
    # Yeni modeller yalnızca testte öncekinden iyiyse yayımlanır (eski uygulamalar bu alanları yok sayar).
    if test['x12']['ai'] < test['x12']['poisson']:
        model['x12'] = [[round(v, 6) for v in r] for r in fit12(X12, y12)]
    t = test['x12_mkt']
    if t['ai'] <= t['market'] and t['ai'] < t['poisson']:
        model['x12_mkt'] = [[round(v, 6) for v in r] for r in fit12(X12m[h12], y12[h12])]
    if test['btts_x']['ai'] < test['btts_x']['onceki']:
        model['btts_x'] = [round(v, 6) for v in fit(Xb[h12], yb[h12])]
    with open(out_path, 'w') as f:
        json.dump(model, f, indent=1)
    print('yazıldı:', out_path)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2]))
