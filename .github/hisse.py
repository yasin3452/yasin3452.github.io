"""Atlas Sinyal - hisse senedi verisi (Borsa İstanbul ve ABD).

GitHub Actions'ta çalışır. Her pazar için:
  1. Hisse listesini alır (ABD: nasdaqtrader, BIST: TradingView tarayıcısı).
  2. Yahoo Finance'ten 2 yıllık günlük fiyatları indirir.
  3. Göstergeleri hesaplar (RSI, MACD, EMA 20/50/200, ATR, hacim, momentum).
  4. Kurala dayalı sinyal puanı üretir (-5..+5; +3 ve üstü AL, -3 ve altı SAT).
  5. Yapay zeka: 5 işlem günü sonra fiyatın daha yüksek olma olasılığını tahmin eden
     lojistik regresyon. Son 6 ay modele gösterilmeden test edilir, sonuç dosyaya yazılır.
  6. Karne: dün ve 5 işlem günü önce verilen sinyallerin sonuçları.
Çıktı (veri dalı hisse-veri):
  hisse/{bist,abd}.json      : liste, model ve karne
  hisse/g/{bist,abd}_X.json  : grafik için son 120 günlük kapanışlar (X = ilk harf)
"""
import io, json, math, os, re, sys, time, urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

UA = {'User-Agent': 'Mozilla/5.0 (AtlasSinyal veri gorevi)'}
H_FWD = 5          # tahmin ufku (işlem günü)
CHART_DAYS = 120
# Her gün hisseler arasında sıraya çevrilen (kesitsel) özellikler:
FEATURES = ['r1', 'r5', 'r10', 'r20', 'r60', 'r120', 'rsi', 'rsi_d5', 'macd', 'e20', 'e50', 'e200', 'atr',
            'vol20', 'volr', 'vr', 'dvol', 'hi52', 'lo20', 'rel20', 'gap']
# Olduğu gibi kullanılan (piyasa rejimi ve ham oynaklık) özellikler:
RAW = ['atr', 'vol20', 'mkt_r5', 'mkt_r20', 'mkt_up', 'mkt_vol']
HISTORY = '5y'


def http(url, data=None, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={**UA, **({'Content-Type': 'application/json'} if data else {})})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:
            print('tekrar', url, e, file=sys.stderr)
            time.sleep(3 + 3 * i)
    raise RuntimeError('indirilemedi: ' + url)


# ------------------------------------------------------------------ listeler

def us_universe():
    out = {}
    for url, symcol in (('https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt', 'Symbol'),
                        ('https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt', 'ACT Symbol')):
        df = pd.read_csv(io.BytesIO(http(url)), sep='|', dtype=str).fillna('')
        df = df[~df[symcol].str.startswith('File Creation')]
        df = df[(df.get('ETF', 'N') == 'N') & (df['Test Issue'] == 'N')]
        for sym, name in zip(df[symcol], df['Security Name']):
            if not sym or '$' in sym or re.search(r'\b(Warrant|Warrants|Unit|Units|Right|Rights|Preferred|Notes?|Debentures?)\b', name, re.I):
                continue
            nm = re.split(r' - | Common Stock| Class [A-Z] | Ordinary Shares| American Depositary', name)[0].strip()
            out[sym.replace('.', '-')] = nm[:40] or sym
    return out


BIST_FALLBACK = ('AKBNK ARCLK ASELS ASTOR BIMAS DOAS EKGYO ENKAI EREGL FROTO GARAN GUBRF HEKTS ISCTR KCHOL KONTR '
                 'KOZAL KRDMD MGROS ODAS OYAKC PETKM PGSUS SAHOL SASA SISE TCELL THYAO TOASO TTKOM TUPRS VAKBN YKBNK').split()


def bist_universe():
    body = json.dumps({'filter': [{'left': 'type', 'operation': 'equal', 'right': 'stock'}],
                       'markets': ['turkey'], 'columns': ['name', 'description'], 'range': [0, 2000]}).encode()
    try:
        js = json.loads(http('https://scanner.tradingview.com/turkey/scan', body))
        out = {}
        for row in js.get('data', []):
            sym, desc = row['d'][0], row['d'][1]
            if re.fullmatch(r'[A-Z0-9]{3,6}', sym or ''):
                out[sym] = (desc or sym).title()[:40]
        if len(out) > 100:
            return out
        print('UYARI: BIST listesi kısa geldi:', len(out), file=sys.stderr)
    except Exception as e:
        print('UYARI: BIST listesi alınamadı, yedek liste kullanılıyor:', e, file=sys.stderr)
    return {s: s for s in BIST_FALLBACK}


# ------------------------------------------------------------------ fiyatlar

def download(tickers, suffix=''):
    import yfinance as yf
    frames = {}
    todo = list(tickers)
    for attempt in range(2):
        failed = []
        for i in range(0, len(todo), 150):
            chunk = todo[i:i + 150]
            ys = [t + suffix for t in chunk]
            try:
                df = yf.download(ys, period=HISTORY, interval='1d', group_by='ticker', auto_adjust=True,
                                 threads=True, progress=False)
            except Exception as e:
                print('parça hatası', e, file=sys.stderr)
                failed += chunk
                time.sleep(20)
                continue
            for t, y in zip(chunk, ys):
                try:
                    sub = df[y] if isinstance(df.columns, pd.MultiIndex) else df
                    sub = sub[['Open', 'High', 'Low', 'Close', 'Volume']].dropna(subset=['Close'])
                    if len(sub) >= 30:
                        frames[t] = sub
                    elif len(sub) == 0:
                        failed.append(t)
                except Exception:
                    failed.append(t)
            time.sleep(1.5)
            print(f'  {min(i + 150, len(todo))}/{len(todo)} indirildi, veri: {len(frames)}', flush=True)
        todo = failed
        if not todo:
            break
        print('yeniden denenecek:', len(todo), flush=True)
        time.sleep(30)
    return frames


def panel(frames):
    """Tarih x hisse geniş tablolar."""
    keys = sorted(frames)
    def wide(col):
        return pd.concat({k: frames[k][col] for k in keys}, axis=1).sort_index()
    C, H, L, V = wide('Close'), wide('High'), wide('Low'), wide('Volume')
    C.index = pd.to_datetime(C.index).tz_localize(None).normalize()
    for X in (H, L, V):
        X.index = C.index
    return C, H, L, V


# ------------------------------------------------------------------ hesap

def features(C, H, L, V):
    ema = lambda x, n: x.ewm(span=n, adjust=False, min_periods=n).mean()
    lc = np.log(C)
    f = {}
    f['r1'] = lc.diff(1); f['r5'] = lc.diff(5); f['r20'] = lc.diff(20); f['r60'] = lc.diff(60)
    d = C.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    rsi = rsi.where(dn > 0, 100.0).where(up.notna())
    f['rsi'] = rsi
    macd = ema(C, 12) - ema(C, 26)
    f['macd'] = (macd - macd.ewm(span=9, adjust=False).mean()) / C
    e20, e50, e200 = ema(C, 20), ema(C, 50), ema(C, 200)
    f['e20'] = C / e20 - 1; f['e50'] = C / e50 - 1; f['e200'] = C / e200 - 1
    pc = C.shift(1)
    tr = np.fmax(np.fmax(H - L, (H - pc).abs()), (L - pc).abs())
    f['atr'] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / C
    f['vr'] = np.log((V + 1) / (V.rolling(20, min_periods=10).mean() + 1))
    f['hi52'] = C / C.rolling(252, min_periods=60).max() - 1
    f['rel20'] = f['r20'].sub(f['r20'].median(axis=1), axis=0)
    f['r10'] = lc.diff(10); f['r120'] = lc.diff(120)
    f['rsi_d5'] = rsi - rsi.shift(5)
    lr = lc.diff()
    f['vol20'] = lr.rolling(20, min_periods=15).std()
    f['volr'] = f['vol20'] / lr.rolling(60, min_periods=40).std()
    f['dvol'] = np.log((C * V).rolling(20, min_periods=10).mean() + 1)
    f['lo20'] = C / C.rolling(20, min_periods=15).min() - 1
    f['gap'] = np.log(C / H.rolling(5, min_periods=3).max())
    # Piyasa rejimi: o günün tüm hisseleri için aynı değer.
    def bcast(series):
        return pd.DataFrame(np.repeat(series.to_numpy()[:, None], C.shape[1], axis=1), index=C.index, columns=C.columns)
    f['mkt_r5'] = bcast(f['r5'].median(axis=1)); f['mkt_r20'] = bcast(f['r20'].median(axis=1))
    f['mkt_up'] = bcast((f['r1'] > 0).sum(axis=1) / f['r1'].notna().sum(axis=1).clip(lower=1))
    f['mkt_vol'] = bcast(f['r1'].std(axis=1))
    return f, (e20, e50)


def rule_score(f, e20, e50):
    s = (np.sign(f['e50']).fillna(0) + np.sign(e20 - e50).fillna(0) + np.sign(f['macd']).fillna(0)
         + np.sign(f['r20']).fillna(0))
    r = f['rsi']
    s = s + ((r > 50) & (r < 70)).astype(int) - ((r < 50) & (r > 30)).astype(int)
    return s.clip(-5, 5)


def to_matrix(f, dates, tickers):
    """Her gün kesitsel yüzdelik sıra (-0.5..0.5): uç değerlere dayanıklı, pazarlar arası tutarlı."""
    mats = []
    for k in FEATURES:
        x = f[k].loc[dates, tickers]
        mats.append((x.rank(axis=1, pct=True) - 0.5).to_numpy(dtype=np.float32))
    for k in RAW:
        mats.append(f[k].loc[dates, tickers].to_numpy(dtype=np.float32))
    return np.stack(mats, axis=-1)  # gün x hisse x özellik


def fit_logit(X, y, l2=1.0, iters=50):
    """Newton yöntemiyle L2 cezalı lojistik regresyon (sklearn gerekmez)."""
    X1 = np.hstack([np.ones((len(X), 1), dtype=np.float64), X.astype(np.float64)])
    w = np.zeros(X1.shape[1])
    R = np.eye(len(w)) * l2; R[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X1 @ w)))
        g = X1.T @ (p - y) + R @ w
        Hs = (X1 * (p * (1 - p))[:, None]).T @ X1 + R
        step = np.linalg.solve(Hs, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def predict(w, X):
    return 1 / (1 + np.exp(-(w[0] + X @ w[1:])))


def auc(p, y):
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    pos = y == 1; n1 = pos.sum(); n0 = len(y) - n1
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else 0.5


def rnd(x, n=4):
    if x is None or not np.isfinite(x):
        return None
    if x == 0:
        return 0
    return float(f'{x:.{n}g}')


def compute(C, H, L, V, names, market, now=None):
    now = now or datetime.now(timezone.utc)
    C = C.dropna(how='all', axis=1)
    tickers = list(C.columns)
    H, L, V = H[tickers], L[tickers], V[tickers]
    # Bayat seri: son 10 işlem gününde fiyatı olmayan hisseler listeden çıkar.
    alive = C.tail(10).notna().any()
    f, (e20, e50) = features(C, H, L, V)
    score = rule_score(f, e20, e50)
    fwd = np.log(C.shift(-H_FWD) / C)
    dates = C.index
    dv = (C * V).rolling(20, min_periods=10).mean()
    X = to_matrix(f, dates, tickers)
    F = fwd.to_numpy()
    # Hedef: 5 işlem günü içinde o günkü hisselerin ortancasından (piyasadan) daha iyi gitmek.
    med = np.nanmedian(np.where(np.abs(F) > 1e-9, F, np.nan), axis=1)[:, None]
    nfin = np.isfinite(X).sum(axis=-1)
    # Fiyatı hiç değişmeyen (işlem görmeyen/durdurulmuş) örnekler sonucu bozar: dışarıda.
    valid = (nfin >= X.shape[-1] - 4) & np.isfinite(F) & (np.abs(F) > 1e-9) & (dv.to_numpy() > 0) & np.isfinite(med)
    # Çok sığ hisseler eğitimde ve testte yok (her gün likiditenin alt %20'si).
    liq_ok = (dv.rank(axis=1, pct=True) > 0.2).to_numpy()
    Y = F > med
    UP = F > 0
    n_days = len(dates)
    W = 126  # yaklaşık 6 ay
    test_start = n_days - H_FWD - W
    val_start = test_start - H_FWD - W
    first = 260
    rng = np.random.default_rng(7)

    def rows(d0, d1, cap=1_200_000):
        m = valid[d0:d1] & liq_ok[d0:d1]
        idx = np.argwhere(m)
        if len(idx) > cap:
            idx = idx[np.sort(rng.choice(len(idx), cap, replace=False))]
        d, j = idx[:, 0] + d0, idx[:, 1]
        return X[d, j], Y[d, j].astype(float), UP[d, j].astype(float), F[d, j], d

    def fit(kind, Xa, ya, iters=None):
        if kind == 'logit':
            Z = np.nan_to_num(Xa[:, :len(FEATURES)])
            w = fit_logit(Z, ya)
            return ('logit', w)
        from sklearn.ensemble import HistGradientBoostingClassifier
        params = dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=800, l2_regularization=1.0,
                      max_features=0.7, random_state=7)
        if iters is None:
            m = HistGradientBoostingClassifier(max_iter=600, early_stopping=True, validation_fraction=0.15,
                                               n_iter_no_change=30, **params)
        else:
            m = HistGradientBoostingClassifier(max_iter=max(iters, 20), early_stopping=False, **params)
        m.fit(Xa, ya)
        return ('gb', m)

    def prob(model, Xa):
        kind, m = model
        if kind == 'logit':
            return predict(m, np.nan_to_num(Xa[:, :len(FEATURES)]))
        return m.predict_proba(Xa)[:, 1]

    def score_set(p, y, up, fr, d):
        """Gün gün: en iyimser %10 ve en kötümser %10 arasındaki fark (uzun-kısa), isabet."""
        hits_top, hits_bot, spread, top_up = [], [], [], []
        for day in np.unique(d):
            k = d == day
            if k.sum() < 30:
                continue
            q1, q9 = np.quantile(p[k], [0.1, 0.9])
            t, b = k & (p >= q9), k & (p <= q1)
            hits_top.append(y[t].mean()); hits_bot.append(y[b].mean()); top_up.append(up[t].mean())
            spread.append((np.exp(fr[t]).mean() - np.exp(fr[b]).mean()) * 100)
        return dict(auc=round(auc(p, y), 4), ust10=round(float(np.mean(hits_top)) * 100, 1),
                    alt10=round(float(np.mean(hits_bot)) * 100, 1),
                    ust10_yukselen=round(float(np.mean(top_up)) * 100, 1),
                    fark=round(float(np.mean(spread)), 3))

    model = {'ufuk_gun': H_FWD, 'hedef': 'piyasayi_gecme'}
    final = None
    if val_start - H_FWD > first + 250:
        # 1) Doğrulama döneminde yöntem seçimi (test dönemine hiç bakılmaz).
        Xtr, ytr, _, _, _ = rows(first, val_start - H_FWD)
        Xva, yva, uva, fva, dva = rows(val_start, test_start - H_FWD, cap=10**8)
        trials = {}
        for kind in ('logit', 'gb'):
            try:
                mdl = fit(kind, Xtr, ytr)
                trials[kind] = (mdl, score_set(prob(mdl, Xva), yva, uva, fva, dva))
                print(market, 'doğrulama', kind, trials[kind][1], flush=True)
            except Exception as e:
                print(market, 'yöntem hatası', kind, e, file=sys.stderr)
        best = max(trials, key=lambda k: (trials[k][1]['auc'], trials[k][1]['fark']))
        iters = trials[best][0][1].n_iter_ if best == 'gb' else None
        # 2) Seçilen yöntem doğrulama dahil yeniden eğitilir, son 6 ayda (görülmemiş) test edilir.
        Xtr2, ytr2, _, _, _ = rows(first, test_start - H_FWD)
        mdl = fit(best, Xtr2, ytr2, iters)
        Xte, yte, ute, fte, dte = rows(test_start, n_days - H_FWD, cap=10**8)
        pt = prob(mdl, Xte)
        res = score_set(pt, yte, ute, fte, dte)
        model.update(
            yontem={'logit': 'lojistik regresyon', 'gb': 'karar ağaçları (gradient boosting)'}[best],
            dogrulama={k: v[1] for k, v in trials.items()},
            test_ornek=int(len(yte)), test_baslangic=str(dates[test_start].date()),
            gecme_orani=round(float(yte.mean()) * 100, 1),
            yukselis_orani=round(float(ute.mean()) * 100, 1),
            isabet=round(float(((pt > 0.5) == (yte == 1)).mean()) * 100, 1),
            auc=res['auc'], en_iyi_yuzde10=res['ust10'], en_kotu_yuzde10=res['alt10'],
            en_iyi_yuzde10_yukselen=res['ust10_yukselen'], fark_5gun=res['fark'],
            egitim_yili=round((test_start - first) / 252, 1),
        )
        print(market, 'model testi', {k: v for k, v in model.items() if k != 'dogrulama'}, flush=True)
        # 3) Canlı tahmin için son verilerle yeniden eğitim. Karne günleri (son 2x5 gün) eğitime girmez.
        Xall, yall, _, _, _ = rows(first, n_days - 2 * H_FWD)
        final = fit(best, Xall, yall, iters)
    else:
        Xall, yall, _, _, _ = rows(first, n_days - 2 * H_FWD)
        if len(yall) > 1000:
            final = fit('logit', Xall, yall)

    def p_at(di):
        p = np.full(len(tickers), np.nan)
        if final is None:
            return p
        x = X[di]
        ok = np.isfinite(x).sum(axis=-1) >= X.shape[-1] - 4
        if ok.any():
            p[ok] = prob(final, x[ok])
        return p

    last = n_days - 1
    p_now = p_at(last)
    cur = lambda k: f[k].iloc[last]
    out_rows = []
    for j, t in enumerate(tickers):
        c = C[t].iloc[last]
        if not alive[t] or not np.isfinite(c):
            continue
        r1, r5 = cur('r1')[t], cur('r5')[t]
        out_rows.append([
            t, names.get(t, t), rnd(c, 5),
            rnd((math.exp(r1) - 1) * 100, 3) if np.isfinite(r1) else None,
            rnd((math.exp(r5) - 1) * 100, 3) if np.isfinite(r5) else None,
            int(score[t].iloc[last]) if np.isfinite(score[t].iloc[last]) else 0,
            None if not np.isfinite(p_now[j]) else int(round(p_now[j] * 100)),
            rnd(cur('rsi')[t], 3),
            rnd(cur('e20')[t] * 100, 3), rnd(cur('e50')[t] * 100, 3), rnd(cur('e200')[t] * 100, 3),
            rnd(dv[t].iloc[last] / 1e6, 3),
            rnd(cur('atr')[t] * 100, 3),
        ])

    def karne(back):
        di = last - back
        if di < 220:
            return None
        sc = score.iloc[di]; p = p_at(di)
        ret = (C.iloc[last] / C.iloc[di] - 1) * 100
        ok = ret.notna() & np.isfinite(sc) & (ret.abs() > 1e-9)
        al = ok & (sc >= 3); sat = ok & (sc <= -3)
        pser = pd.Series(p, index=tickers)
        ok_p = ok & pser.notna()
        top_ai = pser[ok_p].nlargest(20).index
        best = sc[al].index
        best = sorted(best, key=lambda t: (-sc[t], -(pser[t] if np.isfinite(pser[t]) else 0)))[:25]
        return {
            'tarih': str(dates[di].date()), 'bitis': str(dates[last].date()), 'gun': back,
            'tum_yukselen': round(float((ret[ok] > 0).mean()) * 100, 1) if ok.any() else None,
            'al_sayi': int(al.sum()), 'al_tutan': round(float((ret[al] > 0).mean()) * 100, 1) if al.any() else None,
            'al_ort': rnd(float(ret[al].mean()), 3) if al.any() else None,
            'sat_sayi': int(sat.sum()), 'sat_tutan': round(float((ret[sat] < 0).mean()) * 100, 1) if sat.any() else None,
            'sat_ort': rnd(float(ret[sat].mean()), 3) if sat.any() else None,
            'yz_ilk20_tutan': round(float((ret[top_ai] > 0).mean()) * 100, 1) if len(top_ai) else None,
            'yz_ilk20_gecen': round(float((ret[top_ai] > ret[ok].median()).mean()) * 100, 1) if len(top_ai) else None,
            'piyasa_ort': rnd(float(ret[ok].median()), 3) if ok.any() else None,
            'yz_ilk20_ort': rnd(float(ret[top_ai].mean()), 3) if len(top_ai) else None,
            'ornekler': [[t, int(sc[t]), None if not np.isfinite(pser[t]) else int(round(pser[t] * 100)),
                          rnd(float(ret[t]), 3)] for t in best],
            'yz_ornekler': [[t, int(sc[t]), int(round(pser[t] * 100)), rnd(float(ret[t]), 3)] for t in top_ai[:10]],
        }

    summary = {
        'surum': 2, 'pazar': market, 'guncellendi': now.strftime('%Y-%m-%dT%H:%MZ'),
        'veri_tarihi': str(dates[last].date()), 'para': 'TRY' if market == 'bist' else 'USD',
        'sutunlar': ['sembol', 'ad', 'fiyat', 'deg1', 'deg5', 'puan', 'yz', 'rsi', 'e20', 'e50', 'e200', 'hacim_m', 'atr'],
        'model': model, 'karne': {'dun': karne(1), 'hafta': karne(H_FWD)}, 'hisseler': out_rows,
    }
    keep = {r[0] for r in out_rows}
    tail = C.tail(CHART_DAYS)
    charts = {}
    for t in keep:
        b = (t[0] if t[0].isalpha() else '0').upper()
        charts.setdefault(b, {})[t] = [rnd(v, 5) for v in tail[t].tolist()]
    chart_dates = [int(d.strftime('%Y%m%d')) for d in tail.index]
    return summary, charts, chart_dates


def write(root, market, summary, charts, chart_dates):
    os.makedirs(f'{root}/g', exist_ok=True)
    for fn in os.listdir(f'{root}/g'):
        if fn.startswith(market + '_'):
            os.remove(f'{root}/g/{fn}')
    with open(f'{root}/{market}.json', 'w') as fh:
        json.dump(summary, fh, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    for b, d in charts.items():
        with open(f'{root}/g/{market}_{b}.json', 'w') as fh:
            json.dump({'tarihler': chart_dates, 'kapanis': d}, fh, separators=(',', ':'), allow_nan=False)
    idx_path = f'{root}/index.json'
    idx = json.load(open(idx_path)) if os.path.exists(idx_path) else {}
    idx[market] = {'guncellendi': summary['guncellendi'], 'veri_tarihi': summary['veri_tarihi'],
                   'hisse': len(summary['hisseler'])}
    json.dump(idx, open(idx_path, 'w'), ensure_ascii=False, indent=1)


def run(market, root):
    t0 = time.time()
    if market == 'bist':
        names = bist_universe(); suffix = '.IS'
    else:
        names = us_universe(); suffix = ''
    print(market, 'liste:', len(names), flush=True)
    frames = download(sorted(names), suffix)
    print(market, 'fiyatı gelen:', len(frames), f'{time.time() - t0:.0f} sn', flush=True)
    if len(frames) < 20:
        raise RuntimeError(f'{market}: çok az veri geldi ({len(frames)})')
    C, H, L, V = panel(frames)
    summary, charts, cd = compute(C, H, L, V, names, market)
    write(root, market, summary, charts, cd)
    print(market, 'yazıldı:', len(summary['hisseler']), 'hisse', f'{time.time() - t0:.0f} sn', flush=True)


if __name__ == '__main__':
    root = sys.argv[1] if len(sys.argv) > 1 else 'hisse'
    markets = (sys.argv[2] if len(sys.argv) > 2 else 'bist,abd').split(',')
    errors = []
    for m in markets:
        try:
            run(m.strip(), root)
        except Exception as e:
            print('HATA', m, e, file=sys.stderr)
            errors.append(m)
    if len(errors) == len(markets):
        sys.exit(1)
