"""Atlas Sinyal - hisse senedi verisi (Borsa İstanbul ve ABD).

GitHub Actions'ta çalışır. Her pazar için:
  1. Hisse listesi (ABD: nasdaqtrader, BIST: TradingView tarayıcısı) ve şirket bilgileri
     (sektör, piyasa değeri, F/K, bilanço tarihi, analist hedef fiyatı: TradingView tarayıcısı).
  2. Yahoo Finance'ten 5 yıllık günlük fiyatlar; piyasa ortamı için endeks, kur ve VIX.
  3. Göstergeler: momentum, RSI, MACD, EMA 20/50/200, oynaklık, hacim, sektöre göre güç,
     büyüklük, bilanço benzeri olaylar (hacim patlaması + sert hareket) ve sonrası.
  4. Kural sinyali (-5..+5; +3 ve üstü AL, -3 ve altı SAT).
  5. Yapay zeka, iki ufuk (5 ve 20 işlem günü): hisse piyasadan (o günkü hisselerin
     ortancasından) daha iyi gider mi? Lojistik regresyon, karar ağaçları ve ikisinin
     ortalaması yarışır; kazanan ayrı bir dönemde seçilir, görülmemiş son 6 ayda test edilir.
  6. Hedef fiyat: tahmin diliminin geçmişteki ortalama getirisi ve hissenin oynaklığıyla
     beklenen fiyat ve yaklaşık %68'lik aralık; aralığın testte tutma oranı da yazılır.
  7. Karne (dün ve geçen hafta) ve "Haftanın 10 hissesi" sanal portföyü (geçmiş test + canlı).
Çıktı (veri dalı hisse-veri):
  hisse/{bist,abd}.json        : liste, modeller, karne, portföy
  hisse/portfoy_{bist,abd}.json: canlı portföy durumu
  hisse/g/{bist,abd}_X.json    : grafik için son 120 günlük kapanışlar (X = ilk harf)
"""
import io, json, math, os, re, sys, time, urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

UA = {'User-Agent': 'Mozilla/5.0 (AtlasSinyal veri gorevi)'}
H_FWD = 5          # kısa ufuk (işlem günü)
H_LONG = 20        # uzun ufuk
CHART_DAYS = 120
HISTORY = '5y'
# Her gün hisseler arasında sıraya çevrilen (kesitsel) özellikler:
FEATURES = ['r1', 'r5', 'r10', 'r20', 'r60', 'r120', 'rsi', 'rsi_d5', 'macd', 'e20', 'e50', 'e200', 'atr',
            'vol20', 'volr', 'vr', 'dvol', 'hi52', 'lo20', 'rel20', 'gap',
            'sec_r20', 'rel_sec20', 'rel_sec5', 'size', 'ev_ret', 'ev_drift']
# Olduğu gibi kullanılan özellikler (ham oynaklık, piyasa rejimi, olaydan beri geçen gün):
RAW_BASE = ['atr', 'vol20', 'mkt_r5', 'mkt_r20', 'mkt_up', 'mkt_vol', 'ev_days']
MAX_NAN = 7        # bir örnekte en çok bu kadar eksik özellik olabilir
ENV = {
    'bist': {'XU100.IS': 'endeks', 'USDTRY=X': 'kur'},
    'abd': {'^GSPC': 'endeks', '^VIX': 'vix'},
}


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




# ------------------------------------------------------------------ şirket bilgileri ve piyasa ortamı

TV_COLS = ['name', 'sector', 'market_cap_basic', 'price_earnings_ttm', 'earnings_release_next_date',
           'price_target_average']


def fundamentals(market):
    """TradingView tarayıcısından toplu şirket bilgisi. Alınamazsa boş sözlük (model yine çalışır)."""
    tv_market = 'turkey' if market == 'bist' else 'america'
    out = {}
    for cols in (TV_COLS, TV_COLS[:4], TV_COLS[:2]):
        body = json.dumps({'filter': [{'left': 'type', 'operation': 'equal', 'right': 'stock'}],
                           'markets': [tv_market], 'columns': cols, 'range': [0, 12000]}).encode()
        try:
            js = json.loads(http(f'https://scanner.tradingview.com/{tv_market}/scan', body, tries=2))
        except Exception as e:
            print('UYARI: şirket bilgisi alınamadı', cols, e, file=sys.stderr)
            continue
        for row in js.get('data', []):
            d = dict(zip(cols, row.get('d', [])))
            sym = (d.get('name') or '').replace('.', '-')
            if not sym:
                continue
            nxt = d.get('earnings_release_next_date')
            out.setdefault(sym, {}).update({
                'sektor': d.get('sector') or None,
                'pd': d.get('market_cap_basic'),
                'fk': d.get('price_earnings_ttm'),
                'bilanco': (datetime.fromtimestamp(nxt, timezone.utc).strftime('%Y-%m-%d')
                            if isinstance(nxt, (int, float)) and nxt > 0 else None),
                'analist': d.get('price_target_average'),
            })
        print(market, 'şirket bilgisi:', len(out), 'hisse, sütunlar:', len(cols), flush=True)
        break
    return out


def fix_splits(C, H, L, V, lo=0.89, hi=1.12):
    """BIST'te günlük fiyat limiti ±%10'dur; bundan büyük sıçramalar bedelsiz sermaye artırımı ya da
    bölünmenin düzeltilmemiş halidir. Sıçramadan önceki fiyatlar oranla ölçeklenir (hacim tersine)."""
    C, H, L, V = C.copy(), H.copy(), L.copy(), V.copy()
    fixed = 0
    for col in C.columns:
        c = C[col].to_numpy(dtype=float).copy()
        idx = np.where(np.isfinite(c))[0]
        if len(idx) < 2:
            continue
        v = c[idx]
        r = v[1:] / v[:-1]
        bad = np.where((r < lo) | (r > hi))[0]
        if not len(bad):
            continue
        h, l, vol = (X[col].to_numpy(dtype=float).copy() for X in (H, L, V))
        for k in bad:
            cut = idx[k] + 1          # sıçramanın olduğu gün; öncesi ölçeklenir
            f = r[k]
            c[:cut] *= f; h[:cut] *= f; l[:cut] *= f; vol[:cut] /= f
            fixed += 1
        C[col] = c; H[col] = h; L[col] = l; V[col] = vol
    print('düzeltilen fiyat sıçraması:', fixed, flush=True)
    return C, H, L, V


def env_series(market, index):
    """Piyasa ortamı: endeks, kur ya da VIX günlük kapanışları (tarih dizinine hizalı)."""
    import yfinance as yf
    out = {}
    for sym, key in ENV[market].items():
        try:
            df = yf.download(sym, period=HISTORY, interval='1d', auto_adjust=True, progress=False)
            c = df['Close']
            if isinstance(c, pd.DataFrame):
                c = c.iloc[:, 0]
            c.index = pd.to_datetime(c.index).tz_localize(None).normalize()
            out[key] = c.reindex(index).ffill()
            print(market, 'ortam', sym, int(out[key].notna().sum()), 'gün', flush=True)
        except Exception as e:
            print('UYARI: ortam verisi alınamadı', sym, e, file=sys.stderr)
    return out


# ------------------------------------------------------------------ göstergeler

def features(C, H, L, V, sectors=None, mcap=None, env=None):
    ema = lambda x, n: x.ewm(span=n, adjust=False, min_periods=n).mean()
    lc = np.log(C)
    f = {}
    f['r1'] = lc.diff(1); f['r5'] = lc.diff(5); f['r10'] = lc.diff(10); f['r20'] = lc.diff(20)
    f['r60'] = lc.diff(60); f['r120'] = lc.diff(120)
    d = C.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    rsi = rsi.where(dn > 0, 100.0).where(up.notna())
    f['rsi'] = rsi
    f['rsi_d5'] = rsi - rsi.shift(5)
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
    lr = lc.diff()
    f['vol20'] = lr.rolling(20, min_periods=15).std()
    f['volr'] = f['vol20'] / lr.rolling(60, min_periods=40).std()
    f['dvol'] = np.log((C * V).rolling(20, min_periods=10).mean() + 1)
    f['lo20'] = C / C.rolling(20, min_periods=15).min() - 1
    f['gap'] = np.log(C / H.rolling(5, min_periods=3).max())

    def bcast(series):
        a = series.to_numpy(dtype=float)
        return pd.DataFrame(np.repeat(a[:, None], C.shape[1], axis=1), index=C.index, columns=C.columns)

    f['mkt_r5'] = bcast(f['r5'].median(axis=1)); f['mkt_r20'] = bcast(f['r20'].median(axis=1))
    f['mkt_up'] = bcast((f['r1'] > 0).sum(axis=1) / f['r1'].notna().sum(axis=1).clip(lower=1))
    f['mkt_vol'] = bcast(f['r1'].std(axis=1))

    # Sektör: sektör ortancası momentum ve hissenin sektörüne göre gücü.
    sec = pd.Series({t: (sectors or {}).get(t) or 'Diğer' for t in C.columns})
    sec_r20 = pd.DataFrame(np.nan, index=C.index, columns=C.columns)
    sec_r5 = pd.DataFrame(np.nan, index=C.index, columns=C.columns)
    for name, cols in sec.groupby(sec).groups.items():
        cols = list(cols)
        m20 = f['r20'][cols].median(axis=1); m5 = f['r5'][cols].median(axis=1)
        sec_r20[cols] = np.repeat(m20.to_numpy()[:, None], len(cols), axis=1)
        sec_r5[cols] = np.repeat(m5.to_numpy()[:, None], len(cols), axis=1)
    f['sec_r20'] = sec_r20
    f['rel_sec20'] = f['r20'] - sec_r20
    f['rel_sec5'] = f['r5'] - sec_r5

    # Büyüklük: bugünkü piyasa değeri / bugünkü fiyat = hisse adedi; geçmiş değer = fiyat x adet.
    if mcap:
        last = C.ffill().iloc[-1]
        shares = pd.Series({t: (mcap.get(t) or np.nan) / last[t] if last[t] else np.nan for t in C.columns})
        f['size'] = np.log(C * shares)
    else:
        f['size'] = pd.DataFrame(np.nan, index=C.index, columns=C.columns)

    # Olay (bilanço benzeri): hacim 50 günlük ortalamanın 3 katı ve günlük hareket %4'ten büyük.
    vavg = V.rolling(50, min_periods=20).mean().shift(1)
    E = (V > 3 * vavg) & (f['r1'].abs() > 0.04)
    n = len(C.index)
    pos = pd.DataFrame(np.where(E.to_numpy(), np.arange(n)[:, None], np.nan), index=C.index, columns=C.columns).ffill()
    days = np.arange(n)[:, None] - pos.to_numpy()
    ev_ret = f['r1'].where(E).ffill()
    ev_drift = lc - lc.where(E).ffill()
    recent = days <= 60
    f['ev_days'] = pd.DataFrame(np.where(recent, days, 61.0), index=C.index, columns=C.columns)
    f['ev_ret'] = ev_ret.where(recent, 0.0)
    f['ev_drift'] = ev_drift.where(recent, 0.0)

    # Piyasa ortamı (endeks, kur, VIX).
    env_keys = []
    for key, s in (env or {}).items():
        if s is None or s.notna().sum() < 100:
            continue
        ls = np.log(s)
        if key == 'vix':
            f['env_vix'] = bcast(s); f['env_vix_d5'] = bcast(s - s.shift(5)); env_keys += ['env_vix', 'env_vix_d5']
        else:
            f[f'env_{key}_r5'] = bcast(ls.diff(5)); f[f'env_{key}_r20'] = bcast(ls.diff(20))
            f[f'env_{key}_e50'] = bcast(s / s.ewm(span=50, adjust=False, min_periods=50).mean() - 1)
            env_keys += [f'env_{key}_r5', f'env_{key}_r20', f'env_{key}_e50']
    return f, (e20, e50), RAW_BASE + env_keys


def rule_score(f, e20, e50):
    s = (np.sign(f['e50']).fillna(0) + np.sign(e20 - e50).fillna(0) + np.sign(f['macd']).fillna(0)
         + np.sign(f['r20']).fillna(0))
    r = f['rsi']
    s = s + ((r > 50) & (r < 70)).astype(int) - ((r < 50) & (r > 30)).astype(int)
    return s.clip(-5, 5)


def to_matrix(f, raw, dates, tickers):
    """Kesitsel yüzdelik sıra (-0.5..0.5) + ham özellikler: gün x hisse x özellik."""
    mats = []
    for k in FEATURES:
        x = f[k].loc[dates, tickers]
        mats.append((x.rank(axis=1, pct=True) - 0.5).to_numpy(dtype=np.float32))
    for k in raw:
        mats.append(f[k].loc[dates, tickers].to_numpy(dtype=np.float32))
    return np.stack(mats, axis=-1)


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


def fit_model(kind, Xa, ya, iters=None):
    if kind == 'logit':
        return ('logit', fit_logit(np.nan_to_num(Xa[:, :len(FEATURES)]), ya))
    if kind == 'ort':
        return ('ort', (fit_model('logit', Xa, ya), fit_model('gb', Xa, ya, iters)))
    from sklearn.ensemble import HistGradientBoostingClassifier
    params = dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=800, l2_regularization=1.0,
                  max_features=0.7, random_state=7)
    if iters is None:
        m = HistGradientBoostingClassifier(max_iter=600, early_stopping=True, validation_fraction=0.15,
                                           n_iter_no_change=30, **params)
    else:
        m = HistGradientBoostingClassifier(max_iter=max(int(iters), 20), early_stopping=False, **params)
    m.fit(Xa, ya)
    return ('gb', m)


def model_prob(model, Xa):
    kind, m = model
    if kind == 'logit':
        return predict(m, np.nan_to_num(Xa[:, :len(FEATURES)]))
    if kind == 'ort':
        return (model_prob(m[0], Xa) + model_prob(m[1], Xa)) / 2
    return m.predict_proba(Xa)[:, 1]


def day_rank(p, d):
    """Her gün kendi içinde yüzdelik sıra (0..1)."""
    return pd.Series(p).groupby(d).rank(pct=True).to_numpy()


def score_set(p, y, up, fr, d):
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


METHOD_NAMES = {'logit': 'lojistik regresyon', 'gb': 'karar ağaçları (gradient boosting)',
                'ort': 'lojistik regresyon + karar ağaçları ortalaması'}


def compute(C, H, L, V, names, market, now=None, info=None, env=None, prev_port=None):
    now = now or datetime.now(timezone.utc)
    info = info or {}
    C = C.dropna(how='all', axis=1)
    tickers = list(C.columns)
    H, L, V = H[tickers], L[tickers], V[tickers]
    alive = C.tail(10).notna().any()
    sectors = {t: (info.get(t) or {}).get('sektor') for t in tickers}
    mcap = {t: (info.get(t) or {}).get('pd') for t in tickers if (info.get(t) or {}).get('pd')}
    f, (e20, e50), raw = features(C, H, L, V, sectors, mcap, env)
    score = rule_score(f, e20, e50)
    dates = C.index
    n_days = len(dates)
    dv = (C * V).rolling(20, min_periods=10).mean()
    X = to_matrix(f, raw, dates, tickers)
    nf = X.shape[-1]
    feat_ok = np.isfinite(X).sum(axis=-1) >= nf - MAX_NAN
    dv_rank = dv.rank(axis=1, pct=True).to_numpy()
    liq_ok = dv_rank > 0.2
    # Portföy için daha güvenli evren: BIST'te en likit %30 ve günlük oynaklığı %6'nın altında
    # (taban serisine giren küçük hisseleri dışarıda tutar); ABD'de 5$ üstü, oynaklık %8 altı.
    atr_now = f['atr'].to_numpy()
    if market == 'bist':
        pick_ok = (dv_rank > 0.7) & (atr_now < 0.06)
    else:
        pick_ok = (dv_rank > 0.5) & (C.to_numpy() >= 5.0) & (atr_now < 0.08)
    dv_ok = dv.to_numpy() > 0
    vol = f['vol20'].to_numpy()
    rng = np.random.default_rng(7)
    first = 260
    W = 126
    print(market, 'özellik sayısı', nf, 'ortam', [k for k in raw if k.startswith('env_')], flush=True)

    def horizon(h):
        F = np.log(C.shift(-h) / C).to_numpy()
        moved = np.isfinite(F) & (np.abs(F) > 1e-9)
        with np.errstate(all='ignore'):
            med = np.nanmedian(np.where(moved, F, np.nan), axis=1)[:, None]
        valid = feat_ok & moved & dv_ok & np.isfinite(med)
        Y = F > med
        UP = F > 0
        test_start = n_days - h - W
        val_start = test_start - h - W

        def rows(d0, d1, cap=1_200_000):
            m = valid[d0:d1] & liq_ok[d0:d1]
            idx = np.argwhere(m)
            if len(idx) > cap:
                idx = idx[np.sort(rng.choice(len(idx), cap, replace=False))]
            d, j = idx[:, 0] + d0, idx[:, 1]
            return X[d, j], Y[d, j].astype(float), UP[d, j].astype(float), F[d, j], d, j

        out = {'info': {'ufuk_gun': h, 'hedef': 'piyasayi_gecme'}, 'model': None, 'backtest': [],
               'excess': np.zeros(10), 'drift': 0.0, 'z': 1.0}
        if val_start - h <= first + 250:
            Xa, ya, *_ = rows(first, n_days - 2 * h)
            if len(ya) > 1000:
                out['model'] = fit_model('logit', Xa, ya)
            return out
        # 1) Doğrulama döneminde yöntem seçimi.
        Xtr, ytr, *_ = rows(first, val_start - h)
        Xva, yva, uva, fva, dva, jva = rows(val_start, test_start - h, cap=10**8)
        models, probs = {}, {}
        for kind in ('logit', 'gb'):
            try:
                models[kind] = fit_model(kind, Xtr, ytr)
                probs[kind] = model_prob(models[kind], Xva)
            except Exception as e:
                print(market, h, 'yöntem hatası', kind, e, file=sys.stderr)
        if 'logit' in probs and 'gb' in probs:
            probs['ort'] = (probs['logit'] + probs['gb']) / 2
        scores = {k: score_set(p, yva, uva, fva, dva) for k, p in probs.items()}
        for k, v in scores.items():
            print(market, f'{h}g doğrulama', k, v, flush=True)
        best = max(scores, key=lambda k: (scores[k]['auc'], scores[k]['fark']))
        iters = models['gb'][1].n_iter_ if 'gb' in models else None
        # 2) Hedef fiyat ayarı doğrulama döneminden: günlük sıra dilimine göre piyasaya göre fazla getiri,
        #    uzun dönem piyasa eğilimi ve oynaklığa göre aralık genişliği.
        rk = day_rank(probs[best], dva)
        dec = np.minimum((rk * 10).astype(int), 9)
        medv = med[dva, 0]
        excess = np.array([np.mean(fva[dec == k] - medv[dec == k]) if (dec == k).any() else 0.0 for k in range(10)])
        lab = np.isfinite(med[:, 0])
        drift = float(np.nanmean(med[max(first, n_days - h - 504):n_days - h, 0])) if lab.any() else 0.0
        sv = vol[dva, jva] * math.sqrt(h)
        okv = np.isfinite(sv) & (sv > 0)
        center_v = excess[dec] + drift
        z = float(np.quantile(np.abs(fva[okv] - center_v[okv]) / sv[okv], 0.68)) if okv.sum() > 100 else 1.0
        # 3) Seçilen yöntem doğrulama dahil yeniden eğitilir, son 6 ayda (görülmemiş) test edilir.
        Xtr2, ytr2, *_ = rows(first, test_start - h)
        mdl = fit_model(best, Xtr2, ytr2, iters)
        Xte, yte, ute, fte, dte, jte = rows(test_start, n_days - h, cap=10**8)
        pt = model_prob(mdl, Xte)
        res = score_set(pt, yte, ute, fte, dte)
        dec_t = np.minimum((day_rank(pt, dte) * 10).astype(int), 9)
        center_t = excess[dec_t] + drift
        st = vol[dte, jte] * math.sqrt(h)
        okt = np.isfinite(st) & (st > 0)
        cover = float(np.mean(np.abs(fte[okt] - center_t[okt]) <= z * st[okt])) * 100 if okt.any() else None
        err = float(np.median(np.abs(np.exp(fte) - np.exp(center_t)))) * 100
        naive = float(np.median(np.abs(np.exp(fte) - 1))) * 100
        out['info'].update(
            yontem=METHOD_NAMES[best],
            dogrulama=scores,
            test_ornek=int(len(yte)), test_baslangic=str(dates[test_start].date()),
            gecme_orani=round(float(yte.mean()) * 100, 1),
            yukselis_orani=round(float(ute.mean()) * 100, 1),
            isabet=round(float(((pt > 0.5) == (yte == 1)).mean()) * 100, 1),
            auc=res['auc'], en_iyi_yuzde10=res['ust10'], en_kotu_yuzde10=res['alt10'],
            en_iyi_yuzde10_yukselen=res['ust10_yukselen'], fark_5gun=res['fark'],
            egitim_yili=round((test_start - first) / 252, 1),
            hedef_aralik_tutma=None if cover is None else round(cover, 1),
            hedef_hata=round(err, 2), saf_hata=round(naive, 2),
            ozellik_sayisi=int(nf),
        )
        print(market, f'{h}g model testi', {k: v for k, v in out['info'].items() if k != 'dogrulama'}, flush=True)
        # 4) Geçmiş test portföyü: test döneminde her 5 günde bir modelin en iyimser 10 hissesi.
        if h == H_FWD:
            for day in range(test_start, n_days - h, h):
                k = dte == day
                if k.sum() < 30:
                    continue
                cand = np.where(k & pick_ok[dte, jte])[0]
                if len(cand) < 10:
                    continue
                top = cand[np.argsort(-pt[cand])[:10]]
                allm = valid[day]
                out['backtest'].append({
                    'tarih': str(dates[day].date()), 'bitis': str(dates[day + h].date()),
                    'getiri': round(float(np.mean(np.exp(fte[top]) - 1)) * 100, 2),
                    'piyasa': round(float(np.median(np.exp(F[day, allm]) - 1)) * 100, 2),
                    'gecen': int(np.sum(yte[top])),
                    'semboller': [tickers[j] for j in jte[top]],
                })
        # 5) Canlı tahmin için en güncel verilerle yeniden eğitim (son 2 ufuk eğitime girmez: karne temiz kalır).
        Xa, ya, *_ = rows(first, n_days - 2 * h)
        out['model'] = fit_model(best, Xa, ya, iters)
        out.update(excess=excess, drift=drift, z=z)
        return out

    hz = {h: horizon(h) for h in (H_FWD, H_LONG)}

    def p_at(h, di):
        p = np.full(len(tickers), np.nan)
        m = hz[h]['model']
        if m is None:
            return p
        ok = feat_ok[di]
        if ok.any():
            p[ok] = model_prob(m, X[di][ok])
        return p

    last = n_days - 1
    p5, p20 = p_at(H_FWD, last), p_at(H_LONG, last)

    def targets(h, p):
        o = hz[h]
        res = {}
        ok = np.isfinite(p)
        if not ok.any():
            return res
        rk = pd.Series(p[ok]).rank(pct=True).to_numpy()
        dec = np.minimum((rk * 10).astype(int), 9)
        for j, dk in zip(np.where(ok)[0], dec):
            c, sd = C.iloc[last, j], vol[last, j]
            if not (np.isfinite(c) and np.isfinite(sd)):
                continue
            mu = o['excess'][dk] + o['drift']
            w = o['z'] * sd * math.sqrt(h)
            res[j] = (c * math.exp(mu), c * math.exp(mu - w), c * math.exp(mu + w))
        return res

    t5, t20 = targets(H_FWD, p5), targets(H_LONG, p20)
    cur = lambda k: f[k].iloc[last]
    out_rows = []
    for j, t in enumerate(tickers):
        c = C[t].iloc[last]
        if not alive[t] or not np.isfinite(c):
            continue
        r1, r5 = cur('r1')[t], cur('r5')[t]
        inf = info.get(t) or {}
        a5, a20 = t5.get(j), t20.get(j)
        out_rows.append([
            t, names.get(t, t), rnd(c, 5),
            rnd((math.exp(r1) - 1) * 100, 3) if np.isfinite(r1) else None,
            rnd((math.exp(r5) - 1) * 100, 3) if np.isfinite(r5) else None,
            int(score[t].iloc[last]) if np.isfinite(score[t].iloc[last]) else 0,
            None if not np.isfinite(p5[j]) else int(round(p5[j] * 100)),
            rnd(cur('rsi')[t], 3),
            rnd(cur('e20')[t] * 100, 3), rnd(cur('e50')[t] * 100, 3), rnd(cur('e200')[t] * 100, 3),
            rnd(dv[t].iloc[last] / 1e6, 3),
            rnd(cur('atr')[t] * 100, 3),
            None if not np.isfinite(p20[j]) else int(round(p20[j] * 100)),
            inf.get('sektor'),
            rnd(inf['pd'] / 1e6, 4) if isinstance(inf.get('pd'), (int, float)) else None,
            rnd(inf['fk'], 3) if isinstance(inf.get('fk'), (int, float)) else None,
            inf.get('bilanco'),
            *(rnd(v, 5) for v in (a5 or (None, None, None))),
            *(rnd(v, 5) for v in (a20 or (None, None, None))),
            rnd(inf['analist'], 5) if isinstance(inf.get('analist'), (int, float)) else None,
        ])

    def karne(back):
        di = last - back
        if di < 220:
            return None
        sc = score.iloc[di]; p = p_at(H_FWD, di)
        ret = (C.iloc[last] / C.iloc[di] - 1) * 100
        ok = ret.notna() & np.isfinite(sc) & (ret.abs() > 1e-9)
        al = ok & (sc >= 3); sat = ok & (sc <= -3)
        pser = pd.Series(p, index=tickers)
        ok_p = ok & pser.notna()
        top_ai = pser[ok_p].nlargest(20).index
        best = sorted(sc[al].index, key=lambda t: (-sc[t], -(pser[t] if np.isfinite(pser[t]) else 0)))[:25]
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

    port = live_portfolio(prev_port, C, dates, tickers, p5, pick_ok[last] & alive.to_numpy())

    summary = {
        'surum': 3, 'pazar': market, 'guncellendi': now.strftime('%Y-%m-%dT%H:%MZ'),
        'veri_tarihi': str(dates[last].date()), 'para': 'TRY' if market == 'bist' else 'USD',
        'sutunlar': ['sembol', 'ad', 'fiyat', 'deg1', 'deg5', 'puan', 'yz', 'rsi', 'e20', 'e50', 'e200', 'hacim_m',
                     'atr', 'yz20', 'sektor', 'pd_m', 'fk', 'bilanco', 'h5', 'h5_alt', 'h5_ust', 'h20', 'h20_alt',
                     'h20_ust', 'analist'],
        'model': hz[H_FWD]['info'], 'model20': hz[H_LONG]['info'],
        'karne': {'dun': karne(1), 'hafta': karne(H_FWD)},
        'portfoy': {'canli': port, 'gecmis_test': hz[H_FWD]['backtest']},
        'hisseler': out_rows,
    }
    keep = {r[0] for r in out_rows}
    tail = C.tail(CHART_DAYS)
    charts = {}
    for t in keep:
        b = (t[0] if t[0].isalpha() else '0').upper()
        charts.setdefault(b, {})[t] = [rnd(v, 5) for v in tail[t].tolist()]
    chart_dates = [int(d.strftime('%Y%m%d')) for d in tail.index]
    return summary, charts, chart_dates


def live_portfolio(prev, C, dates, tickers, p5, ok_last):
    """Haftanın 10 hissesi: 5 işlem günü tutulur, sonra kapanır ve yenisi seçilir."""
    st = {'acik': None, 'kapanan': []}
    if isinstance(prev, dict):
        st['acik'] = prev.get('acik'); st['kapanan'] = list(prev.get('kapanan') or [])
    last = len(dates) - 1
    pos = {str(d.date()): i for i, d in enumerate(dates)}
    col = {t: j for j, t in enumerate(tickers)}
    Cn = C.to_numpy()

    def market_ret(i0, i1):
        a, b = Cn[i0], Cn[i1]
        ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (np.abs(b / np.where(a > 0, a, 1) - 1) > 1e-9)
        return float(np.median(b[ok] / a[ok] - 1)) * 100 if ok.any() else None

    def rets(syms, entry, i1):
        out = []
        for s, e in zip(syms, entry):
            j = col.get(s)
            v = Cn[i1, j] if j is not None else np.nan
            out.append(round((v / e - 1) * 100, 2) if (e and np.isfinite(v)) else None)
        return out

    op = st['acik']
    if op:
        i0 = pos.get(op.get('tarih'))
        if i0 is None or i0 == last:
            # Bulunamayan ya da bugün açılmış hafta: en güncel modelle yeniden seçilir.
            op = None
        elif last - i0 >= H_FWD:
            i1 = i0 + H_FWD
            r = rets(op['semboller'], op['giris'], i1)
            vals = [x for x in r if x is not None]
            mk = market_ret(i0, i1)
            st['kapanan'].append({
                'tarih': op['tarih'], 'bitis': str(dates[i1].date()),
                'getiri': round(float(np.mean(vals)), 2) if vals else None,
                'piyasa': None if mk is None else round(mk, 2),
                'gecen': int(sum(1 for x in vals if mk is not None and x > mk)),
                'semboller': op['semboller'], 'getiriler': r,
            })
            op = None
    if op is None:
        cand = np.where(np.isfinite(p5) & ok_last)[0]
        top = cand[np.argsort(-p5[cand])[:10]] if len(cand) >= 10 else []
        if len(top):
            op = {'tarih': str(dates[last].date()),
                  'semboller': [tickers[j] for j in top],
                  'giris': [rnd(Cn[last, j], 6) for j in top],
                  'yz': [int(round(p5[j] * 100)) for j in top]}
    st['acik'] = op
    st['kapanan'] = st['kapanan'][-52:]
    view = {'kapanan': st['kapanan'], 'acik': None}
    if op:
        i0 = pos[op['tarih']]
        r = rets(op['semboller'], op['giris'], last)
        vals = [x for x in r if x is not None]
        mk = market_ret(i0, last) if last > i0 else 0.0
        view['acik'] = {**op, 'guncel': r, 'gun': last - i0,
                        'getiri': round(float(np.mean(vals)), 2) if vals else 0.0,
                        'piyasa': None if mk is None else round(mk, 2)}
    return {'durum': st, **view}


def write(root, market, summary, charts, chart_dates):
    os.makedirs(f'{root}/g', exist_ok=True)
    for fn in os.listdir(f'{root}/g'):
        if fn.startswith(market + '_'):
            os.remove(f'{root}/g/{fn}')
    port = summary['portfoy']['canli']
    state = port.pop('durum', None)
    if state is not None:
        with open(f'{root}/portfoy_{market}.json', 'w') as fh:
            json.dump(state, fh, ensure_ascii=False, separators=(',', ':'))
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


# ------------------------------------------------------------------ altın, döviz, fonlar

ARACLAR = [  # kimlik, ad, birim, Yahoo sembolü (ya da hesaplama)
    ('gram', 'Gram altın', 'TRY', None),
    ('ceyrek', 'Çeyrek altın (hesaplanan)', 'TRY', None),
    ('ons', 'Ons altın', 'USD', 'GC=F'),
    ('gumus', 'Gram gümüş', 'TRY', None),
    ('usd', 'Dolar / TL', 'TRY', 'USDTRY=X'),
    ('eur', 'Euro / TL', 'TRY', 'EURTRY=X'),
    ('gbp', 'Sterlin / TL', 'TRY', 'GBPTRY=X'),
    ('eurusd', 'Euro / Dolar', 'USD', 'EURUSD=X'),
    ('bist100', 'BIST 100', 'TRY', 'XU100.IS'),
    ('brent', 'Brent petrol', 'USD', 'BZ=F'),
]
ONS_GRAM = 31.1034768


def piyasa(root, funds=True):
    """Altın, döviz, endeks ve (isteğe bağlı) TEFAS yatırım fonları -> hisse/piyasa.json."""
    import yfinance as yf
    path = f'{root}/piyasa.json'
    old = json.load(open(path)) if os.path.exists(path) else {}
    syms = sorted({y for *_, y in ARACLAR if y} | {'SI=F'})
    raw = {}
    for sy in syms:
        try:
            df = yf.download(sy, period='2y', interval='1d', auto_adjust=True, progress=False)
            c = df['Close']
            if isinstance(c, pd.DataFrame):
                c = c.iloc[:, 0]
            c.index = pd.to_datetime(c.index).tz_localize(None).normalize()
            raw[sy] = c.dropna()
        except Exception as e:
            print('UYARI: piyasa verisi', sy, e, file=sys.stderr)
    out = {}
    usd = raw.get('USDTRY=X')

    def put(key, name, cur, ser):
        ser = ser.dropna()
        if len(ser) < 30:
            return
        ser = ser.tail(520)
        v = ser.to_numpy(dtype=float)
        def chg(n):
            return rnd((v[-1] / v[-1 - n] - 1) * 100, 4) if len(v) > n and v[-1 - n] > 0 else None
        ytd = ser[ser.index >= pd.Timestamp(ser.index[-1].year, 1, 1)]
        out[key] = {'ad': name, 'para': cur, 'fiyat': rnd(v[-1], 6), 'tarih': str(ser.index[-1].date()),
                    'deg1': chg(1), 'deg7': chg(5), 'deg30': chg(21), 'deg365': chg(252),
                    'degyb': rnd((v[-1] / ytd.iloc[0] - 1) * 100, 4) if len(ytd) > 1 else None,
                    'baslangic': int(ser.index[0].strftime('%Y%m%d')),
                    'tarihler': [int(d.strftime('%Y%m%d')) for d in ser.index],
                    'seri': [rnd(x, 6) for x in v]}

    for key, name, cur, sy in ARACLAR:
        if sy and sy in raw:
            put(key, name, cur, raw[sy])
    if usd is not None and 'GC=F' in raw:
        gold, u = raw['GC=F'].align(usd, join='inner')
        gram = gold * u / ONS_GRAM
        put('gram', 'Gram altın', 'TRY', gram)
        # Çeyrek: 1,75 g, 22 ayar (0,916) -> 1,6038 g saf altın; kuyumcu işçiliği dahil değil.
        put('ceyrek', 'Çeyrek altın (hesaplanan)', 'TRY', gram * 1.75 * 0.9166)
    if usd is not None and 'SI=F' in raw:
        sil, u = raw['SI=F'].align(usd, join='inner')
        put('gumus', 'Gram gümüş', 'TRY', sil * u / ONS_GRAM)
    order = [k for k, *_ in ARACLAR]
    res = {'guncellendi': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
           'araclar': {k: out[k] for k in order if k in out},
           'fonlar': old.get('fonlar', []), 'fon_tarihi': old.get('fon_tarihi')}
    if funds:
        try:
            fl = tefas_funds()
            if len(fl) > 50:
                res['fonlar'] = fl
                res['fon_tarihi'] = datetime.now(timezone.utc).strftime('%Y-%m-%d')
        except Exception as e:
            print('UYARI: fon verisi alınamadı', e, file=sys.stderr)
    with open(path, 'w') as fh:
        json.dump(res, fh, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    print('piyasa yazıldı:', len(res['araclar']), 'araç,', len(res['fonlar']), 'fon', flush=True)


def tefas_funds(limit=3000):
    """TEFAS yatırım fonları (YAT): son 12 ayın fiyatlarından getiriler."""
    from tefas import Crawler
    from datetime import timedelta
    end = datetime.now(timezone.utc).date()
    start = end - timedelta(days=372)
    try:
        cr = Crawler(fund_limit=limit)
    except TypeError:
        cr = Crawler()
    df = cr.fetch(start=start.isoformat(), end=end.isoformat(), columns=['code', 'date', 'price', 'title'], kind='YAT')
    print('TEFAS satır:', len(df), flush=True)
    df = df.dropna(subset=['price'])
    df['date'] = pd.to_datetime(df['date'])
    out = []
    for code, g in df.groupby('code'):
        g = g.sort_values('date')
        g = g[g['price'] > 0]
        if len(g) < 5:
            continue
        p = g.set_index('date')['price']
        last_d, last = p.index[-1], float(p.iloc[-1])
        if (pd.Timestamp(end) - last_d).days > 10:
            continue

        def back(days):
            prev = p[p.index <= last_d - pd.Timedelta(days=days)]
            return rnd((last / float(prev.iloc[-1]) - 1) * 100, 4) if len(prev) else None

        ytd = p[p.index >= pd.Timestamp(last_d.year, 1, 1)]
        g1 = rnd((last / float(p.iloc[-2]) - 1) * 100, 4) if len(p) > 1 else None
        weekly = p.resample('W').last().dropna().tail(53)
        out.append([code, str(g['title'].iloc[-1])[:70], rnd(last, 6), g1, back(7), back(30), back(91), back(182),
                    back(365), rnd((last / float(ytd.iloc[0]) - 1) * 100, 4) if len(ytd) > 1 else None,
                    [rnd(x, 6) for x in weekly.to_numpy(dtype=float)]])
    return out


# ------------------------------------------------------------------ mevduat

MEVDUAT_VADE = [32, 46, 92, 181, 365]
MEVDUAT_TUTAR = [100000, 1000000]
# TL mevduat stopajı (GVK geçici 67; 10041 s. CB Kararı, 11444 s. Karar ile 31.12.2026'ya uzatıldı).
STOPAJ = [[182, 17.5], [365, 15.0], [100000, 10.0]]
STOPAJ_GECERLILIK = '2026-12-31'
_MEV_RE = re.compile(r'"productKey":"([^"]+)"[^{}]*?"name":"([^"]*)"[^{}]*?"bankName":"([^"]+)"[^{}]*?'
                     r'"interestRate":\{"title":"([^"]*)","text":"([^"]+)"\}')


def mevduat_teklifleri(vade, tutar):
    url = f'https://www.hesapkurdu.com/mevduat-karsilastirma/{vade}-gun-{tutar}-tl'
    html = http(url).decode('utf-8', 'replace').replace('\\"', '"')
    seen = {}
    for key, urun, banka, baslik, oran in _MEV_RE.findall(html):
        m = re.search(r'([0-9]+(?:[.,][0-9]+)?)', oran)
        if not m:
            continue
        r = float(m.group(1).replace(',', '.'))
        if not (0 < r < 150) or key in seen:
            continue
        temiz = lambda x: re.sub(r'\s+', ' ', re.sub(r'\\[rnt]', ' ', x)).strip()
        seen[key] = [temiz(banka), temiz(urun), r, 1 if 'kâr' in baslik.lower() or 'kar payı' in baslik.lower() else 0]
    return sorted(seen.values(), key=lambda x: -x[2])


def mevduat(root):
    """Bankaların vadeli TL mevduat faizleri (vade x tutar) -> hisse/mevduat.json, günlük geçmişle."""
    path = f'{root}/mevduat.json'
    old = json.load(open(path)) if os.path.exists(path) else {}
    old_off = old.get('teklifler', {})
    gecmis = old.get('gecmis', {})
    bugun = int(datetime.now(timezone.utc).strftime('%Y%m%d'))
    teklifler = {}
    for v in MEVDUAT_VADE:
        for t in MEVDUAT_TUTAR:
            k = f'{v}_{t}'
            try:
                rows = mevduat_teklifleri(v, t)
            except Exception as e:
                print('UYARI: mevduat', k, e, file=sys.stderr)
                rows = []
            if len(rows) < 3:
                if k in old_off:
                    teklifler[k] = old_off[k]
                continue
            prev = {(r[0], r[1]): r[2] for r in old_off.get(k, [])}
            teklifler[k] = [[b, u, rnd(r, 3), prev.get((b, u)), kp] for b, u, r, kp in rows]
            rates = [r for _, _, r, _ in rows]
            h = [x for x in gecmis.get(k, []) if x[0] != bugun]
            h.append([bugun, rnd(max(rates), 3), rnd(float(np.median(rates)), 3)])
            gecmis[k] = h[-400:]
            time.sleep(1.5)
    if not teklifler:
        print('UYARI: mevduat verisi gelmedi', file=sys.stderr)
        return
    res = {'guncellendi': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
           'kaynak': 'hesapkurdu.com', 'vadeler': MEVDUAT_VADE, 'tutarlar': MEVDUAT_TUTAR,
           'stopaj': STOPAJ, 'stopaj_gecerlilik': STOPAJ_GECERLILIK,
           'teklifler': teklifler, 'gecmis': gecmis}
    with open(path, 'w') as fh:
        json.dump(res, fh, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    print('mevduat yazıldı:', {k: len(v) for k, v in teklifler.items()}, flush=True)


def run(market, root):
    t0 = time.time()
    if market == 'bist':
        names = bist_universe(); suffix = '.IS'
    else:
        names = us_universe(); suffix = ''
    print(market, 'liste:', len(names), flush=True)
    info = fundamentals(market)
    frames = download(sorted(names), suffix)
    print(market, 'fiyatı gelen:', len(frames), f'{time.time() - t0:.0f} sn', flush=True)
    if len(frames) < 20:
        raise RuntimeError(f'{market}: çok az veri geldi ({len(frames)})')
    C, H, L, V = panel(frames)
    # Kaynak bazı günleri yalnız birkaç hisse için verebiliyor (ör. 15.12.2026). Hisselerin yarısından
    # azının fiyatı olan günler panelden tamamen atılır; yoksa günlük değişim ve göstergeler boş kalır.
    cnt = C.notna().sum(axis=1)
    full = cnt >= 0.5 * cnt.tail(30).max()
    if (~full).any() and full.any():
        print(market, 'eksik günler atıldı:', [str(d.date()) for d in C.index[~full]][-10:], flush=True)
        C, H, L, V = (X.loc[full] for X in (C, H, L, V))
    # Seans sürerken çalışırsa bugünün yarım mumunu kullanma.
    now = datetime.now(timezone.utc)
    close_utc = 15.5 if market == 'bist' else 21.0
    if len(C) and C.index[-1].date() == now.date() and now.hour + now.minute / 60 < close_utc:
        print(market, 'seans sürüyor, bugünkü yarım gün atıldı', flush=True)
        C, H, L, V = (X.iloc[:-1] for X in (C, H, L, V))
    if market == 'bist':
        C, H, L, V = fix_splits(C, H, L, V)
    env = env_series(market, C.index)
    prev = None
    pp = f'{root}/portfoy_{market}.json'
    if os.path.exists(pp):
        try:
            prev = json.load(open(pp))
        except Exception:
            prev = None
    summary, charts, cd = compute(C, H, L, V, names, market, info=info, env=env, prev_port=prev)
    old_n = 0
    try:
        old_n = len(json.load(open(f'{root}/{market}.json')).get('hisseler', []))
    except Exception:
        pass
    if old_n >= 50 and len(summary['hisseler']) < 0.6 * old_n:
        raise RuntimeError(f"{market}: yeni veri eksik ({len(summary['hisseler'])} hisse, önceki {old_n}); eski veri korundu")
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
            import traceback; traceback.print_exc()
            print('HATA', m, e, file=sys.stderr)
            errors.append(m)
        # Altın-döviz-fon ve mevduat, hisse adımı başarısız olsa da güncellenir.
        try:
            piyasa(root, funds=(m.strip() == 'bist'))
        except Exception as e:
            print('UYARI: piyasa adımı', e, file=sys.stderr)
        try:
            mevduat(root)
        except Exception as e:
            print('UYARI: mevduat adımı', e, file=sys.stderr)
    if len(errors) == len(markets):
        sys.exit(1)
