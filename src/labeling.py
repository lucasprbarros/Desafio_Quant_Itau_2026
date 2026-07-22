import os
import glob
import pandas as pd
import numpy as np

def get_daily_vol(close: pd.Series, span0: int = 100) -> pd.Series:
    """Volatilidade diária via EWMA dos retornos (Snippet 3.1)."""
    df0 = close.index.searchsorted(close.index - pd.Timedelta(days=1))
    df0 = df0[df0 > 0]
    df0 = pd.Series(close.index[df0 - 1], index=close.index[close.shape[0] - df0.shape[0]:])
    df0 = close.loc[df0.index] / close.loc[df0.values].values - 1
    return df0.ewm(span=span0).std()


def cusum_filter(close: pd.Series, threshold) -> pd.DatetimeIndex:
    """Filtro CUSUM simétrico para gerar os eventos (tEvents) (Snippet 2.4)."""
    t_events, s_pos, s_neg = [], 0, 0
    diff = close.pct_change().dropna()  # retorno, não diferença absoluta -- casa unidade com get_daily_vol
    is_series = isinstance(threshold, pd.Series)

    for t in diff.index:
        if is_series:
            h = threshold.loc[t] if t in threshold.index else np.nan
        else:
            h = threshold
        if pd.isna(h):
            continue
        s_pos = max(0, s_pos + diff.loc[t])
        s_neg = min(0, s_neg + diff.loc[t])
        if s_neg < -h:
            s_neg = 0
            t_events.append(t)
        elif s_pos > h:
            s_pos = 0
            t_events.append(t)
    return pd.DatetimeIndex(t_events)


def add_vertical_barrier(t_events: pd.DatetimeIndex, close: pd.Series, num_bars: int = 5) -> pd.Series:
    """Define t1 (barreira vertical / limite de tempo) num_bars barras à frente."""
    idx_pos = close.index.searchsorted(t_events)
    t1 = []
    for t, pos in zip(t_events, idx_pos):
        target_pos = pos + num_bars
        t1.append(close.index[target_pos] if target_pos < len(close) else pd.NaT)
    return pd.Series(t1, index=t_events, name='t1')


def apply_pt_sl_on_t1(close: pd.Series, events: pd.DataFrame, pt_sl: list) -> pd.DataFrame:
    """Aplica as 3 barreiras e retorna o primeiro toque de cada uma (Snippet 3.2)."""
    out = events[['t1']].copy(deep=True)

    pt = pt_sl[0] * events['trgt'] if pt_sl[0] > 0 else pd.Series(index=events.index, dtype=float)
    sl = -pt_sl[1] * events['trgt'] if pt_sl[1] > 0 else pd.Series(index=events.index, dtype=float)

    for loc, t1 in events['t1'].fillna(close.index[-1]).items():
        df0 = close[loc:t1]
        df0 = (df0 / close[loc] - 1) * events.at[loc, 'side']
        out.loc[loc, 'sl'] = df0[df0 < sl[loc]].index.min() if not pd.isna(sl[loc]) else pd.NaT
        out.loc[loc, 'pt'] = df0[df0 > pt[loc]].index.min() if not pd.isna(pt[loc]) else pd.NaT

    return out


def get_events(close, t_events, pt_sl, trgt, min_ret=0.0, t1=None, side=None) -> pd.DataFrame:
    """Monta o dataframe de eventos e aplica a barreira tripla (Snippet 3.3, single-thread)."""
    trgt = trgt.reindex(t_events).dropna()
    trgt = trgt[trgt > min_ret]

    if t1 is None:
        t1 = pd.Series(pd.NaT, index=t_events)

    if side is None:
        side_ = pd.Series(1.0, index=trgt.index)
        pt_sl_ = [pt_sl, pt_sl] if not isinstance(pt_sl, (list, tuple)) else pt_sl
    else:
        side_ = side.reindex(trgt.index)
        pt_sl_ = pt_sl

    events = pd.concat({'t1': t1.reindex(trgt.index), 'trgt': trgt, 'side': side_}, axis=1).dropna(subset=['trgt'])

    df0 = apply_pt_sl_on_t1(close, events, pt_sl_)
    first_touch = df0[['sl', 'pt', 't1']].dropna(how='all')
    events['t1'] = first_touch.min(axis=1)
    # qual barreira foi tocada primeiro: 'sl', 'pt' ou 't1' (vertical/tempo)
    events['barrier'] = first_touch.idxmin(axis=1)

    if side is None:
        events = events.drop('side', axis=1)

    return events


def get_bins(events: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    events_ = events.dropna(subset=['t1'])
    px = events_.index.union(events_['t1'].values).drop_duplicates()
    px = close.reindex(px, method='bfill')

    out = pd.DataFrame(index=events_.index)
    out['ret'] = px.loc[events_['t1'].values].values / px.loc[events_.index] - 1
    out['t1'] = events_['t1']          # <-- ADICIONADO: necessário para purge no validation.py
    out['barrier'] = events_['barrier']  # qual barreira resolveu o evento: 'sl', 'pt' ou 't1'

    if 'side' in events_:
        out['ret'] *= events_['side']

    out['bin'] = np.sign(out['ret'])
    # rótulo 0 = evento resolvido pela barreira vertical (tempo), não pelo sinal do retorno
    out.loc[out['barrier'] == 't1', 'bin'] = 0
    if 'side' in events_:
        out['side'] = events_['side']

    return out


def run_pipeline_for_asset(csv_path, span0=20, cusum_mult=1.0, num_bars_vertical=5,
                            pt_sl=(1, 1), min_ret=0.0, scale_by_horizon=True) -> pd.DataFrame:
    """Pipeline completo: getDailyVol -> CUSUM -> vertical barrier -> triple barrier -> getBins.

    scale_by_horizon: se True (padrão), a largura das barreiras horizontais (trgt) é
        escalada por sqrt(num_bars_vertical), seguindo a regra clássica de que a
        volatilidade cresce com a raiz do tempo (random walk). Isso é essencial quando
        num_bars_vertical é grande (médio/longo prazo) -- sem escalar, a barreira
        horizontal fica do tamanho de 1 dia enquanto o preço caminha por dezenas de
        dias, e ela é estourada quase sempre nos primeiros dias, distorcendo os
        rótulos. Para horizontes curtos (poucos dias) o efeito é pequeno, mas para
        horizontes longos ele é decisivo.
    """
    name = os.path.splitext(os.path.basename(csv_path))[0]

    df = pd.read_csv(csv_path, parse_dates=['Date']).sort_values('Date')
    df = df.drop_duplicates(subset='Date').set_index('Date')
    close = df['Close'].astype(float)

    daily_vol = get_daily_vol(close, span0=span0)
    t_events = cusum_filter(close, daily_vol * cusum_mult)

    if len(t_events) == 0:
        print(f"[{name}] Nenhum evento CUSUM disparado -- ajuste cusum_mult/span0.")
        return pd.DataFrame()

    t1 = add_vertical_barrier(t_events, close, num_bars=num_bars_vertical)

    # largura das barreiras horizontais: vol diária escalada para o horizonte da barreira vertical
    trgt = daily_vol * np.sqrt(num_bars_vertical) if scale_by_horizon else daily_vol

    events = get_events(close, t_events, pt_sl=list(pt_sl), trgt=trgt,
                         min_ret=min_ret, t1=t1, side=None)

    bins = get_bins(events, close)
    bins.insert(0, 'asset', name)
    bins.index.name = "Date"
    return bins


def label_all_assets(series_dir: str, labels_dir: str, params: dict) -> pd.DataFrame:
    """Roda run_pipeline_for_asset para todos os CSVs em series_dir e salva os rótulos.
    Retorna o DataFrame combinado com os rótulos de todos os ativos."""
    os.makedirs(labels_dir, exist_ok=True)
    csv_files = sorted(glob.glob(os.path.join(series_dir, '*.csv')))
    all_bins = []

    for path in csv_files:
        bins = run_pipeline_for_asset(path, **params)
        if not bins.empty:
            asset = bins['asset'].iloc[0]
            out_path = os.path.join(labels_dir, f"{asset}_labels.csv")
            bins.to_csv(out_path)
            print(f"[{asset}] {len(bins)} eventos rotulados -> {out_path} | "
                  f"distribuição: {bins['bin'].value_counts().to_dict()}")
            all_bins.append(bins)

    if not all_bins:
        print("Nenhum evento rotulado em nenhum ativo.")
        return pd.DataFrame()

    combined = pd.concat(all_bins)
    combined.to_csv(os.path.join(labels_dir, 'all_assets_labels.csv'))
    print(f"\nTotal de eventos rotulados: {len(combined)}")
    return combined
