import numpy as np
import pandas as pd


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/window, adjust=False).mean()

    rs = avg_gain / (avg_loss + 1e-12)

    return 100 - (100 / (1 + rs))


def _macd(close: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()

    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()

    return macd_line, signal_line, macd_line - signal_line


def _atr(high, low, close, window=14):
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    return tr.ewm(alpha=1/window, adjust=False).mean()


def _adx(high, low, close, window=14):
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where(
        (up_move > down_move) & (up_move > 0),
        up_move,
        0.0
    )

    minus_dm = np.where(
        (down_move > up_move) & (down_move > 0),
        down_move,
        0.0
    )

    atr = _atr(high, low, close, window)

    plus_di = (
        100 *
        pd.Series(plus_dm, index=high.index)
        .ewm(alpha=1/window, adjust=False)
        .mean()
        /
        (atr + 1e-12)
    )

    minus_di = (
        100 *
        pd.Series(minus_dm, index=high.index)
        .ewm(alpha=1/window, adjust=False)
        .mean()
        /
        (atr + 1e-12)
    )

    dx = (
        100 *
        (plus_di - minus_di).abs()
        /
        (plus_di + minus_di + 1e-12)
    )

    return dx.ewm(alpha=1/window, adjust=False).mean()


def _stochastic(high, low, close, window=14, smooth=3):
    lowest_low = low.rolling(window).min()
    highest_high = high.rolling(window).max()

    percent_k = (
        100 *
        (close - lowest_low)
        /
        (highest_high - lowest_low + 1e-12)
    )

    return percent_k, percent_k.rolling(smooth).mean()


def _obv(close, volume):
    direction = np.sign(close.diff().fillna(0))
    return (direction * volume).cumsum()


def add_features(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    close = df['Close']
    high = df['High']
    low = df['Low']
    open_ = df['Open']
    volume = df['Volume']


    # =========================================================
    # Retornos e volatilidade
    # Curto / Médio / Longo prazo
    # =========================================================

    df['Log_Return'] = np.log(close / close.shift(1))
    df['HL_Spread'] = np.log(high / low)
    df['CO_Return'] = np.log(close / open_)

    df['Rolling_Vol'] = df['Log_Return'].rolling(20).std()
    df['Rolling_Vol_60'] = df['Log_Return'].rolling(60).std()
    df['Rolling_Vol_120'] = df['Log_Return'].rolling(120).std()

    df['Close_to_Vol'] = (
        df['Log_Return']
        /
        (df['Rolling_Vol'] + 1e-8)
    )

    df['Close_to_Vol_60'] = (
        df['Log_Return']
        /
        (df['Rolling_Vol_60'] + 1e-8)
    )

    df['Close_to_Vol_120'] = (
        df['Log_Return']
        /
        (df['Rolling_Vol_120'] + 1e-8)
    )


    # =========================================================
    # Momentum
    # =========================================================

    df['RSI_14'] = _rsi(close, 14)
    df['RSI_50'] = _rsi(close, 50)
    df['RSI_100'] = _rsi(close, 100)

    macd_line, signal_line, hist = _macd(close)

    df['MACD'] = macd_line / close
    df['MACD_Signal'] = signal_line / close
    df['MACD_Hist'] = hist / close

    df['ROC_10'] = close.pct_change(10) * 100
    df['ROC_30'] = close.pct_change(30) * 100
    df['ROC_60'] = close.pct_change(60) * 100

    percent_k, percent_d = _stochastic(high, low, close)

    df['Stoch_K'] = percent_k
    df['Stoch_D'] = percent_d


    # =========================================================
    # Tendência
    # =========================================================

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema100 = close.ewm(span=100, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()


    df['EMA20_50_Diff'] = (ema20 - ema50) / close
    df['EMA50_200_Diff'] = (ema50 - ema200) / close

    df['Close_to_EMA20'] = (close - ema20) / close
    df['Close_to_EMA100'] = (close - ema100) / close
    df['Close_to_EMA200'] = (close - ema200) / close


    df['ADX_14'] = _adx(high, low, close, 14)
    df['ADX_50'] = _adx(high, low, close, 50)


    # =========================================================
    # Volatilidade
    # =========================================================

    atr14 = _atr(high, low, close, 14)
    atr50 = _atr(high, low, close, 50)
    atr100 = _atr(high, low, close, 100)

    df['ATR_Pct'] = atr14 / close
    df['ATR50_Pct'] = atr50 / close
    df['ATR100_Pct'] = atr100 / close


    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()

    ma50 = close.rolling(50).mean()
    std50 = close.rolling(50).std()


    df['BB_Width'] = (4 * std20) / (ma20 + 1e-12)

    df['BB_Position'] = (
        close - (ma20 - 2 * std20)
    ) / (4 * std20 + 1e-12)


    df['BB50_Width'] = (4 * std50) / (ma50 + 1e-12)

    df['BB50_Position'] = (
        close - (ma50 - 2 * std50)
    ) / (4 * std50 + 1e-12)



    # =========================================================
    # Volume
    # =========================================================

    obv = _obv(close, volume)

    df['OBV_ROC'] = (
        obv.diff(10)
        /
        (volume.rolling(10).sum() + 1e-12)
    )

    df['OBV_ROC_30'] = (
        obv.diff(30)
        /
        (volume.rolling(30).sum() + 1e-12)
    )

    df['OBV_ROC_60'] = (
        obv.diff(60)
        /
        (volume.rolling(60).sum() + 1e-12)
    )


    df['Relative_Volume'] = (
        volume
        /
        (volume.rolling(20).mean() + 1e-12)
    )

    df['Relative_Volume_60'] = (
        volume
        /
        (volume.rolling(60).mean() + 1e-12)
    )


    return df