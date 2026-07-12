import numpy as np
import pandas as pd


def compute_realized_vol(close: pd.Series, window: int = 20) -> pd.Series:
    """Volatilidade realizada: desvio padrão (rolling) dos log-retornos, anualizada."""
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(window=window).std() * np.sqrt(252)


def add_regime(
    df: pd.DataFrame,
    vol_col: str = None,
    window: int = 20,
    n_regimes: int = 2,
    min_periods: int = 252,
) -> pd.DataFrame:
    """Classifica cada linha em um regime de volatilidade (0 = baixa, 1 = alta,
    ou 0/1/2 para baixa/média/alta se n_regimes=3), com base nos quantis
    HISTÓRICOS (expanding, sem look-ahead) da própria volatilidade realizada do ativo.

    Parâmetros
    ----------
    df : DataFrame indexado por Date, contendo 'Close' (ou já uma coluna de vol).
    vol_col : se você já tem uma coluna de volatilidade pronta (ex: 'Rolling_Vol'
        do features.py), passe o nome dela aqui para reusar em vez de recalcular.
    window : janela do rolling std, se for calcular a vol do zero.
    n_regimes : 2 (baixa/alta) ou 3 (baixa/média/alta).
    min_periods : quantos dias mínimos de histórico antes de começar a classificar
        (evita quantis instáveis no início da série). Default ~1 ano útil.
    """
    df = df.copy()

    if vol_col is not None:
        vol = df[vol_col]
    else:
        vol = compute_realized_vol(df["Close"], window=window)

    if n_regimes == 2:
        # quantil expanding (só olha o passado até t, nunca o futuro)
        threshold = vol.expanding(min_periods=min_periods).quantile(0.5)
        regime = (vol > threshold).astype(float)
        regime[vol.isna() | threshold.isna()] = np.nan
    elif n_regimes == 3:
        q_low = vol.expanding(min_periods=min_periods).quantile(1 / 3)
        q_high = vol.expanding(min_periods=min_periods).quantile(2 / 3)
        regime = pd.Series(np.nan, index=vol.index)
        regime[vol <= q_low] = 0
        regime[(vol > q_low) & (vol <= q_high)] = 1
        regime[vol > q_high] = 2
        regime[vol.isna() | q_low.isna()] = np.nan
    else:
        raise ValueError("n_regimes deve ser 2 ou 3.")

    df["Volatility_Regime"] = regime
    df["Realized_Vol"] = vol
    return df