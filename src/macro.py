import pandas as pd
import yfinance as yf
import requests
import numpy as np


def _download_yf_series(ticker: str, start_date: str, end_date: str, col_name: str) -> pd.DataFrame:
    df = yf.Ticker(ticker).history(start=start_date, end=end_date, auto_adjust=True)
    df = df.reset_index()[["Date", "Close"]].rename(columns={"Close": col_name})
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    return df


def download_ibovespa(start_date: str, end_date: str) -> pd.DataFrame:
    """Ibovespa (^BVSP) via Yahoo Finance."""
    return _download_yf_series("^BVSP", start_date, end_date, "Ibovespa")


def download_usdbrl(start_date: str, end_date: str) -> pd.DataFrame:
    """USD/BRL (BRL=X) via Yahoo Finance."""
    return _download_yf_series("BRL=X", start_date, end_date, "USD_BRL")


def download_selic(start_date: str, end_date: str) -> pd.DataFrame:
    """Selic diária (série 11 do SGS/BCB) via API pública do Banco Central.
    Documentação: https://dadosabertos.bcb.gov.br/dataset/11-taxa-de-juro---selic
    """
    url = (
        "https://api.bcb.gov.br/dados/serie/bcdata.sgs.11/dados"
        f"?formato=json&dataInicial={pd.to_datetime(start_date).strftime('%d/%m/%Y')}"
        f"&dataFinal={pd.to_datetime(end_date).strftime('%d/%m/%Y')}"
    )
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    df = pd.DataFrame(data)
    df["Date"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
    df["Selic"] = df["valor"].astype(float)
    return df[["Date", "Selic"]]


def download_all_macro(start_date: str, end_date: str) -> pd.DataFrame:
    """Baixa Ibovespa, USD/BRL e Selic e junta tudo num único DataFrame por Date."""
    ibov = download_ibovespa(start_date, end_date)
    usd = download_usdbrl(start_date, end_date)
    selic = download_selic(start_date, end_date)

    macro = ibov.merge(usd, on="Date", how="outer").merge(selic, on="Date", how="outer")
    macro = macro.sort_values("Date").reset_index(drop=True)

    # Selic e câmbio não fecham em todo dia útil de bolsa (feriados diferentes,
    # ou defasagem de divulgação) -- preenche pra frente, mantendo causalidade.
    macro[["Ibovespa", "USD_BRL", "Selic"]] = macro[["Ibovespa", "USD_BRL", "Selic"]].ffill()
    return macro


def add_macro(df: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
    left = df.reset_index().copy()
    right = macro_df.copy()

    # Garante o mesmo tipo de datetime para ambos
    left["Date"] = pd.to_datetime(left["Date"]).dt.tz_localize(None)
    right["Date"] = pd.to_datetime(right["Date"]).dt.tz_localize(None)

    left["Date"] = left["Date"].values.astype("datetime64[ns]")
    right["Date"] = right["Date"].values.astype("datetime64[ns]")

    left = left.sort_values("Date")
    right = right.sort_values("Date")

    merged = pd.merge_asof(
        left,
        right,
        on="Date",
        direction="backward"
    )

    merged = merged.set_index("Date")

    # transforma níveis (não-estacionários) em retornos/variações
    merged['Ibov_Return'] = np.log(merged['Ibovespa'] / merged['Ibovespa'].shift(1))
    merged['USD_Return'] = np.log(merged['USD_BRL'] / merged['USD_BRL'].shift(1))
    merged['Selic_Diff'] = merged['Selic'].diff()

    return merged