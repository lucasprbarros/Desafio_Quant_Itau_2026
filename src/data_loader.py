import os
import pandas as pd
import yfinance as yf


def download_assets(tickers: dict, start_date: str, end_date: str, series_dir: str) -> pd.DataFrame:
    """Baixa histórico diário (OHLCV) de cada ativo e salva um CSV por ativo em series_dir.
    Retorna um DataFrame resumo (empresa, ticker, linhas, inicio, fim)."""
    os.makedirs(series_dir, exist_ok=True)

    resumo = []
    for empresa, ticker in tickers.items():
        print(f"Baixando {empresa} ({ticker})...")
        try:
            df = yf.Ticker(ticker).history(start=start_date, end=end_date, auto_adjust=True)
        except Exception as e:
            print(f"  ERRO ao baixar {ticker}: {e}")
            continue

        if df.empty:
            print(f"  ATENÇÃO: nenhum dado retornado para {ticker}")
            continue

        df = df.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]]
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)

        out_path = os.path.join(series_dir, f"{ticker.replace('.', '_')}.csv")
        df.to_csv(out_path, index=False)
        print(f"  Salvo em {out_path}  ({len(df)} linhas, {df['Date'].min().date()} a {df['Date'].max().date()})")

        resumo.append({
            "empresa": empresa, "ticker": ticker, "linhas": len(df),
            "inicio": df["Date"].min().date(), "fim": df["Date"].max().date(),
        })

    return pd.DataFrame(resumo)