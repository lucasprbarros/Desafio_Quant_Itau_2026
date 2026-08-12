"""
Backtest simples, event-driven, comparando a estratégia de reversão contra o CDI.

COMO FUNCIONA (leia antes de rodar):
- Reaproveita o sinal já validado em reversal_rule_backtest.py (EMA50_200_Diff
  abaixo do 30º percentil causal do próprio ativo).
- Cada evento disparado vira uma "operação": entra no dia t0, sai no dia t1
  (já calculados pela tríplice barreira), com o retorno `ret` já salvo em
  Labels/*_labels.csv -- não precisamos recalcular o caminho do preço dia a
  dia, só usamos o retorno já resolvido de cada operação.
- SIMPLIFICAÇÃO IMPORTANTE (documentar no relatório): o valor de uma posição
  aberta fica constante até o dia da saída, onde o ganho/perda é realizado de
  uma vez. Não fazemos marcação a mercado diária da posição aberta -- é uma
  simplificação aceitável dado o prazo, mas é uma limitação real do backtest.
- Capital não alocado em nenhuma operação rende CDI todo dia (juros compostos).
- CUSTO DE TRANSAÇÃO: cada operação paga um custo fixo (%) uma vez, aplicado
  sobre o retorno da operação -- representa a corretagem/taxas de ENTRADA +
  SAÍDA somadas (por isso é maior que uma perna só). Ajuste TRANSACTION_COST
  conforme a faixa real da sua corretora (0,1%-0,3% é razoável para B3).
- POSIÇÃO: cada operação nova recebe uma fração fixa do capital TOTAL no
  momento (POSITION_SIZE_FRACTION), limitado a um número máximo de operações
  simultâneas (MAX_CONCURRENT_POSITIONS) -- evita concentrar tudo de uma vez
  se vários sinais dispararem no mesmo período.

CDI: por enquanto usa uma taxa ANUAL APROXIMADA constante (ver CDI_ANNUAL_RATE
abaixo) -- É UM PLACEHOLDER. Assim que vocês tiverem a série diária real do
Selic/CDI (via macro.py, API do BACEN), troque a função `daily_cdi_return()`
para usar essa série de verdade. Rodar hoje com a aproximação já permite ver
a curva funcionando; trocar por dados reais é a tarefa de amanhã.

Uso: python backtest_simple.py
(rodar na raiz do projeto, onde estão Series/ e Labels/)
"""
import glob
import os
import numpy as np
import pandas as pd
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'src'))

from features import add_features

from features import add_features

SERIES_DIR = "Series"
LABELS_DIR = "Labels"

CAUSAL_WINDOW_MIN_PERIODS = 100
QUANTILE_THRESHOLD = 0.30

TRANSACTION_COST = 0.002          # 0,2% por operação (entrada+saída somadas) -- ajuste pra sua realidade
POSITION_SIZE_FRACTION = 0.10     # 10% do capital total por operação nova
MAX_CONCURRENT_POSITIONS = 6      # trava de concentração -- não deixa abrir posições ilimitadas

CDI_ANNUAL_RATE = 0.11            # PLACEHOLDER -- troque pela série real do BACEN quando integrar macro.py
INITIAL_CAPITAL = 1.0             # capital normalizado (1.0 = 100%); a curva é sempre em % de crescimento


def daily_cdi_return(rate_annual=CDI_ANNUAL_RATE):
    """Retorno diário do CDI, convertendo a taxa anual (252 dias úteis).
    TODO: substituir por uma série diária real (ex.: DataFrame indexado por
    data com a taxa Selic/CDI do dia, do macro.py) quando disponível."""
    return (1 + rate_annual) ** (1 / 252) - 1


def load_signal_events(asset_stem: str) -> pd.DataFrame:
    """Mesma lógica do reversal_rule_backtest.py: identifica quais eventos
    tiveram o sinal de reversão disparado, com limiar causal."""
    price_path = os.path.join(SERIES_DIR, f"{asset_stem}.csv")
    label_path = os.path.join(LABELS_DIR, f"{asset_stem}_labels.csv")
    if not (os.path.exists(price_path) and os.path.exists(label_path)):
        return None

    df = pd.read_csv(price_path, parse_dates=["Date"]).set_index("Date")
    df = add_features(df)

    labels = pd.read_csv(label_path, parse_dates=["Date"]).set_index("Date")
    labels["t1"] = pd.to_datetime(labels["t1"])

    causal_threshold = (
        df["EMA50_200_Diff"]
        .expanding(min_periods=CAUSAL_WINDOW_MIN_PERIODS)
        .quantile(QUANTILE_THRESHOLD)
        .shift(1)
    )

    merged = labels.join(df[["EMA50_200_Diff"]], how="left")
    merged["threshold"] = causal_threshold.reindex(merged.index)
    merged["signal"] = merged["EMA50_200_Diff"] < merged["threshold"]
    merged["asset"] = asset_stem

    return merged.dropna(subset=["EMA50_200_Diff", "threshold", "ret", "t1"])


def build_trade_list() -> pd.DataFrame:
    asset_stems = sorted(
        os.path.splitext(os.path.basename(p))[0]
        for p in glob.glob(os.path.join(SERIES_DIR, "*.csv"))
    )

    all_events = []
    for stem in asset_stems:
        events = load_signal_events(stem)
        if events is not None and len(events) > 0:
            all_events.append(events)

    combined = pd.concat(all_events)
    trades = combined.loc[combined["signal"]].reset_index()
    trades = trades.rename(columns={"Date": "t0"})
    trades = trades[["t0", "t1", "asset", "ret"]].sort_values("t0").reset_index(drop=True)
    trades["net_ret"] = trades["ret"] - TRANSACTION_COST
    return trades


def run_backtest(trades: pd.DataFrame):
    if len(trades) == 0:
        raise ValueError("Nenhuma operação disparada -- confira o sinal/dados.")

    start_date = trades["t0"].min()
    end_date = trades["t1"].max()
    calendar = pd.bdate_range(start_date, end_date)

    cash = INITIAL_CAPITAL
    open_positions = []  # cada item: {"exit_date": ..., "size": ..., "net_ret": ...}

    # agenda de entradas por data (pode haver mais de uma no mesmo dia)
    entries_by_date = {}
    for _, row in trades.iterrows():
        entries_by_date.setdefault(row["t0"], []).append(row)

    cdi_curve = []
    strategy_curve = []
    cdi_capital = INITIAL_CAPITAL
    daily_cdi = daily_cdi_return()

    for day in calendar:
        # 1) fecha posições que vencem hoje -- realiza o ganho/perda
        still_open = []
        for pos in open_positions:
            if pos["exit_date"] <= day:
                cash += pos["size"] * (1 + pos["net_ret"])
            else:
                still_open.append(pos)
        open_positions = still_open

        # 2) capital em caixa rende CDI hoje
        cash *= (1 + daily_cdi)
        cdi_capital *= (1 + daily_cdi)  # curva de referência: 100% CDI o tempo todo

        # 3) abre novas posições que entram hoje, se houver capacidade
        for row in entries_by_date.get(day, []):
            if len(open_positions) >= MAX_CONCURRENT_POSITIONS:
                continue  # sinal ignorado por falta de capacidade -- documentar isso
            total_capital = cash + sum(p["size"] for p in open_positions)
            size = POSITION_SIZE_FRACTION * total_capital
            if size > cash:
                continue  # sem caixa suficiente -- pula a operação
            cash -= size
            open_positions.append({
                "exit_date": row["t1"],
                "size": size,
                "net_ret": row["net_ret"],
            })

        total_capital = cash + sum(p["size"] for p in open_positions)
        strategy_curve.append((day, total_capital))
        cdi_curve.append((day, cdi_capital))

    strategy_df = pd.DataFrame(strategy_curve, columns=["date", "capital"]).set_index("date")
    cdi_df = pd.DataFrame(cdi_curve, columns=["date", "capital"]).set_index("date")
    return strategy_df, cdi_df


def compute_metrics(equity: pd.Series, label: str):
    daily_ret = equity.pct_change().dropna()
    total_return = equity.iloc[-1] / equity.iloc[0] - 1
    n_years = (equity.index[-1] - equity.index[0]).days / 365.25
    annual_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else np.nan
    annual_vol = daily_ret.std() * np.sqrt(252)

    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    max_drawdown = drawdown.min()

    print(f"--- {label} ---")
    print(f"  Retorno total: {total_return:+.2%}")
    print(f"  Retorno anualizado: {annual_return:+.2%}")
    print(f"  Volatilidade anualizada: {annual_vol:.2%}")
    print(f"  Máximo drawdown: {max_drawdown:.2%}")
    return {
        "total_return": total_return,
        "annual_return": annual_return,
        "annual_vol": annual_vol,
        "max_drawdown": max_drawdown,
    }


def main():
    print("Construindo lista de operações a partir do sinal de reversão...")
    trades = build_trade_list()
    print(f"Total de operações: {len(trades)}")
    print(f"Período: {trades['t0'].min().date()} a {trades['t1'].max().date()}")
    print()

    print("Rodando simulação (capital vs. CDI)...")
    strategy_df, cdi_df = run_backtest(trades)
    print()

    strategy_metrics = compute_metrics(strategy_df["capital"], "ESTRATÉGIA (reversão)")
    print()
    cdi_metrics = compute_metrics(cdi_df["capital"], "CDI (100% do tempo)")
    print()

    excess_return = strategy_metrics["annual_return"] - cdi_metrics["annual_return"]
    sharpe_like = excess_return / strategy_metrics["annual_vol"] if strategy_metrics["annual_vol"] > 0 else np.nan
    print(f"Retorno em excesso ao CDI (a.a.): {excess_return:+.2%}")
    print(f"Sharpe (excesso sobre CDI / vol da estratégia): {sharpe_like:.3f}")

    # salva pra plotar depois / colar no relatório
    out = strategy_df.join(cdi_df, lsuffix="_estrategia", rsuffix="_cdi")
    out.to_csv("backtest_equity_curve.csv")
    print("\nCurva de capital salva em backtest_equity_curve.csv (pra plotar no relatório)")


if __name__ == "__main__":
    main()