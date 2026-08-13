"""
Backtest simples, event-driven, comparando a estratégia de reversão 
contra o CDI e contra um cenário Buy & Hold.

COMO FUNCIONA:
- Reaproveita o sinal já validado em reversal_rule_backtest.py.
- Compara a performance dinâmica (sinais) contra a posse passiva (Buy & Hold).
- Custos de transação aplicados em ambas as abordagens para lisura do teste.
"""
import glob
import os
import sys
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'src'))

from features import add_features

SERIES_DIR = "Series"
LABELS_DIR = "Labels"
DI_CSV_PATH = os.path.join(BASE_DIR, "src", "di.csv")

CAUSAL_WINDOW_MIN_PERIODS = 100
QUANTILE_THRESHOLD = 0.30

TRANSACTION_COST = 0.002          
POSITION_SIZE_FRACTION = 0.10     
MAX_CONCURRENT_POSITIONS = 10     # Universo de 10 ativos

CDI_ANNUAL_RATE_FALLBACK = 0.11   
INITIAL_CAPITAL = 1.0             

# =============================================================================
# FUNÇÃO DE AUDITORIA DE DADOS
# =============================================================================

def auditar_dados(df: pd.DataFrame, nome_tabela: str = "Tabela"):
    """Realiza uma verificação de integridade no DataFrame."""
    print(f"\n--- AUDITORIA DE DADOS: {nome_tabela} ---")
    if df is None or df.empty:
        print("[ALERTA] A tabela fornecida está vazia ou é nula!")
        print("-" * 40)
        return

    duplicados = df.index.duplicated().sum()
    if duplicados > 0:
        print(f"[ALERTA] Foram encontrados {duplicados} índices/datas duplicados!")
    else:
        print("[OK] Nenhum índice duplicado encontrado.")

    nans_totais = df.isna().sum().sum()
    if nans_totais > 0:
        print(f"[ALERTA] Foram encontrados {nans_totais} valores vazios (NaN)!")
    else:
        print("[OK] Nenhum valor vazio (NaN) encontrado.")
    print("-" * 40)


# =============================================================================
# FUNÇÕES PARA GESTÃO DO DI E DADOS
# =============================================================================

def fetch_and_save_di(start_date="02/06/2020", end_date="30/06/2026"):
    url = f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.12/dados?formato=json&dataInicial={start_date}&dataFinal={end_date}"
    response = requests.get(url)
    response.raise_for_status() 
    df = pd.DataFrame(response.json())
    df['data'] = pd.to_datetime(df['data'], format='%d/%m/%Y')
    df['valor'] = df['valor'].astype(float)
    df = df.rename(columns={'data': 'Date', 'valor': 'DI'})
    df = df.set_index('Date')
    os.makedirs(os.path.dirname(DI_CSV_PATH), exist_ok=True)
    df.to_csv(DI_CSV_PATH)
    return df

def load_di_series() -> pd.DataFrame:
    if not os.path.exists(DI_CSV_PATH):
        fetch_and_save_di()
    df = pd.read_csv(DI_CSV_PATH, parse_dates=["Date"]).set_index("Date")
    df = df[~df.index.duplicated(keep='first')] 
    df = df.dropna(subset=['DI']).sort_index()                        
    return df

def daily_di_return(di_value_pct: float) -> float:
    return di_value_pct / 100.0


# =============================================================================
# ESTRATÉGIA ORIGINAL E LÓGICA DE EVENTOS
# =============================================================================

def load_signal_events(asset_stem: str) -> pd.DataFrame:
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
        if events is not None and not events.empty:
            all_events.append(events)
            
    if not all_events:
        return pd.DataFrame()

    combined = pd.concat(all_events)
    trades = combined.loc[combined["signal"]].reset_index()
    trades = trades.rename(columns={"Date": "t0"})
    trades = trades[["t0", "t1", "asset", "ret"]].sort_values("t0").reset_index(drop=True)
    trades["net_ret"] = trades["ret"] - TRANSACTION_COST
    return trades

def run_backtest(trades: pd.DataFrame):
    if len(trades) == 0:
        raise ValueError("Nenhuma operação disparada -- confira o sinal/dados.")

    di_df = load_di_series()
    start_date = trades["t0"].min()
    end_date = trades["t1"].max()
    
    valid_dates_mask = (di_df.index >= start_date) & (di_df.index <= end_date)
    calendar = di_df.loc[valid_dates_mask].index

    cash = INITIAL_CAPITAL
    open_positions = [] 
    entries_by_date = {}
    
    for _, row in trades.iterrows():
        entries_by_date.setdefault(row["t0"], []).append(row)

    cdi_curve = []
    strategy_curve = []
    cdi_capital = INITIAL_CAPITAL
    
    controls = {
        "total_signals": len(trades),
        "executed_trades": 0,
        "ignored_by_max_positions": 0,
        "ignored_by_cash": 0
    }
    executed_trades_list = [] 

    for day in calendar:
        still_open = []
        for pos in open_positions:
            if pos["exit_date"] <= day:
                cash += pos["size"] * (1 + pos["net_ret"])
            else:
                still_open.append(pos)
        open_positions = still_open

        daily_cdi = daily_di_return(di_df.loc[day, "DI"])
        cash *= (1 + daily_cdi)
        cdi_capital *= (1 + daily_cdi) 

        for row in entries_by_date.get(day, []):
            if len(open_positions) >= MAX_CONCURRENT_POSITIONS:
                controls["ignored_by_max_positions"] += 1
                continue 
                
            total_capital = cash + sum(p["size"] for p in open_positions)
            size = POSITION_SIZE_FRACTION * total_capital
            
            if size > cash:
                controls["ignored_by_cash"] += 1
                continue 
                
            cash -= size
            open_positions.append({
                "exit_date": row["t1"],
                "size": size,
                "net_ret": row["net_ret"],
            })
            controls["executed_trades"] += 1
            executed_trades_list.append({"asset": row["asset"], "net_ret": row["net_ret"]})

        total_capital = cash + sum(p["size"] for p in open_positions)
        strategy_curve.append((day, total_capital))
        cdi_curve.append((day, cdi_capital))

    strategy_df = pd.DataFrame(strategy_curve, columns=["date", "capital_estrategia"]).set_index("date")
    cdi_df = pd.DataFrame(cdi_curve, columns=["date", "capital_di"]).set_index("date")
    return strategy_df, cdi_df, controls, pd.DataFrame(executed_trades_list)


# =============================================================================
# ESTRATÉGIA BUY AND HOLD (BASELINE)
# =============================================================================

def run_buy_and_hold(series_dir: str, start_date: pd.Timestamp, end_date: pd.Timestamp, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Simula uma alocação estática no portfólio completo com peso igual (equal-weight)
    no primeiro dia, mantendo os ativos até o final, deduzindo os custos de transação globais.
    """
    asset_stems = sorted(
        os.path.splitext(os.path.basename(p))[0]
        for p in glob.glob(os.path.join(series_dir, "*.csv"))
    )
    
    prices = {}
    for stem in asset_stems:
        price_path = os.path.join(series_dir, f"{stem}.csv")
        df = pd.read_csv(price_path, parse_dates=["Date"]).set_index("Date")
        
        col_close = next((c for c in df.columns if 'close' in c.lower()), df.columns[3])
        prices[stem] = df[col_close]
        
    bnh_df = pd.DataFrame(prices)
    bnh_df = bnh_df.loc[start_date:end_date]
    bnh_df = bnh_df.reindex(calendar).ffill().bfill()
    
    num_assets = len(bnh_df.columns)
    weight = INITIAL_CAPITAL / num_assets
    
    asset_capital = (bnh_df.div(bnh_df.iloc[0])) * (weight * (1 - TRANSACTION_COST))
    bnh_curve = asset_capital.sum(axis=1)
    
    return pd.DataFrame({"capital_bnh": bnh_curve}, index=calendar)


# =============================================================================
# MÉTRICAS E ANÁLISE COMPORTAMENTAL
# =============================================================================

def compute_drawdown_details(equity_series: pd.Series):
    running_max = equity_series.cummax()
    drawdown = (equity_series - running_max) / running_max
    max_drawdown = drawdown.min()
    if max_drawdown == 0:
        return 0.0, None, None, None
    trough_date = drawdown.idxmin()
    start_date = equity_series.loc[:trough_date].idxmax()
    recovery_mask = equity_series.loc[trough_date:] >= equity_series.loc[start_date]
    recovery_date = recovery_mask.idxmax() if recovery_mask.any() else None
    return max_drawdown, start_date, trough_date, recovery_date

def compute_sharpe(asset_returns: pd.Series, risk_free_returns: pd.Series):
    excess = asset_returns - risk_free_returns
    mean_excess = excess.mean()
    std_excess = excess.std()
    
    if std_excess == 0 or pd.isna(std_excess):
        return mean_excess, 0.0, 0.0, np.nan, excess
        
    sharpe = (mean_excess / std_excess) * np.sqrt(252)
    ann_vol_excess = std_excess * np.sqrt(252)
    return mean_excess, std_excess, ann_vol_excess, sharpe, excess

def calculate_annual_table(strategy_df: pd.DataFrame, bnh_df: pd.DataFrame, cdi_df: pd.DataFrame) -> pd.DataFrame:
    df = strategy_df.join(bnh_df).join(cdi_df)
    df['year'] = df.index.year
    
    annual_data = []
    for year, group in df.groupby('year'):
        strat_ret = group['capital_estrategia'].iloc[-1] / group['capital_estrategia'].iloc[0] - 1
        bnh_ret = group['capital_bnh'].iloc[-1] / group['capital_bnh'].iloc[0] - 1
        di_ret = group['capital_di'].iloc[-1] / group['capital_di'].iloc[0] - 1
        
        annual_data.append({
            "Ano": year, 
            "Estratégia": strat_ret, 
            "Buy & Hold": bnh_ret,
            "DI": di_ret, 
            "Alfa (Estrat. - B&H)": strat_ret - bnh_ret
        })
        
    return pd.DataFrame(annual_data).set_index("Ano")

def print_final_ablation_table(strat_metrics: dict, bnh_metrics: dict, di_metrics: dict):
    """
    Imprime uma tabela de ablação final consolidada formatada em Markdown.
    Inclui os 3 cenários e uma nota explicativa sobre os modelos de ML.
    """
    print("\n" + "="*80)
    print("📋 TABELA DE ABLAÇÃO FINAL (Pronta para copiar para o Relatório Markdown)")
    print("="*80 + "\n")
    
    print("| Métrica | Estratégia (Com Sinal) | Buy-and-Hold (Sem Sinal) | Benchmark (DI) |")
    print("| :--- | :--- | :--- | :--- |")
    
    print(f"| Retorno Anualizado | {strat_metrics['ann_ret']:+.2%} | {bnh_metrics['ann_ret']:+.2%} | {di_metrics['ann_ret']:+.2%} |")
    print(f"| Volatilidade (a.a.) | {strat_metrics['ann_vol']:.2%} | {bnh_metrics['ann_vol']:.2%} | N/A |")
    print(f"| Índice Sharpe | {strat_metrics['sharpe']:.2f} | {bnh_metrics['sharpe']:.2f} | N/A |")
    print(f"| Max Drawdown | {strat_metrics['mdd']:.2%} | {bnh_metrics['mdd']:.2%} | N/A |")
    print(f"| Calmar Ratio | {strat_metrics['calmar']:.2f} | {bnh_metrics['calmar']:.2f} | N/A |")
    
    print("\n*Nota: Modelos de Machine Learning (GRU, Regressão Logística, XGBoost) foram testados em etapas paralelas do projeto. Todos apresentaram uma Área Sob a Curva (AUC) de aproximadamente 0.50 (nível de chance aleatória), indicando que não geram um sinal direcional confiável neste contexto de dados. Por esse motivo, não foram incluídos no backtest de portfólio.*")
    print("\n" + "="*80)

def print_metrics(strategy_df, cdi_df, bnh_df, controls, exec_trades_df):
    strat_eq = strategy_df["capital_estrategia"]
    bnh_eq = bnh_df["capital_bnh"]
    di_eq = cdi_df["capital_di"]
    
    strat_ret_daily = strat_eq.pct_change().dropna()
    bnh_ret_daily = bnh_eq.pct_change().dropna()
    di_ret_daily = di_eq.pct_change().dropna()
    
    n_years = (strat_eq.index[-1] - strat_eq.index[0]).days / 365.25
    
    # 1. Estratégia
    strat_tot_ret = strat_eq.iloc[-1] / strat_eq.iloc[0] - 1
    strat_ann_ret = (1 + strat_tot_ret) ** (1 / n_years) - 1 if n_years > 0 else np.nan
    strat_ann_vol = strat_ret_daily.std() * np.sqrt(252)
    strat_mdd, _, _, _ = compute_drawdown_details(strat_eq)
    strat_calmar = strat_ann_ret / abs(strat_mdd) if strat_mdd != 0 else np.nan
    _, _, _, strat_sharpe, _ = compute_sharpe(strat_ret_daily, di_ret_daily)
    
    # 2. Buy & Hold
    bnh_tot_ret = bnh_eq.iloc[-1] / bnh_eq.iloc[0] - 1
    bnh_ann_ret = (1 + bnh_tot_ret) ** (1 / n_years) - 1 if n_years > 0 else np.nan
    bnh_ann_vol = bnh_ret_daily.std() * np.sqrt(252)
    bnh_mdd, _, _, _ = compute_drawdown_details(bnh_eq)
    bnh_calmar = bnh_ann_ret / abs(bnh_mdd) if bnh_mdd != 0 else np.nan
    _, _, _, bnh_sharpe, _ = compute_sharpe(bnh_ret_daily, di_ret_daily)
    
    # 3. Benchmark (DI)
    di_tot_ret = di_eq.iloc[-1] / di_eq.iloc[0] - 1
    di_ann_ret = (1 + di_tot_ret) ** (1 / n_years) - 1 if n_years > 0 else np.nan

    comp_dict = {
        "Métrica": ["Retorno Total", "Ret. Anualizado", "Vol. (a.a.)", "Max Drawdown", "Calmar Ratio", "Sharpe vs DI"],
        "Estratégia": [f"{strat_tot_ret:+.2%}", f"{strat_ann_ret:+.2%}", f"{strat_ann_vol:.2%}", f"{strat_mdd:.2%}", f"{strat_calmar:.2f}", f"{strat_sharpe:.2f}"],
        "Buy & Hold": [f"{bnh_tot_ret:+.2%}", f"{bnh_ann_ret:+.2%}", f"{bnh_ann_vol:.2%}", f"{bnh_mdd:.2%}", f"{bnh_calmar:.2f}", f"{bnh_sharpe:.2f}"],
        "DI (Benchmark)": [f"{di_tot_ret:+.2%}", f"{di_ann_ret:+.2%}", "N/A", "N/A", "N/A", "N/A"]
    }
    
    print("\n" + "="*60)
    print("QUADRO COMPARATIVO: ESTRATÉGIA vs BUY & HOLD vs DI")
    print("="*60)
    print(pd.DataFrame(comp_dict).set_index("Métrica").to_string())
    
    print("\n--- CONTROLO DE OPERAÇÕES (ESTRATÉGIA) ---")
    print(f"Total de Sinais Gerados: {controls['total_signals']}")
    print(f"Executadas: {controls['executed_trades']}")
    print(f"Ignoradas (Falta de Caixa): {controls['ignored_by_cash']}")
    print(f"Ignoradas (Limite Posições): {controls['ignored_by_max_positions']}")

    print("\n--- ANÁLISE ANUAL ---")
    annual_df = calculate_annual_table(strategy_df, bnh_df, cdi_df)
    print(annual_df.map(lambda x: f"{x:+.2%}"))

    print("\n--- ANÁLISE POR ATIVO (Apenas Estratégia) ---")
    if not exec_trades_df.empty:
        asset_stats = exec_trades_df.groupby('asset').agg(
            Operacoes=('net_ret', 'count'),
            Retorno_Medio=('net_ret', 'mean')
        )
        asset_stats['Retorno_Medio'] = asset_stats['Retorno_Medio'].apply(lambda x: f"{x:+.2%}")
        print(asset_stats)
    else:
        print("Nenhuma operação executada.")
        
    strat_metrics = {
        'ann_ret': strat_ann_ret,
        'ann_vol': strat_ann_vol,
        'sharpe': strat_sharpe,
        'mdd': strat_mdd,
        'calmar': strat_calmar
    }
    bnh_metrics = {
        'ann_ret': bnh_ann_ret,
        'ann_vol': bnh_ann_vol,
        'sharpe': bnh_sharpe,
        'mdd': bnh_mdd,
        'calmar': bnh_calmar
    }
    di_metrics = {
        'ann_ret': di_ann_ret
    }
    
    print_final_ablation_table(strat_metrics, bnh_metrics, di_metrics)


def main():
    print("Construindo lista de operações a partir do sinal de reversão...")
    trades = build_trade_list()
    auditar_dados(trades, nome_tabela="Lista de Operações (Trades)")
    
    if trades.empty:
        print("Nenhuma operação encontrada nos dados atuais.")
        return
        
    print("A simular estratégia dinâmica e Benchmark DI...")
    strategy_df, cdi_df, controls, exec_trades_df = run_backtest(trades)
    
    if strategy_df is None:
        return
    
    print("A calcular baseline Buy & Hold...")
    start_date = strategy_df.index.min()
    end_date = strategy_df.index.max()
    bnh_df = run_buy_and_hold(SERIES_DIR, start_date, end_date, strategy_df.index)

    auditar_dados(strategy_df, nome_tabela="Curva de Capital - Estratégia")
    auditar_dados(bnh_df, nome_tabela="Curva de Capital - Buy & Hold")
        
    print_metrics(strategy_df, cdi_df, bnh_df, controls, exec_trades_df)

    out = strategy_df.join(bnh_df).join(cdi_df)
    out.to_csv("backtest_equity_curve.csv")

    # =========================================================================
    # GERAÇÃO DO GRÁFICO (Atualizado com Sombreado de Drawdown e Alta Resolução)
    # =========================================================================
    plt.figure(figsize=(10, 6))
    
    # 1. Desenhar as 3 Curvas
    plt.plot(out.index, out["capital_estrategia"], label="Estratégia", color="blue", linewidth=1.5)
    plt.plot(out.index, out["capital_bnh"], label="Buy & Hold (Equiponderado)", color="green", linestyle="-.", alpha=0.8)
    plt.plot(out.index, out["capital_di"], label="DI (Caixa Livre)", color="orange", linestyle="--")
    
    # 2. Destacar o período de Max Drawdown com sombreado cinzento
    try:
        dd_start = pd.to_datetime('2024-04-16')
        dd_end = pd.to_datetime('2024-11-22')
        # Utilizamos plt.axvspan para colorir o intervalo no eixo x
        plt.axvspan(dd_start, dd_end, color='gray', alpha=0.2, label='Drawdown (Estratégia: Abr/24 - Nov/24)')
    except Exception as e:
        print(f"Aviso: Não foi possível aplicar o sombreado do drawdown ({e}).")

    # 3. Formatação Final do Gráfico
    plt.title("Evolução do Capital: Estratégia vs. Buy-and-Hold vs. DI")
    plt.xlabel("Data")
    plt.ylabel("Capital (1.0 = Base)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    # 4. Guardar com Alta Resolução (300 DPI) para o relatório
    plt.savefig("backtest_equity_curve.png", dpi=300)
    print("\n[SUCESSO] Gráfico 'backtest_equity_curve.png' gerado com sucesso (300 DPI)!")

if __name__ == "__main__":
    main()