"""
Backtest simples, event-driven, comparando a estratégia de reversão contra o CDI.

COMO FUNCIONA:
- Reaproveita o sinal já validado em reversal_rule_backtest.py (EMA50_200_Diff
  abaixo do 30º percentil causal do próprio ativo).
- Cada evento disparado vira uma "operação": entra no dia t0, sai no dia t1
  (já calculados pela tríplice barreira).

LIMITAÇÃO IMPORTANTE - MARCAÇÃO A MERCADO:
- O valor de uma posição aberta fica constante até o dia da saída (t1), onde
  o ganho/perda é realizado de uma vez. NÃO FAZEMOS marcação a mercado diária.
- Motivo: Como os rótulos ('ret' e 't1') vêm de uma Tríplice Barreira, utilizar
  fechamentos diários para desenhar o miolo da operação geraria distorções em
  relação ao momento exato em que o stop/take foi atingido.

CUSTO DE TRANSAÇÃO: aplicado uma vez (entrada + saída somadas).
POSIÇÃO: Fração fixa do capital total no momento, limitado a MAX_CONCURRENT_POSITIONS.
BENCHMARK: Utiliza a série real da Taxa DI da B3, extraída via BCB SGS 12.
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
MAX_CONCURRENT_POSITIONS = 15   

CDI_ANNUAL_RATE_FALLBACK = 0.11   
INITIAL_CAPITAL = 1.0             

# =============================================================================
# FUNÇÃO DE AUDITORIA DE DADOS
# =============================================================================

def auditar_dados(df: pd.DataFrame, nome_tabela: str = "Tabela"):
    """
    Realiza uma verificação de integridade no DataFrame, buscando
    por datas/índices duplicados e valores ausentes (NaN).
    """
    print(f"\n--- AUDITORIA DE DADOS: {nome_tabela} ---")
    if df is None or df.empty:
        print("[ALERTA] A tabela fornecida está vazia ou é nula!")
        print("-" * 40)
        return

    # 1. Verifica duplicidade no índice (ex: datas repetidas)
    duplicados = df.index.duplicated().sum()
    if duplicados > 0:
        print(f"[ALERTA] Foram encontrados {duplicados} índices/datas duplicados!")
    else:
        print("[OK] Nenhum índice duplicado encontrado.")

    # 2. Verifica a existência de valores vazios (NaN)
    nans_totais = df.isna().sum().sum()
    if nans_totais > 0:
        print(f"[ALERTA] Foram encontrados {nans_totais} valores vazios (NaN)!")
        colunas_com_nan = df.isna().sum()
        print("  Detalhe por coluna:")
        print(colunas_com_nan[colunas_com_nan > 0])
    else:
        print("[OK] Nenhum valor vazio (NaN) encontrado.")

    print("-" * 40)

# =============================================================================
# FUNÇÕES PARA GESTÃO DO DI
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
    df = df.dropna(subset=['DI'])               
    df = df.sort_index()                        
    return df

def daily_di_return(di_value_pct: float) -> float:
    return di_value_pct / 100.0

def daily_cdi_return_fallback(rate_annual=CDI_ANNUAL_RATE_FALLBACK) -> float:
    return (1 + rate_annual) ** (1 / 252) - 1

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
        if events is not None and len(events) > 0:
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

    try:
        di_df = load_di_series()
    except Exception as e:
        print(f"Erro Crítico ao carregar DI: {e}")
        return None, None, None, None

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
    
    executed_trades_list = [] # Para armazenar as operações que de fato entraram

    for day in calendar:
        # 1) Fecha posições vencidas
        still_open = []
        for pos in open_positions:
            if pos["exit_date"] <= day:
                cash += pos["size"] * (1 + pos["net_ret"])
            else:
                still_open.append(pos)
        open_positions = still_open

        # 2) Rendimento DI
        daily_cdi = daily_di_return(di_df.loc[day, "DI"])
        cash *= (1 + daily_cdi)
        cdi_capital *= (1 + daily_cdi) 

        # 3) Abre novas posições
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
    executed_trades_df = pd.DataFrame(executed_trades_list)
    
    return strategy_df, cdi_df, controls, executed_trades_df

# =============================================================================
# ETAPA 3: NOVAS FUNÇÕES DE MÉTRICAS E ANÁLISE
# =============================================================================

def compute_drawdown_details(equity_series: pd.Series):
    """Calcula o drawdown e encontra as datas de pico, vale e recuperação."""
    running_max = equity_series.cummax()
    drawdown = (equity_series - running_max) / running_max
    max_drawdown = drawdown.min()
    
    if max_drawdown == 0:
        return 0.0, None, None, None
        
    trough_date = drawdown.idxmin()
    start_date = equity_series.loc[:trough_date].idxmax()
    
    # Verifica quando a curva ultrapassa o pico anterior após o vale
    recovery_mask = equity_series.loc[trough_date:] >= equity_series.loc[start_date]
    recovery_date = recovery_mask.idxmax() if recovery_mask.any() else None
    
    return max_drawdown, start_date, trough_date, recovery_date

def compute_sharpe(strategy_returns: pd.Series, di_returns: pd.Series):
    """Calcula o Sharpe Tradicional usando a série diária de retornos excedentes."""
    excess_daily_return = strategy_returns - di_returns
    
    mean_excess = excess_daily_return.mean()
    std_excess = excess_daily_return.std()
    
    if std_excess == 0 or pd.isna(std_excess):
        sharpe = np.nan
        ann_vol_excess = 0.0
    else:
        sharpe = (mean_excess / std_excess) * np.sqrt(252)
        ann_vol_excess = std_excess * np.sqrt(252)
        
    return mean_excess, std_excess, ann_vol_excess, sharpe, excess_daily_return

def calculate_annual_table(strategy_df: pd.DataFrame, cdi_df: pd.DataFrame) -> pd.DataFrame:
    """Gera uma tabela com a performance ano a ano."""
    df = strategy_df.join(cdi_df)
    df['year'] = df.index.year
    
    annual_data = []
    for year, group in df.groupby('year'):
        strat_ret = group['capital_estrategia'].iloc[-1] / group['capital_estrategia'].iloc[0] - 1
        di_ret = group['capital_di'].iloc[-1] / group['capital_di'].iloc[0] - 1
        excess = strat_ret - di_ret
        annual_data.append({"Ano": year, "Estratégia": strat_ret, "DI": di_ret, "Excesso": excess})
        
    return pd.DataFrame(annual_data).set_index("Ano")

def print_metrics(strategy_df: pd.DataFrame, cdi_df: pd.DataFrame, controls: dict, exec_trades_df: pd.DataFrame):
    
    # 1. Preparação das Séries e Retornos Diários
    strat_eq = strategy_df["capital_estrategia"]
    di_eq = cdi_df["capital_di"]
    
    strat_daily_ret = strat_eq.pct_change().dropna()
    di_daily_ret = di_eq.pct_change().dropna()
    
    # Alinha as séries para evitar problemas de índice
    strat_daily_ret, di_daily_ret = strat_daily_ret.align(di_daily_ret, join='inner')
    
    n_years = (strat_eq.index[-1] - strat_eq.index[0]).days / 365.25
    
    # 2. Métricas Estratégia
    strat_tot_ret = strat_eq.iloc[-1] / strat_eq.iloc[0] - 1
    strat_ann_ret = (1 + strat_tot_ret) ** (1 / n_years) - 1 if n_years > 0 else np.nan
    strat_ann_vol = strat_daily_ret.std() * np.sqrt(252)
    strat_max_dd, strat_dd_start, strat_dd_trough, strat_dd_recov = compute_drawdown_details(strat_eq)
    
    # 3. Métricas DI
    di_tot_ret = di_eq.iloc[-1] / di_eq.iloc[0] - 1
    di_ann_ret = (1 + di_tot_ret) ** (1 / n_years) - 1 if n_years > 0 else np.nan
    
    # 4. Comparação e Sharpe
    ann_excess = strat_ann_ret - di_ann_ret
    mean_excess, std_excess, ann_vol_excess, sharpe_tradicional, excess_series = compute_sharpe(strat_daily_ret, di_daily_ret)
    
    # ================= OUTPUT TERMINAL =================
    print("\n--- ESTRATÉGIA ---")
    print(f"Retorno total: {strat_tot_ret:+.2%}")
    print(f"Retorno anualizado: {strat_ann_ret:+.2%}")
    print(f"Volatilidade anualizada: {strat_ann_vol:.2%}")
    
    print(f"Max Drawdown: {strat_max_dd:.2%}")
    if strat_max_dd < 0:
        recov_str = strat_dd_recov.strftime('%Y-%m-%d') if strat_dd_recov else "Ainda não recuperado"
        print(f"  -> Queda iniciada em: {strat_dd_start.strftime('%Y-%m-%d')}")
        print(f"  -> Fundo atingido em: {strat_dd_trough.strftime('%Y-%m-%d')}")
        print(f"  -> Recuperação em: {recov_str}")
        print(f"  * Nota: O Max Drawdown indica que a estratégia esteve {abs(strat_max_dd):.2%} abaixo do seu maior patrimônio acumulado anteriormente.")

    print("\n--- DI ---")
    print(f"Retorno total: {di_tot_ret:+.2%}")
    print(f"Retorno anualizado: {di_ann_ret:+.2%}")

    print("\n--- COMPARAÇÃO ---")
    print(f"Excesso anualizado: {ann_excess:+.2%} (Diferença simples entre os retornos)")
    print(f"Sharpe (Tradicional): {sharpe_tradicional:.3f}")
    print(f"Volatilidade do excesso (a.a.): {ann_vol_excess:.2%}")
    print(f"  * Nota: O Índice Sharpe de {sharpe_tradicional:.3f} é calculated dividindo a média diária dos retornos excedentes ({mean_excess:+.4%}) pelo risco desses mesmos retornos ({std_excess:.4%}), ajustado para o ano. Não confunda a volatilidade da estratégia com a volatilidade do excesso!")

    print("\n--- OPERAÇÕES ---")
    print(f"Total de sinais: {controls['total_signals']}")
    print(f"Executadas: {controls['executed_trades']}")
    print(f"Ignoradas por limite de posições: {controls['ignored_by_max_positions']}")
    print(f"Ignoradas por falta de caixa: {controls['ignored_by_cash']}")
    
    print("\n--- ANÁLISE ANUAL ---")
    annual_df = calculate_annual_table(strategy_df, cdi_df)
    # Formatação de display compatível com Pandas recente
    print(annual_df.map(lambda x: f"{x:+.2%}"))

    print("\n--- ANÁLISE POR ATIVO (Operações Executadas) ---")
    if not exec_trades_df.empty:
        asset_stats = exec_trades_df.groupby('asset').agg(
            Operacoes=('net_ret', 'count'),
            Retorno_Medio=('net_ret', 'mean')
        )
        asset_stats['Retorno_Medio'] = asset_stats['Retorno_Medio'].apply(lambda x: f"{x:+.2%}")
        print(asset_stats)
    else:
        print("Nenhuma operação executada.")


def main():
    print("Construindo lista de operações a partir do sinal de reversão...")
    trades = build_trade_list()
    
    # Auditoria da lista inicial de operações
    auditar_dados(trades, nome_tabela="Lista de Operações (Trades)")
    
    if trades.empty:
        print("Nenhuma operação encontrada nos dados atuais.")
        return
        
    print("Rodando simulação (capital vs. CDI)...")
    strategy_df, cdi_df, controls, exec_trades_df = run_backtest(trades)
    
    if strategy_df is None:
        return
        
    # Auditoria das curvas de capital geradas
    auditar_dados(strategy_df, nome_tabela="Curva de Capital da Estratégia")
    auditar_dados(cdi_df, nome_tabela="Curva de Capital do DI")
        
    print_metrics(strategy_df, cdi_df, controls, exec_trades_df)

    # Salva o arquivo CSV com curvas completas
    out = strategy_df.join(cdi_df)
    csv_path = "backtest_equity_curve.csv"
    out.to_csv(csv_path)

    # Gera o gráfico comparativo
    plt.figure(figsize=(10, 6))
    plt.plot(out.index, out["capital_estrategia"], label="Estratégia", color="blue")
    plt.plot(out.index, out["capital_di"], label="DI", color="orange", linestyle="--")
    plt.title("Evolução do Capital: Estratégia vs DI")
    plt.xlabel("Data")
    plt.ylabel("Capital (1.0 = Inicial)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("backtest_equity_curve.png")

if __name__ == "__main__":
    main()