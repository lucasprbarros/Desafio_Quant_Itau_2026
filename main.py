import os
import sys

# Garante que 'src' seja encontrado independente de onde o script for executado
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'src'))

import numpy as np
import pandas as pd

from data_loader import download_assets
from labeling import label_all_assets
from features import add_features
from macro import download_all_macro, add_macro
from regime import add_regime
from dataset import load_all_assets, scale_features, save_dataset
from validation import split_all_assets, calendar_split_all_assets

# ============================================================
# CONFIGURAÇÃO DO EXPERIMENTO
# ============================================================
SERIES_DIR = 'Series'
LABELS_DIR = 'Labels'
OUTPUT_DIR = 'processed_data'

TICKERS = {
    "Vale": "VALE3.SA",
    "Itaú Unibanco": "ITUB4.SA",
    "Petrobras": "PETR4.SA",
    "Banco do Brasil": "BBAS3.SA",
    "Bradesco": "BBDC4.SA",
    "Ambev": "ABEV3.SA",
    "Weg": "WEGE3.SA",
    "Localiza": "RENT3.SA",
    "Suzano": "SUZB3.SA",
    "Taesa": "TAEE11.SA",
}

START_DATE = "2020-01-01"
END_DATE = "2026-07-01"

PARAMS = dict(span0=60, cusum_mult=1.5, num_bars_vertical=15, pt_sl=(0.65, 0.65), min_ret=0.0, scale_by_horizon=True)

LOOKBACK = 15

FEATURE_COLS = [
    'Log_Return',
    'HL_Spread',
    'Rolling_Vol',
    'ATR_Pct',
    'RSI_14',
    'MACD_Hist',
    'EMA20_50_Diff',
    'BB_Position',
    'Relative_Volume',
    'Ibov_Return'
]

# ============================================================
# 1) BAIXAR PREÇOS DOS ATIVOS
# ============================================================
resumo = download_assets(TICKERS, START_DATE, END_DATE, SERIES_DIR)
print(resumo)

# ============================================================
# 2) RODAR O TRIPLE-BARRIER METHOD E GERAR LABELS
# ============================================================
combined_labels = label_all_assets(SERIES_DIR, LABELS_DIR, PARAMS)

# ============================================================
# 3) BAIXAR DADOS MACRO (uma vez só, fora do loop por ativo)
# ============================================================
macro_df = download_all_macro(START_DATE, END_DATE)

# ============================================================
# 4) FUNÇÃO QUE JUNTA FEATURES + MACRO + REGIME PARA CADA ATIVO
# ============================================================
def build_asset_df(df):
    df = add_features(df)
    df = add_macro(df, macro_df)
    df = add_regime(df, vol_col=None, window=60)
    return df

# ============================================================
# 5) MONTAR JANELAS POR ATIVO (ainda não concatenado)
# ============================================================
data_by_asset = load_all_assets(SERIES_DIR, LABELS_DIR, build_asset_df, FEATURE_COLS, lookback=LOOKBACK)

# ============================================================
# 6) SPLIT TEMPORAL COM PURGE + EMBARGO, POR ATIVO (CALENDÁRIO)
# ============================================================
t1_by_asset = {asset: t1 for asset, (X, y, t1) in data_by_asset.items()}
train_idx, val_idx, test_idx = calendar_split_all_assets(t1_by_asset, train_end_date="2024-12-31", val_end_date="2025-12-31", embargo_frac=0.01)

X_all = np.concatenate([X for X, y, t1 in data_by_asset.values()], axis=0)
y_all = np.concatenate([y for X, y, t1 in data_by_asset.values()], axis=0)

X_train, X_val, X_test = X_all[train_idx], X_all[val_idx], X_all[test_idx]
y_train, y_val, y_test = y_all[train_idx], y_all[val_idx], y_all[test_idx]

# ============================================================
# 7) ESCALAR E SALVAR
# ============================================================
X_train, X_val, X_test, scaler = scale_features(X_train, X_val, X_test)
out_path = save_dataset(X_train, X_val, X_test, y_train, y_val, y_test, OUTPUT_DIR)

# ============================================================
# 8) VERIFICAÇÕES DE INTEGRIDADE (não pular isso)
# ============================================================
import collections

print("\n--- Verificação 1: vazamento (purge) entre Treino, Validação e Teste ---")
offset = 0
for asset, t1_series in t1_by_asset.items():
    n = len(t1_series)
    
    # Obter os índices locais para este ativo
    asset_train_idx = train_idx[(train_idx >= offset) & (train_idx < offset + n)] - offset
    asset_val_idx = val_idx[(val_idx >= offset) & (val_idx < offset + n)] - offset
    asset_test_idx = test_idx[(test_idx >= offset) & (test_idx < offset + n)] - offset
    
    # 1. Vazamento do Treino para Validação
    if len(asset_val_idx) > 0 and len(asset_train_idx) > 0:
        val_start_date = t1_series.index[asset_val_idx].min()
        train_t1_max = t1_series.iloc[asset_train_idx].max()
        if pd.notna(train_t1_max) and train_t1_max >= val_start_date:
            print(f"  [VAZAMENTO] {asset}: t1 do Treino ({train_t1_max}) invade a Validação (início {val_start_date})")
        else:
            print(f"  [OK] {asset}: Treino -> Validação sem overlap (t1_max={train_t1_max} < val_start={val_start_date})")
    else:
        print(f"  [OK] {asset}: Treino -> Validação (sem dados suficientes para avaliar)")
        
    # 2. Vazamento da Validação para Teste
    if len(asset_test_idx) > 0 and len(asset_val_idx) > 0:
        test_start_date = t1_series.index[asset_test_idx].min()
        val_t1_max = t1_series.iloc[asset_val_idx].max()
        if pd.notna(val_t1_max) and val_t1_max >= test_start_date:
            print(f"  [VAZAMENTO] {asset}: t1 da Validação ({val_t1_max}) invade o Teste (início {test_start_date})")
        else:
            print(f"  [OK] {asset}: Validação -> Teste sem overlap (t1_max={val_t1_max} < test_start={test_start_date})")
    else:
        print(f"  [OK] {asset}: Validação -> Teste (sem dados suficientes para avaliar)")
        
    offset += n

print("\n--- Verificação 2: NaN / Inf nos dados finais ---")
for name, arr in [("X_train", X_train), ("X_val", X_val), ("X_test", X_test)]:
    n_nan, n_inf = np.isnan(arr).sum(), np.isinf(arr).sum()
    status = "OK" if (n_nan == 0 and n_inf == 0) else "ATENÇÃO"
    print(f"  [{status}] {name}: NaN={n_nan}, Inf={n_inf}")

print("\n--- Verificação 3: balanceamento de classes ---")
print("  Treino   :", dict(collections.Counter(y_train)))
print("  Validação:", dict(collections.Counter(y_val)))
print("  Teste    :", dict(collections.Counter(y_test)))

print("\nShapes finais:")
print("X_train:", X_train.shape, "| y_train:", y_train.shape)
print("X_val:  ", X_val.shape, "| y_val:  ", y_val.shape)
print("X_test: ", X_test.shape, "| y_test: ", y_test.shape)
print("Salvo em:", out_path)