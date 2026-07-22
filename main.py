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
from validation import split_all_assets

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

PARAMS = dict(span0=60, cusum_mult=1.5, num_bars_vertical=40, pt_sl=(0.6, 0.6), min_ret=0.0, scale_by_horizon=True)

LOOKBACK = 30

FEATURE_COLS = [

    # =========================
    # Retornos
    # =========================
    'Log_Return',
    'HL_Spread',
    'CO_Return',

    # =========================
    # Volatilidade
    # =========================
    'Rolling_Vol',
    'Rolling_Vol_60',
    'Rolling_Vol_120',

    'Close_to_Vol',
    'Close_to_Vol_60',
    'Close_to_Vol_120',

    'ATR_Pct',
    'ATR50_Pct',
    'ATR100_Pct',

    # =========================
    # Momentum
    # =========================
    'RSI_14',
    'RSI_50',
    'RSI_100',

    'MACD',
    'MACD_Signal',
    'MACD_Hist',

    'ROC_10',
    'ROC_30',
    'ROC_60',

    'Stoch_K',
    'Stoch_D',


    # =========================
    # Tendência
    # =========================
    'EMA20_50_Diff',
    'EMA50_200_Diff',

    'Close_to_EMA20',
    'Close_to_EMA100',
    'Close_to_EMA200',

    'ADX_14',
    'ADX_50',


    # =========================
    # Bollinger
    # =========================
    'BB_Width',
    'BB_Position',

    'BB50_Width',
    'BB50_Position',


    # =========================
    # Volume
    # =========================
    'OBV_ROC',
    'OBV_ROC_30',
    'OBV_ROC_60',

    'Relative_Volume',
    'Relative_Volume_60',


    # =========================
    # Macro
    # =========================
    'Ibov_Return',
    'USD_Return',
    'Selic_Diff',


    # =========================
    # Regime
    # =========================
    'Volatility_Regime',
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
# 6) SPLIT TEMPORAL COM PURGE + EMBARGO, POR ATIVO
# ============================================================
t1_by_asset = {asset: t1 for asset, (X, y, t1) in data_by_asset.items()}
train_idx, test_idx = split_all_assets(t1_by_asset, test_frac=0.2, embargo_frac=0.01)

X_all = np.concatenate([X for X, y, t1 in data_by_asset.values()], axis=0)
y_all = np.concatenate([y for X, y, t1 in data_by_asset.values()], axis=0)

X_train, X_test = X_all[train_idx], X_all[test_idx]
y_train, y_test = y_all[train_idx], y_all[test_idx]

# ============================================================
# 7) ESCALAR E SALVAR
# ============================================================
X_train, X_test, scaler = scale_features(X_train, X_test)
out_path = save_dataset(X_train, X_test, y_train, y_test, OUTPUT_DIR)

# ============================================================
# 8) VERIFICAÇÕES DE INTEGRIDADE (não pular isso)
# ============================================================
import collections

print("\n--- Verificação 1: vazamento (purge) entre treino e teste ---")
for asset, t1_series in t1_by_asset.items():
    n = len(t1_series)
    split = int(n * (1 - 0.2))
    test_start_date = t1_series.index[split]

    train_before_test = t1_series.iloc[:split][t1_series.iloc[:split] < np.datetime64(test_start_date)]
    train_t1_max = train_before_test.max() if len(train_before_test) > 0 else pd.NaT

    if pd.notna(train_t1_max) and train_t1_max >= test_start_date:
        print(f"  [VAZAMENTO] {asset}: t1 do treino ({train_t1_max}) invade o teste (início {test_start_date})")
    else:
        print(f"  [OK] {asset}: sem overlap detectado")

print("\n--- Verificação 2: NaN / Inf nos dados finais ---")
for name, arr in [("X_train", X_train), ("X_test", X_test)]:
    n_nan, n_inf = np.isnan(arr).sum(), np.isinf(arr).sum()
    status = "OK" if (n_nan == 0 and n_inf == 0) else "ATENÇÃO"
    print(f"  [{status}] {name}: NaN={n_nan}, Inf={n_inf}")

print("\n--- Verificação 3: balanceamento de classes ---")
print("  Treino:", dict(collections.Counter(y_train)))
print("  Teste :", dict(collections.Counter(y_test)))

print("\nShapes finais:")
print("X_train:", X_train.shape, "| y_train:", y_train.shape)
print("X_test:", X_test.shape, "| y_test:", y_test.shape)
print("Salvo em:", out_path)

X_tr = np.load("processed_data/X_train.npy")
y_tr = np.load("processed_data/y_train.npy")

X_te = np.load("processed_data/X_test.npy")
y_te = np.load("processed_data/y_test.npy")

# Verificando os dados carregados
print("X_train:", X_tr.shape)
print("y_train:", y_tr.shape)
print("X_test:", X_te.shape)
print("y_test:", y_te.shape)

print("Classes em y_train:", np.unique(y_tr))
print("Classes em y_test:", np.unique(y_te))