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

TEST_FRAC = 0.2
VAL_FRAC = 0.2          # A6: conjunto de validação, cortado por data global, com purge/embargo próprio
EMBARGO_DAYS = 5        # embargo em dias corridos (calendário), não mais fração de posições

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
    # 'Rolling_Vol',  # removida: curtíssimo prazo (janela 20), redundante com Rolling_Vol_60/120 -- desalinhada com horizonte de 40 pregões
    'Rolling_Vol_60',
    'Rolling_Vol_120',

    'Close_to_Vol',
    'Close_to_Vol_60',
    'Close_to_Vol_120',

    # 'ATR_Pct',  # removida: mesmo motivo (ATR14)
    'ATR50_Pct',
    'ATR100_Pct',

    # =========================
    # Momentum
    # =========================
    # 'RSI_14',  # removida: mesmo motivo (RSI de 14 dias)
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
    # 'BB_Width',  # removida: janela 20, curtíssimo prazo
    'BB_Position',

    'BB50_Width',
    'BB50_Position',


    # =========================
    # Volume
    # =========================
    # 'OBV_ROC',  # removida: janela 10, curtíssimo prazo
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
# 6) SPLIT TEMPORAL POR DATA GLOBAL, COM PURGE + EMBARGO (treino/val/teste)
# ============================================================
t1_by_asset = {asset: t1 for asset, (X, y, t1) in data_by_asset.items()}
train_idx, val_idx, test_idx = split_all_assets(
    t1_by_asset, test_frac=TEST_FRAC, val_frac=VAL_FRAC, embargo_days=EMBARGO_DAYS
)

X_all = np.concatenate([X for X, y, t1 in data_by_asset.values()], axis=0)
y_all = np.concatenate([y for X, y, t1 in data_by_asset.values()], axis=0)

X_train, X_val, X_test = X_all[train_idx], X_all[val_idx], X_all[test_idx]
y_train, y_val, y_test = y_all[train_idx], y_all[val_idx], y_all[test_idx]

# ============================================================
# 7) ESCALAR E SALVAR (scaler ajustado SOMENTE no treino, aplicado em val e teste)
# ============================================================
X_train, X_test, scaler = scale_features(X_train, X_test)
X_val_scaled = scaler.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)
out_path = save_dataset(X_train, X_test, y_train, y_test, OUTPUT_DIR,
                         X_val=X_val_scaled, y_val=y_val)

# ============================================================
# 8) VERIFICAÇÕES DE INTEGRIDADE (não pular isso)
# ============================================================
import collections
from validation import get_global_split_dates

val_split_date, test_split_date = get_global_split_dates(t1_by_asset, TEST_FRAC, VAL_FRAC)

# t1/t0 concatenados NA MESMA ORDEM usada para montar X_all/y_all -- assim os
# índices train_idx/val_idx/test_idx (já calculados de fato no passo 6) indexam
# corretamente estes arrays também, e a checagem usa o resultado REAL do split,
# não um recálculo paralelo que pode divergir da lógica de purge de validation.py
t0_all = np.concatenate([t1.index.values for t1 in t1_by_asset.values()])
t1_all = np.concatenate([t1.values for t1 in t1_by_asset.values()])

print("\n--- Verificação 1: vazamento (purge) entre treino/validação/teste ---")
train_t1_max = t1_all[train_idx].max() if len(train_idx) > 0 else np.datetime64('NaT')
val_t1_max = t1_all[val_idx].max() if len(val_idx) > 0 else np.datetime64('NaT')

leak_train_val = pd.notna(train_t1_max) and train_t1_max >= np.datetime64(val_split_date)
leak_val_test = pd.notna(val_t1_max) and val_t1_max >= np.datetime64(test_split_date)

print(f"  Maior t1 do treino: {train_t1_max} | início da validação: {val_split_date} "
      f"-> {'[VAZAMENTO]' if leak_train_val else '[OK]'}")
print(f"  Maior t1 da validação: {val_t1_max} | início do teste: {test_split_date} "
      f"-> {'[VAZAMENTO]' if leak_val_test else '[OK]'}")

print(f"\nData de corte validação: {val_split_date} | Data de corte teste: {test_split_date}")
print("(devem ser as MESMAS datas para todos os ativos -- A5; já garantido por construção)")

print("\n--- Verificação 2: NaN / Inf nos dados finais ---")
for name, arr in [("X_train", X_train), ("X_val", X_val_scaled), ("X_test", X_test)]:
    n_nan, n_inf = np.isnan(arr).sum(), np.isinf(arr).sum()
    status = "OK" if (n_nan == 0 and n_inf == 0) else "ATENÇÃO"
    print(f"  [{status}] {name}: NaN={n_nan}, Inf={n_inf}")

print("\n--- Verificação 3: balanceamento de classes ---")
print("  Treino    :", dict(collections.Counter(y_train)))
print("  Validação :", dict(collections.Counter(y_val)))
print("  Teste     :", dict(collections.Counter(y_test)))

print("\nShapes finais:")
print("X_train:", X_train.shape, "| y_train:", y_train.shape)
print("X_val:", X_val_scaled.shape, "| y_val:", y_val.shape)
print("X_test:", X_test.shape, "| y_test:", y_test.shape)
print("Salvo em:", out_path)

X_tr = np.load(f"{OUTPUT_DIR}/X_train.npy")
y_tr = np.load(f"{OUTPUT_DIR}/y_train.npy")

X_va = np.load(f"{OUTPUT_DIR}/X_val.npy")
y_va = np.load(f"{OUTPUT_DIR}/y_val.npy")

X_te = np.load(f"{OUTPUT_DIR}/X_test.npy")
y_te = np.load(f"{OUTPUT_DIR}/y_test.npy")

# Verificando os dados carregados
print("X_train:", X_tr.shape)
print("y_train:", y_tr.shape)
print("X_val:", X_va.shape)
print("y_val:", y_va.shape)
print("X_test:", X_te.shape)
print("y_test:", y_te.shape)

print("Classes em y_train:", np.unique(y_tr))
print("Classes em y_val:", np.unique(y_va))
print("Classes em y_test:", np.unique(y_te))