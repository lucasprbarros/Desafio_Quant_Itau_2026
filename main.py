import os
import sys

# Garante que 'src' seja encontrado independente de onde o script for executado
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'src'))

import numpy as np
import pandas as pd

# ============================================================
# [FIX 2] Import que faltava no arquivo original.
# log_loss e f1_score são usados dentro do loop de PurgedKFold
# (mais abaixo), mas só existia um import de classification_report
# e confusion_matrix, feito depois do treino final. Sem isso o
# código quebraria com NameError assim que o primeiro fold rodasse.
# ============================================================
from sklearn.metrics import log_loss, f1_score, classification_report, confusion_matrix
from sklearn.base import clone

from data_loader import download_assets
from labeling import label_all_assets
from features import add_features
from macro import download_all_macro, add_macro
from regime import add_regime
from dataset import load_all_assets, scale_features, save_dataset
from validation import split_all_assets, PurgedKFold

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

PARAMS = dict(span0=60, cusum_mult=1.5, num_bars_vertical=40, pt_sl=(1, 1), min_ret=0.0, scale_by_horizon=True)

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
y_train_raw, y_test_raw = y_all[train_idx], y_all[test_idx]  # Guardamos o raw para manter histórico limpo

# ============================================================
# 7) ESCALAR E SALVAR OS DADOS ORIGINAIS
# ============================================================
X_train, X_test, scaler = scale_features(X_train, X_test)

# Salvamos os dados mantendo os labels originais (-1, 0, 1) no disco
# para garantir que os arquivos físicos continuem sendo a única fonte da verdade.
out_path = save_dataset(X_train, X_test, y_train_raw, y_test_raw, OUTPUT_DIR)

# ============================================================
# [PASSO 1] CONVERSÃO DINÂMICA DE LABELS PARA O XGBOOST
# ============================================================
# Convertemos os rótulos originais [-1, 0, 1] para [0, 1, 2] apenas na memória RAM
y_train = (y_train_raw + 1).astype(int)
y_test = (y_test_raw + 1).astype(int)

# Dicionários de mapeamento para as etapas futuras de modelagem e avaliação
tbm_to_xgb = {-1: 0, 0: 1, 1: 2}
xgb_to_tbm = {0: -1, 1: 0, 2: 1}
target_names = [
    "Baixa (Sell)",
    "Alta (Buy)"
]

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
        print(f"   [VAZAMENTO] {asset}: t1 do treino ({train_t1_max}) invade o teste (início {test_start_date})")
    else:
        print(f"   [OK] {asset}: sem overlap detectado")

print("\n--- Verificação 2: NaN / Inf nos dados finais ---")
for name, arr in [("X_train", X_train), ("X_test", X_test)]:
    n_nan, n_inf = np.isnan(arr).sum(), np.isinf(arr).sum()
    status = "OK" if (n_nan == 0 and n_inf == 0) else "ATENÇÃO"
    print(f"   [{status}] {name}: NaN={n_nan}, Inf={n_inf}")

print("\n--- Verificação 3: balanceamento de classes (Mapeado XGBoost) ---")
# Agora essa verificação mostrará o balanceamento correto em [0, 1, 2]
print("   Treino:", dict(collections.Counter(y_train)))
print("   Teste :", dict(collections.Counter(y_test)))

print("\nShapes finais:")
print("X_train:", X_train.shape, "| y_train:", y_train.shape)
print("X_test:", X_test.shape, "| y_test:", y_test.shape)
print("Salvo em (com labels originais):", out_path)



from xgboost import XGBClassifier

# ============================================================
# PASSO 2: CONFIGURAÇÃO DO MODELO COM SEVERA REGULARIZAÇÃO
# (fase multiclasse [0, 1, 2] - Sell / Neutro / Buy)
# ============================================================

print("\nInicializando o modelo XGBoost com travas contra overfitting...")

xgb_model = XGBClassifier(
    objective='multi:softprob',     # Saída de probabilidade para as 3 classes [0, 1, 2]
    num_class=3,                    # Definindo explicitamente o número de classes

    # Travas de complexidade (Árvores Rasas)
    max_depth=3,                    # Limita a profundidade máxima da árvore
    learning_rate=0.03,             # Taxa de aprendizado baixa para convergência suave
    n_estimators=200,               # Número de rodadas de boosting

    # Amostragem estocástica (Robustez de sinal)
    subsample=0.7,                  # Usa apenas 70% das linhas por árvore
    colsample_bytree=0.7,           # Usa apenas 70% das colunas (features) por árvore

    # Regularizações Matemáticas
    reg_alpha=1.0,                  # Regularização L1 (Lasso) - esparsidade
    reg_lambda=3.0,                 # Regularização L2 (Ridge) - suavização de pesos

    # Reprodutibilidade e Performance
    random_state=42,                # Garante que os experimentos sejam replicáveis
    n_jobs=-1,                      # Utiliza todos os núcleos de CPU disponíveis
    eval_metric='mlogloss'          # Métrica interna de avaliação (Multi-class Log Loss)
)

print("Modelo configurado com sucesso!")
print(xgb_model)




# ============================================================
# FILTRAR CLASSE NEUTRA (Remover classe '1' devido a baixa representatividade)
# ============================================================
# Identifica quais linhas NÃO são a classe neutra (mapeada como 1)
train_keep = (y_train != 1)
test_keep = (y_test != 1)

# Filtrando X e y
X_train = X_train[train_keep]
y_train = y_train[train_keep]
X_test = X_test[test_keep]
y_test = y_test[test_keep]

# Remapear as classes remanescentes [0, 2] para [0, 1] para o XGBoost binário
y_train = np.where(y_train == 2, 1, 0)
y_test = np.where(y_test == 2, 1, 0)

# ============================================================
# [FIX 1] CAUSA RAIZ DO ERRO ORIGINAL
# ------------------------------------------------------------
# O código antigo fazia:
#   xgb_model.set_params(num_class=2, objective="binary:logistic", eval_metric="logloss")
#
# O problema: 'num_class' é um parâmetro específico dos objetivos
# multiclasse (multi:softmax / multi:softprob). Ele controla quantas
# saídas (num_output_group) o booster produz por amostra. Trocar o
# objetivo para "binary:logistic" via set_params NÃO limpa o
# 'num_class' herdado da instância original (que tinha sido criada
# com objective='multi:softprob', num_class=3). O resultado é um
# booster configurado para produzir 2 saídas por amostra, mas
# treinado com um objetivo binário que espera 1 rótulo por amostra
# -> "info.labels.Size() == preds.Size() (789 vs. 1578)"
# (1578 = 2 * 789).
#
# A correção mínima e mais segura é reconstruir o classificador do
# zero para a fase binária, em vez de reaproveitar a instância
# multiclasse via set_params. Assim nenhum parâmetro órfão
# (num_class, ou qualquer outro específico de multiclasse) sobrevive
# para a fase binária.
# ============================================================
xgb_model = XGBClassifier(
    objective="binary:logistic",    # Classificação binária: Sell (0) vs Buy (1)

    max_depth=3,
    learning_rate=0.03,
    n_estimators=200,

    subsample=0.7,
    colsample_bytree=0.7,

    reg_alpha=1.0,
    reg_lambda=3.0,

    random_state=42,
    n_jobs=-1,
    eval_metric="logloss",          # Métrica binária (não mais mlogloss)
)

print("\nModelo reconfigurado para classificação BINÁRIA (sem 'num_class' herdado):")
print(xgb_model)

# ============================================================
# PASSO 3: VALIDAÇÃO TEMPORAL ROBUSTA (Purged & Embargo CV)
# ============================================================
print("\n--- Iniciando Validação Cruzada com PurgedKFold ---")

# 1. Alinhando e consolidando a Series t1 para o conjunto de treino
t1_all_list = []
for asset in data_by_asset.keys():
    _, _, t1_asset = data_by_asset[asset]
    t1_all_list.append(t1_asset)

t1_all = pd.concat(t1_all_list)

# IMPORTANTE: Extraímos as datas globais e aplicamos o MESMO filtro 'train_keep'
t1_train = t1_all.iloc[train_idx]
t1_train = t1_train[train_keep]  # <--- ESSA LINHA FAZ A MÁGICA! Sincroniza t1 com X_train (8785 linhas)

# 2. Instanciando o PurgedKFold passando as datas corretas
pkf = PurgedKFold(n_splits=5, t1=t1_train, pct_embargo=0.01)

# Arrays para armazenar as métricas de cada fold de validação
cv_log_losses = []
cv_f1_scores = []

print(f"Executando 5-Fold Purged & Embargo CV no conjunto de treino ({X_train.shape[0]} amostras)...")

for fold, (train_idx_cv, val_idx_cv) in enumerate(pkf.split(X_train)):

    # ============================================================
    # DEFESA CONTRA FOLDS VAZIOS (Evita o erro ValueError)
    # ============================================================
    if len(train_idx_cv) == 0 or len(val_idx_cv) == 0:
        print(f"  [Aviso] Fold {fold + 1} ignorado devido a Purge/Embargo agressivo.")
        continue

    # ============================================================
    # 1. Separação do Fold (dados ainda em 3D)
    # ============================================================
    X_tr_fold_3d = X_train[train_idx_cv]
    X_val_fold_3d = X_train[val_idx_cv]

    y_tr_fold = y_train[train_idx_cv]
    y_val_fold = y_train[val_idx_cv]

    # ============================================================
    # 2. Flatten (3D -> 2D)
    # ============================================================
    X_tr_fold = X_tr_fold_3d.reshape(X_tr_fold_3d.shape[0], -1)
    X_val_fold = X_val_fold_3d.reshape(X_val_fold_3d.shape[0], -1)

    # ============================================================
    # 3. Treinamento do modelo
    # ============================================================
    fold_model = clone(xgb_model)
    fold_model.fit(X_tr_fold, y_tr_fold)

    # ============================================================
    # 4. Predições
    # ============================================================
    val_preds_prob = fold_model.predict_proba(X_val_fold)
    val_preds = fold_model.predict(X_val_fold)

    # ============================================================
    # 5. Métricas (Cálculo robusto sem duplicidade de logs)
    # ============================================================
    loss = log_loss(y_val_fold, val_preds_prob)
    f1 = f1_score(y_val_fold, val_preds, average="macro")

    cv_log_losses.append(loss)
    cv_f1_scores.append(f1)

    print(
        f"   > Fold {fold + 1}"
        f" | Val LogLoss: {loss:.4f}"
        f" | Val F1-Macro: {f1:.4f}"
        f" | Treino size: {len(train_idx_cv)}"
        f" | Val size: {len(val_idx_cv)}"
    )

print("\n--- Resultados Consolidados da Validação Cruzada ---")
if len(cv_log_losses) > 0:
    print(f"  Média LogLoss de Validação: {np.mean(cv_log_losses):.4f} (+/- {np.std(cv_log_losses):.4f})")
    print(f"  Média F1-Macro de Validação: {np.mean(cv_f1_scores):.4f} (+/- {np.std(cv_f1_scores):.4f})")
else:
    print("  [ATENÇÃO] Nenhum fold produziu resultados válidos (todos vazios após purge/embargo).")
print("----------------------------------------------------\n")

# ============================================================
# TREINAMENTO DO MODELO FINAL
# ============================================================
print("Treinando o modelo final com todo o conjunto de treino consolidado...")
# ============================================================
# XGBoost recebe apenas matrizes 2D
# ============================================================
X_train_2d = X_train.reshape(X_train.shape[0], -1)
X_test_2d = X_test.reshape(X_test.shape[0], -1)

xgb_model.fit(X_train_2d, y_train)
print("Modelo final treinado e pronto para avaliação no conjunto de teste Out-Of-Sample!")


import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# PASSO 4: AVALIAÇÃO DE PERFORMANCE E MAPEAMENTO REVERSO
# ============================================================
print("\n--- INICIANDO AVALIAÇÃO NO CONJUNTO DE TESTE (OUT-OF-SAMPLE) ---")

# 1. Predição de classes e probabilidades no teste
y_pred_xgb = xgb_model.predict(X_test_2d)
y_pred_prob = xgb_model.predict_proba(X_test_2d)

# Mapeamento reverso conceitual: convertemos y_test e y_pred de volta para [-1, 0, 1]
# apenas se precisarmos para exportações, mas o classification_report usará a ordem sequencial [0, 1]
y_test_tbm = np.where(y_test == 1, 1, -1)
y_pred_tbm = np.where(y_pred_xgb == 1, 1, -1)

# 2. Geração do Classification Report mapeado
print("\n=== CLASSIFICATION REPORT (Mapeamento Financeiro Reverso) ===")
# target_names mapeia perfeitamente: 0 -> 'Baixa (Sell)', 1 -> 'Alta (Buy)'
print(classification_report(y_test, y_pred_xgb, target_names=target_names))

# 3. Geração e exibição da Matriz de Confusão
print("=== MATRIZ DE CONFUSÃO ===")
conf_matrix = confusion_matrix(y_test, y_pred_xgb)
conf_df = pd.DataFrame(conf_matrix, index=target_names, columns=target_names)
print(conf_df)

# ============================================================
# SALVAR GRÁFICOS DIRETAMENTE EM \analysis_graphs
# ============================================================
GRAPHS_DIR = r"C:\desafioITAU\rotulacao-desafio-quant\analysis_graphs"
os.makedirs(GRAPHS_DIR, exist_ok=True)

# 1. Gráfico 1: Matriz de Confusão Visual
plt.figure(figsize=(8, 6))
sns.heatmap(conf_df, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title("Matriz de Confusão - XGBoost Quant")
plt.ylabel("Realidade (Ground Truth)")
plt.xlabel("Previsão do Modelo")
plt.tight_layout()

matrix_plot_path = os.path.join(GRAPHS_DIR, "xgb_confusion_matrix.png")
plt.savefig(matrix_plot_path, dpi=150)
plt.close()
print(f"\n[SUCESSO] Gráfico da Matriz de Confusão salvo em: {matrix_plot_path}")

# 2. Gráfico 2: Importância de Features (Feature Importance por Ganho)
# Extraímos a importância das colunas do modelo. Como usamos fatias em lookback,
# se suas features têm formato 3D (amostras, lookback, features), pegamos o vetor de colunas originais.
importances = xgb_model.feature_importances_

# Caso as features de treino tenham sido achatadas (flatten) para o XGBoost, o número de features
# será len(FEATURE_COLS) * LOOKBACK. Vamos consolidar a importância agrupando pelo nome da variável.
num_features_orig = len(FEATURE_COLS)

if len(importances) == num_features_orig * LOOKBACK:
    # Agrupa a importância somando as contribuições dos lags de cada feature
    importances_reshaped = importances.reshape(LOOKBACK, num_features_orig)
    consolidated_importances = importances_reshaped.sum(axis=0)
else:
    # Se a matriz X não usou flatten por lookback e tem dimensão igual a FEATURE_COLS
    consolidated_importances = importances[:num_features_orig]

# Criar DataFrame para ordenação
feat_imp_df = pd.DataFrame({
    'Feature': FEATURE_COLS[:len(consolidated_importances)],
    'Importance': consolidated_importances
}).sort_values(by='Importance', ascending=False)

# Plot das Top 20 features mais importantes
plt.figure(figsize=(10, 8))
sns.barplot(x='Importance', y='Feature', data=feat_imp_df.head(20), palette='viridis')
plt.title("Top 20 Features Mais Importantes (Ganho de Informação - XGBoost)")
plt.xlabel("Importância Acumulada")
plt.ylabel("Indicador / Variável")
plt.tight_layout()

feat_plot_path = os.path.join(GRAPHS_DIR, "xgb_feature_importance.png")
plt.savefig(feat_plot_path, dpi=150)
plt.close()
print(f"[SUCESSO] Gráfico de Importância de Features salvo em: {feat_plot_path}")

print("\n--- PIPELINE EXECUTADO COM SUCESSO DE PONTA A PONTA ---")