"""
Diagnóstico rápido -- roda em minutos, sem GPU, sem torch.
Objetivo: descobrir se o problema é a GRU/modelo ou se é o sinal (features/rótulos).

Uso:
  python quick_diagnostics.py                        -> usa processed_data/
  python quick_diagnostics.py processed_data_relative -> usa outra pasta

NÃO importa main.py -- main.py roda o pipeline inteiro assim que é importado
(não tem guarda if __name__ == "__main__"), então importar daqui disparava o
download + labeling + dataset de novo por baixo dos panos. A lista de
features está copiada diretamente aqui.
"""
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from scipy.stats import spearmanr

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "processed_data"
print(f"Usando pasta: {DATA_DIR}/\n")

X_train = np.load(f"{DATA_DIR}/X_train.npy")
y_train = np.load(f"{DATA_DIR}/y_train.npy")
X_test = np.load(f"{DATA_DIR}/X_test.npy")
y_test = np.load(f"{DATA_DIR}/y_test.npy")

# lista copiada do main.py (FEATURE_COLS) -- mantém em sincronia manualmente
# se você mudar as features lá; usada só pra rotular o print do IC
FEATURE_COLS = [
    'Log_Return', 'HL_Spread', 'CO_Return',
    'Rolling_Vol_60', 'Rolling_Vol_120',
    'Close_to_Vol', 'Close_to_Vol_60', 'Close_to_Vol_120',
    'ATR50_Pct', 'ATR100_Pct',
    'RSI_50', 'RSI_100',
    'MACD', 'MACD_Signal', 'MACD_Hist',
    'ROC_10', 'ROC_30', 'ROC_60',
    'Stoch_K', 'Stoch_D',
    'EMA20_50_Diff', 'EMA50_200_Diff',
    'Close_to_EMA20', 'Close_to_EMA100', 'Close_to_EMA200',
    'ADX_14', 'ADX_50',
    'BB_Position',
    'BB50_Width', 'BB50_Position',
    'OBV_ROC_30', 'OBV_ROC_60',
    'Relative_Volume', 'Relative_Volume_60',
    'Ibov_Return', 'USD_Return', 'Selic_Diff',
    'Volatility_Regime',
]

# usa só o ÚLTIMO dia de cada janela (o dia do evento)
X_train_flat = X_train[:, -1, :]
X_test_flat = X_test[:, -1, :]

if X_train_flat.shape[1] != len(FEATURE_COLS):
    print(f"AVISO: X tem {X_train_flat.shape[1]} features mas a lista embutida "
          f"tem {len(FEATURE_COLS)} nomes -- provavelmente você mudou FEATURE_COLS "
          "no main.py depois desta cópia. Os nomes abaixo podem estar desalinhados; "
          "atualize a lista FEATURE_COLS neste arquivo pra bater com o main.py atual.")
    FEATURE_COLS = [f"feat_{i}" for i in range(X_train_flat.shape[1])]

print("=" * 60)
print("1) BASELINE TRIVIAL: sempre prever a classe majoritária")
print("=" * 60)
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train_flat, y_train)
pred_dummy = dummy.predict(X_test_flat)
print(f"  accuracy: {accuracy_score(y_test, pred_dummy):.4f}")
print(f"  f1_macro: {f1_score(y_test, pred_dummy, average='macro', zero_division=0):.4f}")

print()
print("=" * 60)
print("2) BASELINE LINEAR: regressão logística")
print("   (só com o último dia da janela, sem nada de sequência/GRU)")
print("=" * 60)
logreg = LogisticRegression(max_iter=2000, class_weight="balanced")
logreg.fit(X_train_flat, y_train)
pred_logreg = logreg.predict(X_test_flat)
proba_logreg = logreg.predict_proba(X_test_flat)

n_classes = len(np.unique(y_train))
print(f"  classes detectadas: {sorted(np.unique(y_train).tolist())} ({n_classes} classes)")
print(f"  accuracy: {accuracy_score(y_test, pred_logreg):.4f}")
print(f"  f1_macro: {f1_score(y_test, pred_logreg, average='macro', zero_division=0):.4f}")
try:
    if n_classes > 2:
        auc = roc_auc_score(y_test, proba_logreg, multi_class="ovr", average="macro")
    else:
        auc = roc_auc_score(y_test, proba_logreg[:, 1])
    print(f"  auc_roc: {auc:.4f}")
except ValueError as e:
    print(f"  auc_roc: erro ({e})")

print()
print("=" * 60)
print("3) IC POR FEATURE (Spearman entre feature e direção do rótulo)")
print("   |IC| tipicamente > 0.02-0.03 já é considerado sinal em finanças")
print("=" * 60)
ics = []
for i, name in enumerate(FEATURE_COLS):
    ic, _ = spearmanr(X_train_flat[:, i], y_train)
    ics.append((name, ic))

ics.sort(key=lambda x: -abs(x[1]) if x[1] == x[1] else 0)
print(f"  {'feature':<25s} {'IC':>8s}")
for name, ic in ics[:15]:
    print(f"  {name:<25s} {ic:>8.4f}")

print()
print("=" * 60)
print("INTERPRETAÇÃO")
print("=" * 60)
print("""
- Se a regressão logística (2) também ficar com AUC ~0.50: o problema NÃO é
  a GRU, é o sinal (features/rótulos não carregam informação suficiente pra
  prever direção nesse horizonte). Trocar arquitetura de modelo não resolve.

- Se a regressão logística tiver AUC bem acima de 0.50 (ex. >0.55) mas a GRU
  não: aí sim vale investigar a GRU (overfit, hiperparâmetros, arquitetura
  grande demais pra 1337 amostras).

- Se nenhuma feature tiver |IC| > ~0.03-0.05: reforça que não há sinal linear
  nem monotônico claro nas features atuais para esse horizonte de rótulo.
""")