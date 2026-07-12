import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def get_train_times(t1: pd.Series, test_times: pd.Series) -> pd.Series:
    """Purga (remove) do treino qualquer observação cujo intervalo [t0, t1] se
    sobreponha com algum intervalo de teste. (AFML, Snippet 7.1)

    t1 : Series indexada por t0 (início do evento), valor = t1 (fim/resolução do evento).
         Cobre todo o conjunto candidato a treino.
    test_times : mesmo formato, mas só os eventos que estão no conjunto de teste.
    """
    trn = t1.copy(deep=True)
    for i, j in test_times.items():
        starts_inside = trn[(i <= trn.index) & (trn.index <= j)].index
        ends_inside = trn[(i <= trn) & (trn <= j)].index
        engulfs_test = trn[(trn.index <= i) & (j <= trn)].index
        trn = trn.drop(starts_inside.union(ends_inside).union(engulfs_test))
    return trn


class PurgedKFold(KFold):
    """K-Fold para séries temporais com rótulos que dependem de uma janela futura
    (como o Triple-Barrier). Purga do treino qualquer amostra cujo t1 invada o
    período de teste, e aplica um embargo extra logo após o teste. (AFML, cap. 7)

    Uso: dentro do conjunto de TREINO (já separado do teste final por
    purge_and_embargo_split), para cross-validation em tuning de hiperparâmetros.
    """

    def __init__(self, n_splits: int = 5, t1: pd.Series = None, pct_embargo: float = 0.01):
        if not isinstance(t1, pd.Series):
            raise ValueError("t1 deve ser um pd.Series indexado por t0, com valores t1.")
        super().__init__(n_splits, shuffle=False)
        self.t1 = t1
        self.pct_embargo = pct_embargo

    def split(self, X, y=None, groups=None):
        n = X.shape[0] if hasattr(X, "shape") else len(X)
        if n != len(self.t1):
            raise ValueError("X e t1 precisam ter o mesmo número de linhas, na mesma ordem.")

        indices = np.arange(n)
        embargo = int(n * self.pct_embargo)
        test_ranges = [(idx[0], idx[-1] + 1) for idx in np.array_split(indices, self.n_splits)]

        for start_i, end_i in test_ranges:
            test_indices = indices[start_i:end_i]
            t0_test = self.t1.index[start_i]
            test_times = pd.Series(self.t1.iloc[test_indices].max(), index=[t0_test])

            train_t1 = get_train_times(self.t1, test_times)
            train_indices = self.t1.index.searchsorted(train_t1.index)

            # embargo: remove também as `embargo` observações logo após o fim do fold de teste
            train_indices = train_indices[
                (train_indices < start_i) | (train_indices >= end_i + embargo)
            ]

            yield train_indices, test_indices


def purge_and_embargo_split(t1: pd.Series, test_frac: float = 0.2, embargo_frac: float = 0.01):
    """Split cronológico treino/teste (substitui o corte ingênuo por posição),
    com purge (remove do treino qualquer amostra cujo t1 invada o teste) e
    embargo (buffer extra antes do início do teste).

    t1 : Series indexada por t0 (data do evento, já ordenada cronologicamente
         DENTRO de um único ativo -- não passar múltiplos ativos concatenados aqui).

    Retorna: train_idx, test_idx (arrays de posições relativas a esse t1).
    """
    n = len(t1)
    split = int(n * (1 - test_frac))
    embargo = int(n * embargo_frac)

    test_start_date = t1.index[split]
    test_idx = np.arange(split, n)

    # purge: remove do treino qualquer amostra cujo t1 (resolução do rótulo)
    # já cai dentro ou depois do início do teste
    is_leaking = t1.iloc[:split].values >= np.datetime64(test_start_date)
    train_idx = np.arange(0, split)[~is_leaking]

    # embargo adicional: some as últimas `embargo` observações do treino
    if embargo > 0:
        train_idx = train_idx[train_idx < (split - embargo)]

    return train_idx, test_idx


def split_all_assets(samples_by_asset: dict, test_frac: float = 0.2, embargo_frac: float = 0.01):
    """Aplica purge_and_embargo_split POR ATIVO (nunca no array já concatenado
    de todos os ativos -- ver explicação no chat) e devolve os índices globais
    de treino/teste já prontos para indexar X, y concatenados na mesma ordem
    de iteração usada aqui.

    samples_by_asset : dict {asset_name: t1_series_do_ativo} na MESMA ordem em
        que os arrays X/y daquele ativo foram concatenados em load_all_assets.
    """
    train_idx_global, test_idx_global = [], []
    offset = 0

    for asset, t1_series in samples_by_asset.items():
        train_idx, test_idx = purge_and_embargo_split(t1_series, test_frac, embargo_frac)
        train_idx_global.append(train_idx + offset)
        test_idx_global.append(test_idx + offset)
        offset += len(t1_series)

    return np.concatenate(train_idx_global), np.concatenate(test_idx_global)