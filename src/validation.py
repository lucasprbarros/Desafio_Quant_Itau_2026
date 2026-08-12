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


def get_global_split_dates(samples_by_asset: dict, test_frac: float = 0.2, val_frac: float = 0.0):
    """Calcula data(s) de corte GLOBAIS -- comuns a TODOS os ativos -- a partir
    da distribuição agrupada (pooled) das datas de evento (t0) de todos os
    ativos juntos. Substitui o corte por posição-dentro-do-ativo (A5): antes,
    cada ativo cortava nos seus próprios 80/20%, o que gerava datas de início
    de teste diferentes por ativo -- e portanto contaminação cruzada (dado de
    um ativo já "do futuro" em relação ao teste de outro).

    Retorna (val_split_date, test_split_date). Se val_frac == 0, val_split_date
    vem como None (sem conjunto de validação).
    """
    all_dates = np.sort(np.concatenate([t1.index.values for t1 in samples_by_asset.values()]))
    n = len(all_dates)
    if n == 0:
        raise ValueError("samples_by_asset não contém nenhum evento.")

    test_split_date = pd.Timestamp(all_dates[int(n * (1 - test_frac))])

    val_split_date = None
    if val_frac > 0:
        val_pos = int(n * (1 - test_frac - val_frac))
        val_split_date = pd.Timestamp(all_dates[val_pos])

    return val_split_date, test_split_date


def _train_keep_mask(t1: pd.Series, cutoff_date, embargo_days: int) -> np.ndarray:
    """Máscara booleana de quais posições de `t1` podem ficar do lado
    'anterior' a `cutoff_date` (treino, ou validação quando o cutoff é o início
    do teste): exige t0 < cutoff_date - embargo E t1 (resolução do evento)
    também < cutoff_date - embargo, ou seja, purge + embargo na MESMA data de
    corte usada para separar os conjuntos."""
    embargo_start = pd.Timestamp(cutoff_date) - pd.Timedelta(days=embargo_days)
    before_embargo = t1.index < embargo_start
    not_leaking = t1.values < np.datetime64(embargo_start)
    return before_embargo & not_leaking


def split_asset_train_val_test(t1: pd.Series, val_split_date, test_split_date, embargo_days: int = 5):
    """Aplica os cortes de data GLOBAIS a um único ativo, com purge + embargo
    em cada fronteira (treino/validação e validação/teste, ou treino/teste
    se não houver validação). Retorna (train_idx, val_idx, test_idx) -- arrays
    de posições relativas a esse `t1` (o `split_all_assets` soma o offset)."""
    idx = np.arange(len(t1))

    test_mask = t1.index >= test_split_date
    test_idx = idx[test_mask]

    if val_split_date is not None:
        val_mask = (t1.index >= val_split_date) & (~test_mask)
        # purge+embargo na fronteira treino/validação
        train_keep = _train_keep_mask(t1, val_split_date, embargo_days) & (~val_mask) & (~test_mask)
        # purge+embargo na fronteira validação/teste
        val_keep = _train_keep_mask(t1, test_split_date, embargo_days) & val_mask
        train_idx = idx[train_keep]
        val_idx = idx[val_keep]
    else:
        train_keep = _train_keep_mask(t1, test_split_date, embargo_days) & (~test_mask)
        train_idx = idx[train_keep]
        val_idx = np.array([], dtype=int)

    return train_idx, val_idx, test_idx


def split_all_assets(samples_by_asset: dict, test_frac: float = 0.2, val_frac: float = 0.0,
                      embargo_days: int = 5):
    """Aplica o split treino/[validação]/teste por DATA GLOBAL (comum a todos
    os ativos -- A5), com purge + embargo próprios em cada fronteira,
    respeitando as fronteiras de ativo (A6: a validação nunca mistura posições
    de ativos diferentes, e tem seu próprio purge/embargo, igual ao treino/teste).

    samples_by_asset : dict {asset_name: t1_series_do_ativo} na MESMA ordem em
        que os arrays X/y daquele ativo foram concatenados em load_all_assets.
    embargo_days : embargo em DIAS CORRIDOS (não mais fração de posições --
        já que o corte agora é por data, o embargo também precisa ser por
        calendário para ter o mesmo significado em todos os ativos).

    Retorna: train_idx_global, val_idx_global, test_idx_global (arrays de
    posições absolutas, prontas para indexar X/y já concatenados na mesma
    ordem de iteração usada aqui). val_idx_global vem vazio se val_frac == 0.
    """
    val_split_date, test_split_date = get_global_split_dates(samples_by_asset, test_frac, val_frac)

    train_idx_global, val_idx_global, test_idx_global = [], [], []
    offset = 0

    for asset, t1_series in samples_by_asset.items():
        train_idx, val_idx, test_idx = split_asset_train_val_test(
            t1_series, val_split_date, test_split_date, embargo_days
        )
        train_idx_global.append(train_idx + offset)
        val_idx_global.append(val_idx + offset)
        test_idx_global.append(test_idx + offset)
        offset += len(t1_series)

    return (np.concatenate(train_idx_global),
            np.concatenate(val_idx_global) if val_frac > 0 else np.array([], dtype=int),
            np.concatenate(test_idx_global))