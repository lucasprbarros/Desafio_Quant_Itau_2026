from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler


def build_windows(df: pd.DataFrame, feature_cols: list, label_col: str = 'bin',
                   t1_col: str = 't1', lookback: int = 30):
    """Monta as janelas 3D (X) a partir da série DIÁRIA COMPLETA de features
    (não das linhas esparsas pós-join com rótulos). Uma janela só é mantida se
    a sua ÚLTIMA data (a mais recente) coincidir com um evento rotulado -- essa
    é a data que o purge usa. Assim, cada janela contém `lookback` dias de
    calendário/pregão consecutivos de features, e não `lookback` eventos
    consecutivos (que, com CUSUM esparso, podiam abranger meses)."""
    feat_df = df[feature_cols].dropna()

    if len(feat_df) < lookback:
        return None, None, None

    X_raw = feat_df.values
    dates = feat_df.index

    # rótulos alinhados à mesma sequência diária de features (NaN nos dias sem evento)
    label_lookup = df[[label_col, t1_col]].reindex(dates)
    label_arr = label_lookup[label_col].values
    t1_arr = label_lookup[t1_col].values

    X_list, y_list, t1_list, event_dates = [], [], [], []
    for i in range(len(X_raw) - lookback + 1):
        end_pos = i + lookback - 1
        if pd.isna(label_arr[end_pos]) or pd.isna(t1_arr[end_pos]):
            continue
        X_list.append(X_raw[i:i + lookback])
        y_list.append(label_arr[end_pos])
        t1_list.append(t1_arr[end_pos])
        event_dates.append(dates[end_pos])

    if not X_list:
        return None, None, None

    return (np.array(X_list), np.array(y_list),
            pd.Series(t1_list, index=pd.DatetimeIndex(event_dates)))


def process_single_asset(price_path, label_path, feature_fn, feature_cols, lookback=30,
                          label_col='bin'):
    """Carrega o preço, aplica feature_fn, junta com o rótulo (coluna `label_col` + 't1')
    e monta as janelas. Retorna X, y, t1_series (t1_series indexada pela data
    da última barra de cada janela -- usada depois pelo purge).

    label_col : nome da coluna de rótulo a usar -- 'bin' (padrão, absoluto,
        vindo da tríplice barreira) ou 'bin_relative' (cross-section, gerado
        por compute_relative_labels.py a partir dos mesmos eventos)."""
    df = pd.read_csv(price_path, parse_dates=['Date']).set_index('Date')
    labels = pd.read_csv(label_path, parse_dates=['Date']).set_index('Date')

    df = feature_fn(df)

    # join à ESQUERDA -- preserva a série diária completa de features; a coluna
    # de rótulo/'t1' ficam NaN nos dias sem evento, e o filtro por rótulo
    # acontece dentro de build_windows, depois da janela já estar montada
    # com dias consecutivos reais
    df = df.join(labels[[label_col, 't1']], how='left')
    df['t1'] = pd.to_datetime(df['t1'])

    return build_windows(df, feature_cols, label_col=label_col, t1_col='t1', lookback=lookback)


def load_all_assets(series_dir, labels_dir, feature_fn, feature_cols, lookback=30,
                     label_col='bin'):
    """Retorna um dict {asset_name: (X_asset, y_asset, t1_series_asset)}.
    NÃO concatena aqui -- o agrupamento por ativo precisa sobreviver até o
    split (ver split_all_assets em validation.py), senão o purge não funciona
    e o split deixa de ser temporalmente coerente por ativo.

    label_col : repassado para process_single_asset -- 'bin' (padrão) ou
        'bin_relative' (label cross-section, ver compute_relative_labels.py)."""
    series_path, labels_path = Path(series_dir), Path(labels_dir)
    data_by_asset = {}

    for file_path in sorted(series_path.glob("*.csv")):
        asset_name = file_path.stem
        label_file = labels_path / f"{asset_name}_labels.csv"

        if label_file.exists():
            print(f"Processando: {asset_name}...")
            X_asset, y_asset, t1_asset = process_single_asset(
                file_path, label_file, feature_fn, feature_cols, lookback,
                label_col=label_col
            )
            if X_asset is not None:
                data_by_asset[asset_name] = (X_asset, y_asset, t1_asset)
        else:
            print(f"Nao foi encontrado arquivo de rotulo correspondente a {asset_name}")

    return data_by_asset


def scale_features(X_train, X_test, method: str = 'standard'):
    """Ajusta o scaler SOMENTE no treino e aplica em treino e teste (o fit
    nunca vê dados de teste/validação -- isso já estava correto e continua).

    method : 'standard' (média/desvio-padrão, sensível a outliers) ou
        'robust' (mediana/IQR via sklearn.RobustScaler, resiste melhor a
        fat tails -- retornos e ATR de ações costumam ter caudas pesadas,
        então um outlier extremo em StandardScaler pode comprimir a maior
        parte da distribuição perto de zero). Considere testar 'robust' e
        comparar a distribuição das features escaladas (describe()/histograma)
        antes de decidir qual usar em produção.
    """
    if method == 'robust':
        scaler = RobustScaler()
    elif method == 'standard':
        scaler = StandardScaler()
    else:
        raise ValueError("method deve ser 'standard' ou 'robust'.")

    scaler.fit(X_train.reshape(-1, X_train.shape[-1]))

    X_train_scaled = scaler.transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
    X_test_scaled = scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)

    return X_train_scaled, X_test_scaled, scaler


def save_dataset(X_train, X_test, y_train, y_test, output_dir="processed_data",
                  X_val=None, y_val=None):
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    np.save(output_path / "X_train.npy", X_train)
    np.save(output_path / "y_train.npy", y_train)
    np.save(output_path / "X_test.npy", X_test)
    np.save(output_path / "y_test.npy", y_test)
    if X_val is not None and y_val is not None:
        np.save(output_path / "X_val.npy", X_val)
        np.save(output_path / "y_val.npy", y_val)
    return output_path.resolve()