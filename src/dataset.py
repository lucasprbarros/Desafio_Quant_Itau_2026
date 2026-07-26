from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def build_windows(df: pd.DataFrame, feature_cols: list, label_col: str = 'bin',
                   t1_col: str = 't1', lookback: int = 30):
    """Monta as janelas 3D (X), o vetor y e o vetor t1 (resolução do rótulo
    correspondente à ÚLTIMA data de cada janela -- é essa data que o purge usa)."""
    required_cols = feature_cols + [label_col, t1_col]
    combined_df = df[required_cols].dropna()

    if len(combined_df) < lookback:
        return None, None, None

    X_raw = combined_df[feature_cols].values
    y_raw = combined_df[label_col].values
    t1_raw = combined_df[t1_col].values
    dates = combined_df.index.values

    X_3D, y_aligned, t1_aligned, dates_aligned = [], [], [], []
    for i in range(len(X_raw) - lookback + 1):
        X_3D.append(X_raw[i:i + lookback])
        y_aligned.append(y_raw[i + lookback - 1])
        t1_aligned.append(t1_raw[i + lookback - 1])
        dates_aligned.append(dates[i + lookback - 1])

    return np.array(X_3D), np.array(y_aligned), pd.Series(t1_aligned, index=pd.DatetimeIndex(dates_aligned))


def process_single_asset(price_path, label_path, feature_fn, feature_cols, lookback=30, asset_name=""):
    """Carrega o preço, aplica feature_fn, junta com o rótulo (coluna 'bin' + 't1')
    e monta as janelas. Retorna X, y, t1_series (t1_series indexada pela data
    da última barra de cada janela -- usada depois pelo purge)."""
    df = pd.read_csv(price_path, parse_dates=['Date']).set_index('Date')
    labels = pd.read_csv(label_path, parse_dates=['Date']).set_index('Date')

    df = feature_fn(df)

    # junta explicitamente pelas colunas certas -- nunca por posição/columns[0]
    df = df.join(labels[['bin', 't1']], how='inner')
    df['t1'] = pd.to_datetime(df['t1'])
    
    if asset_name:
        out_dir = Path('processed_data')
        out_dir.mkdir(exist_ok=True)
        df.to_csv(out_dir / f"{asset_name}_processed.csv")

    return build_windows(df, feature_cols, label_col='bin', t1_col='t1', lookback=lookback)


def load_all_assets(series_dir, labels_dir, feature_fn, feature_cols, lookback=30):
    """Retorna um dict {asset_name: (X_asset, y_asset, t1_series_asset)}.
    NÃO concatena aqui -- o agrupamento por ativo precisa sobreviver até o
    split (ver split_all_assets em validation.py), senão o purge não funciona
    e o split deixa de ser temporalmente coerente por ativo."""
    series_path, labels_path = Path(series_dir), Path(labels_dir)
    data_by_asset = {}

    for file_path in sorted(series_path.glob("*.csv")):
        asset_name = file_path.stem
        label_file = labels_path / f"{asset_name}_labels.csv"

        if label_file.exists():
            print(f"Processando: {asset_name}...")
            X_asset, y_asset, t1_asset = process_single_asset(
                file_path, label_file, feature_fn, feature_cols, lookback, asset_name
            )
            if X_asset is not None:
                data_by_asset[asset_name] = (X_asset, y_asset, t1_asset)
        else:
            print(f"Nao foi encontrado arquivo de rotulo correspondente a {asset_name}")

    return data_by_asset


def scale_features(X_train, X_val, X_test):
    """Ajusta o StandardScaler SOMENTE no treino e aplica em treino, validação e teste."""
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, X_train.shape[-1]))

    X_train_scaled = scaler.transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
    X_val_scaled = scaler.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)
    X_test_scaled = scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def save_dataset(X_train, X_val, X_test, y_train, y_val, y_test, output_dir="processed_data"):
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    np.save(output_path / "X_train.npy", X_train)
    np.save(output_path / "y_train.npy", y_train)
    np.save(output_path / "X_val.npy", X_val)
    np.save(output_path / "y_val.npy", y_val)
    np.save(output_path / "X_test.npy", X_test)
    np.save(output_path / "y_test.npy", y_test)
    return output_path.resolve()