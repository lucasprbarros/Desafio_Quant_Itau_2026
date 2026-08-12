"""
Gera um label CROSS-SECTION a partir dos Labels/*_labels.csv já existentes,
sem re-rodar CUSUM nem a tríplice barreira (labeling.py não muda).

Ideia (adaptada do projeto do veterano, seção 0.1 do STRATEGY.md dele):
o label absoluto (bin: -1/0/1, baseado só no PRÓPRIO retorno do evento
tocando PT/SL/tempo) fica dominado pela direção geral do mercado no
período (2020-2026 cobre ciclos inteiros de alta/baixa de juros). Um label
RELATIVO -- "esse evento teve retorno melhor ou pior que a mediana de
eventos de OUTROS ativos no mesmo período?" -- remove esse componente comum
de mercado e pode revelar sinal de seleção entre ativos que o label
absoluto está mascarando.

Metodologia (simplificada para o prazo de hoje):
- Agrupa todos os eventos (todos os ativos) por MÊS de início (t0).
- Para cada mês, calcula a mediana do `ret` de TODOS os eventos daquele mês
  (todos os ativos juntos) -- essa mediana representa o "retorno típico do
  mercado" naquele período.
- bin_relative = 1 se o `ret` do evento > mediana do mês, senão 0.
- Meses com poucos eventos (< MIN_EVENTS_PER_MONTH) têm a mediana pouco
  confiável -- esses eventos são marcados com bin_relative = NaN (descartados
  do experimento, documentar como limitação).

IMPORTANTE -- isto é causal? Parcialmente, com uma ressalva a documentar:
a mediana de um mês usa eventos cujo `t0` caiu naquele mês, mas alguns desses
eventos só RESOLVEM (t1) depois -- ou seja, ao comparar o evento do ativo A
com a mediana do mês, você está implicitamente usando o retorno *já
resolvido* de eventos de outros ativos que começaram no mesmo mês, alguns
dos quais podem ter resolvido depois do t0 do ativo A. Para um experimento
rápido de sinal isso é uma aproximação aceitável (é o que o veterano também
faz ao usar a mediana "contemporânea" do universo), mas para um backtest
walk-forward de verdade isso precisaria ser tratado com mais cuidado
(mediana só de eventos já resolvidos até aquele ponto no tempo).

Saída: cria/atualiza Labels_relative/<asset>_labels.csv -- uma cópia COMPLETA de
cada Labels/<asset>_labels.csv original, com a coluna 'bin_relative' adicionada.
NÃO mexe em Labels/ original -- assim o main.py pode rodar label_all_assets()
normalmente (regenerando Labels/) sem nunca apagar o bin_relative, e você não
precisa comentar nada nem se preocupar com ordem de execução.

Uso: python compute_relative_labels.py
"""
import glob
import os
import numpy as np
import pandas as pd

LABELS_DIR = "Labels"
LABELS_RELATIVE_DIR = "Labels_relative"  # pasta de saída, separada e independente
MIN_EVENTS_PER_MONTH = 5  # abaixo disso, mediana pouco confiável -> NaN


def main():
    os.makedirs(LABELS_RELATIVE_DIR, exist_ok=True)

    label_files = sorted(glob.glob(os.path.join(LABELS_DIR, "*_labels.csv")))
    label_files = [f for f in label_files if "all_assets" not in f]

    if not label_files:
        print(f"Nenhum arquivo *_labels.csv encontrado em {LABELS_DIR}/")
        return

    per_asset = {}
    for path in label_files:
        asset = os.path.basename(path).replace("_labels.csv", "")
        df = pd.read_csv(path, parse_dates=["Date"]).set_index("Date")
        # segurança: se Labels/ (a fonte) já tiver uma coluna bin_relative
        # de uma versão antiga deste script, descarta antes de recalcular
        df = df.drop(columns=["bin_relative"], errors="ignore")
        df["asset"] = asset
        per_asset[asset] = df

    combined = pd.concat(per_asset.values()).sort_index()
    combined["month"] = combined.index.to_period("M")

    # mediana de ret por mês, usando TODOS os ativos juntos (cross-section)
    month_counts = combined.groupby("month").size()
    month_median = combined.groupby("month")["ret"].median()

    valid_months = month_counts[month_counts >= MIN_EVENTS_PER_MONTH].index
    print(f"Meses totais: {len(month_counts)} | "
          f"meses com >= {MIN_EVENTS_PER_MONTH} eventos (usados): {len(valid_months)}")

    combined["bin_relative"] = np.where(
        combined["month"].isin(valid_months),
        (combined["ret"] > combined["month"].map(month_median)).astype(float),
        np.nan
    )

    n_valid = combined["bin_relative"].notna().sum()
    n_total = len(combined)
    print(f"Eventos com bin_relative válido: {n_valid}/{n_total} "
          f"({n_valid/n_total:.1%})")

    if n_valid > 0:
        dist = combined["bin_relative"].value_counts(dropna=True)
        print(f"Distribuição do bin_relative: {dist.to_dict()} "
              "(deve ficar perto de 50/50 por construção)")

    # grava CÓPIA COMPLETA (não sobrescreve Labels/ original) em Labels_relative/
    for asset, df in per_asset.items():
        # CRÍTICO: filtrar combined só para ESTE ativo antes de juntar --
        # combined tem os 10 ativos empilhados, com datas repetidas ENTRE
        # ativos diferentes (dois papéis podem ter evento no mesmo dia).
        # Juntar por data sem filtrar por ativo multiplica linhas (uma linha
        # de df vira várias, uma para cada ativo que compartilhou aquela
        # data) -- foi isso que gerou o "duplicate labels" no build_windows.
        asset_bin_relative = combined.loc[combined["asset"] == asset, ["bin_relative"]]
        merged = df.join(asset_bin_relative, how="left")
        merged = merged.drop(columns=["asset"], errors="ignore")
        out_path = os.path.join(LABELS_RELATIVE_DIR, f"{asset}_labels.csv")
        merged.to_csv(out_path)
        print(f"  [{asset}] gravado -> {out_path}")

    combined_out = combined.drop(columns=["month"]).sort_index()
    combined_out.to_csv(os.path.join(LABELS_RELATIVE_DIR, "all_assets_labels.csv"))
    print(f"\nGravado: {os.path.join(LABELS_RELATIVE_DIR, 'all_assets_labels.csv')}")
    print(f"\n{LABELS_DIR}/ original NÃO foi tocado -- pode rodar main.py normalmente")
    print(f"(inclusive label_all_assets) sem nenhum risco de apagar o bin_relative.")
    print(f"Para usar: aponte LABELS_DIR='{LABELS_RELATIVE_DIR}' só na chamada de")
    print("load_all_assets(...), com label_col='bin_relative' (ver instruções no chat).")


if __name__ == "__main__":
    main()