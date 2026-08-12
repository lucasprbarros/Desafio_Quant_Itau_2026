"""
Backtest simplificado de uma regra de reversão, SEM machine learning.

Hipótese: quando EMA50_200_Diff está muito NEGATIVO (preço bem abaixo da
tendência de longo prazo), o IC apontou reversão para cima -> sinal de compra.

Metodologia (propositalmente simples, dado o prazo de hoje):
- Para cada ativo, calcula um limiar CAUSAL (expanding quantile, shift(1) --
  só usa dados até o dia anterior, nunca vaza o futuro) do 30º percentil de
  EMA50_200_Diff.
- Um evento "dispara" o sinal se seu EMA50_200_Diff, no dia do evento (t0),
  estiver ABAIXO desse limiar causal.
- Compara o retorno realizado (`ret`, já salvo em Labels/*_labels.csv pela
  tríplice barreira) dos eventos que dispararam o sinal vs. todos os eventos.

NÃO é uma equity curve completa (sem position sizing, sem custos de
transação, sem alocação em caixa/Selic) -- é um diagnóstico rápido de
"esse sinal tem hit rate/retorno médio melhor que a média dos eventos?".
Se o resultado for promissor, vale formalizar num backtest.py completo
depois (como o do projeto do veterano).

Uso: python reversal_rule_backtest.py
(rodar na raiz do projeto, onde estão Series/ e Labels/)
"""
import glob
import os
import numpy as np
import pandas as pd

from features import add_features  # reaproveita o cálculo já existente

SERIES_DIR = "Series"
LABELS_DIR = "Labels"
CAUSAL_WINDOW_MIN_PERIODS = 100   # não calcula quantil causal sem histórico mínimo
QUANTILE_THRESHOLD = 0.30          # "muito negativo" = abaixo do 30º percentil histórico


def load_asset_signal(asset_stem: str) -> pd.DataFrame:
    price_path = os.path.join(SERIES_DIR, f"{asset_stem}.csv")
    label_path = os.path.join(LABELS_DIR, f"{asset_stem}_labels.csv")
    if not (os.path.exists(price_path) and os.path.exists(label_path)):
        return None

    df = pd.read_csv(price_path, parse_dates=["Date"]).set_index("Date")
    df = add_features(df)

    labels = pd.read_csv(label_path, parse_dates=["Date"]).set_index("Date")

    # limiar CAUSAL: quantil expandindo, deslocado 1 dia -- nunca usa o
    # próprio dia ou o futuro para definir "o que é considerado extremo"
    causal_threshold = (
        df["EMA50_200_Diff"]
        .expanding(min_periods=CAUSAL_WINDOW_MIN_PERIODS)
        .quantile(QUANTILE_THRESHOLD)
        .shift(1)
    )

    merged = labels.join(df[["EMA50_200_Diff"]], how="left")
    merged["threshold"] = causal_threshold.reindex(merged.index)
    merged["signal"] = merged["EMA50_200_Diff"] < merged["threshold"]
    merged["asset"] = asset_stem

    return merged.dropna(subset=["EMA50_200_Diff", "threshold", "ret"])


def main():
    asset_stems = sorted(
        os.path.splitext(os.path.basename(p))[0]
        for p in glob.glob(os.path.join(SERIES_DIR, "*.csv"))
    )

    all_events = []
    for stem in asset_stems:
        events = load_asset_signal(stem)
        if events is not None and len(events) > 0:
            all_events.append(events)

    if not all_events:
        print("Nenhum evento encontrado -- confira SERIES_DIR/LABELS_DIR.")
        return

    combined = pd.concat(all_events)

    baseline = combined["ret"]
    triggered = combined.loc[combined["signal"], "ret"]
    not_triggered = combined.loc[~combined["signal"], "ret"]

    def summarize(name, s):
        n = len(s)
        if n == 0:
            print(f"  {name}: sem eventos")
            return
        mean_ret = s.mean()
        win_rate = (s > 0).mean()
        std_ret = s.std()
        # Sharpe "de evento" -- não anualizado de verdade (eventos são
        # assíncronos), só uma razão risco/retorno grosseira pra comparação
        naive_sharpe = mean_ret / std_ret if std_ret > 0 else np.nan
        print(f"  {name}: n={n:4d} | ret médio={mean_ret:+.4%} | "
              f"win rate={win_rate:.1%} | std={std_ret:.4%} | "
              f"retorno/risco={naive_sharpe:.3f}")

    print("=" * 70)
    print("REGRA DE REVERSÃO -- EMA50_200_Diff abaixo do 30º percentil causal")
    print("=" * 70)
    print(f"Total de eventos avaliados: {len(combined)}")
    print(f"Eventos com sinal disparado: {len(triggered)} "
          f"({len(triggered)/len(combined):.1%} do total)")
    print()
    summarize("TODOS os eventos (baseline)", baseline)
    summarize("Eventos COM sinal (regra ativa)", triggered)
    summarize("Eventos SEM sinal", not_triggered)

    print()
    print("--- Por ativo (eventos com sinal) ---")
    for asset, grp in combined.groupby("asset"):
        trig = grp.loc[grp["signal"], "ret"]
        if len(trig) > 0:
            print(f"  {asset:12s} n={len(trig):3d} ret médio={trig.mean():+.4%} "
                  f"win rate={(trig > 0).mean():.1%}")

    print()
    print("=" * 70)
    print("LEITURA")
    print("=" * 70)
    print("""
- Se o retorno médio/win rate dos eventos COM sinal for visivelmente melhor
  que o baseline (todos os eventos), a regra captura algo real -- vale
  formalizar num backtest.py completo (position sizing, custos, caixa).
- Se ficar parecido com o baseline, o sinal isolado não é suficientemente
  forte por si só, mesmo com IC individual razoável -- resultado igualmente
  válido de se documentar (mesma conclusão do ablation do projeto veterano).
- É NORMAL o win rate ficar perto de 50% mesmo com edge real -- o que importa
  é se o retorno médio dos vencedores supera o dos perdedores (assimetria),
  não só a frequência de acerto.
""")


if __name__ == "__main__":
    main()