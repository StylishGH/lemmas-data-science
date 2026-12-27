"""
Classifica questões novas com o modelo treinado.

Entrada: um CSV com as colunas id e enunciado.
Saída: um CSV com a matéria principal, todas as matérias e se vale uma pessoa conferir.

Uso: python src/classificar.py novas.csv classificadas.csv
"""

import sys

import joblib
import pandas as pd

from treinar import MODELO


def classificar(questoes, modelo):
    faltando = {"id", "enunciado"} - set(questoes.columns)
    if faltando:
        raise ValueError(f"Faltam colunas no CSV: {sorted(faltando)}")
    if questoes["id"].duplicated().any():
        raise ValueError("Tem id repetido no CSV")

    textos = questoes["enunciado"].fillna("").astype(str)
    saida = modelo.predict(textos)
    saida.insert(0, "id", questoes["id"].to_numpy())
    vazias = (textos.str.strip() == "").to_numpy()
    saida.loc[vazias, ["materia_principal", "materias"]] = None  # sem texto, sem palpite
    saida.loc[vazias, "revisar"] = True
    return saida


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    if not MODELO.exists():
        sys.exit("Modelo não encontrado. Rode antes: python src/treinar.py")
    saida = classificar(pd.read_csv(sys.argv[1]), joblib.load(MODELO))
    saida.to_csv(sys.argv[2], index=False, encoding="utf-8-sig")
    print(f"{len(saida)} questões classificadas, {saida['revisar'].sum()} para conferir: {sys.argv[2]}")


if __name__ == "__main__":
    main()
