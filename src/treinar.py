"""
Treina o classificador de matéria, mede e salva.

1. Validação cruzada (3 partes) no treino: acerta o rótulo final?
2. Prova nas 130 questões rotuladas à mão, que nunca entram no treino.
3. O mesmo modelo treinado com os rótulos antigos do banco, para ver se corrigir valeu.

Entrada: data/raw/questoes.csv e data/processed/questoes_rotuladas.csv
Saída: models/materia.joblib (fora do Git) e data/avaliacao/modelo_materia.json

Uso: python src/treinar.py    (cerca de 1 minuto)
"""

import json

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold

from avaliar_rotulos import PROVA, pontuar
from juntar_rotulos import DATA_RAW, RAIZ, SAIDA, separar
from modelo import MARGEM_SEGURA, ClassificadorDeMaterias, chave

MODELO = RAIZ / "models" / "materia.joblib"
METRICAS = RAIZ / "data" / "avaliacao" / "modelo_materia.json"


def carregar():
    df = pd.read_csv(SAIDA).merge(pd.read_csv(DATA_RAW / "questoes.csv")[["id", "enunciado"]], on="id")
    df["chave"] = df["enunciado"].map(chave)
    prova = df[df["uso"] == "prova"].reset_index(drop=True)
    treino = df[(df["uso"] == "treino") & ~df["chave"].isin(prova["chave"])]
    return treino.drop_duplicates("chave").reset_index(drop=True), prova


def treinar_e_prever(textos, listas, textos_teste):
    modelo = ClassificadorDeMaterias().fit(textos, listas)
    return modelo, modelo.predict(textos_teste)


def main():
    treino, prova = carregar()
    textos = treino["enunciado"]
    finais = treino["materias_final"].map(separar)
    do_banco = treino["materia_banco"].map(lambda t: separar(t)[:1])
    principal = finais.str[0]
    print(f"Treino: {len(treino)} questões | prova: {len(prova)}")

    partes = list(StratifiedKFold(3, shuffle=True, random_state=42).split(textos, principal))
    tarefas = [(textos[a], finais[a], textos[b]) for a, b in partes]
    tarefas += [(textos, finais, prova["enunciado"]), (textos, do_banco, prova["enunciado"])]
    *validacao, (modelo, na_prova), (_, na_prova_banco) = joblib.Parallel(n_jobs=5)(
        joblib.delayed(treinar_e_prever)(*t) for t in tarefas
    )

    previsto = pd.concat([p.set_index(b) for (_, b), (_, p) in zip(partes, validacao)]).sort_index()
    acertou = previsto["materia_principal"] == principal
    seguras = ~previsto["revisar"]
    print("\nValidação cruzada, contra o rótulo final")
    print(classification_report(principal, previsto["materia_principal"]))

    humano = pd.read_csv(PROVA).set_index("id")["humano"].map(separar).loc[prova["id"]]
    placar = {
        "rótulos novos": pontuar(na_prova["materias"].map(separar), humano),
        "rótulos do banco": pontuar(na_prova_banco["materias"].map(separar), humano),
    }
    print("Prova nas 130, mesmo modelo treinado com:")
    print(pd.DataFrame(placar).T.to_string())

    metricas = {
        "questoes_no_treino": len(treino),
        "validacao_cruzada": {
            "acuracia": round(accuracy_score(principal, previsto["materia_principal"]), 3),
            "f1_macro": round(f1_score(principal, previsto["materia_principal"], average="macro"), 3),
            "margem_segura": MARGEM_SEGURA,
            "questoes_com_margem_segura": round(float(seguras.mean()), 3),
            "acuracia_com_margem_segura": round(float(acertou[seguras].mean()), 3),
        },
        "prova_130": {
            nome: {k: None if pd.isna(v) else v if isinstance(v, str) else float(v) for k, v in p.items()}
            for nome, p in placar.items()
        },
    }
    METRICAS.write_text(json.dumps(metricas, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    MODELO.parent.mkdir(exist_ok=True)
    joblib.dump(modelo, MODELO, compress=3)
    print(json.dumps(metricas["validacao_cruzada"], ensure_ascii=False, indent=2))
    print(f"Modelo salvo em {MODELO.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
