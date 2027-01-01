"""
Treina o classificador de matéria, mede e salva.

O treino junta as questões do LemmaS com as novas, que a LLM rotulou. Sem os arquivos das novas, usa só o LemmaS.

1. Validação cruzada (3 partes): acerta o rótulo do treino?
2. Prova nas 130 questões do LemmaS rotuladas à mão, com os rótulos corrigidos e com os antigos do banco.
3. Prova nas questões novas rotuladas à mão, com e sem as novas no treino.
4. Separa as novas que entram direto: a LLM e o modelo, que não aprendeu com a questão, concordam, e ele tem folga.

As questões das duas provas nunca entram no treino.

Entrada: data/raw/questoes.csv e, em data/processed, questoes_rotuladas.csv, novas_questoes.csv e llm_novas.csv
Saída: models/materia.joblib e data/processed/novas_rotuladas.csv (fora do Git) e data/avaliacao/modelo_materia.json

Uso: python src/treinar.py    (cerca de 2 minutos)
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
PROVA_NOVAS = RAIZ / "data" / "avaliacao" / "rotulos_novas_100.csv"
NOVAS = RAIZ / "data" / "processed" / "novas_questoes.csv"  # de importar_questoes.py
NOVAS_LLM = RAIZ / "data" / "processed" / "llm_novas.csv"  # de classificar_openrouter.py
NOVAS_ROTULADAS = RAIZ / "data" / "processed" / "novas_rotuladas.csv"


def carregar():
    df = pd.read_csv(SAIDA).merge(pd.read_csv(DATA_RAW / "questoes.csv")[["id", "enunciado"]], on="id")
    df["chave"] = df["enunciado"].map(chave)
    prova = df[df["uso"] == "prova"].reset_index(drop=True)
    treino = df[(df["uso"] == "treino") & ~df["chave"].isin(prova["chave"])]
    return treino.drop_duplicates("chave").reset_index(drop=True), prova


def separar_novas(novas, llm, gabarito, chaves_do_lemmas):
    """Devolve as novas com o rótulo da LLM e a prova. A coluna `treina` diz quais podem ensinar o modelo."""
    novas = novas.assign(chave=novas["texto"].fillna("").map(chave))
    prova = gabarito.dropna(subset="humano").merge(novas[["id", "texto"]], on="id", validate="1:1")
    na_prova = novas["id"].isin(gabarito["id"])
    proibidas = set(novas.loc[na_prova, "chave"]) | set(chaves_do_lemmas)

    novas = novas[novas["situacao"] == "nova"].merge(llm[["id", "materias_llm", "tecnica"]], on="id", validate="1:1")
    novas["treina"] = ~novas["chave"].isin(proibidas) & ~novas["chave"].duplicated()
    return novas, prova


def precisa_conferir(da_llm, previsao):
    """Só dispensa a revisão quando a LLM e o modelo concordam na principal e o modelo está seguro."""
    return (da_llm.map(separar).str[0] != previsao["materia_principal"]) | previsao["revisar"]


def treinar_e_prever(textos, listas, *testes):
    modelo = ClassificadorDeMaterias().fit(textos, listas)
    return modelo, [modelo.predict(t) for t in testes]


def medir(principal, previsto):
    acertou = previsto["materia_principal"] == principal
    seguras = ~previsto["revisar"]
    return {
        "acuracia": round(accuracy_score(principal, previsto["materia_principal"]), 3),
        "f1_macro": round(f1_score(principal, previsto["materia_principal"], average="macro"), 3),
        "margem_segura": MARGEM_SEGURA,
        "questoes_com_margem_segura": round(float(seguras.mean()), 3),
        "acuracia_com_margem_segura": round(float(acertou[seguras].mean()), 3),
    }


def main():
    treino, prova = carregar()
    tem_novas = NOVAS.exists() and NOVAS_LLM.exists()
    if tem_novas:
        novas, prova_novas = separar_novas(
            pd.read_csv(NOVAS, low_memory=False), pd.read_csv(NOVAS_LLM), pd.read_csv(PROVA_NOVAS),
            pd.concat([treino["chave"], prova["chave"]]),
        )  # fmt: skip
    else:
        novas = pd.DataFrame(columns=["id", "texto", "materias_llm", "treina"]).astype({"treina": bool})
        prova_novas = pd.DataFrame(columns=["id", "texto", "humano", "llm", "lote"])
    ensinam = novas[novas["treina"]]

    n = len(treino)  # as primeiras n são do LemmaS, o resto são as novas
    textos = pd.concat([treino["enunciado"], ensinam["texto"]], ignore_index=True)
    listas = pd.concat([treino["materias_final"], ensinam["materias_llm"]], ignore_index=True).map(separar)
    do_banco = treino["materia_banco"].map(lambda t: separar(t)[:1])
    principal = listas.str[0]
    print(f"Treino: {n} do LemmaS + {len(ensinam)} novas | provas: {len(prova)} do LemmaS + {len(prova_novas)} novas")

    partes = list(StratifiedKFold(3, shuffle=True, random_state=42).split(textos, principal))
    # As novas que não ensinam também precisam de uma previsão. O modelo final nunca viu nenhuma delas.
    de_fora = novas.loc[~novas["treina"], "texto"].reset_index(drop=True)
    testes = [prova["enunciado"]] + ([prova_novas["texto"], de_fora] if tem_novas else [])
    tarefas = [(textos, listas, *testes)]
    tarefas += [(textos[a], listas[a], textos[b]) for a, b in partes]
    tarefas += [(treino["enunciado"], do_banco, prova["enunciado"])]
    if tem_novas:
        tarefas += [(treino["enunciado"], listas[:n], *testes[:2])]
    resultados = joblib.Parallel(n_jobs=6)(joblib.delayed(treinar_e_prever)(*t) for t in tarefas)
    (modelo, previstos), *validacao = resultados[:4]
    so_lemmas = resultados[5][1] if tem_novas else previstos

    previsto = pd.concat([p.set_index(b) for (_, b), (_, [p]) in zip(partes, validacao)]).sort_index()
    print("\nValidação cruzada nas questões do LemmaS, contra o rótulo final")
    print(classification_report(principal[:n], previsto["materia_principal"][:n]))

    def nota(previsao, humano):
        return pontuar(previsao["materias"].map(separar), humano)

    humano = pd.read_csv(PROVA).set_index("id")["humano"].map(separar).loc[prova["id"]]
    provas = {
        "prova_130": {
            "rótulos corrigidos": nota(so_lemmas[0], humano),
            "rótulos do banco": nota(resultados[4][1][0], humano),
        }
    }
    metricas = {"questoes_no_treino": {"lemmas": n, "novas": len(ensinam)}, "validacao_cruzada": medir(principal[:n], previsto[:n])}
    if tem_novas:
        provas["prova_130"]["rótulos corrigidos + novas"] = nota(previstos[0], humano)
        humano = prova_novas["humano"].map(separar)
        for lote, quais in {"": humano.index, "_lote_2": prova_novas.index[prova_novas["lote"] == 2]}.items():
            provas[f"prova_novas{lote}"] = {
                "LLM": pontuar(prova_novas["llm"].map(separar)[quais], humano[quais]),
                "modelo só com LemmaS": nota(so_lemmas[1].loc[quais], humano[quais]),
                "modelo com LemmaS + novas": nota(previstos[1].loc[quais], humano[quais]),
            }

        # Cada nova recebe a previsão de um modelo que não aprendeu com ela
        saida = pd.concat([previsto[n:].set_axis(ensinam.index), previstos[2].set_axis(novas.index[~novas["treina"]])]).sort_index()
        conferir = precisa_conferir(novas["materias_llm"], saida)
        novas.drop(columns=[*saida.columns, "chave"], errors="ignore").join(saida.add_suffix("_modelo")).assign(
            conferir=conferir
        ).to_csv(NOVAS_ROTULADAS, index=False, encoding="utf-8-sig")
        certa = pd.Series([separar(l)[0] in h for l, h in zip(prova_novas["llm"], humano)])
        direto = ~precisa_conferir(prova_novas["llm"], previstos[1])
        metricas["novas_rotuladas"] = {
            "total": len(novas),
            "entram_direto": int((~conferir).sum()),
            "na_prova_direto": f"{certa[direto].sum()} certas de {direto.sum()}",
            "na_prova_conferir": f"{certa[~direto].sum()} certas de {(~direto).sum()}",
        }

    for nome, placar in provas.items():
        print(f"\n{nome}\n{pd.DataFrame(placar).T.to_string()}")
        metricas[nome] = {
            linha: {k: None if pd.isna(v) else v if isinstance(v, str) else float(v) for k, v in p.items()}
            for linha, p in placar.items()
        }
    METRICAS.write_text(json.dumps(metricas, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    MODELO.parent.mkdir(exist_ok=True)
    joblib.dump(modelo, MODELO, compress=3)
    print("\n" + json.dumps({k: metricas[k] for k in metricas if k not in provas}, ensure_ascii=False, indent=2))
    print(f"Modelo salvo em {MODELO.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
