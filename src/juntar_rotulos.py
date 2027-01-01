"""
Junta o rótulo do banco com as duas rodadas do Qwen e gera o rótulo final de cada questão.

Entrada (data/raw, fora do Git): questoes.csv, rotulos.csv, llm_banco_v1.csv, llm_banco_v2.csv
Ajustes feitos à mão: data/ajustes_rotulos.csv
Saída: data/processed/questoes_rotuladas.csv

Uso: python src/juntar_rotulos.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
DATA_RAW = RAIZ / "data" / "raw"
AJUSTES = RAIZ / "data" / "ajustes_rotulos.csv"
SAIDA = RAIZ / "data" / "processed" / "questoes_rotuladas.csv"

LOGICA = "Lógica Matemática"
ESTATISTICA = "Estatística"
FINANCEIRA = "Matemática Financeira"

# Matérias que o banco guardava só no tópico, dentro de Probabilidade e Combinatória ou outra
MATERIA_DO_TOPICO = {
    "Lógica Matemática": LOGICA,
    "Lógica": LOGICA,
    "Teoria dos Conjuntos": LOGICA,
    "Estatística": ESTATISTICA,
    "Medidas de Tendência Central": ESTATISTICA,
    "Matemática Financeira": FINANCEIRA,
}

# O banco e a auditoria usam nomes diferentes para a mesma matéria
UNIFY_MAP = {
    "Álgebra Linear I": "Álgebra Linear",
    "Cálculo 3": "Cálculo",
    "Polinômios": "Polinômios e Complexos",
    "Matemática Básica": "Aritmética",
}


def separar(texto):
    """'Polinômios, Álgebra' -> ['Polinômios e Complexos', 'Álgebra'], sem repetir."""
    if pd.isna(texto):
        return []
    nomes = [n.strip() for n in str(texto).split(",") if n.strip()]
    return list(dict.fromkeys(UNIFY_MAP.get(n, n) for n in nomes))


def escolher_principal(banco, v1):
    """Fica a do banco, a não ser que o Qwen nem cite ela entre as até 3 da v1."""
    if not v1 or banco in v1:
        return banco
    return v1[0]


def rotular(banco, v1, v2, topico="", ajuste=None):
    """Devolve a lista final de matérias, com a principal na frente."""
    principal = ajuste or MATERIA_DO_TOPICO.get(topico)
    if principal is None:
        principal = escolher_principal(banco, v1)
        if principal == LOGICA:  # o Qwen usa Lógica para tudo que "exige raciocínio"
            principal = banco

    # Matéria extra só entra se as duas rodadas citaram
    extras = [m for m in v1 if m in v2 and m not in (principal, LOGICA)]
    if principal in (ESTATISTICA, FINANCEIRA):
        # as duas não estavam na lista do Qwen, que marcava Aritmética no lugar
        extras = [m for m in extras if m != "Aritmética"]
    return [principal, *extras]


def motivo_para_excluir(enunciados):
    """Questões que ninguém consegue classificar só pelo texto. Vazio = pode usar."""
    pede_figura = enunciados.str.contains(r"\[ver figura|figura anexa", case=False)
    tem_imagem = enunciados.str.contains(r"!\[[^\]]*\]\(")
    quebrada = enunciados.str.contains("(A) Alternativa A", regex=False)
    return np.select([quebrada, pede_figura & ~tem_imagem], ["sem enunciado", "figura ausente"], default="")


def juntar(questoes, v1, v2, ajustes, ids_da_prova):
    for nome, tabela in {"questoes": questoes, "v1": v1, "v2": v2, "ajustes": ajustes}.items():
        assert tabela["id"].is_unique, f"id repetido em {nome}"
    assert set(ajustes["id"]) <= set(questoes["id"]), "Tem ajuste para id que não existe"

    df = questoes[["id", "materia", "topico"]].rename(columns={"materia": "materia_banco"})
    df["materias_v1"] = df["id"].map(v1.set_index("id")["materias_llm"])
    df["materias_v2"] = df["id"].map(v2.set_index("id")["materias_llm"])

    manuais = ajustes[ajustes["ajuste"] == "materia"].set_index("id")["materia"].to_dict()
    banco = df["materia_banco"].map(lambda t: separar(t)[0])
    listas = [
        rotular(b, separar(a), separar(c), t, manuais.get(i))
        for i, b, a, c, t in zip(df["id"], banco, df["materias_v1"], df["materias_v2"], df["topico"])
    ]
    df["materia_principal"] = [lista[0] for lista in listas]
    df["materias_final"] = [", ".join(lista) for lista in listas]
    df["mudou"] = df["materia_principal"] != banco

    excluir = ajustes[ajustes["ajuste"] == "excluir"].set_index("id")["motivo"]
    motivo = pd.Series(motivo_para_excluir(questoes["enunciado"]), index=df.index)
    df["motivo_exclusao"] = df["id"].map(excluir).fillna(motivo)

    # As 130 rotuladas à mão são a prova: nunca entram no treino
    df["uso"] = np.select(
        [df["id"].isin(ids_da_prova), df["motivo_exclusao"] != ""], ["prova", "excluida"], default="treino"
    )
    return df


def main():
    df = juntar(
        questoes=pd.read_csv(DATA_RAW / "questoes.csv"),
        v1=pd.read_csv(DATA_RAW / "llm_banco_v1.csv"),
        v2=pd.read_csv(DATA_RAW / "llm_banco_v2.csv"),
        ajustes=pd.read_csv(AJUSTES),
        ids_da_prova=pd.read_csv(DATA_RAW / "rotulos.csv")["id"],
    )
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SAIDA, index=False, encoding="utf-8-sig")

    n_materias = df["materias_final"].str.split(", ").str.len()
    print(f"{len(df)} questões em {SAIDA.relative_to(RAIZ)}")
    print(f"Matéria principal mudou em {df['mudou'].sum()} ({df['mudou'].mean():.1%})")
    print(f"Com mais de uma matéria: {(n_materias > 1).sum()} ({(n_materias > 1).mean():.1%})")
    print(df["uso"].value_counts().to_string())
    antes = df["materia_banco"].map(lambda t: separar(t)[0]).value_counts()
    tabela = pd.DataFrame({"antes": antes, "depois": df["materia_principal"].value_counts()})
    print(tabela.fillna(0).astype(int).sort_values("depois", ascending=False).to_string())


if __name__ == "__main__":
    main()
