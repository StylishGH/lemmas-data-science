"""
Encontra questões de matemática novas no banco-de-questoes do Hugging Face.

1. Separa matemática do resto. Onde a banca não diz a matéria, um filtro treinado no próprio dataset decide.
2. Tira as repetidas: dentro do dataset e contra o banco do LemmaS.
3. Marca as que não dá para usar como estão (item solto, capa, várias juntas, texto ruim, solução junto) e as duvidosas.
4. Classifica a matéria com o modelo treinado.

Entrada: texto.parquet de huggingface.co/datasets/bsvaz/banco-de-questoes, data/raw/questoes.csv e models/materia.joblib
Saída: data/processed/novas_questoes.csv e novas_para_llm.csv, a entrada de classificar_openrouter.py (fora do Git)

Uso: python src/importar_questoes.py caminho/texto.parquet    (cerca de 2 minutos)
"""

import re
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

from juntar_rotulos import DATA_RAW, RAIZ
from treinar import MODELO

SAIDA = RAIZ / "data" / "processed" / "novas_questoes.csv"
PARA_LLM = RAIZ / "data" / "processed" / "novas_para_llm.csv"

# Nome da banca no LemmaS -> código no dataset
BANCAS = {
    "AFA": "afa", "Colégio Naval": "colegio_naval", "EFOMM": "efomm", "ENEM": "enem_inep", "EPCAR": "epcar",
    "Escola Naval": "escola_naval", "EsPCEx": "espcex", "FUVEST": "fuvest", "IME": "ime", "ITA": "ita",
    "UNICAMP": "unicamp",
}  # fmt: skip

SOLUCAO = re.compile(r"^\W*(?:solu[çc][ãa]o|resolução|resposta esperada|expectativa de resposta|objetivo da questão)\b", re.IGNORECASE | re.MULTILINE)
# Parte das provas de Cálculo da UFRJ vem resolvida sem avisar. Quem usa estas palavras é a solução, não o enunciado.
RESOLVIDA = re.compile(
    r"^\W*(?:gabarito|prova:|resposta:)|\b(?:logo|portanto|assim|donde|temos que|teremos|obtemos|segue que|concluímos|"
    r"pela regra|pelo teorema)\b",
    re.IGNORECASE | re.MULTILINE,
)

# As instruções da capa são numeradas e o dataset confunde algumas com questão: "8. Ao final da prova, entregue-a..."
CAPA = re.compile(
    r"^\W*\d*\W*(?:ao\s?fi ?nal da prova|os espaços em branco|respostas sem justifi|marque apenas uma alternativa|"
    r"para cada questão marque|preencha o cart|confira (?:sua|a) prova|não é permitido|não use celular|visite nossas|"
    r"a prova (?:terá|pode ser feita|de \w+ é constituída)|a duração da prova|o cartão.resposta|lembre-se de assinar|"
    r"você deverá transcrever|o tempo mínimo de permanência)",
    re.IGNORECASE,
)


def palavras(texto):
    """Só as palavras, sem fórmulas: é o que sobra igual entre o PDF e o LaTeX."""
    texto = re.sub(r"!\[.*?\]\(.*?\)|\$[^$]*\$|\\[a-zA-Z]+", " ", str(texto).lower())
    texto = re.sub(r"[-¬]\s*\n\s*", "", texto)  # palavra cortada no fim da linha
    return " ".join(re.findall(r"[a-zà-ú]{3,}", texto))


def numeros(texto):
    return set(re.findall(r"\d+", str(texto)))


def numeros_parecidos(a, b):
    """Evita juntar dois exercícios com o mesmo texto e contas diferentes."""
    return len(a & b) >= 0.4 * max(len(a | b), 1)


def filtrar_matematica(df):
    """Usa a matéria da banca quando existe. Senão, um classificador treinado nas que têm."""
    listas = df["materias"].map(lambda m: list(m) if m is not None else [])
    e_mat = listas.map(lambda m: "matematica" in m)
    tem_materia = listas.map(len) > 0
    texto = df["texto"].fillna("").str[:1500]  # o começo já basta e fica bem mais rápido
    treino = tem_materia & (texto.str.len() > 40)
    filtro = make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200_000),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=5, sublinear_tf=True, max_features=80_000),
            n_jobs=2,
        ),
        LinearSVC(C=0.3, class_weight="balanced"),
    ).fit(texto[treino], e_mat[treino])
    pontos = pd.Series(np.nan, index=df.index)  # só pontua onde a banca não disse a matéria
    if (~tem_materia).any():
        pontos[~tem_materia] = filtro.decision_function(texto[~tem_materia])
    df = df.assign(materia_da_banca=tem_materia, pontos_matematica=pontos.round(3))
    return df[e_mat | (~tem_materia & (pontos > 0))].reset_index(drop=True)


def mais_parecida(A, B, mesma_tabela=False, bloco=1000):
    """Para cada linha de A, a mais parecida de B e o quanto."""
    nota, qual = np.zeros(A.shape[0]), np.zeros(A.shape[0], dtype=int)
    for i in range(0, A.shape[0], bloco):
        parte = (A[i : i + bloco] @ B.T).toarray()
        if mesma_tabela:
            linhas = np.arange(parte.shape[0])
            parte[linhas, linhas + i] = 0
        nota[i : i + bloco], qual[i : i + bloco] = parte.max(axis=1), parte.argmax(axis=1)
    return nota, qual


def marcar_repetidas(novas, banco):
    vetor = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    palavras_novas, palavras_banco = novas["texto"].map(palavras), banco["enunciado"].map(palavras)
    vetor.fit(pd.concat([palavras_novas, palavras_banco]))
    A, B = vetor.transform(palavras_novas), vetor.transform(palavras_banco)
    n_novas, n_banco = novas["texto"].map(numeros), banco["enunciado"].map(numeros)

    prova_banco = list(zip(banco["banca"].map(BANCAS), banco["ano"].fillna(0).astype(int)))
    prova_nova = list(zip(novas["banca"], novas["ano"]))
    nota, qual = mais_parecida(A, B)
    ja_tem = [
        (s >= 0.3 and prova_nova[i] == prova_banco[j]) or (s >= 0.6 and numeros_parecidos(n_novas[i], n_banco[j]))
        for i, (s, j) in enumerate(zip(nota, qual))
    ]

    # Entre duas iguais, fica a melhor: sem ser a prova do ledor, texto mais confiável
    ledor = novas["id"].str.contains("ledor")
    ordem = novas.assign(ledor=ledor).sort_values(["ledor", "confianca_texto"], ascending=[True, False]).index
    lugar = pd.Series(range(len(ordem)), index=ordem)
    nota_i, qual_i = mais_parecida(A, A, mesma_tabela=True)
    repetida = [
        lugar[i] > lugar[j]
        and numeros_parecidos(n_novas[i], n_novas[j])
        and s >= (0.6 if prova_nova[i] == prova_nova[j] else 0.8)
        for i, (s, j) in enumerate(zip(nota_i, qual_i))
    ]
    return novas.assign(
        parecida_no_lemmas=banco["id"].to_numpy()[qual],
        semelhanca=nota.round(3),
        ja_no_lemmas=ja_tem,
        repetida=repetida,
        prova_ja_no_lemmas=[p in set(prova_banco) for p in prova_nova],
        n_palavras=palavras_novas.str.split().str.len(),
    )


def varias_juntas(texto):
    """Duas alternativas D diferentes, ou texto longo demais: o recorte pegou mais de uma questão."""
    letra_d = re.findall(r"^\s*[(\[]?\s?D\s?[)\].][^\n]*", texto, re.IGNORECASE | re.MULTILINE)
    return len({d.strip() for d in letra_d}) >= 2 or len(texto) > 2500


def situacao(df):
    ruim = df["flags"].map(lambda f: bool({"fim_cortado", "bloco_curto"} & set(f if f is not None else [])))
    capa = df["texto"].str.contains("quadro de respostas|folha de respostas", case=False) | df["texto"].str.contains(CAPA)
    resolvida = df["texto"].str.contains(SOLUCAO) | (df["id"].str.startswith("ufrj") & df["texto"].str.contains(RESOLVIDA))
    return np.select(
        [
            df["ja_no_lemmas"],
            df["repetida"],
            df["formato"] == "certo_errado",  # só o item, sem o texto que vem antes
            df["id"].str.contains("banco-de-questoes|resp|expectativa|comentad") | resolvida,
            capa,
            df["texto"].map(varias_juntas),
            ruim | (df["n_palavras"] < 5) | (df["confianca_texto"] < 60),
            df["pontos_matematica"] < 0.3,  # vazio (a banca disse que é matemática) não entra aqui
            df["prova_ja_no_lemmas"],  # o texto do PDF pode ter escondido uma repetida
        ],
        ["já tenho", "repetida", "item solto", "solução junto", "capa da prova", "várias juntas", "texto ruim",
         "talvez não seja", "prova que já tenho"],
        default="nova",
    )


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    df = pd.read_parquet(sys.argv[1])
    df["linha"] = range(len(df))  # posição no dataset, para achar a imagem da questão
    df["texto"] = df["texto"].fillna("")
    df = df[df["duplicata_de"].isna()].reset_index(drop=True)
    novas = marcar_repetidas(filtrar_matematica(df), pd.read_csv(DATA_RAW / "questoes.csv"))
    novas["situacao"] = situacao(novas)
    boas = novas["situacao"] == "nova"  # só vale a pena classificar as que vão entrar
    novas = novas.drop(columns="materias").join(joblib.load(MODELO).predict(novas.loc[boas, "texto"]).set_axis(novas.index[boas]))

    colunas = [
        "id", "linha", "banca", "ano", "formato", "texto", "gabarito", "pdf_url", "confianca_texto", "materia_da_banca",
        "pontos_matematica", "parecida_no_lemmas", "semelhanca", "prova_ja_no_lemmas", "situacao",
        "materia_principal", "materias", "margem", "revisar",
    ]  # fmt: skip
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    novas[colunas].to_csv(SAIDA, index=False, encoding="utf-8-sig")

    print(f"{len(novas)} questões de matemática, de {len(df)} no dataset")
    print(novas["situacao"].value_counts().to_string())
    boas = novas[novas["situacao"] == "nova"]
    boas[["id", "texto"]].rename(columns={"texto": "enunciado"}).to_csv(PARA_LLM, index=False, encoding="utf-8")
    print(f"\nNovas: {len(boas)}, {boas['revisar'].mean():.0%} para conferir")
    print(boas["banca"].value_counts().to_string())
    print(boas["materia_principal"].value_counts().to_string())


if __name__ == "__main__":
    main()
