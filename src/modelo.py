"""
O classificador de matéria: TF-IDF + LinearSVC.

São dois modelos sobre o mesmo texto:
- um escolhe a matéria principal, uma só entre as 15;
- outro responde "essa matéria também entra?" para cada uma e gera as extras.
"""

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_union
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

# Escolhidos por validação cruzada no treino, sem olhar as 130 questões da prova
C = 0.3
CORTE_EXTRA = 0.2

# Folga entre a 1ª e a 2ª matéria. Abaixo disso, vale uma pessoa conferir.
MARGEM_SEGURA = 0.4

# Matemática Financeira ainda tem poucos exemplos no treino, então essas sempre passam por uma pessoa
FALA_DE_FINANCAS = r"(?i)\bjuros?\b|empréstimo|financia(?:mento|d[oa])|amortiza|prestaç|parcelas? (?:mensa|iguais|fixas|de r)|à vista|a prazo\b"


def limpar(texto):
    """Tira o link da imagem, que entrega a banca, e o aviso de figura."""
    texto = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", texto)
    return re.sub(r"\[ver figura[^\]]*\]", " ", texto, flags=re.IGNORECASE)


def chave(texto):
    """Só letras e números, para achar enunciados repetidos."""
    return re.sub(r"\W+", "", limpar(texto).lower())


class ClassificadorDeMaterias:
    def fit(self, enunciados, listas):
        """listas: as matérias de cada questão, com a principal na frente."""
        self.vetor = make_union(
            # palavras, pares de palavras e comandos LaTeX como \frac e \sin
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\\[a-zA-Z]+|\b\w\w+\b"),
            # pedaços de palavra, que aproximam "triângulo" de "triangular"
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True, max_features=150_000),
        )
        X = self.vetor.fit_transform([limpar(t) for t in enunciados])
        self.principal = LinearSVC(C=C, class_weight="balanced").fit(X, [lista[0] for lista in listas])
        self.nomes = MultiLabelBinarizer()
        Y = self.nomes.fit_transform(listas)
        self.extras = OneVsRestClassifier(LinearSVC(C=C, class_weight="balanced")).fit(X, Y)
        return self

    def predict(self, enunciados):
        X = self.vetor.transform([limpar(t) for t in enunciados])
        pontos = self.principal.decision_function(X)
        principal = self.principal.classes_[pontos.argmax(axis=1)]
        ordenados = np.sort(pontos, axis=1)
        margem = ordenados[:, -1] - ordenados[:, -2]

        listas = []
        for escolhida, linha in zip(principal, self.extras.decision_function(X)):
            ordem = np.argsort(-linha)
            extras = [self.nomes.classes_[j] for j in ordem if linha[j] > CORTE_EXTRA]
            listas.append([escolhida] + [m for m in extras if m != escolhida])

        return pd.DataFrame(
            {
                "materia_principal": principal,
                "materias": [", ".join(lista) for lista in listas],
                "margem": margem.round(3),
                "revisar": (margem < MARGEM_SEGURA) | pd.Series(enunciados).str.contains(FALA_DE_FINANCAS).to_numpy(),
            }
        )
