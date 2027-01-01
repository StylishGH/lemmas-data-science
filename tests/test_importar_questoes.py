import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from importar_questoes import marcar_repetidas, numeros, numeros_parecidos, palavras, situacao


def nova(id, banca, ano, texto, confianca=100):
    return {"id": id, "banca": banca, "ano": ano, "texto": texto, "confianca_texto": confianca}


class TestImportar(unittest.TestCase):
    def test_palavras_ignora_formula_figura_e_junta_palavra_cortada(self):
        self.assertEqual(palavras("Calcule $x^2$ da ![f](/a.png) circun-\nferência \\frac"), "calcule circunferência")

    def test_mesmo_texto_com_outras_contas_nao_e_repetida(self):
        self.assertTrue(numeros_parecidos(numeros("lados 3, 4 e 5"), numeros("lados 3, 4 e 5")))
        self.assertFalse(numeros_parecidos(numeros("lados 3, 4 e 5"), numeros("lados 7, 8 e 9")))

    def test_acha_repetida_no_lemmas_e_dentro_do_dataset(self):
        trapezio = "Um trapézio isósceles possui bases medindo 10 e 16 centímetros, determine sua altura sabendo a área 52"
        dado = "Um dado honesto foi lançado 3 vezes seguidas, qual a probabilidade de sair somente número par"
        novas = pd.DataFrame(
            [
                nova("a", "afa", 2020, trapezio),
                nova("b", "uerj", 2020, dado, 70),
                nova("c", "uerj", 2020, dado, 99),
                nova("d", "ita", 2021, "Seja uma matriz quadrada inversível cujo determinante vale 8, calcule o traço"),
            ]
        )
        banco = pd.DataFrame([{"id": 1, "banca": "AFA", "ano": 2020, "enunciado": trapezio}])
        saida = marcar_repetidas(novas, banco).set_index("id")
        self.assertEqual(saida["ja_no_lemmas"].to_dict(), {"a": True, "b": False, "c": False, "d": False})
        self.assertEqual(saida["repetida"].to_dict(), {"a": False, "b": True, "c": False, "d": False})  # fica o texto melhor

    def test_situacao(self):
        base = {"id": "x", "ja_no_lemmas": False, "repetida": False, "formato": "multipla_escolha", "flags": None,
                "n_palavras": 20, "confianca_texto": 100, "texto": "Calcule", "pontos_matematica": None,
                "prova_ja_no_lemmas": False}  # fmt: skip
        casos = [{}, {"ja_no_lemmas": True}, {"formato": "certo_errado"}, {"flags": ["fim_cortado"]}, {"n_palavras": 2},
                 {"id": "unicamp-mat-resp-q1"}, {"texto": "Calcule x\nSolução: x = 1"}, {"pontos_matematica": 0.1},
                 {"prova_ja_no_lemmas": True},
                 {"texto": "8. Ao fi nal da prova, entregue-a ao professor junto com o cartão-resposta."},
                 {"texto": "1. Quanto é 1 + 1?\nC) 2\nD) 3\n2. Quanto é 2 + 2?\nC) 4\nD) 5"},
                 {"texto": "26) Assinale no cartão-resposta a soma dos números.\nD) 3\nD) 3"},
                 {"id": "ufrj-calculo-q3", "texto": "Questão 3\nPela regra da cadeia, o gradiente é zero."},
                 {"texto": "Calcule a área.\nEXPECTATIVA DE RESPOSTA:\nA área é 8."}]  # fmt: skip
        df = pd.DataFrame([base | c for c in casos]).astype({"pontos_matematica": float})
        self.assertEqual(list(situacao(df)), ["nova", "já tenho", "item solto", "texto ruim", "texto ruim", "solução junto",
                    "solução junto", "talvez não seja", "prova que já tenho", "capa da prova", "várias juntas", "nova", "solução junto", "solução junto"])


if __name__ == "__main__":
    unittest.main()
