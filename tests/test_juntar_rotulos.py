import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from avaliar_rotulos import PROVA, placar
from juntar_rotulos import AJUSTES, LOGICA, juntar, rotular, separar

COMB = "Probabilidade e Combinatória"
TN = "Teoria dos Números"


class Rotular(unittest.TestCase):
    def test_separar_padroniza_e_nao_repete(self):
        self.assertEqual(separar("Polinômios, Álgebra, Polinômios e Complexos"), ["Polinômios e Complexos", "Álgebra"])
        self.assertEqual(separar(float("nan")), [])

    def test_banco_fica_quando_o_qwen_cita(self):
        self.assertEqual(rotular("Geometria Plana", [COMB, "Geometria Plana"], ["Geometria Plana"]), ["Geometria Plana"])

    def test_troca_quando_o_qwen_nao_cita(self):
        self.assertEqual(rotular("Álgebra", ["Aritmética"], ["Aritmética"]), ["Aritmética"])

    def test_sem_resposta_fica_o_banco(self):
        self.assertEqual(rotular("Álgebra", [], [TN]), ["Álgebra"])

    def test_extra_so_entra_se_as_duas_rodadas_citam(self):
        self.assertEqual(rotular(TN, [TN, "Álgebra", COMB], [TN, "Álgebra"]), [TN, "Álgebra"])

    def test_logica_so_com_topico_ou_ajuste(self):
        self.assertEqual(rotular(COMB, [LOGICA, TN], [LOGICA, TN]), [COMB, TN])
        self.assertEqual(rotular(COMB, [COMB], [COMB], topico=LOGICA), [LOGICA, COMB])
        self.assertEqual(rotular("Álgebra", [LOGICA], [LOGICA], ajuste=LOGICA), [LOGICA])

    def test_estatistica_e_financeira_vem_do_topico_sem_aritmetica_de_sobra(self):
        self.assertEqual(rotular(COMB, ["Aritmética"], ["Aritmética"], topico="Estatística"), ["Estatística"])
        self.assertEqual(
            rotular("Aritmética", ["Aritmética", "Funções"], ["Aritmética", "Funções"], topico="Matemática Financeira"),
            ["Matemática Financeira", "Funções"],
        )

    def test_ajuste_manual_vence_o_topico(self):
        self.assertEqual(rotular("Aritmética", [LOGICA], [], topico=LOGICA, ajuste="Geometria Espacial"), ["Geometria Espacial"])


class Juntar(unittest.TestCase):
    def test_uso_separa_prova_treino_e_excluidas(self):
        textos = ["Some 1 e 2.", "Uma questão de química.", "Qual é a planta? (A) [Ver figura anexa]",
                  "Veja ![f](a.png) (A) [Ver figura anexa]", "Já rotulada."]
        questoes = pd.DataFrame({"id": range(1, 6), "materia": "Álgebra", "topico": "Álgebra", "enunciado": textos})
        llm = pd.DataFrame({"id": [1], "materias_llm": ["Álgebra"]})
        ajustes = pd.DataFrame({"id": [2], "ajuste": ["excluir"], "materia": [None], "motivo": ["química"]})
        df = juntar(questoes, llm, llm, ajustes, ids_da_prova=[5])
        self.assertEqual(list(df["uso"]), ["treino", "excluida", "excluida", "treino", "prova"])


class Placar(unittest.TestCase):
    def test_numeros_do_readme(self):
        p = placar(pd.read_csv(PROVA), pd.read_csv(AJUSTES))
        self.assertEqual(p.loc["só o banco", "principal_certa"], 94)
        self.assertEqual(p.loc["final (banco + v1 + v2)", "principal_certa"], 103)


if __name__ == "__main__":
    unittest.main()
