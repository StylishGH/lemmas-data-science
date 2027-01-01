import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from modelo import chave
from treinar import PROVA_NOVAS, precisa_conferir, separar_novas


class Treinar(unittest.TestCase):
    def test_prova_e_repetidas_nunca_entram_no_treino(self):
        textos = {"a": "some 1", "b": "some 2", "c": "Some 2!", "d": "some 3", "e": "some 4", "f": "some 4", "g": "x", "h": "some 9"}
        novas = pd.DataFrame({"id": list(textos), "texto": textos.values(), "situacao": "nova"})
        novas.loc[novas["id"] == "g", "situacao"] = "capa da prova"
        llm = pd.DataFrame({"id": list(textos), "materias_llm": "Aritmética", "tecnica": "somar"})
        gabarito = pd.DataFrame({"id": ["b", "h"], "humano": ["Aritmética", None], "llm": "Álgebra", "lote": 1})

        saida, prova = separar_novas(novas, llm, gabarito, [chave("some 3")])
        self.assertEqual(list(prova["id"]), ["b"])  # sem rótulo humano não dá para corrigir
        # b e h são da prova, c é cópia de b, d já está no LemmaS, f repete e, g não é questão
        self.assertEqual(list(saida.loc[saida["treina"], "id"]), ["a", "e"])
        self.assertNotIn("g", set(saida["id"]))

    def test_so_entra_direto_quem_concorda_e_tem_folga(self):
        llm = pd.Series(["Cálculo, Funções", "Cálculo", "Funções"])
        modelo = pd.DataFrame({"materia_principal": ["Cálculo"] * 3, "revisar": [False, True, False]})
        self.assertEqual(list(precisa_conferir(llm, modelo)), [False, True, True])

    def test_gabarito_das_novas(self):
        g = pd.read_csv(PROVA_NOVAS)
        self.assertEqual((len(g), g["id"].nunique(), g["humano"].notna().sum()), (100, 100, 95))


if __name__ == "__main__":
    unittest.main()
