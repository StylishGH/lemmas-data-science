import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from classificar import classificar
from modelo import ClassificadorDeMaterias, chave, limpar

GEO, PROB = "Geometria Plana", "Probabilidade e Combinatória"


class Modelo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        textos = [f"Calcule a área do triângulo de lado {i} e altura {i}" for i in range(20)]
        textos += [f"Qual a probabilidade de sortear a bola {i} na urna" for i in range(20)]
        textos += [f"Um ponto no triângulo de lado {i}: qual a probabilidade de cair na área" for i in range(20)]
        textos += [f"Determine o resto da divisão de {i} por 7" for i in range(20)]
        listas = [[GEO]] * 20 + [[PROB]] * 20 + [[PROB, GEO]] * 20 + [["Teoria dos Números"]] * 20
        cls.modelo = ClassificadorDeMaterias().fit(textos, listas)

    def test_limpar_tira_o_link_que_entrega_a_banca(self):
        self.assertEqual(limpar("Veja ![f](/enem/2020.png) [Ver figura anexa]").split(), ["Veja"])
        self.assertEqual(chave("Some 1 + 2!"), chave("some  1+2"))

    def test_principal_vem_primeiro_e_nao_repete(self):
        p = self.modelo.predict(["área do triângulo", "probabilidade de sortear a bola na urna"])
        self.assertEqual(list(p["materia_principal"]), [GEO, PROB])
        for principal, materias in zip(p["materia_principal"], p["materias"].str.split(", ")):
            self.assertEqual(materias[0], principal)
            self.assertEqual(len(materias), len(set(materias)))

    def test_questao_de_juros_sempre_vai_para_conferir(self):
        p = self.modelo.predict(["Calcule a área do triângulo de lado 3 e altura 3 comprado com juros de 2%"])
        self.assertTrue(p["revisar"][0])

    def test_classificar_mantem_o_id_e_nao_chuta_sem_enunciado(self):
        s = classificar(pd.DataFrame({"id": [7, 3], "enunciado": ["área do triângulo", None]}, index=[5, 9]), self.modelo)
        self.assertEqual(list(s["id"]), [7, 3])
        self.assertEqual(s["materia_principal"][0], GEO)
        self.assertTrue(pd.isna(s["materia_principal"][1]) and s["revisar"][1])

    def test_classificar_recusa_csv_errado(self):
        with self.assertRaises(ValueError):
            classificar(pd.DataFrame({"id": [1], "texto": ["x"]}), self.modelo)


if __name__ == "__main__":
    unittest.main()
