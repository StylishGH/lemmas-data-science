"""
Compara cada forma de rotular com as 130 questões rotuladas à mão.

Roda só com o que está no repositório: data/avaliacao/rotulos_130.csv tem id e matérias, sem enunciados.

Uso: python src/avaliar_rotulos.py
"""

import numpy as np
import pandas as pd

from juntar_rotulos import AJUSTES, RAIZ, escolher_principal, rotular, separar

PROVA = RAIZ / "data" / "avaliacao" / "rotulos_130.csv"


def so_com_a_lista(banco, ia):
    """Regra simples, sem os ajustes: principal escolhida + o resto da lista da IA."""
    principal = escolher_principal(banco, ia)
    return [principal] + [m for m in ia if m != principal]


def intervalo(acertos, n, z=1.96):
    """Intervalo de Wilson de 95%, em %."""
    p = acertos / n
    centro = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    raio = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return f"{(centro - raio) * 100:.0f}-{(centro + raio) * 100:.0f}"


def pontuar(listas, humano):
    pares = list(zip(listas, humano))
    certas = sum(bool(lista) and lista[0] in h for lista, h in pares)
    extras = [m in h for lista, h in pares for m in lista[1:]]
    return {
        "principal_certa": certas,
        "%": round(100 * certas / len(pares), 1),
        "IC95_%": intervalo(certas, len(pares)),
        "extras": len(extras),
        "extras_certas_%": round(100 * np.mean(extras), 1) if extras else np.nan,
        "f1_por_questao": round(np.mean([2 * len(set(l) & set(h)) / (len(l) + len(h)) for l, h in pares]), 3),
    }


def placar(prova, ajustes):
    col = {c: prova[c].map(separar) for c in ("humano", "banco", "gemma4", "v1", "v2")}
    banco = col["banco"].str[0]
    manuais = ajustes[ajustes["ajuste"] == "materia"].set_index("id")["materia"].to_dict()

    formas = {
        "só o banco": col["banco"],
        "só Gemma": col["gemma4"],
        "só Qwen v1": col["v1"],
        "só Qwen v2": col["v2"],
        "banco + Gemma": [so_com_a_lista(b, i) for b, i in zip(banco, col["gemma4"])],
        "banco + Qwen v1": [so_com_a_lista(b, i) for b, i in zip(banco, col["v1"])],
        "banco + Qwen v2": [so_com_a_lista(b, i) for b, i in zip(banco, col["v2"])],
        "final (banco + v1 + v2)": [
            rotular(b, x, y, t, manuais.get(i))
            for i, b, x, y, t in zip(prova["id"], banco, col["v1"], col["v2"], prova["topico"])
        ],
    }
    return pd.DataFrame({nome: pontuar(listas, col["humano"]) for nome, listas in formas.items()}).T


if __name__ == "__main__":
    print(placar(pd.read_csv(PROVA), pd.read_csv(AJUSTES)).to_string())
