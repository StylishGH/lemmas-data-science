# Dados

Enunciados e soluções não são versionados. Os notebooks esperam os arquivos locais em `data/raw/`.

## No repositório

| Arquivo | O que tem |
| --- | --- |
| `avaliacao/rotulos_130.csv` | As 130 questões da prova: o meu rótulo, o do banco e o de cada LLM. Só id, matérias e tópico. |
| `avaliacao/modelo_materia.json` | As notas do modelo, gravadas por `src/treinar.py` |
| `ajustes_rotulos.csv` | Ajustes decididos na revisão, com o motivo. `materia` fixa a principal e `excluir` tira a questão do treino. |

A lista de ajustes veio de uma busca por palavras-chave e da leitura dos casos, com ajuda do Claude. Pode ter ficado algum de fora.

## Só no computador (`data/raw/` e `data/processed/`)

| Arquivo | O que tem |
| --- | --- |
| `raw/questoes.csv` | A base extraída do LemmaS, com enunciado, banca, ano, matéria e tópico |
| `raw/rotulos.csv` | Os rótulos feitos às cegas |
| `raw/llm_banco_v1.csv` e `raw/llm_banco_v2.csv` | As respostas do Qwen nas 21.442 questões, geradas no notebook 03 |
| `processed/questoes_rotuladas.csv` | O rótulo final, gerado por `src/juntar_rotulos.py` |

A coluna `uso` do arquivo final separa o que vai para `treino`, o que é `prova` (as 130, nunca usadas no treino) e o que foi `excluida`.
