# LemmaS Data Science

**Da questão solta ao lugar certo no banco.**

O [LemmaS](https://lemmas.com.br) é minha plataforma de estudo de matemática, com mais de 21 mil questões. Este repositório conta, etapa por etapa, como vou refazer a classificação dessas questões e medir se ela funciona.

> **Situação:** diagnóstico inicial feito, objetivos 0 e 1 em andamento. Os primeiros resultados estão em [Os rótulos de matéria](#os-rótulos-de-matéria), [O modelo de matéria](#o-modelo-de-matéria) e [As questões novas](#as-questões-novas). As metas da tabela ainda não são resultados.

## O problema

O primeiro painel que montei dizia que só 1,2% das questões estavam sem lema. Parecia ótimo.

O painel media se a ligação **existia**, não se ela estava **certa**. Olhando os lemas de perto, 75% das ligações apontavam para textos de enchimento, criados só para completar o catálogo.

| O que foi medido | Valor |
| --- | ---: |
| Questões no banco | 21.444 |
| Questões com um lema associado | 21.179 (98,8%) |
| Ligações para lemas de enchimento | 15.871 (75% das ligações) |
| Lemas de enchimento no catálogo | 1.531 de 3.000 |
| Questões sem ano | 14.583 (68%) |
| Questões com solução salva | 16.447 (77%) |

*Consulta ao banco em 22/12/2026. Um lema conta como enchimento quando o título é um nome genérico numerado, como "Configuração Canônica #204".*

![Painel da fase 1, com o diagnóstico da base crua](bi/diagnostico-base-crua.png)

[Relatório da fase 1 em PDF](bi/diagnostico-base-crua.pdf)

## Por que isso importa

Um lema é a ideia matemática que resolve a questão, como o teorema de Pitágoras com as suas hipóteses.

Hoje, quem erra uma questão revisa a mesma questão e acaba decorando a resposta. Com o lema certo, a revisão pode trazer **outra questão que usa a mesma ideia**.

## A pergunta central

> Ler a **resolução** identifica o lema melhor do que ler só o **enunciado**?

Minha hipótese é que sim, porque o enunciado às vezes engana. Se os dados disserem que não, esse será o resultado publicado.

## O plano

São nove objetivos. Cada um tem uma pergunta, um teste e um resultado, inclusive quando der errado.

| | Objetivo | Pergunta | Meta inicial | Situação |
| :-: | --- | --- | --- | --- |
| 0 | Base e catálogo limpos | Quanto do banco está certo? | Base recriada com um comando e nenhum lema de enchimento | Em andamento |
| 1 | Matéria e tópico | Um modelo simples classifica pelo enunciado? | F1 macro de 0,80 em matéria | Em andamento |
| 2 | Resolver a questão | A IA chega ao gabarito? | 80% de acerto em provas militares de 2026 | A fazer |
| 3 | Atribuir o lema | Resolução ou enunciado? | 90% de precisão nas ligações publicadas | A fazer |
| 4 | Lemas próximos | Uma fórmula supera embeddings sozinhos? | Vencer em nDCG@3 | A fazer |
| 5 | Questões próximas | Qual é a melhor questão para revisar? | 2 úteis entre as 3 primeiras | A fazer |
| 6 | RAG nas dicas | Buscar o lema melhora a dica? | Menos erros, sem revelar a resposta | A fazer |
| 7 | Revisão com FSRS | Dá para revisar o lema sem repetir a questão? | Fluxo testado de ponta a ponta | A fazer |
| 8 | Pipeline | Uma questão nova acha seu lugar sozinha? | Até 5% de erro nas que entram direto | A fazer |

```mermaid
flowchart LR
    A[Questão nova] --> B[Matéria e tópico]
    B --> C[Resolução]
    C --> D[Lema]
    D --> E{Tudo confere?}
    E -- sim --> F[Banco de questões]
    E -- não --> G[Revisão humana]
    G --> F
```

## Os rótulos de matéria

*Objetivo 1, primeira parte.*

Um modelo só aprende o que os rótulos ensinam. Então, antes de treinar, fui ver se a matéria marcada no banco estava certa.

**1. O banco parecia ótimo, até eu tapar a resposta.** Na primeira auditoria ele acertou 94 de 99 questões, mas eu via o rótulo dele enquanto marcava o meu. Refiz às cegas, com 130 questões, e ele acertou 94 de 130 (72%).

**2. Uma LLM sozinha não resolveu.** O Qwen3.8 27B, lendo só o enunciado, empatou com o banco: 94 de 130. O Gemma 4 31B fez 99, diferença que pode ser sorte.

**3. Os dois juntos acertam mais.** Banco e LLM erram em questões diferentes. A regra é uma pergunta só: *a matéria do banco aparece na lista da LLM?* Se sim, fica a do banco. Se não, entra a primeira da LLM.

| Forma de rotular | Principal certa | Intervalo de 95% | F1 por questão |
| --- | ---: | :-: | ---: |
| Só o banco | 72% | 64 a 79% | 0,60 |
| Só o Qwen | 72% | 64 a 79% | 0,65 |
| Só o Gemma | 76% | 68 a 83% | 0,64 |
| **Rótulo final: banco + Qwen** | **79%** | 71 a 85% | **0,68** |

*130 questões rotuladas à mão. A principal conta como certa quando está entre as matérias que eu marquei. O F1 por questão compara a lista inteira. Para refazer a tabela: `python src/avaliar_rotulos.py`.*

Trocando o banco pelo rótulo final, 10 das 130 questões foram consertadas e 1 foi estragada.

**4. A média escondia um erro.** Olhando os resultados, vi que o Qwen tinha marcado 517 questões como Lógica Matemática. Quase todas eram problemas de olimpíada sobre jogos, tabuleiros e contagem. Parte da culpa era do meu prompt. Corrigi a regra e sobraram 75. No caminho apareceram questões que nem são de matemática, como química do ENEM e história.

**5. Faltavam duas matérias.** Estatística e Matemática Financeira só existiam como tópico, e a LLM não podia escolher o que não estava na lista: mandava quase tudo para Aritmética. Criei as duas, com 76 e 13 questões, revisadas uma a uma.

**O que mudou no banco inteiro:** a matéria principal trocou em 3.231 das 21.442 questões (15%), e 4.019 (19%) passaram a ter mais de uma matéria.

### O que esse resultado não prova

- **A nota pode estar otimista.** Escolhi a regra olhando essas mesmas 130 questões. Falta confirmar em questões novas.
- **O gabarito é de uma pessoa só.** Rotulando 30 questões duas vezes, repeti a matéria principal em 18.
- **Das matérias extras, só metade bate com o meu gabarito.** Elas ainda precisam melhorar.
- **O site ainda não mudou.** Os rótulos novos não foram para o LemmaS.

## O modelo de matéria

*Objetivo 1, segunda parte.*

Com os rótulos corrigidos, treinei um modelo que lê só o enunciado e roda sem GPU: TF-IDF com LinearSVC. As 130 questões da prova nunca entram no treino.

**Corrigir os rótulos valeu a pena?** Treinei o mesmo modelo, com as mesmas 21.249 questões, mudando só o rótulo:

| Treinado com | Principal certa nas 130 | Intervalo de 95% |
| --- | ---: | :-: |
| Rótulos antigos do banco | 78% | 70 a 84% |
| **Rótulos corrigidos** | **83%** | 76 a 89% |

**Ainda falta para a meta.** Na validação cruzada, com 15 matérias, o F1 macro é 0,74 e a meta é 0,80. As matérias mais difíceis são Aritmética (0,50), Trigonometria (0,60) e Geometria Analítica (0,61).

**O modelo avisa quando está em dúvida.** Ele compara a primeira matéria com a segunda. Em 77% das questões a folga é boa, e nelas ele acerta 88% dos rótulos finais. As outras 23% saem marcadas para uma pessoa conferir, junto com toda questão que fala de juros ou parcelas.

**Cuidado ao ler esses números:** a regra dos rótulos foi escolhida nas mesmas 130 questões, então os 83% também podem estar otimistas. E a validação cruzada compara com rótulos que ainda têm erro. Estatística (0,73) e Matemática Financeira (0,83) têm poucas questões, achadas em parte por palavras-chave, então a nota delas deve cair em questões novas. Nenhuma das 130 é dessas duas matérias.

## As questões novas

*Objetivo 1, terceira parte, e o começo do objetivo 8.*

Para o banco crescer, busquei questões de matemática em um [dataset público de provas](https://huggingface.co/datasets/bsvaz/banco-de-questoes). Depois de tirar repetidas, capas de prova e questões que já vinham resolvidas, sobraram 6.619.

**1. O modelo caiu em questões novas.** Sorteei 100 e rotulei à mão. Cinco não davam para classificar. Nas outras 95, o modelo treinado só com o LemmaS acertou 60%, bem menos que os 83% da prova anterior. São outras bancas, e o texto vem de PDF.

**2. A LLM ensinou o modelo.** O Qwen classificou todas as novas por cerca de US$ 1,42. Depois treinei o modelo de novo com esses rótulos, sem nenhuma das 100 sorteadas:

| Nas 95 questões novas | Principal certa | Intervalo de 95% |
| --- | ---: | :-: |
| Modelo só com LemmaS | 60% | 50 a 69% |
| **Modelo com LemmaS + novas** | **81%** | 72 a 88% |
| Qwen | 84% | 76 a 90% |

Nas 130 questões do LemmaS ficou igual, 83%. Na validação cruzada, o F1 macro caiu um pouco, de 0,74 para 0,73.

**3. Nem toda questão precisa de revisão.** Quando o Qwen e o modelo concordam e o modelo tem folga, a matéria estava certa em 48 de 49. Quando não, em 32 de 46. Com essa regra, 3.555 das 6.619 (54%) dispensam a revisão da matéria. Para decidir isso, cada questão é avaliada por um modelo que não aprendeu com ela.

**Cuidado ao ler esses números:** as 95 foram rotuladas em dois sorteios. O primeiro ajudou a escolher como treinar. No segundo, que só confirmou, o modelo foi de 64% para 82%, em 50 questões. E 48 de 49 ainda é pouco para garantir menos de 5% de erro.

**A seguir:** decidir o que fazer com as que precisam de revisão e atacar as matérias mais fracas.

## Como vou medir

- A métrica e a meta são escolhidas antes do teste.
- O ajuste é feito em um conjunto, e o teste em outro, uma única vez.
- Todo método é comparado com uma alternativa simples.
- Os resultados trazem intervalo de confiança e análise dos erros.
- O gabarito de lemas é rotulado à mão, antes de ver a resposta da IA.

## O que já foi tentado

A pasta [`anteriores/`](anteriores) guarda um piloto de similaridade com 62 questões. Nele, uma fórmula que combinava lema e significado do texto teve o melhor resultado, mas foi escolhida e testada nas mesmas 8 consultas. Por isso ele vale como exploração, não como prova. O objetivo 5 repete o teste com consultas novas.

## O que há aqui

| Pasta | Conteúdo |
| --- | --- |
| [`bi/`](bi) | Painel Power BI da fase 1, em imagem e PDF |
| [`anteriores/`](anteriores) | Dados e mapas de calor do piloto |
| [`notebooks/`](notebooks) | A história em ordem: [base](notebooks/01-eda.ipynb), [auditoria](notebooks/02-ael.ipynb), [Qwen](notebooks/03-llm-colab.ipynb) e [Gemma](notebooks/04-llm-gemma-colab.ipynb) |
| [`src/`](src) | Rótulos, treino do modelo, classificação e importação de questões novas, carga no PostgreSQL |
| [`sql/`](sql) | Consultas da fase 1 |
| [`tests/`](tests) | Testes da regra dos rótulos, do modelo, do treino e da importação |
| [`data/`](data) | Rótulos feitos à mão, ajustes feitos à mão e explicação dos dados |

O código e os resultados entram conforme cada objetivo avança. Enunciados e soluções não são publicados aqui.

### Para rodar

```bash
pip install -r requirements.txt
python src/avaliar_rotulos.py          # refaz a tabela com o que está no repositório
python -m unittest discover -s tests
python src/juntar_rotulos.py           # precisa dos dados locais em data/raw
python src/treinar.py                  # treina, mede e salva o modelo
python src/importar_questoes.py texto.parquet                                      # acha as questões novas
python src/classificar_openrouter.py data/processed/novas_para_llm.csv data/processed/llm_novas.csv   # pago, usa a chave do .env
python src/treinar.py                  # treina de novo, agora com as novas
python src/classificar.py novas.csv classificadas.csv
```

## Autor

**Guilherme Henrique Mendes** · [LinkedIn](https://www.linkedin.com/in/ghmendes02) · [GitHub](https://github.com/StylishGH) · [Código do LemmaS](https://github.com/StylishGH/LemmaS)
