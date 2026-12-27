# LemmaS Data Science

**Da questão solta ao lugar certo no banco.**

O [LemmaS](https://lemmas.com.br) é minha plataforma de estudo de matemática, com mais de 21 mil questões. Este repositório conta, etapa por etapa, como vou refazer a classificação dessas questões e medir se ela funciona.

> **Situação:** diagnóstico inicial feito, objetivos 0 e 1 em andamento. O primeiro resultado está em [Os rótulos de matéria](#os-rótulos-de-matéria). As metas da tabela ainda não são resultados.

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

**O que mudou no banco inteiro:** a matéria principal trocou em 3.196 das 21.442 questões (15%), e 4.020 (19%) passaram a ter mais de uma matéria.

### O que esse resultado não prova

- **A nota pode estar otimista.** Escolhi a regra olhando essas mesmas 130 questões. Falta confirmar em questões novas.
- **O gabarito é de uma pessoa só.** Rotulando 30 questões duas vezes, repeti a matéria principal em 18.
- **Das matérias extras, só metade bate com o meu gabarito.** Elas ainda precisam melhorar.
- **O site ainda não mudou.** Os rótulos novos não foram para o LemmaS.

**A seguir:** treinar o modelo simples com esses rótulos. O ponto de partida é TF-IDF com LinearSVC, que chega a F1 macro de 0,68 contra os rótulos antigos do banco.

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
| [`src/`](src) | Junção e avaliação dos rótulos, e carga no PostgreSQL |
| [`sql/`](sql) | Consultas da fase 1 |
| [`tests/`](tests) | Testes da regra que junta os rótulos |
| [`data/`](data) | Rótulos das 130 questões, ajustes feitos à mão e explicação dos dados |

O código e os resultados entram conforme cada objetivo avança. Enunciados e soluções não são publicados aqui.

### Para rodar

```bash
pip install -r requirements.txt
python src/avaliar_rotulos.py          # refaz a tabela com o que está no repositório
python -m unittest discover -s tests
python src/juntar_rotulos.py           # precisa dos dados locais em data/raw
```

## Autor

**Guilherme Henrique Mendes** · [LinkedIn](https://www.linkedin.com/in/ghmendes02) · [GitHub](https://github.com/StylishGH) · [Código do LemmaS](https://github.com/StylishGH/LemmaS)
