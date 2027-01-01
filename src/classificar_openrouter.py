"""Classifica questões de matemática via OpenRouter (mesma REGRA e ESQUEMA do 06-llm-50-colab.ipynb).

Uso:
    (a chave OPENROUTER_API_KEY fica no arquivo .env, na raiz do projeto)
    python src/classificar_openrouter.py data/processed/transcricoes_50.csv data/processed/llm_50.csv

Retoma de onde parou usando a coluna `id` do CSV de saída.
Sem dependências externas (usa apenas stdlib do Python 3.10+).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "qwen/qwen3.8-27b"

MATERIAS = [
    "Álgebra",
    "Álgebra Linear",
    "Aritmética",
    "Cálculo",
    "Estatística",
    "Funções",
    "Geometria Analítica",
    "Geometria Espacial",
    "Geometria Plana",
    "Lógica Matemática",
    "Matemática Financeira",
    "Polinômios e Complexos",
    "Probabilidade e Combinatória",
    "Teoria dos Números",
    "Trigonometria",
]

REGRA = """Você classifica questões de matemática por matéria.

REGRA: uma matéria entra se ela é necessária para RESOLVER a questão. Se só aparece no enunciado, não entra.
Escolha primeiro a matéria "principal": a que dá a ideia central da solução.
Depois pense se falta alguma em "outras" (de 0 a 2). Só entra se a solução usa um teorema ou técnica própria dela e não sai sem isso. Muitas questões têm só a principal: nesse caso, deixe "outras" vazia.

MATÉRIAS:
- Álgebra: equações, sistemas, desigualdades, sequências, manipulação algébrica.
- Álgebra Linear: matrizes, determinantes, vetores, espaços e transformações lineares.
- Aritmética: contas com números dados, frações, porcentagem, razão e proporção.
- Cálculo: limites, derivadas, integrais.
- Estatística: média de dados, mediana, moda, desvio, histograma, conclusão a partir de gráfico ou tabela de dados.
- Funções: propriedades de funções, equações funcionais, exponencial e logaritmo.
- Geometria Analítica: retas, circunferências e cônicas em coordenadas.
- Geometria Espacial: sólidos, volumes, figuras em três dimensões.
- Geometria Plana: triângulos, círculos, polígonos, áreas, ângulos.
- Lógica Matemática: dedução, proposições e operações com conjuntos.
- Matemática Financeira: juros, empréstimo, financiamento, parcelas, amortização, à vista contra a prazo. Porcentagem ou desconto simples é Aritmética.
- Polinômios e Complexos: raízes, coeficientes, fatoração de polinômios, números complexos.
- Probabilidade e Combinatória: contagem, probabilidade, grafos, existência de configurações, jogos com estratégia vencedora.
- Teoria dos Números: divisibilidade, primos, congruências, equações em inteiros.
- Trigonometria: seno, cosseno, tangente e suas identidades.

FRONTEIRAS:
- Ter números inteiros não basta para Teoria dos Números: é preciso usar propriedades deles, como divisibilidade, paridade ou primos.
- Incógnita no expoente é Funções, não Polinômios e Complexos.
- Fazer contas simples durante a solução não basta para Aritmética.
- Manipular expressões ou usar letras não basta para Álgebra: a equação, o sistema ou a desigualdade precisa ser uma etapa central.
- Ter f(x) no enunciado não basta para Funções: é preciso usar propriedades da função.
- Pedir uma demonstração não basta para Lógica Matemática.

Primeiro escreva em "tecnica" uma frase curta sobre como a questão se resolve. Depois dê a principal e as outras."""

ESQUEMA = {
    "type": "object",
    "properties": {
        "tecnica": {"type": "string", "maxLength": 300},
        "principal": {"type": "string", "enum": MATERIAS},
        "outras": {
            "type": "array",
            "minItems": 0,
            "maxItems": 2,
            "items": {"type": "string", "enum": MATERIAS},
        },
    },
    "required": ["tecnica", "principal", "outras"],
    "additionalProperties": False,
}

FIELDNAMES = ["id", "materias_llm", "tecnica", "modelo"]
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def ler_chave(arquivo: Path = Path(__file__).resolve().parent.parent / ".env") -> str:
    """Pega a chave do ambiente ou, se não houver, do .env."""
    chave = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not chave and arquivo.exists():
        for linha in arquivo.read_text(encoding="utf-8-sig").splitlines():
            nome, _, valor = linha.partition("=")
            if nome.strip() == "OPENROUTER_API_KEY":
                chave = valor.strip().strip("\"'")
    return chave


def ler_resposta(texto: str) -> tuple[str | None, str | None]:
    """Devolve (materias, tecnica), ou (None, None) se o JSON veio quebrado."""
    try:
        r = json.loads(texto, strict=False)  # o LaTeX às vezes vem com tab solto
        materias = list(dict.fromkeys([r["principal"], *r["outras"]]))
        if any(m not in MATERIAS for m in materias):
            return None, None
        return ", ".join(materias), str(r["tecnica"])
    except (ValueError, KeyError, TypeError):
        return None, None


def montar_payload(enunciado: str, model: str, require_params: bool) -> dict:
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 400,
        "reasoning": {"enabled": False},
        "messages": [
            {"role": "system", "content": REGRA},
            {"role": "user", "content": f"Questão:\n{enunciado}"},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "classificacao_matematica",
                "strict": True,
                "schema": ESQUEMA,
            },
        },
    }
    if require_params:
        payload["provider"] = {"require_parameters": True}
    return payload


def chamar_openrouter(
    api_key: str,
    enunciado: str,
    model: str,
    require_params: bool,
    timeout: int = 90,
    max_retries: int = 4,
) -> tuple[str, dict]:
    body = json.dumps(montar_payload(enunciado, model, require_params)).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/StylishGH/lemmas-data-science",
        "X-Title": "LemmaS Classificador 50",
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(API_URL, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
            return content, usage
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")[:500]
            last_err = RuntimeError(f"HTTP {e.code}: {err_body}")
            if e.code not in RETRYABLE_STATUS or attempt == max_retries - 1:
                raise last_err from e
            retry_after = e.headers.get("Retry-After")
            wait = float(retry_after) if retry_after and retry_after.isdigit() else 2 ** (attempt + 1)
            time.sleep(min(wait, 30))
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            last_err = e
            if attempt == max_retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    raise last_err or RuntimeError("Falha desconhecida ao chamar OpenRouter")


def detectar_coluna_texto(fieldnames: list[str] | None, preferida: str | None) -> str:
    if not fieldnames or "id" not in fieldnames:
        raise ValueError(f"CSV de entrada precisa da coluna 'id'. Achadas: {fieldnames}")
    if preferida:
        if preferida not in fieldnames:
            raise ValueError(f"Coluna '{preferida}' não encontrada no CSV. Achadas: {fieldnames}")
        return preferida
    for candidata in ("enunciado", "texto_transcrito"):
        if candidata in fieldnames:
            return candidata
    raise ValueError(f"CSV precisa de 'enunciado' ou 'texto_transcrito'. Achadas: {fieldnames}")


def carregar_pendentes(entrada: Path, saida: Path, text_col: str | None) -> tuple[list[dict[str, str]], str]:
    with entrada.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        coluna = detectar_coluna_texto(list(reader.fieldnames or []), text_col)
        rows = list(reader)

    feitos: set[str] = set()
    if saida.exists():
        with saida.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("id"):
                    feitos.add(str(r["id"]))
    return [r for r in rows if str(r["id"]) not in feitos], coluna


def main() -> int:
    parser = argparse.ArgumentParser(description="Classifica questões de matemática via OpenRouter.")
    parser.add_argument("entrada", type=Path, help="CSV com colunas id e enunciado (ou texto_transcrito)")
    parser.add_argument("saida", type=Path, help="CSV de saída (id, materias_llm, tecnica, modelo)")
    parser.add_argument("--text-col", default=None, help="Nome da coluna com o texto (autodetecta enunciado/texto_transcrito)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Modelo OpenRouter (padrão: {DEFAULT_MODEL})")
    parser.add_argument("--workers", type=int, default=4, help="Requisições paralelas (padrão: 4)")
    parser.add_argument(
        "--no-require-params",
        action="store_true",
        help="Não exigir suporte nativo a todos os parâmetros no roteamento do provedor",
    )
    parser.add_argument("--dry-run", action="store_true", help="Valida entrada e mostra payload sem chamar a API")
    args = parser.parse_args()

    pendentes, text_col = carregar_pendentes(args.entrada, args.saida, args.text_col)
    print(
        f"Faltam {len(pendentes)} questões | coluna_texto={text_col} | "
        f"modelo={args.model} | workers={args.workers}",
        flush=True,
    )
    if not pendentes:
        return 0

    if args.dry_run:
        sample = montar_payload(pendentes[0][text_col][:200] + "...", args.model, not args.no_require_params)
        print(json.dumps(sample, ensure_ascii=False, indent=2))
        return 0

    api_key = ler_chave()
    if not api_key:
        print("ERRO: cole a chave em OPENROUTER_API_KEY= no arquivo .env e salve.", file=sys.stderr)
        return 2

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()
    header_needed = not args.saida.exists() or args.saida.stat().st_size == 0

    ok = 0
    falhas = 0
    prompt_tokens = 0
    completion_tokens = 0
    custo_usd = 0.0
    t0 = time.monotonic()

    def processar(row: dict[str, str]) -> tuple[str, str | None, str | None, dict, str | None]:
        qid = str(row["id"])
        enunciado = (row.get(text_col) or "").strip()
        if not enunciado:
            return qid, None, None, {}, "enunciado vazio"
        try:
            texto, usage = chamar_openrouter(
                api_key=api_key,
                enunciado=enunciado,
                model=args.model,
                require_params=not args.no_require_params,
            )
            materias, tecnica = ler_resposta(texto)
            if not materias:
                return qid, None, None, usage, f"JSON inválido: {texto[:120]}"
            return qid, materias, tecnica, usage, None
        except Exception as e:
            return qid, None, None, {}, str(e)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(processar, r) for r in pendentes]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            qid, materias, tecnica, usage, erro = fut.result()
            prompt_tokens += int(usage.get("prompt_tokens") or 0)
            completion_tokens += int(usage.get("completion_tokens") or 0)
            custo_usd += float(usage.get("cost") or 0.0)
            if erro:
                falhas += 1
                print(f"[{idx}/{len(pendentes)}] FALHA id={qid}: {erro}", flush=True)
                continue
            with write_lock:
                with args.saida.open("a", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                    if header_needed:
                        writer.writeheader()
                        header_needed = False
                    writer.writerow(
                        {
                            "id": qid,
                            "materias_llm": materias,
                            "tecnica": tecnica,
                            "modelo": args.model,
                        }
                    )
            ok += 1
            if ok % 10 == 0 or idx == len(pendentes):
                print(f"[{idx}/{len(pendentes)}] salvas={ok} falhas={falhas}", flush=True)

    dt = time.monotonic() - t0
    print(
        f"Terminou em {dt:.1f}s | salvas={ok} | falhas={falhas} | "
        f"tokens_in={prompt_tokens} | tokens_out={completion_tokens} | "
        f"custo_usd={custo_usd:.5f}"
    )
    return 0 if falhas == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
