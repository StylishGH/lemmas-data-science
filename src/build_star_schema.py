"""
Constrói o esquema estrela (Fase 1 - dados crus) e carrega no PostgreSQL.
"""

import os
from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine

# 1. Caminhos dos arquivos
DATA_RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
DB_URL = os.getenv("DATABASE_URL", "postgresql+psycopg2://postgres:postgres@localhost:5432/lemmas_ds")

# 2. Ler os CSVs crus
df_questoes = pd.read_csv(DATA_RAW / "questoes.csv")
df_lemas = pd.read_csv(DATA_RAW / "lemas.csv")

# 3. Criar as tabelas Dimensão (valores únicos + ID numérico)
bancas = sorted(df_questoes["banca"].dropna().unique())
dim_banca = pd.DataFrame({"banca_id": range(1, len(bancas) + 1), "banca": bancas})

materias = sorted(df_questoes["materia"].dropna().unique())
dim_materia = pd.DataFrame({"materia_id": range(1, len(materias) + 1), "materia": materias})

topicos = sorted(df_questoes["topico"].dropna().unique())
dim_topico = pd.DataFrame({"topico_id": range(1, len(topicos) + 1), "topico": topicos})

dim_lema = df_lemas.rename(columns={"codigo": "lema_codigo"})
dim_lema = dim_lema[["lema_codigo", "titulo", "nivel", "materia", "topico"]].drop_duplicates("lema_codigo")

# 4. Montar a tabela Fato (trocar os textos pelos IDs)
fato = df_questoes[["id", "ano", "banca", "materia", "topico", "lema_codigo"]].copy()
fato = fato.merge(dim_banca, on="banca", how="left")
fato = fato.merge(dim_materia, on="materia", how="left")
fato = fato.merge(dim_topico, on="topico", how="left")

fato_questoes = fato[["id", "ano", "banca_id", "materia_id", "topico_id", "lema_codigo"]].copy()
fato_questoes["ano"] = fato_questoes["ano"].astype("Int64")

# 5. Subir tudo para o PostgreSQL
engine = create_engine(DB_URL)

tabelas = {
    "dim_banca": dim_banca,
    "dim_materia": dim_materia,
    "dim_topico": dim_topico,
    "dim_lema": dim_lema,
    "fato_questoes": fato_questoes,
}

for nome, tabela in tabelas.items():
    tabela.to_sql(nome, engine, if_exists="replace", index=False)
    print(f"Tabela '{nome}' carregada com {len(tabela)} linhas.")
