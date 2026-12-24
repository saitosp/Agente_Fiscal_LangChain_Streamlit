"""Núcleo analítico seguro e determinístico para análise de NF-e (sem execução arbitrária de código)."""

from __future__ import annotations

import json
import zipfile
from typing import Any, BinaryIO, Optional

import pandas as pd


def padronizar_colunas(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza nomes de colunas para snake_case ASCII sem acentos."""
    out = df.copy()
    out.columns = (
        out.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("/", "_", regex=False)
        .str.replace("-", "_", regex=False)
        .str.replace("(", "", regex=False)
        .str.replace(")", "", regex=False)
        .str.normalize("NFD")
        .str.encode("ascii", errors="ignore")
        .str.decode("ascii")
    )
    return out


def load_sample_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retorna um conjunto de dados sintético de NF-e (cabeçalho e itens) para demonstração."""
    cabecalho = pd.DataFrame(
        [
            {
                "chave_de_acesso": "35250500000000000100550010000001011000001010",
                "numero_nf": "000101",
                "data_emissao": "2025-05-02",
                "razao_social_emitente": "Tech Solucoes Ltda",
                "uf_emitente": "SP",
                "uf_destinatario": "SP",
                "valor_total_nota": 4500.00,
            },
            {
                "chave_de_acesso": "33250500000000000200550010000001021000001021",
                "numero_nf": "000102",
                "data_emissao": "2025-05-05",
                "razao_social_emitente": "Distribuidora Atlantica S/A",
                "uf_emitente": "RJ",
                "uf_destinatario": "SP",
                "valor_total_nota": 12300.50,
            },
            {
                "chave_de_acesso": "43250500000000000300550010000001031000001032",
                "numero_nf": "000103",
                "data_emissao": "2025-05-10",
                "razao_social_emitente": "Sul Equipamentos Medicos",
                "uf_emitente": "RS",
                "uf_destinatario": "PR",
                "valor_total_nota": 8900.00,
            },
            {
                "chave_de_acesso": "35250500000000000100550010000001041000001043",
                "numero_nf": "000104",
                "data_emissao": "2025-05-14",
                "razao_social_emitente": "Tech Solucoes Ltda",
                "uf_emitente": "SP",
                "uf_destinatario": "MG",
                "valor_total_nota": 3200.00,
            },
        ]
    )
    itens = pd.DataFrame(
        [
            {
                "chave_de_acesso": "35250500000000000100550010000001011000001010",
                "descricao_do_produto_servico": "Notebook Corporativo 14p",
                "cfop": "5102",
                "ncm": "84713012",
                "quantidade": 1,
                "valor_unitario": 4500.00,
                "valor_total": 4500.00,
            },
            {
                "chave_de_acesso": "33250500000000000200550010000001021000001021",
                "descricao_do_produto_servico": "Monitor 27p 4K",
                "cfop": "6102",
                "ncm": "85285220",
                "quantidade": 5,
                "valor_unitario": 2460.10,
                "valor_total": 12300.50,
            },
            {
                "chave_de_acesso": "43250500000000000300550010000001031000001032",
                "descricao_do_produto_servico": "Sensor Digital Calibrado",
                "cfop": "6102",
                "ncm": "90189099",
                "quantidade": 2,
                "valor_unitario": 4450.00,
                "valor_total": 8900.00,
            },
            {
                "chave_de_acesso": "35250500000000000100550010000001041000001043",
                "descricao_do_produto_servico": "Estacao Dock USB-C {Kit}",
                "cfop": "6102",
                "ncm": "84733099",
                "quantidade": 4,
                "valor_unitario": 800.00,
                "valor_total": 3200.00,
            },
        ]
    )
    return cabecalho, itens


def _preprocess_single(df: Optional[pd.DataFrame], is_header: bool) -> Optional[pd.DataFrame]:
    if df is None:
        return None
    out = padronizar_colunas(df)
    if is_header and "valor_nota_fiscal" in out.columns and "valor_total_nota" not in out.columns:
        out = out.rename(columns={"valor_nota_fiscal": "valor_total_nota"})
    if "chave_de_acesso" in out.columns:
        out["chave_de_acesso"] = out["chave_de_acesso"].astype(str)
    if is_header:
        if "data_emissao" in out.columns:
            out["data_emissao"] = pd.to_datetime(out["data_emissao"], errors="coerce")
        if "valor_total_nota" in out.columns:
            out["valor_total_nota"] = pd.to_numeric(out["valor_total_nota"], errors="coerce")
    else:
        for col in ("quantidade", "valor_unitario", "valor_total"):
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def preprocess_data(
    cabecalho_df: Optional[pd.DataFrame], itens_df: Optional[pd.DataFrame]
) -> tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Pré-processa cabeçalho e/ou itens; aceita upload de apenas um dos dois CSVs."""
    return _preprocess_single(cabecalho_df, is_header=True), _preprocess_single(itens_df, is_header=False)


def parse_uploaded_files(
    uploaded_files: list[tuple[str, BinaryIO]],
) -> tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Lê arquivos CSV ou ZIP (com proteção contra zip slip / arquivos não-CSV)."""
    cabecalho_df: Optional[pd.DataFrame] = None
    itens_df: Optional[pd.DataFrame] = None

    for file_name, file_obj in uploaded_files:
        low_name = file_name.lower()
        if low_name.endswith(".zip"):
            with zipfile.ZipFile(file_obj, "r") as zf:
                for member in zf.namelist():
                    if member.endswith("/") or not member.lower().endswith(".csv"):
                        continue
                    ml = member.lower()
                    with zf.open(member) as csv_file:
                        df = pd.read_csv(csv_file, encoding="utf-8", on_bad_lines="skip")
                    if "cabecalho" in ml or "header" in ml:
                        cabecalho_df = df
                    elif "itens" in ml or "items" in ml:
                        itens_df = df
                    elif cabecalho_df is None:
                        cabecalho_df = df
        elif low_name.endswith(".csv"):
            df = pd.read_csv(file_obj, encoding="utf-8", on_bad_lines="skip")
            if "itens" in low_name or "items" in low_name:
                itens_df = df
            elif "cabecalho" in low_name or "header" in low_name or cabecalho_df is None:
                cabecalho_df = df
            elif itens_df is None:
                itens_df = df

    return cabecalho_df, itens_df


def get_dataset_summary(
    cabecalho_df: Optional[pd.DataFrame], itens_df: Optional[pd.DataFrame]
) -> dict[str, Any]:
    """Calcula resumo estatístico seguro sem assumir colunas obrigatórias."""
    summary: dict[str, Any] = {}

    if cabecalho_df is not None:
        cab_info: dict[str, Any] = {
            "total_registros": int(len(cabecalho_df)),
            "colunas": list(cabecalho_df.columns),
        }
        if "valor_total_nota" in cabecalho_df.columns:
            vals = pd.to_numeric(cabecalho_df["valor_total_nota"], errors="coerce").dropna()
            if not vals.empty:
                cab_info["valor_total_notas"] = round(float(vals.sum()), 2)
                cab_info["valor_medio_nota"] = round(float(vals.mean()), 2)
                cab_info["valor_minimo_nota"] = round(float(vals.min()), 2)
                cab_info["valor_maximo_nota"] = round(float(vals.max()), 2)
        if "data_emissao" in cabecalho_df.columns:
            dates = pd.to_datetime(cabecalho_df["data_emissao"], errors="coerce").dropna()
            if not dates.empty:
                cab_info["periodo_inicio"] = str(dates.min().date())
                cab_info["periodo_fim"] = str(dates.max().date())
        if "uf_emitente" in cabecalho_df.columns and "uf_destinatario" in cabecalho_df.columns:
            inter = cabecalho_df["uf_emitente"].astype(str) != cabecalho_df["uf_destinatario"].astype(str)
            cab_info["operacoes_interestaduais"] = int(inter.sum())
            cab_info["operacoes_estaduais"] = int((~inter).sum())
        summary["cabecalho"] = cab_info

    if itens_df is not None:
        it_info: dict[str, Any] = {
            "total_registros": int(len(itens_df)),
            "colunas": list(itens_df.columns),
        }
        if "descricao_do_produto_servico" in itens_df.columns:
            it_info["produtos_unicos"] = int(itens_df["descricao_do_produto_servico"].nunique())
        if "valor_total" in itens_df.columns:
            vals = pd.to_numeric(itens_df["valor_total"], errors="coerce").dropna()
            if not vals.empty:
                it_info["valor_total_itens"] = round(float(vals.sum()), 2)
        if "cfop" in itens_df.columns:
            it_info["cfops_unicos"] = int(itens_df["cfop"].nunique())
        summary["itens"] = it_info

    return summary


def aggregate_dataset(
    df: Optional[pd.DataFrame],
    group_col: str,
    value_col: Optional[str] = None,
    agg: str = "sum",
    top_n: int = 10,
) -> dict[str, Any]:
    """Agrupa e agrega uma coluna validada contra o esquema do DataFrame."""
    if df is None or df.empty:
        return {"erro": "Dataset não disponível ou vazio."}
    if group_col not in df.columns:
        return {"erro": f"Coluna '{group_col}' não encontrada. Disponíveis: {list(df.columns)}"}

    allowed_aggs = {"sum", "mean", "count", "min", "max"}
    if agg not in allowed_aggs:
        return {"erro": f"Agregação '{agg}' não suportada. Use uma de: {sorted(allowed_aggs)}"}

    top_n = max(1, min(int(top_n), 50))
    if agg == "count" or not value_col:
        series = df.groupby(group_col, dropna=False).size().sort_values(ascending=False).head(top_n)
        return {
            "agrupamento": group_col,
            "metrica": "count",
            "resultados": [{"grupo": str(k), "valor": int(v)} for k, v in series.items()],
        }

    if value_col not in df.columns:
        return {"erro": f"Coluna numérica '{value_col}' não encontrada. Disponíveis: {list(df.columns)}"}

    tmp = df[[group_col]].copy()
    tmp["_val"] = pd.to_numeric(df[value_col], errors="coerce")
    series = getattr(tmp.groupby(group_col, dropna=False)["_val"], agg)().sort_values(ascending=False).head(top_n)
    return {
        "agrupamento": group_col,
        "coluna_valor": value_col,
        "metrica": agg,
        "resultados": [
            {"grupo": str(k), "valor": round(float(v), 2) if pd.notna(v) else 0.0}
            for k, v in series.items()
        ],
    }


def filter_dataset(
    df: Optional[pd.DataFrame],
    column: str,
    query: str,
    value_col: Optional[str] = None,
    limit: int = 15,
) -> dict[str, Any]:
    """Filtra linhas por correspondência de substring (case-insensitive) de forma segura."""
    if df is None or df.empty:
        return {"erro": "Dataset não disponível ou vazio."}
    if column not in df.columns:
        return {"erro": f"Coluna '{column}' não encontrada. Disponíveis: {list(df.columns)}"}

    mask = df[column].astype(str).str.contains(str(query), case=False, na=False, regex=False)
    filtered = df[mask]
    limit = max(1, min(int(limit), 50))
    out: dict[str, Any] = {
        "coluna": column,
        "filtro": query,
        "total_encontrado": int(len(filtered)),
        "amostra": json.loads(filtered.head(limit).to_json(orient="records", date_format="iso")),
    }
    if value_col and value_col in filtered.columns:
        vals = pd.to_numeric(filtered[value_col], errors="coerce").dropna()
        out["soma_coluna_valor"] = round(float(vals.sum()), 2) if not vals.empty else 0.0
    return out


def build_safe_system_message(
    cabecalho_df: Optional[pd.DataFrame],
    itens_df: Optional[pd.DataFrame],
    max_rows: int = 10,
) -> str:
    """Constrói mensagem de sistema sem Python .format() (imune a '{' e '}' nos dados)."""
    summary = get_dataset_summary(cabecalho_df, itens_df)
    sample_n = max(1, min(int(max_rows), 50))

    cab_sample = (
        json.loads(cabecalho_df.head(sample_n).to_json(orient="records", date_format="iso"))
        if cabecalho_df is not None
        else []
    )
    it_sample = (
        json.loads(itens_df.head(sample_n).to_json(orient="records", date_format="iso"))
        if itens_df is not None
        else []
    )

    payload = {
        "resumo_estatistico": summary,
        "amostra_cabecalho": cab_sample,
        "amostra_itens": it_sample,
    }
    return (
        "Você é um especialista em análise fiscal brasileira (NF-e, CFOP, NCM, UF).\n"
        "Use as ferramentas parametrizadas disponíveis para consultar e agregar os DataFrames completos.\n"
        "Não invente números fora dos resultados das ferramentas ou do resumo abaixo.\n"
        "Formate valores monetários em R$ e responda em português claro.\n\n"
        "<dados_fiscais_json>\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + "\n</dados_fiscais_json>"
    )


ALLOWED_TOOL_NAMES: frozenset[str] = frozenset({"resumo_geral", "agregar_dados", "filtrar_dados"})
ALLOWED_DATASETS: frozenset[str] = frozenset({"cabecalho", "itens"})


def _resolve_dataset(
    dataset: Any,
    cabecalho_df: Optional[pd.DataFrame],
    itens_df: Optional[pd.DataFrame],
) -> tuple[Optional[pd.DataFrame], Optional[str]]:
    ds = str(dataset or "").strip().lower()
    if ds not in ALLOWED_DATASETS:
        return None, f"Dataset '{dataset}' não permitido. Use apenas: {sorted(ALLOWED_DATASETS)}"
    return (cabecalho_df if ds == "cabecalho" else itens_df), None


def execute_authorized_tool(
    tool_name: str,
    args: Optional[dict[str, Any]],
    cabecalho_df: Optional[pd.DataFrame],
    itens_df: Optional[pd.DataFrame],
) -> dict[str, Any]:
    """Política determinística de autorização de ferramentas (executada fora do LLM).

    Nega explicitamente qualquer ferramenta fora da allowlist, datasets inválidos
    ou argumentos inesperados antes de tocar nos DataFrames.
    """
    if tool_name not in ALLOWED_TOOL_NAMES:
        return {
            "erro": f"Ferramenta não autorizada: '{tool_name}'. Permitidas: {sorted(ALLOWED_TOOL_NAMES)}"
        }

    params = args if isinstance(args, dict) else {}

    if tool_name == "resumo_geral":
        if params:
            return {"erro": f"Argumentos não permitidos para 'resumo_geral': {sorted(params.keys())}"}
        return get_dataset_summary(cabecalho_df, itens_df)

    if tool_name == "agregar_dados":
        allowed_keys = {"dataset", "coluna_grupo", "coluna_valor", "agregacao", "top_n"}
        extra = set(params.keys()) - allowed_keys
        if extra:
            return {"erro": f"Argumentos não permitidos para 'agregar_dados': {sorted(extra)}"}
        df, err = _resolve_dataset(params.get("dataset"), cabecalho_df, itens_df)
        if err:
            return {"erro": err}
        return aggregate_dataset(
            df,
            group_col=str(params.get("coluna_grupo", "")),
            value_col=params.get("coluna_valor") or None,
            agg=str(params.get("agregacao", "sum")),
            top_n=int(params.get("top_n", 10)),
        )

    # filtrar_dados
    allowed_keys = {"dataset", "coluna", "termo", "coluna_valor", "limite"}
    extra = set(params.keys()) - allowed_keys
    if extra:
        return {"erro": f"Argumentos não permitidos para 'filtrar_dados': {sorted(extra)}"}
    df, err = _resolve_dataset(params.get("dataset"), cabecalho_df, itens_df)
    if err:
        return {"erro": err}
    return filter_dataset(
        df,
        column=str(params.get("coluna", "")),
        query=str(params.get("termo", "")),
        value_col=params.get("coluna_valor") or None,
        limit=int(params.get("limite", 15)),
    )

