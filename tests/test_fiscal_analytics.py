"""Testes unitários para o núcleo seguro fiscal_analytics.py e regressões de segurança."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from fiscal_analytics import (
    aggregate_dataset,
    build_safe_system_message,
    execute_authorized_tool,
    filter_dataset,
    get_dataset_summary,
    load_sample_data,
    parse_uploaded_files,
    preprocess_data,
)


def test_sample_data_and_summary() -> None:
    cab_raw, it_raw = load_sample_data()
    cab, it = preprocess_data(cab_raw, it_raw)
    assert cab is not None and it is not None

    summary = get_dataset_summary(cab, it)
    assert summary["cabecalho"]["total_registros"] == 4
    assert summary["cabecalho"]["valor_total_notas"] == 28900.50
    assert summary["cabecalho"]["operacoes_interestaduais"] == 3
    assert summary["itens"]["produtos_unicos"] == 4


def test_single_csv_upload_is_preserved() -> None:
    csv_bytes = io.BytesIO(b"Numero NF,Valor Nota Fiscal,UF Emitente\n1,1500.00,SP\n2,500.00,RJ\n")
    cab_raw, it_raw = parse_uploaded_files([("notas_empresa.csv", csv_bytes)])
    cab, it = preprocess_data(cab_raw, it_raw)

    assert cab is not None
    assert it is None
    assert "valor_total_nota" in cab.columns
    assert cab["valor_total_nota"].sum() == 2000.0


def test_safe_aggregation_and_filter_validation() -> None:
    cab_raw, it_raw = load_sample_data()
    cab, it = preprocess_data(cab_raw, it_raw)

    agg = aggregate_dataset(cab, "uf_emitente", "valor_total_nota", agg="sum")
    assert agg["resultados"][0] == {"grupo": "RJ", "valor": 12300.5}

    bad = aggregate_dataset(cab, "coluna_inexistente", "valor_total_nota")
    assert "erro" in bad

    flt = filter_dataset(it, "descricao_do_produto_servico", "dock", value_col="valor_total")
    assert flt["total_encontrado"] == 1
    assert flt["soma_coluna_valor"] == 3200.0


def test_tool_policy_denies_unauthorized_tools_aggs_columns_and_args() -> None:
    cab_raw, it_raw = load_sample_data()
    cab, it = preprocess_data(cab_raw, it_raw)

    # 1. Ferramentas fora da allowlist devem ser negadas
    for bad_tool in ("python_repl", "shell_exec", "delete_all", "__import__", ""):
        res = execute_authorized_tool(bad_tool, {}, cab, it)
        assert "erro" in res and "não autorizada" in res["erro"].lower()

    # 2. Agregações fora da allowlist (ex.: tentativa de injeção de atributo/método) devem ser negadas
    for bad_agg in ("eval", "exec", "__class__", "pipe", "apply"):
        res = execute_authorized_tool(
            "agregar_dados",
            {
                "dataset": "cabecalho",
                "coluna_grupo": "uf_emitente",
                "coluna_valor": "valor_total_nota",
                "agregacao": bad_agg,
            },
            cab,
            it,
        )
        assert "erro" in res and "não suportada" in res["erro"].lower()

    # 3. Dataset fora da allowlist negado
    bad_ds = execute_authorized_tool(
        "filtrar_dados",
        {"dataset": "sistema_arquivos", "coluna": "uf_emitente", "termo": "SP"},
        cab,
        it,
    )
    assert "erro" in bad_ds and "não permitido" in bad_ds["erro"].lower()

    # 4. Coluna inexistente no filtro negada
    bad_col = execute_authorized_tool(
        "filtrar_dados",
        {"dataset": "itens", "coluna": "coluna_fantasma", "termo": "x"},
        cab,
        it,
    )
    assert "erro" in bad_col and "não encontrada" in bad_col["erro"].lower()

    # 5. Argumentos extras inesperados negados
    bad_args = execute_authorized_tool("resumo_geral", {"cmd": "rm -rf /"}, cab, it)
    assert "erro" in bad_args and "não permitidos" in bad_args["erro"].lower()


def test_curly_braces_in_csv_do_not_break_system_message() -> None:
    cab_raw, it_raw = load_sample_data()
    cab, it = preprocess_data(cab_raw, it_raw)
    msg = build_safe_system_message(cab, it, max_rows=10)
    assert "{Kit}" in msg
    assert "<dados_fiscais_json>" in msg


def test_no_unsandboxed_repl_or_eval_in_app_source() -> None:
    import ast

    root = Path(__file__).resolve().parents[1]
    forbidden = {"PythonAstREPLTool", "PythonREPLTool", "ZeroShotAgent", "eval", "exec"}
    for py_file in (root / "Agente_fiscal_final.py", root / "fiscal_analytics.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "langchain_experimental" not in node.module
            if isinstance(node, ast.Name):
                assert node.id not in forbidden, f"Identificador proibido {node.id} em {py_file.name}"
