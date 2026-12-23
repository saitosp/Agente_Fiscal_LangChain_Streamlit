"""Testes unitários para o núcleo seguro fiscal_analytics.py e regressões de segurança."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from fiscal_analytics import (
    aggregate_dataset,
    build_safe_system_message,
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
