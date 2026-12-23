"""Análise Fiscal com Streamlit — Agente Seguro com Tool Calling (sem execução arbitrária de código)."""

from __future__ import annotations

import json
import os
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from fiscal_analytics import (
    build_safe_system_message,
    execute_authorized_tool,
    load_sample_data,
    parse_uploaded_files,
    preprocess_data,
)

load_dotenv()

st.set_page_config(
    page_title="Análise Fiscal IA - Brasil",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

SUPPORTED_GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "meta-llama/llama-4-scout-17b-16e-instruct",
]


def check_dependencies() -> None:
    required_packages = {
        "langchain_groq": "langchain-groq",
        "langchain_core": "langchain-core",
        "groq": "groq",
        "plotly": "plotly",
    }
    missing = []
    for package, pip_name in required_packages.items():
        try:
            __import__(package)
        except ImportError:
            missing.append(pip_name)
    if missing:
        st.error(f"Dependências faltando: {', '.join(missing)}")
        st.code(f"pip install {' '.join(missing)}")
        st.stop()


def setup_sidebar() -> tuple[str, str, float, int]:
    st.sidebar.title("Configurações")
    default_key = os.getenv("GROQ_API_KEY", "")
    api_key = st.sidebar.text_input(
        "Chave API Groq:",
        value=default_key,
        type="password",
        help="Obtenha em console.groq.com ou defina GROQ_API_KEY no arquivo .env",
    )
    model = st.sidebar.selectbox(
        "Modelo Groq:",
        SUPPORTED_GROQ_MODELS,
        help="Modelos ativos suportados na API da Groq",
    )
    temp = st.sidebar.slider("Temperatura:", min_value=0.0, max_value=1.0, value=0.1, step=0.1)
    max_rows = st.sidebar.number_input(
        "Máx. linhas na amostra de contexto:",
        min_value=5,
        max_value=50,
        value=10,
        step=5,
        help="Atenção: o resumo estatístico e essa amostra são enviados à API externa da Groq.",
    )
    st.sidebar.info(
        "Aviso de privacidade: consultas e amostras dos dados são enviadas via HTTPS à API da Groq. "
        "Não envie dados sigilosos sem anonimização prévia."
    )
    return api_key, model, float(temp), int(max_rows)


def run_safe_tool_agent(
    api_key: str,
    model: str,
    temperature: float,
    cabecalho_df: Optional[pd.DataFrame],
    itens_df: Optional[pd.DataFrame],
    question: str,
    max_rows: int = 10,
) -> str:
    """Executa consultas via tool-calling estruturado com autorização fora do LLM."""
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
    from langchain_core.tools import tool
    from langchain_groq import ChatGroq

    @tool
    def resumo_geral() -> str:
        """Retorna estatísticas gerais exatas dos datasets de cabeçalho e itens carregados."""
        return json.dumps(execute_authorized_tool("resumo_geral", {}, cabecalho_df, itens_df), ensure_ascii=False)

    @tool
    def agregar_dados(
        dataset: str,
        coluna_grupo: str,
        coluna_valor: str = "",
        agregacao: str = "sum",
        top_n: int = 10,
    ) -> str:
        """Agrupa 'cabecalho' ou 'itens' por coluna_grupo aplicando sum/mean/count/min/max em coluna_valor."""
        res = execute_authorized_tool(
            "agregar_dados",
            {
                "dataset": dataset,
                "coluna_grupo": coluna_grupo,
                "coluna_valor": coluna_valor,
                "agregacao": agregacao,
                "top_n": top_n,
            },
            cabecalho_df,
            itens_df,
        )
        return json.dumps(res, ensure_ascii=False)

    @tool
    def filtrar_dados(
        dataset: str,
        coluna: str,
        termo: str,
        coluna_valor: str = "",
        limite: int = 15,
    ) -> str:
        """Filtra linhas em 'cabecalho' ou 'itens' onde coluna contém termo (case-insensitive)."""
        res = execute_authorized_tool(
            "filtrar_dados",
            {
                "dataset": dataset,
                "coluna": coluna,
                "termo": termo,
                "coluna_valor": coluna_valor,
                "limite": limite,
            },
            cabecalho_df,
            itens_df,
        )
        return json.dumps(res, ensure_ascii=False)

    tools = [resumo_geral, agregar_dados, filtrar_dados]

    llm = ChatGroq(
        groq_api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=2048,
    ).bind_tools(tools)

    messages = [
        SystemMessage(content=build_safe_system_message(cabecalho_df, itens_df, max_rows=max_rows)),
        HumanMessage(content=question),
    ]

    for _ in range(6):
        ai_msg = llm.invoke(messages)
        messages.append(ai_msg)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            return str(ai_msg.content)

        for call in tool_calls:
            result = execute_authorized_tool(
                call.get("name", ""),
                call.get("args", {}),
                cabecalho_df,
                itens_df,
            )
            messages.append(
                ToolMessage(content=json.dumps(result, ensure_ascii=False), tool_call_id=call["id"])
            )

    return "Não foi possível concluir a análise no limite de passos. Reformule a pergunta de forma mais específica."


def display_data_overview(cabecalho_df: Optional[pd.DataFrame], itens_df: Optional[pd.DataFrame]) -> None:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Cabeçalho das Notas")
        if cabecalho_df is not None:
            st.metric("Total de Notas", f"{len(cabecalho_df):,}")
            if "valor_total_nota" in cabecalho_df.columns:
                st.metric("Valor Total", f"R$ {cabecalho_df['valor_total_nota'].sum():,.2f}")
            st.dataframe(cabecalho_df.head(), use_container_width=True)
        else:
            st.info("Nenhum dado de cabeçalho carregado.")

    with col2:
        st.subheader("Itens das Notas")
        if itens_df is not None:
            st.metric("Total de Itens", f"{len(itens_df):,}")
            if "descricao_do_produto_servico" in itens_df.columns:
                st.metric("Produtos Únicos", f"{itens_df['descricao_do_produto_servico'].nunique():,}")
            st.dataframe(itens_df.head(), use_container_width=True)
        else:
            st.info("Nenhum dado de itens carregado.")


def create_visualizations(cabecalho_df: Optional[pd.DataFrame]) -> None:
    if cabecalho_df is None or cabecalho_df.empty:
        return
    st.subheader("Visualizações")
    col1, col2 = st.columns(2)

    with col1:
        if "uf_emitente" in cabecalho_df.columns and "valor_total_nota" in cabecalho_df.columns:
            uf_valores = cabecalho_df.groupby("uf_emitente")["valor_total_nota"].sum().sort_values(ascending=False)
            fig = px.bar(
                x=uf_valores.index,
                y=uf_valores.values,
                title="Valor Total por UF Emitente",
                labels={"x": "UF", "y": "Valor Total (R$)"},
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if "data_emissao" in cabecalho_df.columns:
            dates = pd.to_datetime(cabecalho_df["data_emissao"], errors="coerce").dropna()
            if not dates.empty:
                timeline = dates.dt.date.value_counts().sort_index()
                fig = px.line(
                    x=timeline.index,
                    y=timeline.values,
                    title="Emissões por Data",
                    labels={"x": "Data", "y": "Número de Notas"},
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    check_dependencies()
    st.title("Análise Fiscal com IA (Agente Seguro)")
    st.markdown("Análise de Notas Fiscais Eletrônicas com ferramentas parametrizadas — sem execução arbitrária de código.")

    api_key, model, temp, max_rows = setup_sidebar()

    st.subheader("Carregamento de Dados")
    uploaded_files = st.file_uploader(
        "Carregar arquivos de NF-e (CSV ou ZIP):",
        accept_multiple_files=True,
        type=["csv", "zip"],
    )

    if uploaded_files:
        sig = tuple((f.name, f.size) for f in uploaded_files)
        if st.session_state.get("upload_sig") != sig:
            cab_raw, it_raw = parse_uploaded_files([(f.name, f) for f in uploaded_files])
            st.session_state["cabecalho_df"], st.session_state["itens_df"] = preprocess_data(cab_raw, it_raw)
            st.session_state["upload_sig"] = sig
    elif st.button("Usar dados sintéticos de exemplo"):
        cab_raw, it_raw = load_sample_data()
        st.session_state["cabecalho_df"], st.session_state["itens_df"] = preprocess_data(cab_raw, it_raw)
        st.session_state["upload_sig"] = "sample"

    cabecalho_df = st.session_state.get("cabecalho_df")
    itens_df = st.session_state.get("itens_df")

    if cabecalho_df is None and itens_df is None:
        st.info("Carregue um ou mais CSVs/ZIPs de NF-e ou clique em 'Usar dados sintéticos de exemplo'.")
        return

    display_data_overview(cabecalho_df, itens_df)
    create_visualizations(cabecalho_df)

    st.subheader("Agente de Análise Fiscal")
    if not api_key:
        st.warning("Informe sua GROQ_API_KEY na barra lateral (ou no arquivo .env) para fazer perguntas ao agente.")
        return

    user_question = st.text_input(
        "Sua pergunta:",
        placeholder="Ex: Qual o valor total por UF emitente e quantas operações são interestaduais?",
    )
    if st.button("Analisar", type="primary"):
        if not user_question.strip():
            st.warning("Digite uma pergunta.")
            return
        with st.spinner("Analisando dados com ferramentas seguras..."):
            try:
                answer = run_safe_tool_agent(
                    api_key=api_key,
                    model=model,
                    temperature=temp,
                    cabecalho_df=cabecalho_df,
                    itens_df=itens_df,
                    question=user_question,
                    max_rows=max_rows,
                )
                st.markdown("### Resposta da Análise")
                st.markdown(answer)
            except Exception as exc:
                st.error(f"Erro na análise: {exc}")


if __name__ == "__main__":
    main()
