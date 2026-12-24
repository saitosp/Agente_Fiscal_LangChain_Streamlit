# Sistema de Análise Fiscal com IA (Streamlit + LangChain + Groq)

Protótipo acadêmico desenvolvido no curso **I2A2** para exploração e análise de Notas Fiscais Eletrônicas (NF-e) em CSV/ZIP com interface Streamlit, gráficos Plotly e agente LLM via **tool-calling parametrizado**.

> **Aviso de Segurança e Privacidade:**
> - **Sem execução arbitrária de código:** o agente utiliza apenas ferramentas analíticas parametrizadas (`fiscal_analytics.py`), sem `PythonAstREPLTool`, `eval` ou `exec`.
> - **Uso de API externa:** embora os arquivos CSV sejam lidos localmente no seu computador, o **resumo estatístico, amostras configuráveis e resultados das ferramentas são enviados via HTTPS à API da Groq** para geração das respostas. **Não carregue documentos fiscais sigilosos sem anonimização prévia.**

## Instalação

```bash
uv sync
# ou: pip install -e .
```

Opcionalmente, crie `.env` a partir de `.env.example` com sua `GROQ_API_KEY`:
```bash
cp .env.example .env
```

## Execução

```bash
streamlit run Agente_fiscal_final.py
```

Você pode enviar um ou mais arquivos `.csv`/`.zip` (cabeçalho e/ou itens) ou clicar em **"Usar dados sintéticos de exemplo"** para testar imediatamente.

## Modelos Groq suportados

- `llama-3.3-70b-versatile` (padrão)
- `llama-3.1-8b-instant`
- `meta-llama/llama-4-scout-17b-16e-instruct`

## Testes

```bash
pytest -v
```

## Licença

Licenciado sob a [Licença MIT](LICENSE).