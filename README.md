# Fraud Investigator Agent

An AI agent that investigates a suspicious bank transaction like a fraud analyst: it looks up the transaction and card history, gets an ML fraud score, checks the bank's fraud policy, and produces a structured report. High-risk cases pause for a human analyst's approval.

![Demo](docs/demo.gif)

## Why an agent?

A fraud model returns a number. An analyst needs more: the evidence, the policy that applies, the gaps in the data, and a recommended action. This project wraps an XGBoost fraud model in a LangGraph agent that gathers that evidence with tools and explains its decision, while keeping a human in control of high-risk decisions.

## Architecture

```mermaid
flowchart LR
    A[Transaction ID] --> B[Agent LLM]
    B <--> C[Tools]
    C --- D[get_transaction_details]
    C --- E[get_fraud_score]
    C --- F[search_policy]
    B --> G[Structured report]
    G -->|LOW / MEDIUM| H[Done]
    G -->|HIGH| I[Pause: analyst approval]
    I --> H
```

- **Agent**: LangGraph graph with a tool-calling loop, a structured-report step (Pydantic) and a human approval step (`interrupt`).
- **Tools**: transaction and card-history lookup, XGBoost fraud probability, keyword search over fraud policy documents.
- **LLM**: Google Gemini through `langchain-google-genai` (configurable in `.env`).
- **UI**: Streamlit.

## Screenshots

| Low risk case | High risk case with analyst approval |
|---|---|
| ![Low risk](docs/ui_low_risk.png) | ![High risk](docs/ui_high_risk.png) |

## Evaluation

Evaluated on 30 transactions (15 fraud, 15 normal) sampled from a held-out split that the fraud model never saw during training. Run it with `python -m eval.run_eval`; full per-case results are in `eval/results.csv`.

| Metric | Model only (score >= 0.20) | Agent (MEDIUM or HIGH) |
|---|---|---|
| Accuracy | 73.3% | 73.3% |
| Precision | 81.8% | 81.8% |
| Recall | 60.0% | 60.0% |

| Agent behaviour | Value |
|---|---|
| Tool-call success rate | 100.0% |
| Cases where all 3 tools were used | 100.0% |
| Average latency per investigation | 5.8 s |
| HIGH risk cases sent to analyst | 4 |

**Reading the results:** the agent's verdicts match the model's because the policy rules are driven by the model score. The agent does not improve detection. What it adds is a structured explanation (evidence, policy rules, data gaps), consistent policy application, and human review for high-risk cases.

## Limitations

- Only 30 evaluation cases, so the numbers carry a lot of uncertainty.
- The evaluation set is 50% fraud and the training sample is 10% fraud, while real-world fraud is around 3.5%. Precision and recall would be lower in production.
- The fraud model is a simple baseline with 5 features. It misses many fraud cases (recall of 9% at the default 0.5 threshold on the 20% test split).
- Policy search is keyword based, not embedding based.
- The approval step uses an in-memory checkpointer, so paused cases are lost when the app restarts.

## Future work

- Swap in a stronger fraud model (for example a graph neural network model) behind the same `get_fraud_score` tool.
- Replace keyword policy search with embeddings and a vector store (Chroma).
- Add tracing (Langfuse), a FastAPI service, and a persistent checkpointer.
- Grow the evaluation set and report confidence intervals.

## Run it locally

1. Clone the repo and create a virtual environment:

```bash
git clone https://github.com/your-username/fraud-investigator-agent.git
cd fraud-investigator-agent
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

2. Add your API key. Copy `.env.example` to `.env` and set `GOOGLE_API_KEY`.

3. Get the data. Download `train_transaction.csv` from the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) competition, set `SOURCE_PATH` in `scripts/make_sample.py`, then run:

```bash
python scripts/make_sample.py
python scripts/train_model.py
python scripts/create_policies.py
```

4. Run the app or the CLI:

```bash
streamlit run app/streamlit_app.py
python -m scripts.investigate --riskiest
```

## Project structure

```
src/        agent graph, tools, report schemas
scripts/    data sampling, model training, policy generation, CLI
eval/       evaluation script and results
app/        Streamlit UI
data/       policy documents (the transaction sample is generated locally)
models/     trained fraud model
```