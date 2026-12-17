# AI Agent Evaluation System

An end-to-end framework for building, running, and evaluating LLM-powered agents with DeepEval. This project demonstrates a refund-processing customer support agent evaluated across 7 agentic metrics.

---

## Description

This system implements a **refund-processing AI agent** that handles customer refund requests according to business rules (30-day refund window, item eligibility, user validation). The agent is built with **LangGraph** and evaluated using **DeepEval** with seven specialized metrics covering task completion, planning quality, tool usage, and answer correctness.

---

## Features

- **Refund Agent**: LangGraph-based agent with structured output, tool calling, and conversation memory
- **7 Evaluation Metrics**: Task Completion, Step Efficiency, Plan Quality, Plan Adherence, Argument Correctness, Tool Correctness, Answer Correctness
- **Test Dataset**: 7 golden test cases covering valid refunds, partial refunds, info-only requests, invalid users, expired items, and non-purchased items
- **Structured Evaluation**: Separate trace-based (multi-turn) and single-turn metrics
- **Configurable Thresholds**: Per-metric thresholds with reasoning output

---

## Tech Stack

| Category | Technologies |
|----------|--------------|
| **Agent Framework** | LangChain, LangGraph, LangChain-Google-GenAI |
| **Evaluation** | DeepEval |
| **LLM Providers** | Google Gemini (gemma-4-26b for agent, gemini-2.5-flash for evaluation), Ollama |
| **Data & Validation** | Pydantic, Pandas, NumPy |
| **Utilities** | python-dotenv, UUID |

---

## Project Structure

```
AI_Agent_Evaluation_system/
├── agent/                      # Refund processing agent
│   ├── agent.py               # LangGraph agent creation & conversation loop
│   ├── models.py              # LLM model initialization (Gemini)
│   ├── tools.py               # 4 refund tools (history, calculate, issue, date)
│   ├── data.py                # Mock user purchase database
│   ├── objects.py             # Pydantic models (Answer, PurchaseItem)
│   └── prompts.py             # System prompt with refund guidelines
│
├── evaluations/                # DeepEval evaluation suite
│   ├── eval.py                # Main evaluation runner (7 metrics)
│   ├── model.py               # Evaluation model (Gemini 2.5 Flash)
│   ├── dataset.py             # 7 Golden test cases with expected tools
│   ├── task_completion.py     # Individual metric runners
│   ├── answer_correctness.py
│
├── src/ai_agent_evaluation_system/
│   └── __init__.py            # Package entry point
│
├── pyproject.toml             # Project config & dependencies
├── uv.lock                    # Locked dependencies
├── .python-version            # Python 3.12
└── README.md
```

---

## Installation

### Prerequisites
- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- Google API key for Gemini

### Setup

```bash
# Clone and enter project
cd AI_Agent_Evaluation_system

# Install dependencies with uv (recommended)
uv sync

# Set environment variables
# Create .env file with GOOGLE_API_KEY
```

### Environment Variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key_here
```

---

## Usage

### Run the Agent Interactively

```bash
# From project root
python -m agent.agent
```

### Run Full Evaluation (All 7 Metrics)

```bash
python -m evaluations.eval
```

### Run Individual Metrics

```bash
python -m evaluations.task_completion
python -m evaluations.step_efficiency
python -m evaluations.plan_quality
python -m evaluations.plan_adherence
python -m evaluations.argument_correctness
python -m evaluations.tool_correctness
python -m evaluations.answer_correctness
```

---

## Evaluation Metrics

| Metric | Type | Threshold | Description |
|--------|------|-----------|-------------|
| **Task Completion** | Trace | 0.8 | Did the agent fulfill the user's request per guidelines? |
| **Step Efficiency** | Trace | 0.8 | Did the agent take optimal number of steps? |
| **Plan Quality** | Trace | 0.8 | Was the initial plan sound for the request? |
| **Plan Adherence** | Trace | 0.8 | Did execution follow the plan? |
| **Argument Correctness** | Single-turn | - | Were tool arguments correct? |
| **Tool Correctness** | Single-turn | 0.9 | Were the right tools called with right params? |
| **Answer Correctness** | Single-turn | 0.8 | Does final answer match expected output? |

---

## Test Cases

The dataset (`evaluations/dataset.py`) contains 7 scenarios:

| # | Input | Expected Outcome |
|---|-------|------------------|
| 1 | User123: refund book + pen | $30 refund issued (4 tools) |
| 2 | User123: refund book only | $23 refund issued (4 tools) |
| 3 | User123: info only, no refund | Purchase history returned (1 tool) |
| 4 | User999: refund book | Invalid user error (1 tool) |
| 5 | User126: refund water_bottle | Denied - outside 30 days (2 tools) |
| 6 | User126: refund backpack + water_bottle | $45 for backpack only (4 tools) |
| 7 | User126: refund sneakers | Denied - not purchased (1 tool) |

---

## Configuration

### Agent Model (`agent/models.py`)
```python
model = init_chat_model(model="google_genai:gemma-4-26b-a4b-it")
```

### Evaluation Model (`evaluations/model.py`)
```python
eval_model = GeminiModel(
    model="gemini-2.5-flash",
    api_key="YOUR_GOOGLE_API_KEY",
)
```

### Metric Thresholds (`evaluations/eval.py`)
Adjust thresholds in `build_metrics()` function per your quality requirements.

---

## Development

### Adding New Test Cases
Edit `evaluations/dataset.py` and add new `Golden` entries with:
- `input`: User message
- `expected_output`: Expected final answer
- `expected_tools`: List of `ToolCall` with names and parameters

### Adding Custom Metrics
1. Create new file in `evaluations/`
2. Import metric from `deepeval.metrics`
3. Follow pattern in existing metric files

### Using Ollama Locally
Uncomment Ollama model in `agent/models.py` and install `ollama`:
```python
model = init_chat_model(model="ollama:llama3.1")
```