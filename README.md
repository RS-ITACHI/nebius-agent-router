# NebiusRouter — Multi-Model AI Inference Router & Circuit Breaker

**Team:** Itachi_rs  
**Builder:** Rhinkar Shah (`rhinkar.shah@iitgn.ac.in` · GitHub: `@RS-ITACHI`)  
**Hackathon:** Nebius AI Builder Hackathon (Devpost — \$50,000)

## What It Does
- Selects the optimal open-weight model hosted on Nebius AI Studio (`Llama-3.1-8B`, `Qwen2.5-72B`, `DeepSeek-R1`) based on `cost`, `latency`, `quality`, or `balanced` prompt complexity scoring.
- Implements a **3-strike circuit breaker** (`/api/breaker/report`) with automatic fallback to healthy models.
- Runs cleanly in zero-key deterministic mode and switches automatically to live Nebius inference when `NEBIUS_API_KEY` is configured.

## Run Locally
```bash
pip install fastapi uvicorn pytest httpx
python -m pytest -q
uvicorn app:app --reload --port 8029
```
