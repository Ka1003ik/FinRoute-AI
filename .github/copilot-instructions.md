# FinRoute-AI Copilot Instructions
- Architecture: FastAPI backend (`api/main.py`), Streamlit UI (`app/app.py`), core ML/inference (`src/`), CLI scripts (`scripts/`).
- Environment: Always use `.venv` when running Python or `pytest` commands. Never commit or modify files inside `data/`, `models/`, or `outputs/`.
- Quality: Keep `tests/` passing (`pytest`) whenever changing API endpoints, label mappings, or inference logic.