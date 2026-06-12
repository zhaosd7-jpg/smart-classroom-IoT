# Smart Classroom IoT MVP

## Environment

Set these variables before starting the backend:

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `OPENAI_MODEL`

Optional for the frontend:

- `BACKEND_BASE_URL` default: `http://127.0.0.1:8000`

## Install

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run the backend

```bash
.venv/bin/uvicorn backend.main:app --reload
```

## Run the frontend

```bash
.venv/bin/streamlit run frontend/app.py
```

## Demo flow

1. Load ontology tasks.
2. Run one `normal` tick.
3. Run one `risk` tick.
4. Inspect generated events and automatic composition.
5. Enter a custom goal and run manual composition.

