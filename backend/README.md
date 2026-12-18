# Local inference API

Start the backend from the repository root with `python -m uvicorn src.api:app --host 127.0.0.1 --port 8000`. Open `http://127.0.0.1:8000/docs` for interactive OpenAPI documentation. Run `python -m streamlit run frontend/app.py` in a separate process for the local interface. Docker Compose mounts only the final artifacts and exposes both services on loopback.

- `GET /health` returns readiness and the frozen experiment identifier.
- `GET /model` returns the feature schema, recorded category values, class order and validation macro F1.
- `POST /predict` accepts optional audited accident inputs and returns a class, probabilities, entropy, missing fields and local input-removal effects.

For example, send `{"Time":"21:30:00","Number_of_vehicles_involved":2}`. Omitted inputs are passed as missing to the saved preprocessor. The confidence is the probability assigned to the selected class. Entropy categories are descriptive labels with fixed boundaries 0.45 and 0.75. A local effect measures the change in the selected probability caused by withholding one supplied field. The application is a research demonstration and is unsuitable for emergency triage.

