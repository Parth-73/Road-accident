import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
BASE = os.environ.get("RTA_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Road Accident Severity", page_icon="🚦", layout="wide")


def api(path, body=None):
    request = Request(
        BASE + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=45) as response:
        return json.load(response)


try:
    model = api("/model")
except (HTTPError, URLError, TimeoutError, OSError):
    st.error("The model API is unavailable.")
    st.code("python -m uvicorn src.api:app --host 127.0.0.1 --port 8000")
    st.stop()

st.markdown(
    """
    <div style="padding:1rem 1.2rem;border-radius:14px;background:linear-gradient(120deg,#102a43,#187e83);color:white">
      <h1 style="margin:0;color:white">Road Accident Severity Prediction</h1>
      <p style="margin:.35rem 0 0;color:#d9f3f2">Initial-assessment research demonstration · not for emergency triage</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_prediction, tab_results = st.tabs(["Severity Prediction", "Model & Results"])

with tab_prediction:
    col_model, col_result = st.columns([1, 2], gap="large")
    with col_model:
        st.subheader("Selected model")
        st.metric(model["model"].replace("_", " ").title(), f'{model["validation_macro_f1"]:.4f}')
        st.caption(f'Phase {model["phase"]} · {model["key"]}')
        st.caption("Validation macro F1")
        st.markdown("**Input guidance**")
        st.write("Enter observed initial-assessment fields. Unavailable fields may be left blank.")

    with col_result:
        st.subheader("Accident information")
        values = {}
        with st.form("accident", clear_on_submit=False):
            columns = st.columns(3)
            for index, name in enumerate(model["field_names"]):
                with columns[index % 3]:
                    label = name.replace("_", " ").capitalize()
                    if name == "Time":
                        values[name] = st.text_input(label, value="17:02:00", placeholder="HH:MM:SS")
                    elif name == "Number_of_vehicles_involved":
                        values[name] = st.number_input(label, min_value=1, max_value=1000, value=2, step=1)
                    else:
                        choices = model["categories"].get(name, [])
                        values[name] = st.selectbox(label, options=[""] + choices, format_func=lambda v: "Unavailable" if v == "" else v)
                        if values[name] == "":
                            values[name] = None
            submitted = st.form_submit_button("Predict severity", type="primary", use_container_width=True)

        if submitted:
            invalid = values.get("Time") and (
                len(values["Time"].split(":")) != 3 or not values["Time"].replace(":", "").isdigit()
            )
            if invalid:
                st.error("Time must use HH:MM:SS format.")
            else:
                try:
                    output = api("/predict", values)
                except HTTPError as error:
                    try:
                        detail = json.loads(error.read().decode()).get("detail", str(error))
                    except Exception:
                        detail = str(error)
                    st.error(f"Prediction rejected: {detail}")
                except (URLError, TimeoutError, OSError) as error:
                    st.error(f"Prediction failed: {error}")
                else:
                    st.success(f"Predicted severity: **{output['predicted_severity']}**")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Confidence", f"{output['confidence']:.1%}")
                    m2.metric("Normalized entropy", f"{output['normalized_entropy']:.3f}")
                    m3.metric("Uncertainty", output["uncertainty_level"])
                    probabilities = pd.DataFrame(
                        {"Severity": list(output["probabilities"].keys()), "Probability": list(output["probabilities"].values())}
                    ).set_index("Severity")
                    st.bar_chart(probabilities)
                    if output["missing_inputs"]:
                        st.caption("Missing inputs: " + ", ".join(output["missing_inputs"]))

with tab_results:
    st.subheader("Verified experiment comparison")
    results_path = ROOT / "results" / "full_experiment_results.csv"
    if results_path.exists():
        results = pd.read_csv(results_path)
        validation = results[(results["phase"] == 1) & (results["split"] == "validation")]
        validation = validation.drop_duplicates(["model", "configuration"]).sort_values("macro_f1", ascending=False)
        chart = validation.set_index(validation["model"] + " (" + validation["configuration"] + ")")[["macro_f1"]]
        st.caption("Phase 1 validation macro F1 (saved experimental results)")
        st.bar_chart(chart)
        st.dataframe(
            validation[["model", "configuration", "macro_f1", "balanced_accuracy", "accuracy"]]
            .rename(columns={"macro_f1": "Macro F1", "balanced_accuracy": "Balanced accuracy", "accuracy": "Accuracy"}),
            use_container_width=True,
            hide_index=True,
        )
    st.markdown(
        """
        - The saved Phase 1 benchmark identifies class-weighted XGBoost as the selected result.
        - Saved full-study comparison: Phase 1 weighted XGBoost test macro F1 0.4642; 
          Phase 2 strong oversampling LightGBM 0.4587; Phase 3 tuned LightGBM 0.4428.
        - These values are from [the existing verified summary](../reports/full_experiment_summary.md).
        """
    )
    figures = ROOT / "results" / "figures"
    if figures.exists():
        image_files = sorted(figures.glob("*.png"))
        if image_files:
            st.subheader("Evaluation visualizations")
            for image in image_files[:6]:
                st.image(str(image), caption=image.stem.replace("_", " ").title(), use_container_width=True)
