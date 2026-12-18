"""Streamlit research interface, served separately from the model API."""
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import streamlit as st

BASE = os.environ.get("RTA_API_URL", "http://localhost:8000").rstrip("/")
st.set_page_config(page_title="Road Safety Research", page_icon="🚦", layout="wide")
st.title("Road accident severity")
st.caption("Research demonstration · Unsuitable for emergency triage")


def api(path, body=None):
    request = Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=45) as response:
        return json.load(response)


try:
    model = api("/model")
except (HTTPError, URLError, TimeoutError):
    st.error("The model API is unavailable. Start the backend and load the frozen checkpoint.")
    st.stop()

with st.sidebar:
    st.header("Model")
    st.write(model["model"].replace("_", " ").title())
    st.metric("Validation macro F1", f'{model["validation_macro_f1"]:.3f}')
    st.caption(f'Phase {model["phase"]} · {model["key"]}')
    st.write("Uncertainty uses normalized entropy of the model's three probabilities.")

st.subheader("Accident information")
st.write("Leave unavailable fields blank.")
values = {}
with st.form("accident"):
    sides = st.columns(3)
    for index, name in enumerate(model["field_names"]):
        with sides[index % 3]:
            label = name.replace("_", " ").capitalize()
            if name == "Time":
                clock = st.text_input(label, placeholder="HH:MM:SS")
                values[name] = clock or None
            elif name == "Number_of_vehicles_involved":
                count = st.number_input(label, min_value=0, max_value=1000, step=1, value=0)
                values[name] = count or None
            else:
                values[name] = st.selectbox(label, [None, *model["categories"][name]],
                                             format_func=lambda value: "Unavailable" if value is None else value)
    sent = st.form_submit_button("Estimate severity", type="primary")

if sent:
    try:
        output = api("/predict", values)
    except (HTTPError, URLError, TimeoutError) as error:
        st.error(f"Prediction failed. Check the supplied values and backend status. {error}")
    else:
        st.divider()
        result, uncertainty, availability = st.columns(3)
        result.metric("Predicted severity", output["predicted_severity"])
        uncertainty.metric("Model uncertainty", output["uncertainty_level"],
                           f'{output["normalized_entropy"]:.2f} entropy', delta_color="off")
        availability.metric("Missing inputs", len(output["missing_inputs"]))
        st.bar_chart(output["probabilities"], horizontal=True, color="#187E83")
        if output["explanations"]:
            st.subheader("Influential supplied inputs")
            st.caption("Change in the selected class probability when an input is withheld. This measures model behavior.")
            st.bar_chart(output["explanations"], horizontal=True, color="#B74864")

