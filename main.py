from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI(
    title="Heart Disease Risk API",
    description="CatBoost model trained on the UCI Heart Disease dataset. "
                "Educational use only, not a medical device.",
)

# ---- load the saved pipeline and read metadata from it ----
pipe = joblib.load("heart_model.joblib")
pre = pipe.named_steps["pre"]

NUM_COLS = list(pre.transformers_[0][2])
CAT_COLS = list(pre.transformers_[1][2])
MEDIANS = dict(zip(NUM_COLS, pre.named_transformers_["num"].named_steps["imp"].statistics_))
CAT_OPTIONS = {
    c: [str(o) for o in cats if str(o) != "missing"]
    for c, cats in zip(CAT_COLS, pre.named_transformers_["cat"].named_steps["ohe"].categories_)
}

LABELS = {
    "age": "Age (years)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "thalch": "Maximum heart rate achieved",
    "oldpeak": "ST depression (oldpeak)",
    "sex": "Sex",
    "dataset": "Data source (dataset)",
    "cp": "Chest pain type (cp)",
    "fbs": "Fasting blood sugar > 120 mg/dl (fbs)",
    "restecg": "Resting ECG (restecg)",
    "exang": "Exercise-induced angina (exang)",
    "slope": "Slope of peak exercise ST segment (slope)",
}
RANGES = {
    "age": (18, 100, 1),
    "trestbps": (60, 250, 1),
    "chol": (50, 700, 1),
    "thalch": (50, 230, 1),
    "oldpeak": (-3, 7, 0.1),
}


class PatientInput(BaseModel):
    """Every field is optional. Omit a field (or send null) if the value is unknown."""
    age: Optional[float] = Field(None, ge=18, le=100)
    trestbps: Optional[float] = Field(None, ge=60, le=250)
    chol: Optional[float] = Field(None, ge=50, le=700)
    thalch: Optional[float] = Field(None, ge=50, le=230)
    oldpeak: Optional[float] = Field(None, ge=-3, le=7)
    sex: Optional[str] = None
    dataset: Optional[str] = None
    cp: Optional[str] = None
    fbs: Optional[str] = None
    restecg: Optional[str] = None
    exang: Optional[str] = None
    slope: Optional[str] = None


class Prediction(BaseModel):
    probability: float
    risk_level: str


@app.get("/options")
def options():
    """Metadata used by the web form: fields, labels, ranges, allowed categories."""
    return {
        "numeric": [
            {"name": c, "label": LABELS.get(c, c),
             "min": RANGES[c][0], "max": RANGES[c][1], "step": RANGES[c][2],
             "default": round(float(MEDIANS[c]), 1)}
            for c in NUM_COLS
        ],
        "categorical": [
            {"name": c, "label": LABELS.get(c, c), "options": CAT_OPTIONS[c]}
            for c in CAT_COLS
        ],
    }


@app.post("/predict", response_model=Prediction)
def predict(patient: PatientInput):
    data = patient.model_dump()

    for c in CAT_COLS:
        v = data.get(c)
        if v is not None and v not in CAT_OPTIONS[c]:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid value '{v}' for '{c}'. Allowed: {CAT_OPTIONS[c]}",
            )

    row = {c: (np.nan if data.get(c) is None else data[c]) for c in NUM_COLS + CAT_COLS}
    X_new = pd.DataFrame([row])

    p = float(pipe.predict_proba(X_new)[0, 1])
    level = "low" if p < 0.3 else "medium" if p < 0.6 else "high"
    return Prediction(probability=round(p, 4), risk_level=level)


PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Heart Disease Risk</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 640px; margin: 2rem auto; padding: 0 1rem; color: #1f2937; }
  h1 { font-size: 1.6rem; }
  .note { color: #6b7280; font-size: .9rem; }
  fieldset { border: 1px solid #e5e7eb; border-radius: 8px; margin: 1rem 0; padding: 1rem; }
  legend { font-weight: 600; padding: 0 .5rem; }
  .row { display: flex; align-items: center; gap: .75rem; margin: .6rem 0; }
  .row label.name { flex: 1 1 55%; font-size: .95rem; }
  .row input[type=number], .row select { flex: 1 1 35%; padding: .4rem; }
  .unk { font-size: .8rem; color: #6b7280; white-space: nowrap; }
  button { background: #dc2626; color: white; border: 0; padding: .7rem 1.4rem; border-radius: 8px; font-size: 1rem; cursor: pointer; }
  #result { margin-top: 1.2rem; padding: 1rem; border-radius: 8px; display: none; }
  .low { background: #dcfce7; } .medium { background: #fef9c3; } .high { background: #fee2e2; }
  .big { font-size: 2rem; font-weight: 700; }
  .bar { height: 10px; background: #e5e7eb; border-radius: 5px; overflow: hidden; margin-top: .5rem; }
  .bar > div { height: 100%; background: #dc2626; }
</style>
</head>
<body>
<h1>Heart Disease Risk Estimate</h1>
<p class="note">Educational model trained on the UCI Heart Disease dataset. Not a medical device
and not a substitute for professional advice.</p>

<form id="form">
  <fieldset><legend>Measurements</legend><div id="numeric"></div></fieldset>
  <fieldset><legend>Categorical features</legend><div id="categorical"></div></fieldset>
  <button type="submit">Calculate</button>
</form>

<div id="result"></div>

<script>
const UNKNOWN = "";
let meta;

async function init() {
  meta = await (await fetch("/options")).json();
  const num = document.getElementById("numeric");
  meta.numeric.forEach(f => {
    num.insertAdjacentHTML("beforeend", `
      <div class="row">
        <label class="name" for="${f.name}">${f.label}</label>
        <input type="number" id="${f.name}" min="${f.min}" max="${f.max}" step="${f.step}" value="${f.default}">
        <label class="unk"><input type="checkbox" id="unk_${f.name}"> unknown</label>
      </div>`);
    document.getElementById("unk_" + f.name).addEventListener("change", e => {
      document.getElementById(f.name).disabled = e.target.checked;
    });
  });
  const cat = document.getElementById("categorical");
  meta.categorical.forEach(f => {
    const opts = ['<option value="">Unknown / not specified</option>']
      .concat(f.options.map(o => `<option value="${o}">${o}</option>`)).join("");
    cat.insertAdjacentHTML("beforeend", `
      <div class="row">
        <label class="name" for="${f.name}">${f.label}</label>
        <select id="${f.name}">${opts}</select>
      </div>`);
  });
}

document.getElementById("form").addEventListener("submit", async e => {
  e.preventDefault();
  const body = {};
  meta.numeric.forEach(f => {
    const unk = document.getElementById("unk_" + f.name).checked;
    const v = document.getElementById(f.name).value;
    body[f.name] = (unk || v === "") ? null : parseFloat(v);
  });
  meta.categorical.forEach(f => {
    const v = document.getElementById(f.name).value;
    body[f.name] = v === UNKNOWN ? null : v;
  });

  const box = document.getElementById("result");
  const res = await fetch("/predict", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  });
  box.style.display = "block";
  if (!res.ok) {
    const err = await res.json();
    box.className = "high";
    box.textContent = "Error: " + JSON.stringify(err.detail);
    return;
  }
  const out = await res.json();
  const pct = (out.probability * 100).toFixed(1);
  box.className = out.risk_level;
  box.innerHTML = `
    <div>Estimated probability of heart disease</div>
    <div class="big">${pct}%</div>
    <div class="bar"><div style="width:${pct}%"></div></div>
    <p>Risk level: <b>${out.risk_level}</b>. This is an approximate estimate;
    please consult a doctor if you have health concerns.</p>`;
});

init();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE
