![dsif_header_1](https://github.com/user-attachments/assets/65aba106-7de7-4db7-a5b6-08148018392c)
---
This repository contains the development of predictive models for the Lending Club platform. The primary aim is to determine whether loan applications should be approved or rejected based on various financial indicators.  In this project we predict default likelihood for loan applicants and rate them with the score.

- Dataset source - [Lending club dataset](https://www.kaggle.com/code/faressayah/lending-club-loan-defaulters-prediction#%E2%9C%94%EF%B8%8F-Artificial-Neural-Networks-(ANNs))
- Follow the technical report to use this repository - [Technical report](https://kokes.github.io/nbviewer.js/viewer.html#aHR0cHM6Ly9naXRodWIuY29tL2hpc2F5bGFtYS9EU0ZfTGVuZGluZ2NsdWItTG9hbi1BcHByb3ZhbC1tbC9ibG9iL21haW4vVGVjaG5pY2FsX1JlcG9ydC5pcHluYg==)

**Note:** Headings with blue fonts in the Technical report are clickable, it links to a notebook which has additional information.
  
## Repository Contents

- `Data_cleaning.ipynb`: Jupyter notebook for initial data cleaning processes.
- `Exploratory_data_analysis.ipynb`: Detailed exploratory data analysis of the lending dataset.
- `Predictive_model.ipynb`: Construction and validation of the predictive model.
- `Model_deployment.ipynb`: Notebook demonstrating the deployment of the predictive model.
- `Technical_Report.ipynb`: Comprehensive report detailing the methodologies, analyses, results, and conclusions of the predictive modeling process.
- `baseline_model_2.pkl`: Model used for initial predictions.
- `app/api.py`, `app/ui.py`: FastAPI scoring service and Streamlit front end.
- `models/`, `data/`, `requirements.txt`: model copy used by the app, a 300-loan sample, and dependencies.
- `ds6utility.py`: `Python` function file is used while running `Predictive_model.ipynb` .

## Project Objective

The goal of this project is to enhance decision-making for loan approvals using data-driven insights. By applying machine learning models, we aim to:
- Deploy a real-time scoring model that can provide instant financial decisions - "Approve or reject loan application"
  
- Implications
    - Minimize the risk of default.
    - Reduce operational costs by automating the decision-making process.

## Real-time Scoring Application
The project investigates the development of a real-time scoring application that classifies loan applicants with a binary label—either 0 or 1—based on predictions from our machine learning model. 

In addition to this classification, each applicant is assigned a score (between 0 to 100) that reflects the probability of successful loan repayment.

## Getting Started

To get started with this project:
1. Clone the repository to your local machine or download all the files.
2. Follow the [`Technical_Report.ipynb`](https://github.com/hisaylama/DSF_Lendingclub-Loan-Approval-ml/blob/main/Technical_Report.ipynb)


## Usage

Each notebook is self-contained and includes comments explaining the purpose of each section of code. Follow the notebooks in the order they are listed to replicate the analysis, model development and predictive analysis.

## Run the scoring app

The model is served with **FastAPI** (`app/api.py`) and used through a **Streamlit** page (`app/ui.py`). Upload loan applicants, get a probability of default (PD), a risk band, and a chart of the features that drive the model.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

uvicorn app.api:app --port 8502      # terminal 1: API
streamlit run app/ui.py              # terminal 2: UI
```

Tick **Use the bundled sample** (`data/sample_applicants.csv`, 300 loans) and press **Run predictions**.

![Loan default scoring app: 300 sample loans scored, average PD 13%, 96 flagged at threshold 0.15, PD histogram and risk bands](images/app.png)

| Endpoint | What it does |
|---|---|
| `GET /health` | Status and the 11 input features |
| `GET /feature-importance` | XGBoost importance per feature |
| `POST /upload_predict/?threshold=0.15` | CSV in; CSV out with `default_probability`, `predicted_default`, `risk_band` |

### Results and limits

- Held-out ROC-AUC is about 0.67 (see `Predictive_model.ipynb`): a baseline that ranks risk better than chance, not a production scorecard.
- About 13% of loans default, so a 0.5 cut-off flags almost nobody. The app flags at PD >= 0.15 by default (slider in the UI).
- Risk bands: Low below 15%, Medium 15-30%, High 30% and above.
- Next steps: probability calibration, SHAP explanations per loan, drift monitoring (PSI), Docker.
