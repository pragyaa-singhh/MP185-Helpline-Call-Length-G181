# MP185 – Helpline Call Length Prediction

**Group ID:** G181  
**Problem ID:** MP185  
**Project Type:** Machine Learning – Regression

## Project Overview
This project predicts the handling duration of citizen helpline calls using historical call-related data. It is a regression problem evaluated using Mean Absolute Error (MAE).

## Objectives
- Analyze and inspect the dataset.
- Identify and correct data quality issues.
- Preprocess and clean the data.
- Train and evaluate regression models.
- Track experiments and model versions using MLflow.
- Build and deploy a prediction API.
- Containerize the API using Docker.
- Deploy and verify the service using Kubernetes.
- Monitor data drift and group-wise performance.
- Retrain and evaluate the model using later data.
- Generate holdout predictions.

## Tech Stack
- Python
- Pandas and NumPy
- Scikit-learn
- MLflow
- DVC
- FastAPI
- Docker
- Kubernetes
- Git and GitHub

## Project Structure

```text
MP185-Helpline-Call-Length-G181/
├── app/
├── data/
├── k8s/
├── models/
├── predictions/
│   └── holdout_predictions.csv
├── reports/
│   └── findings.yaml
├── src/mp185/
├── tests/
├── Dockerfile
├── params.yaml
├── requirements.txt
└── README.md
```

## Project Stages

| Stage | Work | Status |
|---|---|---|
| Stage 1 | Repository setup, data inspection and DVC | Completed |
| Stage 2 | Data cleaning, model training and MLflow tracking | Completed |
| Stage 3 | FastAPI, Docker and Kubernetes deployment | Completed |
| Stage 4 | Drift analysis, group-wise evaluation, V2 retraining, model promotion and holdout predictions | Completed |

## Monitoring and Model Evaluation
- Population Stability Index (PSI) analysis on numeric features.
- Group-wise MAE analysis.
- V1 and V2 model comparison on the evaluation subset of later data.
- Champion model promotion based on the defined improvement rule.
- Holdout predictions generated and saved in `predictions/holdout_predictions.csv`.

## Testing
The project tests were executed using:

```bash
python -m pytest
```

**Test result:** 10 tests passed.

## Team Members

| Name | Student ID |
|---|---|
| Rishabh Pandey Kumar | S24CSEU2129 |
| Pragya Singh | S24CSEU2251 |
| Anya Yadav | S24CSEU2249 |

## Evaluation Metric
**Mean Absolute Error (MAE)** is used to evaluate model prediction performance.

## Repository
[MP185 – Helpline Call Length Prediction](https://github.com/pragyaa-singhh/MP185-Helpline-Call-Length-G181)

---

*Academic project – Group G181*