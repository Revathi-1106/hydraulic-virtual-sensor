# Hydraulic Virtual Sensor

A machine learning-based virtual sensor for estimating
hydraulic pressure using other physical sensor measurements.

## Project Overview

This project demonstrates how machine learning can estimate
hydraulic pressure without using the target pressure sensor
as an input.

The model uses four cycle-averaged sensor measurements:

- Temperature
- Vibration
- Flow rate
- Motor power

## Objectives

- Develop a data-driven virtual pressure sensor.
- Compare different machine learning regression models.
- Investigate sensor relationships and feature importance.
- Analyse model generalization under distribution shift.
- Develop an interactive monitoring dashboard.

## Dataset

UCI Machine Learning Repository:
Condition Monitoring of Hydraulic Systems.

https://doi.org/10.24432/C5CW21

The dataset contains 2205 operating cycles recorded from
an experimental hydraulic test rig. Each cycle is 60 seconds.

### Selected Sensors

| Sensor | Measurement | Unit |
|---|---|---|
| TS1 | Temperature | °C |
| VS1 | Vibration | mm/s |
| FS1 | Flow rate | L/min |
| EPS1 | Motor power | W |
| PS1 | Target pressure | bar |

## Technology Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit
- Jupyter Notebook
- Git and GitHub

## Machine Learning Workflow

1. Data loading and preprocessing
2. Exploratory data analysis
3. Statistical feature extraction
4. Correlation analysis
5. Chronological dataset splitting
6. Baseline model development
7. Regression model comparison
8. Hyperparameter tuning
9. Time-series cross-validation
10. Feature importance analysis
11. Distribution shift analysis
12. Model retraining and serialization
13. Streamlit application development

## Model Comparison

Validation dataset results:

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Linear Regression | 0.8089 | 0.8908 | 0.2195 |
| Ridge Regression | 0.8013 | 0.8892 | 0.2223 |
| Decision Tree | 0.8749 | 1.1432 | -0.2854 |
| Random Forest | 0.2550 | 0.4836 | 0.7700 |
| Tuned Random Forest | 0.2526 | 0.4572 | 0.7944 |

## Selected Model

Random Forest Regressor

Hyperparameters:

- n_estimators: 200
- max_depth: 10
- min_samples_leaf: 1

## Exploratory Evaluation Results

The model was retrained using the combined training and
validation datasets, containing 1764 operating cycles.

| Metric | Result |
|---|---:|
| MAE | 0.2316 bar |
| RMSE | 0.2700 bar |
| R2 | 0.3536 |
| Baseline MAE | 0.4147 bar |

The retrained model achieved approximately 44.16%
lower MAE than the corresponding mean-based baseline.

These results are exploratory because the test dataset
had already been examined before retraining.
Independent evaluation on fresh data is required.

## Application Features

### Manual Prediction

Enter individual cycle-averaged sensor readings to
estimate hydraulic pressure.

### Batch Prediction

Upload a CSV containing multiple sensor records,
generate pressure predictions and download the results.

### Simulated Sensor Monitoring

Replay historical sensor measurements and compare
actual pressure against virtual sensor predictions.

### Input Range Warnings

Detect measurements outside the observed training
ranges and warn users about prediction reliability.

## Project Structure

```text
virtual_sensor/
├── data/
│   ├── raw/
│   └── processed/
│       ├── sensor_features.csv
│       └── sample_batch.csv
├── models/
│   ├── virtual_sensor.joblib
│   └── sensor_ranges.csv
├── notebooks/
│   └── 01_data_exploration.ipynb
├── src/
│   └── predict.py
├── results/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

The project was developed using Python 3.10
on Ubuntu 22.04 through WSL2.

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate the environment:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Limitations

- The model estimates cycle-averaged pressure rather
  than instantaneous pressure.
- Predictions outside training ranges may be unreliable.
- Range checks cannot detect all distribution shifts.
- The application uses recorded data, not live sensors.
- The selected features represent only a subset of
  the available sensor channels.
- Independent testing is required before deployment.
- The application is a research prototype and is not
  intended for industrial safety or automatic control.

## Dataset Attribution

Condition Monitoring of Hydraulic Systems,
UCI Machine Learning Repository.

Authors: Nikolai Helwig, Eliseo Pignanelli,
and Andreas Schütze.

DOI: 10.24432/C5CW21

Dataset license: CC BY 4.0.

## Author

Revathi A N

B.Tech Computer Science and Engineering (AI & ML)
PES University, Bengaluru