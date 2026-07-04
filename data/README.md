# Dataset

This project expects a CSV file at `data/diabetes_dataset.csv` with the
following columns (based on the DiaBD-style diabetes dataset used in the
original research notebook):

| Column                    | Type        | Description                                  |
|---------------------------|-------------|-----------------------------------------------|
| `age`                     | numeric     | Patient age in years                         |
| `gender`                  | categorical | `Male` / `Female`                            |
| `pulse_rate`              | numeric     | Resting pulse rate (bpm)                     |
| `systolic_bp`             | numeric     | Systolic blood pressure (mmHg)               |
| `diastolic_bp`            | numeric     | Diastolic blood pressure (mmHg)              |
| `glucose`                 | numeric     | Blood glucose level                          |
| `height`                  | numeric     | Height in metres                             |
| `weight`                  | numeric     | Weight in kilograms                          |
| `bmi`                     | numeric     | Body Mass Index                              |
| `family_diabetes`         | binary      | Family history of diabetes (0/1)             |
| `hypertensive`            | binary      | Currently hypertensive (0/1)                 |
| `family_hypertension`     | binary      | Family history of hypertension (0/1)         |
| `cardiovascular_disease`  | binary      | History of cardiovascular disease (0/1)      |
| `stroke`                  | binary      | History of stroke (0/1)                      |
| `diabetic`                | categorical | **Target.** `Yes` / `No`                     |

## Getting the data

The dataset itself is **not included** in this repository (for licensing /
size reasons — see the note in the main `README.md`). To run the pipeline:

1. Obtain a diabetes dataset matching the schema above (e.g. the DiaBD
   dataset, or any similarly-structured clinical diabetes dataset).
2. Save it as `data/diabetes_dataset.csv`.
3. Run `python -m src.train`.

If your column names differ, either rename them to match the schema above,
or adjust `TARGET_COLUMN` / `categorical_columns` in `src/preprocess.py`
and `src/utils.py` accordingly.
