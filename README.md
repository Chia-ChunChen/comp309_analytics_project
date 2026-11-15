# COMP 309 — Group 5 Analytics Project

Predictive classification project for **COMP 309 (Data Warehouse and Predictive Analytics)** predicting whether a stolen bicycle in Toronto is likely to be returned, built on Toronto Police Service Open Data.

See [Project 2 Instruction.md](Project%202%20Instruction.md) for the full assignment specification, deliverables, and grading rubric.

## Team (Group 5)

- Po-Kai Chao
- Chia Chun Chen
- Ruifeng Jin
- (huiyu) Diana Ren
- Xinya Tang

## Repository Contents

- `Group5_Exploration.py` — Step 1 data exploration script (target `STATUS` distribution, summary statistics, correlation matrix, missing-value evaluation, and 6 visualizations).
- `Project 2 Instruction.md` — Markdown copy of the project requirements and rubric.
- `.gitignore` — Excludes local datasets (`*.csv`), reference PDFs (`*.pdf`), virtual environments, and secrets.

## Dataset Setup

CSV files are excluded in `.gitignore` so large datasets are not tracked in Git history.

1. Download the dataset CSV from the [Toronto Police Bicycle Thefts Open Data portal](https://data.tps.ca/datasets/a89d10d5e28444ceb0c8d1d4c0ee39cc/explore?location=21.918618%2C-39.811113%2C3) (or obtain the shared group copy).
2. Place the file in the repository root with the filename expected by `Group5_Exploration.py`:
   ```text
   Bicycle_Thefts_Open_Data_-8919999175893776292.csv
   ```

## Running the Exploration Script

Install the Python packages imported by `Group5_Exploration.py`:

```powershell
pip install pandas numpy matplotlib seaborn
```

Run the script from the repository root:

```powershell
python Group5_Exploration.py
```

## Project Progress

- [x] Data exploration (`Group5_Exploration.py`)
- [ ] Data modelling, feature selection, and train/test split
- [ ] Model training and evaluation (minimum: Logistic Regression and Decision Trees)
- [ ] Flask API deployment (`pickle` serialization + test client / Postman)
- [ ] Written report and Week 14 presentation
