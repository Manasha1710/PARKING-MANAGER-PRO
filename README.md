# Data Preprocessing Wizard (Python)

This is a simple, user-friendly command-line application that performs complete preprocessing on a CSV dataset step-by-step.

## Features

- Load any CSV file interactively
- Upload/select CSV using a file picker (Browse) or manual path entry
- Show dataset overview (shape, data types, missing values, sample rows)
- Remove duplicate rows
- Handle missing values for numeric and categorical columns
- Detect and convert datetime columns
- Handle outliers using IQR (cap or remove rows)
- Encode categorical variables (one-hot or label encoding)
- Scale numeric features (standard or min-max)
- Manipulate data before output (drop columns, row filtering, sorting, row sampling)
- Generate post-preprocessing visualizations (distributions, heatmap, scatter, category bars)
- Print an analysis report (summary stats, missing values, strong correlations, top categories)
- Save the final preprocessed dataset to a new CSV
- Print a preprocessing summary report

## Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Start the app:

```bash
python preprocess_app.py
```

Or launch the GUI application (upload CSV inside the app):

```bash
python preprocess_gui_app.py
```

3. Follow the guided prompts in the terminal.

4. At the end, choose `yes` for visualization and analysis to generate charts in a folder (default: `charts`) and see insights in the terminal.

## Notes

- The script is fully interactive and designed for beginners.
- You can skip any step during preprocessing.
- Your original CSV file is never modified.
