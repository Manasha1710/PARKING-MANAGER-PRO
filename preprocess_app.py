import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_object_dtype, is_string_dtype
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

try:
    import tkinter as tk
    from tkinter import filedialog

    TK_AVAILABLE = True
except Exception:
    TK_AVAILABLE = False


def ask_choice(prompt: str, choices: List[str], default: Optional[str] = None) -> str:
    choice_map = {c.lower(): c for c in choices}
    while True:
        if default is not None:
            user_input = input(f"{prompt} ({'/'.join(choices)}) [default: {default}]: ").strip().lower()
            if user_input == "":
                return default
        else:
            user_input = input(f"{prompt} ({'/'.join(choices)}): ").strip().lower()

        if user_input in choice_map:
            return choice_map[user_input]

        print("Invalid choice. Please try again.")


def ask_yes_no(prompt: str, default: str = "yes") -> bool:
    result = ask_choice(prompt, ["yes", "no"], default=default)
    return result == "yes"


def ask_path(prompt: str) -> str:
    while True:
        file_path = input(f"{prompt}: ").strip().strip('"')
        if os.path.isfile(file_path):
            return file_path
        print("File not found. Please provide a valid file path.")


def browse_csv_file() -> Optional[str]:
    if not TK_AVAILABLE:
        return None

    try:
        root = tk.Tk()
        root.withdraw()
        file_path = filedialog.askopenfilename(
            title="Upload/Select CSV File",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        root.destroy()
    except Exception:
        return None

    if file_path and os.path.isfile(file_path):
        return file_path
    return None


def get_csv_input_path() -> str:
    print("\nStep 1: Dataset Upload")
    print("You can upload/select your CSV using a file picker or type the path manually.")

    while True:
        method = ask_choice("Choose input method", ["browse", "manual"], default="browse")

        if method == "browse":
            selected = browse_csv_file()
            if selected:
                print(f"Selected file: {selected}")
                return selected
            print("Could not open file picker or no file selected. Please choose manual path input.")
            continue

        return ask_path("Enter the path to your CSV file")


def display_dataset_overview(df: pd.DataFrame) -> None:
    print("\n=== Dataset Overview ===")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print("\nColumn types:")
    print(df.dtypes)
    print("\nMissing values per column:")
    print(df.isna().sum())
    print("\nFirst 5 rows:")
    print(df.head())


def remove_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    return df, removed


def split_column_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    numeric_cols = [col for col in df.columns if is_numeric_dtype(df[col])]
    categorical_cols = [
        col
        for col in df.columns
        if (is_object_dtype(df[col]) or is_string_dtype(df[col]) or is_bool_dtype(df[col])) and col not in numeric_cols
    ]
    return numeric_cols, categorical_cols


def handle_missing_values(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    numeric_cols, categorical_cols = split_column_types(df)
    report: Dict[str, str] = {}

    if len(numeric_cols) > 0:
        print("\nNumeric columns found:", numeric_cols)
        strategy = ask_choice(
            "How should numeric missing values be handled",
            ["mean", "median", "drop_rows", "skip"],
            default="median",
        )

        if strategy == "mean":
            for col in numeric_cols:
                if df[col].isna().any():
                    df[col] = df[col].fillna(df[col].mean())
            report["numeric_missing"] = "Filled with mean"
        elif strategy == "median":
            for col in numeric_cols:
                if df[col].isna().any():
                    df[col] = df[col].fillna(df[col].median())
            report["numeric_missing"] = "Filled with median"
        elif strategy == "drop_rows":
            before = len(df)
            df = df.dropna(subset=numeric_cols)
            report["numeric_missing"] = f"Dropped {before - len(df)} rows with missing numeric values"
        else:
            report["numeric_missing"] = "Skipped"

    if len(categorical_cols) > 0:
        print("\nCategorical columns found:", categorical_cols)
        strategy = ask_choice(
            "How should categorical missing values be handled",
            ["mode", "constant", "drop_rows", "skip"],
            default="mode",
        )

        if strategy == "mode":
            for col in categorical_cols:
                if df[col].isna().any():
                    mode_values = df[col].mode(dropna=True)
                    fill_val = mode_values.iloc[0] if not mode_values.empty else "unknown"
                    df[col] = df[col].fillna(fill_val)
            report["categorical_missing"] = "Filled with mode"
        elif strategy == "constant":
            constant_value = input("Enter constant value to fill categorical missing values [default: unknown]: ").strip()
            if constant_value == "":
                constant_value = "unknown"
            for col in categorical_cols:
                if df[col].isna().any():
                    df[col] = df[col].fillna(constant_value)
            report["categorical_missing"] = f"Filled with constant '{constant_value}'"
        elif strategy == "drop_rows":
            before = len(df)
            df = df.dropna(subset=categorical_cols)
            report["categorical_missing"] = f"Dropped {before - len(df)} rows with missing categorical values"
        else:
            report["categorical_missing"] = "Skipped"

    return df, report


def try_datetime_conversion(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    converted = []
    object_cols = [col for col in df.columns if is_object_dtype(df[col]) or is_string_dtype(df[col])]

    if not object_cols:
        return df, converted

    print("\nObject columns (possible date columns):", object_cols)
    if not ask_yes_no("Try to auto-detect and convert date columns", default="yes"):
        return df, converted

    threshold_ratio = 0.8
    for col in object_cols:
        sample = df[col].dropna()
        if sample.empty:
            continue
        parsed = pd.to_datetime(sample, errors="coerce")
        success_ratio = parsed.notna().mean()
        if success_ratio >= threshold_ratio:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            converted.append(col)

    return df, converted


def handle_outliers(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    numeric_cols, _ = split_column_types(df)
    if not numeric_cols:
        return df, "No numeric columns available"

    print("\nNumeric columns for outlier handling:", numeric_cols)
    choice = ask_choice(
        "How should outliers be handled using IQR",
        ["cap", "remove_rows", "skip"],
        default="cap",
    )

    if choice == "skip":
        return df, "Skipped"

    if choice == "remove_rows":
        before = len(df)
        keep_mask = pd.Series([True] * len(df), index=df.index)

        for col in numeric_cols:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                continue
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            keep_mask &= df[col].between(lower, upper) | df[col].isna()

        df = df[keep_mask]
        removed = before - len(df)
        return df, f"Removed {removed} rows with outliers"

    for col in numeric_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df[col] = df[col].clip(lower, upper)

    return df, "Capped outliers using IQR bounds"


def encode_categorical(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    _, categorical_cols = split_column_types(df)
    if not categorical_cols:
        return df, "No categorical columns available"

    print("\nCategorical columns:", categorical_cols)
    strategy = ask_choice(
        "Choose categorical encoding strategy",
        ["one_hot", "label", "skip"],
        default="one_hot",
    )

    if strategy == "skip":
        return df, "Skipped"

    if strategy == "one_hot":
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=False)
        return df, "Applied one-hot encoding"

    for col in categorical_cols:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col].astype(str))

    return df, "Applied label encoding"


def scale_numeric(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    numeric_cols, _ = split_column_types(df)
    if not numeric_cols:
        return df, "No numeric columns available"

    print("\nNumeric columns:", numeric_cols)
    strategy = ask_choice(
        "Choose scaling strategy",
        ["standard", "minmax", "skip"],
        default="standard",
    )

    if strategy == "skip":
        return df, "Skipped"

    scaler = StandardScaler() if strategy == "standard" else MinMaxScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    return df, f"Applied {strategy} scaling"


def save_output(df: pd.DataFrame) -> str:
    while True:
        output_path = input("\nEnter output CSV path [default: preprocessed_output.csv]: ").strip().strip('"')
        if output_path == "":
            output_path = "preprocessed_output.csv"

        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            create_dir = ask_yes_no("Output directory does not exist. Create it", default="yes")
            if create_dir:
                os.makedirs(output_dir, exist_ok=True)
            else:
                print("Please choose another path.")
                continue

        df.to_csv(output_path, index=False)
        return output_path


def generate_analysis_report(df: pd.DataFrame) -> Dict[str, str]:
    report: Dict[str, str] = {}
    numeric_cols, categorical_cols = split_column_types(df)

    report["rows"] = str(df.shape[0])
    report["columns"] = str(df.shape[1])
    report["missing_values"] = str(int(df.isna().sum().sum()))

    if numeric_cols:
        stats = df[numeric_cols].describe().loc[["mean", "std", "min", "max"]]
        report["numeric_summary"] = "\n" + stats.to_string()

        corr = df[numeric_cols].corr(numeric_only=True)
        strong_pairs = []
        for i, col_a in enumerate(corr.columns):
            for col_b in corr.columns[i + 1 :]:
                val = corr.loc[col_a, col_b]
                if pd.notna(val) and abs(val) >= 0.7:
                    strong_pairs.append(f"{col_a} vs {col_b}: {val:.3f}")

        if strong_pairs:
            report["strong_correlations"] = "; ".join(strong_pairs)
        else:
            report["strong_correlations"] = "No strong correlations (|r| >= 0.7)"
    else:
        report["numeric_summary"] = "No numeric columns"
        report["strong_correlations"] = "No numeric columns"

    if categorical_cols:
        top_categories = []
        for col in categorical_cols[:5]:
            counts = df[col].value_counts(dropna=False).head(3)
            top_categories.append(f"{col}: {counts.to_dict()}")
        report["top_categories"] = " | ".join(top_categories)
    else:
        report["top_categories"] = "No categorical columns"

    return report


def create_visualizations(df: pd.DataFrame, charts_dir: str = "charts") -> List[str]:
    os.makedirs(charts_dir, exist_ok=True)
    created_files: List[str] = []
    numeric_cols, categorical_cols = split_column_types(df)

    sns.set_theme(style="whitegrid")

    if numeric_cols:
        # Distribution plots for up to 4 numeric columns.
        for col in numeric_cols[:4]:
            plt.figure(figsize=(8, 4.5))
            sns.histplot(df[col].dropna(), kde=True, bins=30)
            plt.title(f"Distribution: {col}")
            plt.tight_layout()
            out_file = os.path.join(charts_dir, f"dist_{col}.png")
            plt.savefig(out_file, dpi=150)
            plt.close()
            created_files.append(out_file)

        plt.figure(figsize=(10, 6))
        corr = df[numeric_cols].corr(numeric_only=True)
        sns.heatmap(corr, annot=False, cmap="coolwarm", linewidths=0.4)
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        out_file = os.path.join(charts_dir, "correlation_heatmap.png")
        plt.savefig(out_file, dpi=150)
        plt.close()
        created_files.append(out_file)

        if len(numeric_cols) >= 2:
            plt.figure(figsize=(7, 5))
            x_col, y_col = numeric_cols[0], numeric_cols[1]
            sns.scatterplot(data=df, x=x_col, y=y_col, alpha=0.7)
            plt.title(f"Scatter: {x_col} vs {y_col}")
            plt.tight_layout()
            out_file = os.path.join(charts_dir, f"scatter_{x_col}_vs_{y_col}.png")
            plt.savefig(out_file, dpi=150)
            plt.close()
            created_files.append(out_file)

    if categorical_cols:
        for col in categorical_cols[:3]:
            plt.figure(figsize=(9, 5))
            counts = df[col].astype(str).value_counts().head(10)
            sns.barplot(x=counts.index, y=counts.values)
            plt.title(f"Top Categories: {col}")
            plt.xticks(rotation=30, ha="right")
            plt.tight_layout()
            out_file = os.path.join(charts_dir, f"category_{col}.png")
            plt.savefig(out_file, dpi=150)
            plt.close()
            created_files.append(out_file)

    return created_files


def main() -> None:
    print("=" * 60)
    print("Data Preprocessing Wizard (CSV)")
    print("This wizard will guide you through end-to-end preprocessing.")
    print("=" * 60)

    csv_path = get_csv_input_path()

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        print(f"Failed to read CSV: {exc}")
        return

    summary: Dict[str, str] = {}
    display_dataset_overview(df)

    if ask_yes_no("Remove duplicate rows", default="yes"):
        df, removed_count = remove_duplicates(df)
        summary["duplicates"] = f"Removed {removed_count} duplicate rows"
    else:
        summary["duplicates"] = "Skipped"

    if ask_yes_no("Handle missing values", default="yes"):
        df, missing_report = handle_missing_values(df)
        summary.update(missing_report)
    else:
        summary["missing_values"] = "Skipped"

    if ask_yes_no("Detect and convert datetime columns", default="yes"):
        df, converted = try_datetime_conversion(df)
        if converted:
            summary["datetime_conversion"] = f"Converted columns: {converted}"
        else:
            summary["datetime_conversion"] = "No columns converted"
    else:
        summary["datetime_conversion"] = "Skipped"

    if ask_yes_no("Handle outliers in numeric columns", default="yes"):
        df, outlier_result = handle_outliers(df)
        summary["outliers"] = outlier_result
    else:
        summary["outliers"] = "Skipped"

    if ask_yes_no("Encode categorical columns", default="yes"):
        df, encoding_result = encode_categorical(df)
        summary["encoding"] = encoding_result
    else:
        summary["encoding"] = "Skipped"

    if ask_yes_no("Scale numeric columns", default="yes"):
        df, scaling_result = scale_numeric(df)
        summary["scaling"] = scaling_result
    else:
        summary["scaling"] = "Skipped"

    print("\n=== Final Dataset Overview ===")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print("\nPreview:")
    print(df.head())

    output_file = save_output(df)

    if ask_yes_no("Generate visualizations and analysis report", default="yes"):
        charts_dir = input("Enter charts output folder [default: charts]: ").strip().strip('"')
        if charts_dir == "":
            charts_dir = "charts"

        chart_files = create_visualizations(df, charts_dir=charts_dir)
        analysis_report = generate_analysis_report(df)

        print("\n=== Analysis Report ===")
        for key, value in analysis_report.items():
            print(f"- {key}: {value}")

        print("\n=== Visualization Output ===")
        if chart_files:
            for path in chart_files:
                print(f"- {path}")
        else:
            print("No charts were generated for this dataset.")

    print("\n=== Preprocessing Summary ===")
    for key, value in summary.items():
        print(f"- {key}: {value}")

    print(f"\nDone. Preprocessed data saved to: {output_file}")


if __name__ == "__main__":
    main()
