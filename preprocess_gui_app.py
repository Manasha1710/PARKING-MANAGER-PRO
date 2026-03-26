import os
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler


def split_column_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    return numeric_cols, categorical_cols


def remove_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    before = len(df)
    df = df.drop_duplicates()
    return df, before - len(df)


def fill_missing_numeric(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    numeric_cols, _ = split_column_types(df)
    if not numeric_cols:
        return df

    if strategy == "mean":
        for col in numeric_cols:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].mean())
    elif strategy == "median":
        for col in numeric_cols:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
    elif strategy == "drop_rows":
        df = df.dropna(subset=numeric_cols)

    return df


def fill_missing_categorical(df: pd.DataFrame, strategy: str, constant_value: str = "unknown") -> pd.DataFrame:
    _, categorical_cols = split_column_types(df)
    if not categorical_cols:
        return df

    if strategy == "mode":
        for col in categorical_cols:
            if df[col].isna().any():
                mode_values = df[col].mode(dropna=True)
                fill_val = mode_values.iloc[0] if not mode_values.empty else "unknown"
                df[col] = df[col].fillna(fill_val)
    elif strategy == "constant":
        for col in categorical_cols:
            if df[col].isna().any():
                df[col] = df[col].fillna(constant_value)
    elif strategy == "drop_rows":
        df = df.dropna(subset=categorical_cols)

    return df


def try_datetime_conversion(df: pd.DataFrame, threshold_ratio: float = 0.8) -> Tuple[pd.DataFrame, List[str]]:
    converted = []
    object_cols = df.select_dtypes(include=["object"]).columns.tolist()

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


def handle_outliers(df: pd.DataFrame, strategy: str) -> Tuple[pd.DataFrame, str]:
    numeric_cols, _ = split_column_types(df)
    if not numeric_cols:
        return df, "No numeric columns"

    if strategy == "skip":
        return df, "Skipped"

    if strategy == "remove_rows":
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
        return df, f"Removed {before - len(df)} outlier rows"

    for col in numeric_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df[col] = df[col].clip(lower, upper)
    return df, "Capped outliers (IQR)"


def encode_categorical(df: pd.DataFrame, strategy: str) -> Tuple[pd.DataFrame, str]:
    _, categorical_cols = split_column_types(df)
    if not categorical_cols:
        return df, "No categorical columns"

    if strategy == "skip":
        return df, "Skipped"

    if strategy == "one_hot":
        return pd.get_dummies(df, columns=categorical_cols, drop_first=False), "One-hot encoding applied"

    for col in categorical_cols:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col].astype(str))
    return df, "Label encoding applied"


def scale_numeric(df: pd.DataFrame, strategy: str) -> Tuple[pd.DataFrame, str]:
    numeric_cols, _ = split_column_types(df)
    if not numeric_cols:
        return df, "No numeric columns"

    if strategy == "skip":
        return df, "Skipped"

    scaler = StandardScaler() if strategy == "standard" else MinMaxScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    return df, f"{strategy} scaling applied"


def create_visualizations(df: pd.DataFrame, charts_dir: str) -> List[str]:
    os.makedirs(charts_dir, exist_ok=True)
    numeric_cols, categorical_cols = split_column_types(df)
    created_files: List[str] = []

    sns.set_theme(style="whitegrid")

    for col in numeric_cols[:4]:
        plt.figure(figsize=(8, 4.5))
        sns.histplot(df[col].dropna(), kde=True, bins=30)
        plt.title(f"Distribution: {col}")
        plt.tight_layout()
        out_file = os.path.join(charts_dir, f"dist_{col}.png")
        plt.savefig(out_file, dpi=150)
        plt.close()
        created_files.append(out_file)

    if numeric_cols:
        plt.figure(figsize=(10, 6))
        corr = df[numeric_cols].corr(numeric_only=True)
        sns.heatmap(corr, annot=True, cmap="coolwarm", linewidths=0.4, fmt=".2f", cbar_kws={"label": "Correlation"})
        plt.title("Correlation Heatmap (with values)")
        plt.tight_layout()
        out_file = os.path.join(charts_dir, "correlation_heatmap.png")
        plt.savefig(out_file, dpi=150)
        plt.close()
        created_files.append(out_file)

        # Add scikit-plot feature importance visualization for numeric columns
        if len(numeric_cols) >= 2:
            plt.figure(figsize=(8, 5))
            importance_data = df[numeric_cols].var().sort_values(ascending=False)
            importance_data.plot(kind="barh")
            plt.title("Feature Variance (Importance)")
            plt.xlabel("Variance")
            plt.tight_layout()
            out_file = os.path.join(charts_dir, "feature_variance.png")
            plt.savefig(out_file, dpi=150)
            plt.close()
            created_files.append(out_file)

    if len(numeric_cols) >= 2:
        x_col, y_col = numeric_cols[0], numeric_cols[1]
        plt.figure(figsize=(7, 5))
        sns.scatterplot(data=df, x=x_col, y=y_col, alpha=0.7)
        plt.title(f"Scatter: {x_col} vs {y_col}")
        plt.tight_layout()
        out_file = os.path.join(charts_dir, f"scatter_{x_col}_vs_{y_col}.png")
        plt.savefig(out_file, dpi=150)
        plt.close()
        created_files.append(out_file)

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


def analysis_text(df: pd.DataFrame) -> str:
    lines = []
    lines.append(f"Rows: {df.shape[0]}")
    lines.append(f"Columns: {df.shape[1]}")
    lines.append(f"Total missing values: {int(df.isna().sum().sum())}")

    numeric_cols, categorical_cols = split_column_types(df)
    if numeric_cols:
        lines.append("\nNumeric summary (mean/std/min/max):")
        stats = df[numeric_cols].describe().loc[["mean", "std", "min", "max"]]
        lines.append(stats.to_string())

    if categorical_cols:
        lines.append("\nTop categories:")
        for col in categorical_cols[:5]:
            lines.append(f"- {col}: {df[col].value_counts(dropna=False).head(3).to_dict()}")

    return "\n".join(lines)


class PreprocessGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("CSV Preprocessing App")
        self.root.geometry("980x720")

        self.csv_path = tk.StringVar()
        self.output_path = tk.StringVar(value="preprocessed_output.csv")
        self.charts_dir = tk.StringVar(value="charts")

        self.remove_duplicates_var = tk.BooleanVar(value=True)
        self.missing_var = tk.BooleanVar(value=True)
        self.datetime_var = tk.BooleanVar(value=True)
        self.outlier_var = tk.BooleanVar(value=True)
        self.encode_var = tk.BooleanVar(value=True)
        self.scale_var = tk.BooleanVar(value=True)
        self.viz_var = tk.BooleanVar(value=True)
        self.manipulate_var = tk.BooleanVar(value=True)

        self.num_missing_strategy = tk.StringVar(value="median")
        self.cat_missing_strategy = tk.StringVar(value="mode")
        self.cat_constant_value = tk.StringVar(value="unknown")
        self.outlier_strategy = tk.StringVar(value="cap")
        self.encoding_strategy = tk.StringVar(value="one_hot")
        self.scaling_strategy = tk.StringVar(value="standard")
        self.drop_columns_value = tk.StringVar(value="")
        self.filter_query_value = tk.StringVar(value="")
        self.sort_column_value = tk.StringVar(value="")
        self.sort_order_value = tk.StringVar(value="asc")
        self.sample_rows_value = tk.StringVar(value="")

        self._build_ui()

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)

        title = ttk.Label(main, text="Data Preprocessing + Visualization + Analysis", font=("Segoe UI", 15, "bold"))
        title.pack(anchor="w", pady=(0, 12))

        file_frame = ttk.LabelFrame(main, text="1) Upload CSV", padding=10)
        file_frame.pack(fill="x", pady=6)

        ttk.Entry(file_frame, textvariable=self.csv_path, width=95).grid(row=0, column=0, padx=(0, 8), pady=4)
        ttk.Button(file_frame, text="Browse", command=self.browse_csv).grid(row=0, column=1, pady=4)

        out_frame = ttk.LabelFrame(main, text="2) Output", padding=10)
        out_frame.pack(fill="x", pady=6)

        ttk.Label(out_frame, text="Processed CSV path:").grid(row=0, column=0, sticky="w")
        ttk.Entry(out_frame, textvariable=self.output_path, width=70).grid(row=0, column=1, padx=6)

        ttk.Label(out_frame, text="Charts folder:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(out_frame, textvariable=self.charts_dir, width=70).grid(row=1, column=1, padx=6, pady=(6, 0))

        steps = ttk.LabelFrame(main, text="3) Preprocessing Options", padding=10)
        steps.pack(fill="x", pady=6)

        ttk.Checkbutton(steps, text="Remove duplicates", variable=self.remove_duplicates_var).grid(row=0, column=0, sticky="w")
        ttk.Checkbutton(steps, text="Handle missing values", variable=self.missing_var).grid(row=1, column=0, sticky="w")
        ttk.Checkbutton(steps, text="Convert datetime columns", variable=self.datetime_var).grid(row=2, column=0, sticky="w")
        ttk.Checkbutton(steps, text="Handle outliers", variable=self.outlier_var).grid(row=3, column=0, sticky="w")
        ttk.Checkbutton(steps, text="Encode categorical", variable=self.encode_var).grid(row=4, column=0, sticky="w")
        ttk.Checkbutton(steps, text="Scale numeric", variable=self.scale_var).grid(row=5, column=0, sticky="w")
        ttk.Checkbutton(steps, text="Generate charts + analysis", variable=self.viz_var).grid(row=6, column=0, sticky="w")

        ttk.Label(steps, text="Numeric missing:").grid(row=1, column=1, sticky="e")
        ttk.Combobox(steps, textvariable=self.num_missing_strategy, values=["mean", "median", "drop_rows"], state="readonly", width=12).grid(row=1, column=2, padx=4)

        ttk.Label(steps, text="Categorical missing:").grid(row=1, column=3, sticky="e")
        ttk.Combobox(steps, textvariable=self.cat_missing_strategy, values=["mode", "constant", "drop_rows"], state="readonly", width=12).grid(row=1, column=4, padx=4)

        ttk.Label(steps, text="Constant value:").grid(row=1, column=5, sticky="e")
        ttk.Entry(steps, textvariable=self.cat_constant_value, width=12).grid(row=1, column=6, padx=4)

        ttk.Label(steps, text="Outliers:").grid(row=3, column=1, sticky="e")
        ttk.Combobox(steps, textvariable=self.outlier_strategy, values=["cap", "remove_rows", "skip"], state="readonly", width=12).grid(row=3, column=2, padx=4)

        ttk.Label(steps, text="Encoding:").grid(row=4, column=1, sticky="e")
        ttk.Combobox(steps, textvariable=self.encoding_strategy, values=["one_hot", "label", "skip"], state="readonly", width=12).grid(row=4, column=2, padx=4)

        ttk.Label(steps, text="Scaling:").grid(row=5, column=1, sticky="e")
        ttk.Combobox(steps, textvariable=self.scaling_strategy, values=["standard", "minmax", "skip"], state="readonly", width=12).grid(row=5, column=2, padx=4)

        manipulation = ttk.LabelFrame(main, text="4) Data Manipulation", padding=10)
        manipulation.pack(fill="x", pady=6)

        ttk.Checkbutton(manipulation, text="Enable manipulation", variable=self.manipulate_var).grid(row=0, column=0, sticky="w")

        ttk.Label(manipulation, text="Drop columns (comma-separated):").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(manipulation, textvariable=self.drop_columns_value, width=45).grid(row=1, column=1, sticky="w", padx=6, pady=(6, 0))

        ttk.Label(manipulation, text="Filter query (pandas query):").grid(row=2, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(manipulation, textvariable=self.filter_query_value, width=45).grid(row=2, column=1, sticky="w", padx=6, pady=(6, 0))

        ttk.Label(manipulation, text="Sort by column:").grid(row=3, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(manipulation, textvariable=self.sort_column_value, width=25).grid(row=3, column=1, sticky="w", padx=6, pady=(6, 0))
        ttk.Combobox(manipulation, textvariable=self.sort_order_value, values=["asc", "desc"], state="readonly", width=8).grid(row=3, column=1, sticky="e", padx=6, pady=(6, 0))

        ttk.Label(manipulation, text="Sample rows (number):").grid(row=4, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(manipulation, textvariable=self.sample_rows_value, width=12).grid(row=4, column=1, sticky="w", padx=6, pady=(6, 0))

        run_frame = ttk.Frame(main)
        run_frame.pack(fill="x", pady=8)
        ttk.Button(run_frame, text="Run Pipeline", command=self.run_pipeline).pack(side="left", padx=2)
        ttk.Button(run_frame, text="Export Report", command=self.export_current_report).pack(side="left", padx=2)
        ttk.Button(run_frame, text="Clear Logs", command=self.clear_logs).pack(side="left", padx=2)

        result_frame = ttk.LabelFrame(main, text="5) Logs & Analysis", padding=8)
        result_frame.pack(fill="both", expand=True, pady=6)

        self.text = tk.Text(result_frame, wrap="word", font=("Consolas", 10))
        self.text.pack(fill="both", expand=True)

    def browse_csv(self):
        path = filedialog.askopenfilename(
            title="Select CSV File",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if path:
            self.csv_path.set(path)
            self.show_preview(path)

    def show_preview(self, csv_path: str):
        try:
            df = pd.read_csv(csv_path)
            preview = f"\n=== Dataset Preview ==="
            preview += f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns"
            preview += f"\n\nColumn Types:\n{df.dtypes.to_string()}"
            preview += f"\n\nMissing Values:\n{df.isna().sum().to_string()}"
            preview += f"\n\nFirst 3 rows:\n{df.head(3).to_string()}"
            messagebox.showinfo("Data Preview", preview)
        except Exception as exc:
            messagebox.showerror("Preview Error", f"Could not load CSV: {exc}")

    def export_report(self, text_content: str):
        try:
            report_path = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
                initialfile="analysis_report.txt",
            )
            if report_path:
                with open(report_path, "w") as f:
                    f.write(text_content)
                messagebox.showinfo("Success", f"Report exported to:\n{report_path}")
        except Exception as exc:
            messagebox.showerror("Export Error", f"Failed to save report: {exc}")

    def log(self, msg: str):
        self.text.insert("end", msg + "\n")
        self.text.see("end")
        self.root.update_idletasks()

    def clear_logs(self):
        self.text.delete("1.0", "end")

    def export_current_report(self):
        content = self.text.get("1.0", "end")
        if content.strip():
            self.export_report(content)
        else:
            messagebox.showwarning("Empty Logs", "No logs to export. Run pipeline first.")

    def run_pipeline(self):
        self.text.delete("1.0", "end")

        csv_path = self.csv_path.get().strip()
        if not csv_path:
            messagebox.showerror("Missing File", "Please upload/select a CSV file first.")
            return
        if not os.path.isfile(csv_path):
            messagebox.showerror("Invalid File", "Selected CSV file does not exist.")
            return

        try:
            self.log("Loading CSV...")
            df = pd.read_csv(csv_path)
            initial_shape = df.shape
            self.log(f"Loaded dataset: {initial_shape[0]} rows x {initial_shape[1]} columns")

            if self.remove_duplicates_var.get():
                df, removed = remove_duplicates(df)
                self.log(f"Removed duplicates: {removed} | Shape now: {df.shape[0]} x {df.shape[1]}")

            if self.missing_var.get():
                df = fill_missing_numeric(df, self.num_missing_strategy.get())
                df = fill_missing_categorical(df, self.cat_missing_strategy.get(), self.cat_constant_value.get())
                self.log(f"Missing values handled | Shape: {df.shape[0]} x {df.shape[1]}")

            if self.datetime_var.get():
                df, converted = try_datetime_conversion(df)
                self.log(f"Datetime converted: {converted if converted else 'none'} | Shape: {df.shape[0]} x {df.shape[1]}")

            if self.outlier_var.get():
                df, outlier_msg = handle_outliers(df, self.outlier_strategy.get())
                self.log(f"Outlier handling: {outlier_msg} | Shape: {df.shape[0]} x {df.shape[1]}")

            if self.encode_var.get():
                df, msg = encode_categorical(df, self.encoding_strategy.get())
                self.log(f"Encoding: {msg}")

            if self.scale_var.get():
                df, msg = scale_numeric(df, self.scaling_strategy.get())
                self.log(f"Scaling: {msg}")

            if self.manipulate_var.get():
                drop_cols = [c.strip() for c in self.drop_columns_value.get().split(",") if c.strip()]
                if drop_cols:
                    existing_drop = [c for c in drop_cols if c in df.columns]
                    missing_drop = [c for c in drop_cols if c not in df.columns]
                    if existing_drop:
                        df = df.drop(columns=existing_drop)
                        self.log(f"Dropped columns: {existing_drop}")
                    if missing_drop:
                        self.log(f"Ignored missing columns: {missing_drop}")

                query_expr = self.filter_query_value.get().strip()
                if query_expr:
                    before = len(df)
                    df = df.query(query_expr)
                    self.log(f"Filter applied: '{query_expr}' ({before} -> {len(df)} rows)")

                sort_col = self.sort_column_value.get().strip()
                if sort_col:
                    if sort_col in df.columns:
                        ascending = self.sort_order_value.get() != "desc"
                        df = df.sort_values(by=sort_col, ascending=ascending)
                        self.log(f"Sorted by {sort_col} ({'ascending' if ascending else 'descending'})")
                    else:
                        self.log(f"Sort skipped. Column not found: {sort_col}")

                sample_rows = self.sample_rows_value.get().strip()
                if sample_rows:
                    try:
                        sample_n = int(sample_rows)
                        if sample_n > 0 and sample_n < len(df):
                            df = df.head(sample_n)
                            self.log(f"Sampled first {sample_n} rows")
                        elif sample_n >= len(df):
                            self.log("Sample rows >= dataset length. Sampling skipped.")
                        else:
                            self.log("Sample rows must be greater than 0. Sampling skipped.")
                    except ValueError:
                        self.log("Invalid sample rows value. Use a whole number.")

            self.log(f"\n=== Final Shape ===")
            self.log(f"Initial: {initial_shape[0]} x {initial_shape[1]}")
            self.log(f"Final: {df.shape[0]} x {df.shape[1]}")
            self.log(f"Rows removed: {initial_shape[0] - df.shape[0]}")
            self.log(f"Columns removed: {initial_shape[1] - df.shape[1]}")

            output_path = self.output_path.get().strip() or "preprocessed_output.csv"
            out_dir = os.path.dirname(output_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            df.to_csv(output_path, index=False)
            self.log(f"Saved preprocessed CSV: {output_path}")

            if self.viz_var.get():
                charts_dir = self.charts_dir.get().strip() or "charts"
                chart_files = create_visualizations(df, charts_dir)
                self.log("Generated charts:")
                for path in chart_files:
                    self.log(f"- {path}")

                self.log("\nAnalysis Summary:")
                self.log(analysis_text(df))

            messagebox.showinfo("Success", "Preprocessing completed successfully.")
        except Exception as exc:
            self.log("\nERROR:")
            self.log(str(exc))
            self.log(traceback.format_exc())
            messagebox.showerror("Processing Error", f"An error occurred: {exc}")


def main():
    root = tk.Tk()
    app = PreprocessGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
