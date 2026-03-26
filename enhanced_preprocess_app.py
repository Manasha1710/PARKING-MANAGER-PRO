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

# Configure color theme
COLORS = {
    "bg_main": "#f0f4f8",
    "bg_frame": "#ffffff",
    "fg_text": "#2c3e50",
    "fg_light": "#7f8c8d",
    "accent_blue": "#3498db",
    "accent_green": "#2ecc71",
    "accent_red": "#e74c3c",
    "accent_orange": "#f39c12",
    "accent_purple": "#9b59b6",
    "border": "#bdc3c7",
}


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
    sns.set_theme(style="whitegrid", palette="husl")

    # Distribution plots
    for col in numeric_cols[:4]:
        plt.figure(figsize=(8, 4.5))
        sns.histplot(df[col].dropna(), kde=True, bins=30, color=COLORS["accent_blue"])
        plt.title(f"Distribution: {col}", fontsize=12, fontweight="bold")
        plt.tight_layout()
        out_file = os.path.join(charts_dir, f"dist_{col}.png")
        plt.savefig(out_file, dpi=150, facecolor="white")
        plt.close()
        created_files.append(out_file)

    # Correlation heatmap
    if numeric_cols:
        plt.figure(figsize=(10, 6))
        corr = df[numeric_cols].corr(numeric_only=True)
        sns.heatmap(corr, annot=True, cmap="RdYlGn", linewidths=0.5, fmt=".2f", cbar_kws={"label": "Correlation"})
        plt.title("Correlation Heatmap", fontsize=12, fontweight="bold")
        plt.tight_layout()
        out_file = os.path.join(charts_dir, "correlation_heatmap.png")
        plt.savefig(out_file, dpi=150, facecolor="white")
        plt.close()
        created_files.append(out_file)

    # Feature variance
    if len(numeric_cols) >= 2:
        plt.figure(figsize=(8, 5))
        variance_data = df[numeric_cols].var().sort_values(ascending=False)
        variance_data.plot(kind="barh", color=COLORS["accent_orange"])
        plt.title("Feature Variance (Importance)", fontsize=12, fontweight="bold")
        plt.xlabel("Variance")
        plt.tight_layout()
        out_file = os.path.join(charts_dir, "feature_variance.png")
        plt.savefig(out_file, dpi=150, facecolor="white")
        plt.close()
        created_files.append(out_file)

    # Scatter plot
    if len(numeric_cols) >= 2:
        x_col, y_col = numeric_cols[0], numeric_cols[1]
        plt.figure(figsize=(7, 5))
        sns.scatterplot(data=df, x=x_col, y=y_col, alpha=0.7, color=COLORS["accent_purple"], s=50)
        plt.title(f"Scatter: {x_col} vs {y_col}", fontsize=12, fontweight="bold")
        plt.tight_layout()
        out_file = os.path.join(charts_dir, f"scatter_{x_col}_vs_{y_col}.png")
        plt.savefig(out_file, dpi=150, facecolor="white")
        plt.close()
        created_files.append(out_file)

    # Category bar charts
    for col in categorical_cols[:3]:
        plt.figure(figsize=(9, 5))
        counts = df[col].astype(str).value_counts().head(10)
        counts.plot(kind="bar", color=COLORS["accent_green"])
        plt.title(f"Top Categories: {col}", fontsize=12, fontweight="bold")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        out_file = os.path.join(charts_dir, f"category_{col}.png")
        plt.savefig(out_file, dpi=150, facecolor="white")
        plt.close()
        created_files.append(out_file)

    return created_files


def analysis_text(df: pd.DataFrame) -> str:
    lines = []
    lines.append("=" * 60)
    lines.append("DATASET ANALYSIS REPORT")
    lines.append("=" * 60)
    lines.append(f"Rows: {df.shape[0]}")
    lines.append(f"Columns: {df.shape[1]}")
    lines.append(f"Total missing values: {int(df.isna().sum().sum())}")
    
    numeric_cols, categorical_cols = split_column_types(df)
    if numeric_cols:
        lines.append("\n" + "=" * 60)
        lines.append("NUMERIC SUMMARY (mean/std/min/max)")
        lines.append("=" * 60)
        stats = df[numeric_cols].describe().loc[["mean", "std", "min", "max"]]
        lines.append(stats.to_string())
        
        lines.append("\n" + "=" * 60)
        lines.append("CORRELATIONS")
        lines.append("=" * 60)
        corr = df[numeric_cols].corr(numeric_only=True)
        strong_corr = []
        for i, col_a in enumerate(corr.columns):
            for col_b in corr.columns[i + 1 :]:
                val = corr.loc[col_a, col_b]
                if pd.notna(val) and abs(val) >= 0.7:
                    strong_corr.append(f"{col_a} vs {col_b}: {val:.3f}")
        if strong_corr:
            lines.extend(strong_corr)
        else:
            lines.append("No strong correlations found (|r| >= 0.7)")

    if categorical_cols:
        lines.append("\n" + "=" * 60)
        lines.append("TOP CATEGORIES")
        lines.append("=" * 60)
        for col in categorical_cols[:5]:
            counts = df[col].value_counts(dropna=False).head(3)
            lines.append(f"\n{col}:")
            lines.append(counts.to_string())

    lines.append("\n" + "=" * 60)
    return "\n".join(lines)


class EnhancedPreprocessApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Enhanced Data Preprocessing Suite")
        self.root.geometry("1200x800")
        self.root.configure(bg=COLORS["bg_main"])

        self.setup_styles()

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

    def setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        
        style.configure("TFrame", background=COLORS["bg_main"])
        style.configure("TLabel", background=COLORS["bg_main"], foreground=COLORS["fg_text"], font=("Segoe UI", 10))
        style.configure("Title.TLabel", background=COLORS["bg_main"], foreground=COLORS["accent_blue"], font=("Segoe UI", 16, "bold"))
        style.configure("Section.TLabel", background=COLORS["bg_frame"], foreground=COLORS["accent_purple"], font=("Segoe UI", 11, "bold"))
        style.configure("TButton", font=("Segoe UI", 10))
        style.map("TButton", background=[("active", COLORS["accent_blue"])])
        
        style.configure("Custom.TLabelframe", background=COLORS["bg_frame"], foreground=COLORS["fg_text"], font=("Segoe UI", 10, "bold"), borderwidth=2, relief="ridge")
        style.configure("Custom.TLabelframe.Label", background=COLORS["bg_frame"], foreground=COLORS["accent_purple"])

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=15)
        main.pack(fill="both", expand=True)

        # Title
        title = ttk.Label(main, text="🎨 Enhanced Data Preprocessing Suite", style="Title.TLabel")
        title.pack(anchor="w", pady=(0, 15))

        # Create scrollable frame
        canvas = tk.Canvas(main, bg=COLORS["bg_main"], highlightthickness=0)
        scrollbar = ttk.Scrollbar(main, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas, padding=10)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        # File Upload Section
        file_frame = ttk.LabelFrame(scrollable_frame, text="📁 Step 1: Upload Dataset (CSV or Excel)", style="Custom.TLabelframe", padding=12)
        file_frame.pack(fill="x", pady=8)

        ttk.Entry(file_frame, textvariable=self.csv_path, width=80).grid(row=0, column=0, padx=(0, 8), pady=6, sticky="ew")
        ttk.Button(file_frame, text="📂 Browse CSV/Excel", command=self.browse_csv).grid(row=0, column=1, padx=2, pady=6)

        file_frame.columnconfigure(0, weight=1)

        # Preprocessing Section
        preprocess_frame = ttk.LabelFrame(scrollable_frame, text="⚙️ Step 2: Preprocessing Options", style="Custom.TLabelframe", padding=12)
        preprocess_frame.pack(fill="x", pady=8)

        row = 0
        ttk.Checkbutton(preprocess_frame, text="✓ Remove duplicates", variable=self.remove_duplicates_var).grid(row=row, column=0, sticky="w", pady=4)
        row += 1
        
        ttk.Checkbutton(preprocess_frame, text="✓ Handle missing values", variable=self.missing_var).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Label(preprocess_frame, text="Numeric:").grid(row=row, column=1, sticky="e", padx=8)
        ttk.Combobox(preprocess_frame, textvariable=self.num_missing_strategy, values=["mean", "median", "drop_rows"], state="readonly", width=12).grid(row=row, column=2, padx=4)
        ttk.Label(preprocess_frame, text="Categorical:").grid(row=row, column=3, sticky="e", padx=8)
        ttk.Combobox(preprocess_frame, textvariable=self.cat_missing_strategy, values=["mode", "constant", "drop_rows"], state="readonly", width=12).grid(row=row, column=4, padx=4)
        row += 1

        ttk.Checkbutton(preprocess_frame, text="✓ Convert datetime columns", variable=self.datetime_var).grid(row=row, column=0, sticky="w", pady=4)
        row += 1

        ttk.Checkbutton(preprocess_frame, text="✓ Handle outliers", variable=self.outlier_var).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Label(preprocess_frame, text="Strategy:").grid(row=row, column=1, sticky="e", padx=8)
        ttk.Combobox(preprocess_frame, textvariable=self.outlier_strategy, values=["cap", "remove_rows", "skip"], state="readonly", width=12).grid(row=row, column=2, padx=4)
        row += 1

        ttk.Checkbutton(preprocess_frame, text="✓ Encode categorical", variable=self.encode_var).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Label(preprocess_frame, text="Strategy:").grid(row=row, column=1, sticky="e", padx=8)
        ttk.Combobox(preprocess_frame, textvariable=self.encoding_strategy, values=["one_hot", "label", "skip"], state="readonly", width=12).grid(row=row, column=2, padx=4)
        row += 1

        ttk.Checkbutton(preprocess_frame, text="✓ Scale numeric features", variable=self.scale_var).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Label(preprocess_frame, text="Strategy:").grid(row=row, column=1, sticky="e", padx=8)
        ttk.Combobox(preprocess_frame, textvariable=self.scaling_strategy, values=["standard", "minmax", "skip"], state="readonly", width=12).grid(row=row, column=2, padx=4)
        row += 1

        # Manipulation Section
        manipulation_frame = ttk.LabelFrame(scrollable_frame, text="🔧 Step 3: Data Manipulation", style="Custom.TLabelframe", padding=12)
        manipulation_frame.pack(fill="x", pady=8)

        ttk.Checkbutton(manipulation_frame, text="✓ Enable manipulation", variable=self.manipulate_var).grid(row=0, column=0, sticky="w", pady=4)
        
        ttk.Label(manipulation_frame, text="Drop columns:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(manipulation_frame, textvariable=self.drop_columns_value, width=50).grid(row=1, column=1, sticky="ew", padx=8, pady=4)
        
        ttk.Label(manipulation_frame, text="Filter (pandas query):").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(manipulation_frame, textvariable=self.filter_query_value, width=50).grid(row=2, column=1, sticky="ew", padx=8, pady=4)
        
        ttk.Label(manipulation_frame, text="Sort by:").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Entry(manipulation_frame, textvariable=self.sort_column_value, width=30).grid(row=3, column=1, sticky="w", padx=8, pady=4)
        ttk.Combobox(manipulation_frame, textvariable=self.sort_order_value, values=["asc", "desc"], state="readonly", width=10).grid(row=3, column=1, sticky="e", padx=8, pady=4)
        
        ttk.Label(manipulation_frame, text="Sample rows:").grid(row=4, column=0, sticky="w", pady=4)
        ttk.Entry(manipulation_frame, textvariable=self.sample_rows_value, width=15).grid(row=4, column=1, sticky="w", padx=8, pady=4)

        manipulation_frame.columnconfigure(1, weight=1)

        # Visualization & Output Section
        viz_frame = ttk.LabelFrame(scrollable_frame, text="📊 Step 4: Visualization & Output", style="Custom.TLabelframe", padding=12)
        viz_frame.pack(fill="x", pady=8)

        ttk.Checkbutton(viz_frame, text="✓ Generate charts & analysis", variable=self.viz_var).grid(row=0, column=0, sticky="w", pady=4)
        
        ttk.Label(viz_frame, text="Output CSV:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(viz_frame, textvariable=self.output_path, width=50).grid(row=1, column=1, sticky="ew", padx=8, pady=4)
        
        ttk.Label(viz_frame, text="Charts folder:").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(viz_frame, textvariable=self.charts_dir, width=50).grid(row=2, column=1, sticky="ew", padx=8, pady=4)

        viz_frame.columnconfigure(1, weight=1)

        # Canvas and scrollbar packing
        canvas.pack(side="left", fill="both", expand=True, padx=10)
        scrollbar.pack(side="right", fill="y")

        # Action Buttons
        button_frame = ttk.Frame(main)
        button_frame.pack(fill="x", pady=12)

        ttk.Button(button_frame, text="▶️ Run Pipeline", command=self.run_pipeline).pack(side="left", padx=4)
        ttk.Button(button_frame, text="💾 Export Report", command=self.export_current_report).pack(side="left", padx=4)
        ttk.Button(button_frame, text="🗑️ Clear Logs", command=self.clear_logs).pack(side="left", padx=4)

        # Output Area
        result_frame = ttk.LabelFrame(main, text="📋 Pipeline Logs & Analysis", style="Custom.TLabelframe", padding=8)
        result_frame.pack(fill="both", expand=True, pady=8)

        self.text = tk.Text(result_frame, wrap="word", font=("Consolas", 9), bg=COLORS["bg_frame"], fg=COLORS["fg_text"], height=12)
        scrollbar_text = ttk.Scrollbar(result_frame, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=scrollbar_text.set)
        self.text.pack(side="left", fill="both", expand=True)
        scrollbar_text.pack(side="right", fill="y")

    def browse_csv(self):
        path = filedialog.askopenfilename(
            title="Select CSV or Excel File",
            filetypes=[("CSV files", "*.csv"), ("Excel files", "*.xlsx *.xls"), ("All files", "*.*")],
        )
        if path:
            self.csv_path.set(path)
            self.show_preview(path)

    def show_preview(self, file_path: str):
        try:
            if file_path.endswith((".xlsx", ".xls")):
                df = pd.read_excel(file_path)
            else:
                df = pd.read_csv(file_path)

            preview = f"\n{'='*60}\nDATASET PREVIEW\n{'='*60}\n"
            preview += f"Shape: {df.shape[0]} rows × {df.shape[1]} columns\n\n"
            preview += f"Column Types:\n{df.dtypes.to_string()}\n\n"
            preview += f"Missing Values:\n{df.isna().sum().to_string()}\n\n"
            preview += f"First 3 rows:\n{df.head(3).to_string()}"
            messagebox.showinfo("Data Preview", preview)
        except Exception as exc:
            messagebox.showerror("Preview Error", f"Could not load file: {exc}")

    def log(self, msg: str):
        self.text.insert("end", msg + "\n")
        self.text.see("end")
        self.root.update_idletasks()

    def clear_logs(self):
        self.text.delete("1.0", "end")

    def export_current_report(self):
        content = self.text.get("1.0", "end")
        if content.strip():
            try:
                report_path = filedialog.asksaveasfilename(
                    defaultextension=".txt",
                    filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
                    initialfile="analysis_report.txt",
                )
                if report_path:
                    with open(report_path, "w") as f:
                        f.write(content)
                    messagebox.showinfo("Success", f"Report exported to:\n{report_path}")
            except Exception as exc:
                messagebox.showerror("Export Error", f"Failed to save report: {exc}")
        else:
            messagebox.showwarning("Empty Logs", "No logs to export. Run pipeline first.")

    def run_pipeline(self):
        self.text.delete("1.0", "end")

        csv_path = self.csv_path.get().strip()
        if not csv_path:
            messagebox.showerror("Missing File", "Please upload/select a file first.")
            return
        if not os.path.isfile(csv_path):
            messagebox.showerror("Invalid File", "Selected file does not exist.")
            return

        try:
            self.log("🔄 Loading dataset...")
            if csv_path.endswith((".xlsx", ".xls")):
                df = pd.read_excel(csv_path)
                self.log(f"✓ Loaded Excel file")
            else:
                df = pd.read_csv(csv_path)
                self.log(f"✓ Loaded CSV file")

            initial_shape = df.shape
            self.log(f"📊 Initial shape: {initial_shape[0]} rows × {initial_shape[1]} columns\n")

            if self.remove_duplicates_var.get():
                df, removed = remove_duplicates(df)
                self.log(f"✓ Removed {removed} duplicates | Shape: {df.shape[0]} × {df.shape[1]}")

            if self.missing_var.get():
                df = fill_missing_numeric(df, self.num_missing_strategy.get())
                df = fill_missing_categorical(df, self.cat_missing_strategy.get(), self.cat_constant_value.get())
                self.log(f"✓ Missing values handled | Shape: {df.shape[0]} × {df.shape[1]}")

            if self.datetime_var.get():
                df, converted = try_datetime_conversion(df)
                self.log(f"✓ Datetime converted: {len(converted)} columns | Shape: {df.shape[0]} × {df.shape[1]}")

            if self.outlier_var.get():
                df, outlier_msg = handle_outliers(df, self.outlier_strategy.get())
                self.log(f"✓ Outlier handling: {outlier_msg} | Shape: {df.shape[0]} × {df.shape[1]}")

            if self.encode_var.get():
                df, msg = encode_categorical(df, self.encoding_strategy.get())
                self.log(f"✓ Encoding: {msg} | Shape: {df.shape[0]} × {df.shape[1]}")

            if self.scale_var.get():
                df, msg = scale_numeric(df, self.scaling_strategy.get())
                self.log(f"✓ Scaling: {msg} | Shape: {df.shape[0]} × {df.shape[1]}")

            if self.manipulate_var.get():
                drop_cols = [c.strip() for c in self.drop_columns_value.get().split(",") if c.strip()]
                if drop_cols:
                    existing = [c for c in drop_cols if c in df.columns]
                    missing = [c for c in drop_cols if c not in df.columns]
                    if existing:
                        df = df.drop(columns=existing)
                        self.log(f"✓ Dropped columns: {existing}")
                    if missing:
                        self.log(f"⚠️ Ignored missing: {missing}")

                query_expr = self.filter_query_value.get().strip()
                if query_expr:
                    before = len(df)
                    df = df.query(query_expr)
                    self.log(f"✓ Filtered: {before} → {len(df)} rows")

                sort_col = self.sort_column_value.get().strip()
                if sort_col and sort_col in df.columns:
                    asc = self.sort_order_value.get() != "desc"
                    df = df.sort_values(by=sort_col, ascending=asc)
                    self.log(f"✓ Sorted by {sort_col} ({'↑' if asc else '↓'})")

                sample_rows = self.sample_rows_value.get().strip()
                if sample_rows:
                    try:
                        sample_n = int(sample_rows)
                        if 0 < sample_n < len(df):
                            df = df.head(sample_n)
                            self.log(f"✓ Sampled first {sample_n} rows")
                    except ValueError:
                        self.log(f"⚠️ Invalid sample rows value")

            self.log(f"\n{'='*60}")
            self.log(f"📈 SHAPE SUMMARY")
            self.log(f"{'='*60}")
            self.log(f"Initial: {initial_shape[0]} × {initial_shape[1]}")
            self.log(f"Final:   {df.shape[0]} × {df.shape[1]}")
            self.log(f"Rows removed: {initial_shape[0] - df.shape[0]}")
            self.log(f"Columns removed: {initial_shape[1] - df.shape[1]}\n")

            output_path = self.output_path.get().strip() or "preprocessed_output.csv"
            out_dir = os.path.dirname(output_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            df.to_csv(output_path, index=False)
            self.log(f"✓ Saved to: {output_path}")

            if self.viz_var.get():
                charts_dir = self.charts_dir.get().strip() or "charts"
                self.log(f"\n🎨 Generating visualizations...")
                chart_files = create_visualizations(df, charts_dir)
                self.log(f"✓ Created {len(chart_files)} charts:")
                for path in chart_files:
                    self.log(f"  - {path}")

                self.log(analysis_text(df))

            messagebox.showinfo("✅ Success", "Pipeline completed successfully!")
        except Exception as exc:
            self.log(f"\n❌ ERROR: {exc}")
            self.log(traceback.format_exc())
            messagebox.showerror("Processing Error", f"An error occurred:\n{exc}")


def main():
    root = tk.Tk()
    app = EnhancedPreprocessApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
