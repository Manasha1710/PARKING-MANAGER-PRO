import os
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import List, Tuple
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

# Parking Manager Color Theme
COLORS = {
    "bg_main": "#ecf0f1",
    "bg_frame": "#ffffff",
    "fg_text": "#1a1a1a",
    "fg_light": "#7f8c8d",
    "accent_primary": "#e74c3c",      # Red (parking sign)
    "accent_secondary": "#3498db",     # Blue
    "accent_success": "#27ae60",        # Green (available)
    "accent_warning": "#f39c12",        # Orange (limited)
    "accent_info": "#9b59b6",           # Purple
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


def create_parking_visualizations(df: pd.DataFrame, charts_dir: str) -> List[str]:
    os.makedirs(charts_dir, exist_ok=True)
    numeric_cols, categorical_cols = split_column_types(df)
    created_files: List[str] = []
    sns.set_theme(style="whitegrid", palette="Set2")

    # Distribution plots
    for col in numeric_cols[:4]:
        plt.figure(figsize=(9, 5))
        sns.histplot(df[col].dropna(), kde=True, bins=30, color=COLORS["accent_primary"])
        plt.title(f"Distribution: {col}", fontsize=13, fontweight="bold", color=COLORS["accent_primary"])
        plt.xlabel(col, fontweight="bold")
        plt.tight_layout()
        out_file = os.path.join(charts_dir, f"01_dist_{col}.png")
        plt.savefig(out_file, dpi=150, facecolor="white")
        plt.close()
        created_files.append(out_file)

    # Correlation heatmap
    if numeric_cols:
        plt.figure(figsize=(11, 7))
        corr = df[numeric_cols].corr(numeric_only=True)
        sns.heatmap(corr, annot=True, cmap="RdYlGn_r", center=0, linewidths=1, fmt=".2f",
                    cbar_kws={"label": "Correlation"}, square=True)
        plt.title("Correlation Matrix - Parking Metrics", fontsize=13, fontweight="bold", color=COLORS["accent_primary"])
        plt.tight_layout()
        out_file = os.path.join(charts_dir, "02_correlation_heatmap.png")
        plt.savefig(out_file, dpi=150, facecolor="white")
        plt.close()
        created_files.append(out_file)

    # Feature variance/importance
    if len(numeric_cols) >= 2:
        plt.figure(figsize=(9, 5))
        variance_data = df[numeric_cols].var().sort_values(ascending=True)
        variance_data.plot(kind="barh", color=COLORS["accent_secondary"])
        plt.title("Feature Variance (Data Variability)", fontsize=13, fontweight="bold", color=COLORS["accent_primary"])
        plt.xlabel("Variance", fontweight="bold")
        plt.tight_layout()
        out_file = os.path.join(charts_dir, "03_feature_variance.png")
        plt.savefig(out_file, dpi=150, facecolor="white")
        plt.close()
        created_files.append(out_file)

    # Scatter plot
    if len(numeric_cols) >= 2:
        x_col, y_col = numeric_cols[0], numeric_cols[1]
        plt.figure(figsize=(9, 6))
        plt.scatter(df[x_col], df[y_col], alpha=0.6, s=60, color=COLORS["accent_info"])
        plt.title(f"Relationship: {x_col} vs {y_col}", fontsize=13, fontweight="bold", color=COLORS["accent_primary"])
        plt.xlabel(x_col, fontweight="bold")
        plt.ylabel(y_col, fontweight="bold")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        out_file = os.path.join(charts_dir, f"04_scatter_{x_col}_vs_{y_col}.png")
        plt.savefig(out_file, dpi=150, facecolor="white")
        plt.close()
        created_files.append(out_file)

    # Category bar charts
    for col in categorical_cols[:4]:
        plt.figure(figsize=(10, 5))
        counts = df[col].astype(str).value_counts().head(12)
        counts.plot(kind="bar", color=COLORS["accent_success"])
        plt.title(f"Category Breakdown: {col}", fontsize=13, fontweight="bold", color=COLORS["accent_primary"])
        plt.xlabel(col, fontweight="bold")
        plt.ylabel("Count", fontweight="bold")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        out_file = os.path.join(charts_dir, f"05_category_{col}.png")
        plt.savefig(out_file, dpi=150, facecolor="white")
        plt.close()
        created_files.append(out_file)

    return created_files


def parking_analysis_text(df: pd.DataFrame) -> str:
    lines = []
    lines.append("\n" + "=" * 70)
    lines.append("🅿️ PARKING MANAGEMENT - DATA ANALYSIS REPORT")
    lines.append("=" * 70)
    lines.append(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 70)

    lines.append(f"\n📊 DATASET OVERVIEW")
    lines.append(f"  • Total Records: {df.shape[0]:,}")
    lines.append(f"  • Total Fields: {df.shape[1]}")
    lines.append(f"  • Missing Values: {int(df.isna().sum().sum())}")

    numeric_cols, categorical_cols = split_column_types(df)

    if numeric_cols:
        lines.append(f"\n📈 NUMERIC METRICS (Parking Data)")
        lines.append("-" * 70)
        stats = df[numeric_cols].describe().loc[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
        for col in numeric_cols:
            lines.append(f"\n  {col.upper()}:")
            for stat in ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]:
                val = stats.loc[stat, col]
                lines.append(f"    {stat.capitalize():8} : {val:>12,.2f}")

        lines.append(f"\n🔗 PARKING METRIC CORRELATIONS (|r| >= 0.7)")
        lines.append("-" * 70)
        corr = df[numeric_cols].corr(numeric_only=True)
        strong_pairs = []
        for i, col_a in enumerate(corr.columns):
            for col_b in corr.columns[i + 1 :]:
                val = corr.loc[col_a, col_b]
                if pd.notna(val) and abs(val) >= 0.7:
                    strong_pairs.append((col_a, col_b, val))
        if strong_pairs:
            for col_a, col_b, val in sorted(strong_pairs, key=lambda x: abs(x[2]), reverse=True):
                lines.append(f"  {col_a} ↔ {col_b}: {val:+.3f}")
        else:
            lines.append("  No strong correlations detected")

    if categorical_cols:
        lines.append(f"\n🏷️ CATEGORICAL BREAKDOWN (Parking Categories)")
        lines.append("-" * 70)
        for col in categorical_cols[:6]:
            lines.append(f"\n  {col.upper()}:")
            counts = df[col].value_counts(dropna=False).head(5)
            for cat, count in counts.items():
                pct = (count / len(df)) * 100
                lines.append(f"    • {cat}: {count:>6,} ({pct:5.1f}%)")

    lines.append("\n" + "=" * 70)
    lines.append("🎯 RECOMMENDATIONS:")
    lines.append("-" * 70)
    if len(df) > 1000:
        lines.append(f"  ✓ Large dataset ({len(df):,} records) - Consider sampling for faster analysis")
    if df.isna().sum().sum() > 0:
        lines.append(f"  ✓ {int(df.isna().sum().sum())} missing values detected - Review data quality")
    lines.append("  ✓ Use visualizations for trend identification")
    lines.append("  ✓ Monitor peak occupancy periods")
    lines.append("=" * 70 + "\n")

    return "\n".join(lines)


class ParkingManagerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("🅿️ Parking Manager - Data Analysis Suite")
        self.root.geometry("1300x850")
        self.root.configure(bg=COLORS["bg_main"])

        self.setup_styles()

        self.csv_path = tk.StringVar()
        self.output_path = tk.StringVar(value="parking_processed.csv")
        self.charts_dir = tk.StringVar(value="parking_charts")

        self.remove_duplicates_var = tk.BooleanVar(value=True)
        self.missing_var = tk.BooleanVar(value=True)
        self.datetime_var = tk.BooleanVar(value=True)
        self.outlier_var = tk.BooleanVar(value=True)
        self.encode_var = tk.BooleanVar(value=True)
        self.scale_var = tk.BooleanVar(value=False)
        self.viz_var = tk.BooleanVar(value=True)
        self.manipulate_var = tk.BooleanVar(value=True)

        self.num_missing_strategy = tk.StringVar(value="median")
        self.cat_missing_strategy = tk.StringVar(value="mode")
        self.outlier_strategy = tk.StringVar(value="cap")
        self.encoding_strategy = tk.StringVar(value="label")
        self.drop_columns_value = tk.StringVar(value="")
        self.filter_query_value = tk.StringVar(value="")

        self._build_ui()

    def setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        
        style.configure("TFrame", background=COLORS["bg_main"])
        style.configure("TLabel", background=COLORS["bg_main"], foreground=COLORS["fg_text"], font=("Segoe UI", 10))
        style.configure("Title.TLabel", background=COLORS["bg_main"], foreground=COLORS["accent_primary"], 
                       font=("Segoe UI", 18, "bold"))
        style.configure("Section.TLabel", background=COLORS["bg_frame"], foreground=COLORS["accent_primary"], 
                       font=("Segoe UI", 11, "bold"))
        style.configure("TButton", font=("Segoe UI", 10, "bold"))
        
        style.configure("Custom.TLabelframe", background=COLORS["bg_frame"], foreground=COLORS["fg_text"], 
                       font=("Segoe UI", 10, "bold"), borderwidth=2, relief="ridge")
        style.configure("Custom.TLabelframe.Label", background=COLORS["bg_frame"], foreground=COLORS["accent_primary"])

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=15)
        main.pack(fill="both", expand=True)

        # Title with parking emoji
        title = ttk.Label(main, text="🅿️ Parking Manager - Full Data Processing Suite", style="Title.TLabel")
        title.pack(anchor="w", pady=(0, 15))

        # Create scrollable area
        canvas = tk.Canvas(main, bg=COLORS["bg_main"], highlightthickness=0)
        scrollbar = ttk.Scrollbar(main, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas, padding=10)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        # 1. FILE UPLOAD
        file_frame = ttk.LabelFrame(scrollable_frame, text="📁 STEP 1: Upload Parking Dataset", 
                                   style="Custom.TLabelframe", padding=12)
        file_frame.pack(fill="x", pady=8)

        ttk.Entry(file_frame, textvariable=self.csv_path, width=90).grid(row=0, column=0, padx=(0, 8), pady=6, sticky="ew")
        ttk.Button(file_frame, text="📂 Browse CSV/Excel", command=self.browse_csv).grid(row=0, column=1, padx=2, pady=6)
        file_frame.columnconfigure(0, weight=1)

        # 2. PREPROCESSING
        preprocess_frame = ttk.LabelFrame(scrollable_frame, text="⚙️ STEP 2: Choose Preprocessing Steps", 
                                         style="Custom.TLabelframe", padding=12)
        preprocess_frame.pack(fill="x", pady=8)

        row = 0
        ttk.Checkbutton(preprocess_frame, text="✓ Remove duplicate parking records", 
                       variable=self.remove_duplicates_var).grid(row=row, column=0, sticky="w", pady=4)
        row += 1
        
        ttk.Checkbutton(preprocess_frame, text="✓ Handle missing values", 
                       variable=self.missing_var).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Label(preprocess_frame, text="Numeric:").grid(row=row, column=1, sticky="e", padx=8)
        ttk.Combobox(preprocess_frame, textvariable=self.num_missing_strategy, 
                    values=["mean", "median", "drop_rows"], state="readonly", width=12).grid(row=row, column=2, padx=4)
        ttk.Label(preprocess_frame, text="Categorical:").grid(row=row, column=3, sticky="e", padx=8)
        ttk.Combobox(preprocess_frame, textvariable=self.cat_missing_strategy, 
                    values=["mode", "constant", "drop_rows"], state="readonly", width=12).grid(row=row, column=4, padx=4)
        row += 1

        ttk.Checkbutton(preprocess_frame, text="✓ Convert date/time columns (Entry/Exit times)", 
                       variable=self.datetime_var).grid(row=row, column=0, sticky="w", pady=4)
        row += 1

        ttk.Checkbutton(preprocess_frame, text="✓ Handle outliers (unusual parking durations)", 
                       variable=self.outlier_var).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Label(preprocess_frame, text="Strategy:").grid(row=row, column=1, sticky="e", padx=8)
        ttk.Combobox(preprocess_frame, textvariable=self.outlier_strategy, 
                    values=["cap", "remove_rows", "skip"], state="readonly", width=12).grid(row=row, column=2, padx=4)
        row += 1

        ttk.Checkbutton(preprocess_frame, text="✓ Encode categorical data (parking types, zones)", 
                       variable=self.encode_var).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Label(preprocess_frame, text="Strategy:").grid(row=row, column=1, sticky="e", padx=8)
        ttk.Combobox(preprocess_frame, textvariable=self.encoding_strategy, 
                    values=["one_hot", "label", "skip"], state="readonly", width=12).grid(row=row, column=2, padx=4)
        row += 1

        ttk.Checkbutton(preprocess_frame, text="✓ Scale numeric metrics (optional)", 
                       variable=self.scale_var).grid(row=row, column=0, sticky="w", pady=4)

        # 3. MANIPULATION
        manipulation_frame = ttk.LabelFrame(scrollable_frame, text="🔧 STEP 3: Data Manipulation", 
                                           style="Custom.TLabelframe", padding=12)
        manipulation_frame.pack(fill="x", pady=8)

        ttk.Checkbutton(manipulation_frame, text="✓ Enable data manipulation", 
                       variable=self.manipulate_var).grid(row=0, column=0, sticky="w", pady=4)
        
        ttk.Label(manipulation_frame, text="Drop columns:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(manipulation_frame, textvariable=self.drop_columns_value, width=70).grid(row=1, column=1, sticky="ew", padx=8, pady=4)
        
        ttk.Label(manipulation_frame, text="Filter records:").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(manipulation_frame, textvariable=self.filter_query_value, width=70).grid(row=2, column=1, sticky="ew", padx=8, pady=4)
        ttk.Label(manipulation_frame, text="(e.g., 'duration > 120' or 'zone == \"A\"')", 
                 font=("Segoe UI", 8), foreground=COLORS["fg_light"]).grid(row=3, column=1, sticky="w", padx=8)

        manipulation_frame.columnconfigure(1, weight=1)

        # 4. VISUALIZATION & OUTPUT
        viz_frame = ttk.LabelFrame(scrollable_frame, text="📊 STEP 4: Visualization & Analysis", 
                                  style="Custom.TLabelframe", padding=12)
        viz_frame.pack(fill="x", pady=8)

        ttk.Checkbutton(viz_frame, text="✓ Generate colorful charts & detailed analysis", 
                       variable=self.viz_var).grid(row=0, column=0, sticky="w", pady=4)
        
        ttk.Label(viz_frame, text="Output CSV file:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(viz_frame, textvariable=self.output_path, width=70).grid(row=1, column=1, sticky="ew", padx=8, pady=4)
        
        ttk.Label(viz_frame, text="Charts folder:").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(viz_frame, textvariable=self.charts_dir, width=70).grid(row=2, column=1, sticky="ew", padx=8, pady=4)

        viz_frame.columnconfigure(1, weight=1)

        # Canvas & Scrollbar
        canvas.pack(side="left", fill="both", expand=True, padx=10)
        scrollbar.pack(side="right", fill="y")

        # Action Buttons
        button_frame = ttk.Frame(main)
        button_frame.pack(fill="x", pady=12)

        ttk.Button(button_frame, text="▶️ RUN FULL PIPELINE", command=self.run_pipeline).pack(side="left", padx=4)
        ttk.Button(button_frame, text="💾 Export Report", command=self.export_report).pack(side="left", padx=4)
        ttk.Button(button_frame, text="🗑️ Clear Logs", command=self.clear_logs).pack(side="left", padx=4)

        # Output Area
        result_frame = ttk.LabelFrame(main, text="📋 Processing Logs & Analysis Results", 
                                     style="Custom.TLabelframe", padding=8)
        result_frame.pack(fill="both", expand=True, pady=8)

        self.text = tk.Text(result_frame, wrap="word", font=("Consolas", 9), 
                           bg=COLORS["bg_frame"], fg=COLORS["fg_text"], height=12)
        scrollbar_text = ttk.Scrollbar(result_frame, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=scrollbar_text.set)
        self.text.pack(side="left", fill="both", expand=True)
        scrollbar_text.pack(side="right", fill="y")

    def browse_csv(self):
        path = filedialog.askopenfilename(
            title="Select Parking Dataset (CSV or Excel)",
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

            preview = f"\n{'='*70}\n🅿️ PARKING DATASET PREVIEW\n{'='*70}\n"
            preview += f"Shape: {df.shape[0]:,} records × {df.shape[1]} fields\n\n"
            preview += f"Column Types:\n{df.dtypes.to_string()}\n\n"
            preview += f"Missing Values:\n{df.isna().sum().to_string()}\n\n"
            preview += f"First 3 Records:\n{df.head(3).to_string()}"
            messagebox.showinfo("Parking Dataset Preview", preview)
        except Exception as exc:
            messagebox.showerror("Preview Error", f"Could not load file:\n{exc}")

    def log(self, msg: str):
        self.text.insert("end", msg + "\n")
        self.text.see("end")
        self.root.update_idletasks()

    def clear_logs(self):
        self.text.delete("1.0", "end")

    def export_report(self):
        content = self.text.get("1.0", "end")
        if content.strip():
            try:
                report_path = filedialog.asksaveasfilename(
                    defaultextension=".txt",
                    filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
                    initialfile="parking_analysis_report.txt",
                )
                if report_path:
                    with open(report_path, "w") as f:
                        f.write(content)
                    messagebox.showinfo("✅ Success", f"Report exported to:\n{report_path}")
            except Exception as exc:
                messagebox.showerror("Export Error", f"Failed to save report:\n{exc}")
        else:
            messagebox.showwarning("Empty Logs", "No content to export. Run pipeline first.")

    def run_pipeline(self):
        self.clear_logs()

        csv_path = self.csv_path.get().strip()
        if not csv_path:
            messagebox.showerror("❌ Missing File", "Please upload a parking dataset first.")
            return
        if not os.path.isfile(csv_path):
            messagebox.showerror("❌ Invalid File", "Selected file does not exist.")
            return

        try:
            self.log("🔄 Loading parking dataset...")
            if csv_path.endswith((".xlsx", ".xls")):
                df = pd.read_excel(csv_path)
                self.log(f"✓ Loaded Excel file successfully")
            else:
                df = pd.read_csv(csv_path)
                self.log(f"✓ Loaded CSV file successfully")

            initial_shape = df.shape
            self.log(f"📊 Initial Records: {initial_shape[0]:,} parking entries × {initial_shape[1]} fields\n")

            if self.remove_duplicates_var.get():
                df, removed = remove_duplicates(df)
                self.log(f"✓ Removed {removed} duplicate records | Current: {df.shape[0]:,} × {df.shape[1]}")

            if self.missing_var.get():
                df = fill_missing_numeric(df, self.num_missing_strategy.get())
                df = fill_missing_categorical(df, self.cat_missing_strategy.get())
                self.log(f"✓ Missing values handled | Current: {df.shape[0]:,} × {df.shape[1]}")

            if self.datetime_var.get():
                df, converted = try_datetime_conversion(df)
                self.log(f"✓ Datetime columns converted: {len(converted)} | Current: {df.shape[0]:,} × {df.shape[1]}")

            if self.outlier_var.get():
                df, outlier_msg = handle_outliers(df, self.outlier_strategy.get())
                self.log(f"✓ Outliers handled: {outlier_msg} | Current: {df.shape[0]:,} × {df.shape[1]}")

            if self.encode_var.get():
                df, msg = encode_categorical(df, self.encoding_strategy.get())
                self.log(f"✓ Categorical encoding: {msg} | Current: {df.shape[0]:,} × {df.shape[1]}")

            if self.scale_var.get():
                df, msg = scale_numeric(df, "standard")
                self.log(f"✓ Scaling applied: {msg} | Current: {df.shape[0]:,} × {df.shape[1]}")

            if self.manipulate_var.get():
                drop_cols = [c.strip() for c in self.drop_columns_value.get().split(",") if c.strip()]
                if drop_cols:
                    existing = [c for c in drop_cols if c in df.columns]
                    if existing:
                        df = df.drop(columns=existing)
                        self.log(f"✓ Dropped columns: {existing}")

                query_expr = self.filter_query_value.get().strip()
                if query_expr:
                    before = len(df)
                    df = df.query(query_expr)
                    self.log(f"✓ Filtered records: {before:,} → {len(df):,}")

            self.log(f"\n{'='*70}")
            self.log(f"📈 DATA TRANSFORMATION SUMMARY")
            self.log(f"{'='*70}")
            self.log(f"Initial:  {initial_shape[0]:,} records × {initial_shape[1]} fields")
            self.log(f"Final:    {df.shape[0]:,} records × {df.shape[1]} fields")
            self.log(f"Records removed: {initial_shape[0] - df.shape[0]:,}")
            self.log(f"Fields removed: {initial_shape[1] - df.shape[1]}\n")

            output_path = self.output_path.get().strip() or "parking_processed.csv"
            out_dir = os.path.dirname(output_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            df.to_csv(output_path, index=False)
            self.log(f"✓ Processed data saved: {output_path}")

            if self.viz_var.get():
                charts_dir = self.charts_dir.get().strip() or "parking_charts"
                self.log(f"\n🎨 Generating visualization charts...")
                chart_files = create_parking_visualizations(df, charts_dir)
                self.log(f"✓ Created {len(chart_files)} charts in folder: {charts_dir}")
                for i, path in enumerate(chart_files, 1):
                    filename = os.path.basename(path)
                    self.log(f"  {i}. {filename}")

                self.log(parking_analysis_text(df))

            messagebox.showinfo("✅ Pipeline Complete", 
                              f"Parking dataset processing completed!\n\n"
                              f"Records: {initial_shape[0]:,} → {df.shape[0]:,}\n"
                              f"Processed file: {output_path}\n"
                              f"Charts folder: {charts_dir if self.viz_var.get() else 'N/A'}")

        except Exception as exc:
            self.log(f"\n❌ ERROR: {str(exc)}")
            self.log(f"\n{traceback.format_exc()}")
            messagebox.showerror("❌ Processing Error", f"An error occurred:\n{exc}")


def main():
    root = tk.Tk()
    app = ParkingManagerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
