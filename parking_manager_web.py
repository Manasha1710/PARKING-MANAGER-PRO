"""
Parking Manager Web Application - Flask Based
Commercial-grade web interface for parking dataset management and analysis
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from io import BytesIO
import base64

# Configuration
app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max
app.config['SECRET_KEY'] = 'parking-manager-2026'
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static', exist_ok=True)
os.makedirs('static/css', exist_ok=True)

# Color scheme for parking manager
PARKING_COLORS = {
    'primary': '#1e3a8a',      # Deep blue
    'secondary': '#dc2626',    # Red (parking sign)
    'success': '#059669',      # Green
    'warning': '#f59e0b',      # Amber
    'info': '#0ea5e9',         # Sky blue
    'light': '#f3f4f6',        # Light gray
    'dark': '#1f2937'          # Dark gray
}

sns.set_palette("husl")


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_dataset(filepath):
    """Load CSV or Excel file."""
    try:
        if filepath.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(filepath)
        else:
            df = pd.read_csv(filepath)
        return df, None
    except Exception as e:
        return None, str(e)


def split_column_types(df):
    """Separate numeric and categorical columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
    return numeric_cols, categorical_cols, datetime_cols


def preprocess_data(df, options):
    """Apply selected preprocessing steps."""
    log = []
    original_shape = df.shape
    
    try:
        # Step 1: Remove duplicates
        if options.get('remove_duplicates'):
            before = len(df)
            df = df.drop_duplicates()
            after = len(df)
            log.append(f"✓ Removed {before - after} duplicate rows")
        
        # Step 2: Fill missing numeric
        if options.get('fill_missing_numeric'):
            numeric_cols, _, _ = split_column_types(df)
            strategy = options.get('numeric_strategy', 'mean')
            for col in numeric_cols:
                if df[col].isna().any():
                    if strategy == 'mean':
                        df[col].fillna(df[col].mean(), inplace=True)
                    elif strategy == 'median':
                        df[col].fillna(df[col].median(), inplace=True)
                    else:  # zero
                        df[col].fillna(0, inplace=True)
            log.append(f"✓ Filled missing values in {len(numeric_cols)} numeric columns ({strategy})")
        
        # Step 3: Fill missing categorical
        if options.get('fill_missing_categorical'):
            _, categorical_cols, _ = split_column_types(df)
            strategy = options.get('categorical_strategy', 'mode')
            for col in categorical_cols:
                if df[col].isna().any():
                    if strategy == 'mode':
                        df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown', inplace=True)
                    else:  # constant
                        df[col].fillna('Unknown', inplace=True)
            log.append(f"✓ Filled missing values in {len(categorical_cols)} categorical columns ({strategy})")
        
        # Step 4: Handle outliers
        if options.get('handle_outliers'):
            numeric_cols, _, _ = split_column_types(df)
            outlier_strategy = options.get('outlier_strategy', 'cap')
            outliers_found = 0
            
            for col in numeric_cols:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
                outliers_found += outlier_mask.sum()
                
                if outlier_strategy == 'cap':
                    df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
                elif outlier_strategy == 'remove':
                    df = df[~outlier_mask]
            
            log.append(f"✓ Handled {outliers_found} outliers ({outlier_strategy})")
        
        # Step 5: Encode categorical
        if options.get('encode_categorical'):
            _, categorical_cols, _ = split_column_types(df)
            encoding_type = options.get('encoding_type', 'label')
            
            for col in categorical_cols:
                if encoding_type == 'label':
                    le = LabelEncoder()
                    df[col] = le.fit_transform(df[col].astype(str))
                else:  # onehot
                    df = pd.get_dummies(df, columns=[col], prefix=col)
            
            log.append(f"✓ Encoded {len(categorical_cols)} categorical columns ({encoding_type})")
        
        # Step 6: Scale numeric
        if options.get('scale_numeric'):
            numeric_cols, _, _ = split_column_types(df)
            scaling_type = options.get('scaling_type', 'minmax')
            
            if scaling_type == 'minmax':
                scaler = MinMaxScaler()
            else:  # standard
                scaler = StandardScaler()
            
            df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
            log.append(f"✓ Scaled {len(numeric_cols)} numeric columns ({scaling_type})")
        
        log.append(f"✓ Dataset shape: {original_shape[0]} × {original_shape[1]} → {df.shape[0]} × {df.shape[1]}")
        return df, log, None
        
    except Exception as e:
        return None, log, str(e)


def create_visualizations(df):
    """Create parking-themed visualizations."""
    charts = {}
    numeric_cols, categorical_cols, _ = split_column_types(df)
    
    try:
        # 1. Distribution plots for numeric columns
        if numeric_cols:
            plt.figure(figsize=(14, 5))
            for i, col in enumerate(numeric_cols[:4], 1):
                plt.subplot(1, min(4, len(numeric_cols)), i)
                plt.hist(df[col].dropna(), bins=20, color=PARKING_COLORS['secondary'], alpha=0.7, edgecolor='black')
                plt.title(f'{col} Distribution', fontsize=10, fontweight='bold')
                plt.xlabel(col)
                plt.ylabel('Frequency')
            plt.tight_layout()
            charts['distributions'] = fig_to_base64()
            plt.close()
        
        # 2. Correlation heatmap
        if len(numeric_cols) > 1:
            plt.figure(figsize=(10, 8))
            correlation = df[numeric_cols].corr()
            sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, 
                       cbar_kws={'label': 'Correlation'}, fmt='.2f', linewidths=1,
                       linecolor='white')
            plt.title('Correlation Matrix - Parking Metrics', fontsize=14, fontweight='bold', pad=20)
            plt.tight_layout()
            charts['correlation'] = fig_to_base64()
            plt.close()
        
        # 3. Category value counts
        if categorical_cols:
            plt.figure(figsize=(12, 5))
            for i, col in enumerate(categorical_cols[:2], 1):
                plt.subplot(1, min(2, len(categorical_cols)), i)
                df[col].value_counts().head(10).plot(kind='bar', color=PARKING_COLORS['primary'], edgecolor='black')
                plt.title(f'{col} Distribution', fontsize=10, fontweight='bold')
                plt.xlabel(col)
                plt.ylabel('Count')
                plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            charts['categories'] = fig_to_base64()
            plt.close()
        
        # 4. Numeric statistics summary as text visualization
        if numeric_cols:
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.axis('tight')
            ax.axis('off')
            
            stats_data = []
            for col in numeric_cols[:8]:
                stats_data.append([
                    col,
                    f"{df[col].mean():.2f}",
                    f"{df[col].median():.2f}",
                    f"{df[col].std():.2f}",
                    f"{df[col].min():.2f}",
                    f"{df[col].max():.2f}"
                ])
            
            table = ax.table(cellText=stats_data,
                           colLabels=['Column', 'Mean', 'Median', 'Std Dev', 'Min', 'Max'],
                           cellLoc='center',
                           loc='center',
                           colWidths=[0.2, 0.15, 0.15, 0.15, 0.15, 0.15])
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            table.scale(1, 2)
            
            # Color header
            for i in range(6):
                table[(0, i)].set_facecolor(PARKING_COLORS['primary'])
                table[(0, i)].set_text_props(weight='bold', color='white')
            
            # Alternate row colors
            for i in range(1, len(stats_data) + 1):
                for j in range(6):
                    if i % 2 == 0:
                        table[(i, j)].set_facecolor(PARKING_COLORS['light'])
                    else:
                        table[(i, j)].set_facecolor('white')
            
            plt.title('Statistical Summary - Parking Dataset', fontsize=14, fontweight='bold', pad=20)
            charts['statistics'] = fig_to_base64()
            plt.close()
        
        return charts, None
        
    except Exception as e:
        return {}, str(e)


def fig_to_base64():
    """Convert matplotlib figure to base64 string."""
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.read()).decode()
    buffer.close()
    return f"data:image/png;base64,{image_base64}"


def generate_analysis_report(df):
    """Generate comprehensive parking analysis report."""
    numeric_cols, categorical_cols, _ = split_column_types(df)
    
    report = []
    report.append("=" * 70)
    report.append("PARKING MANAGER - DATA ANALYSIS REPORT")
    report.append("=" * 70)
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Dataset Overview
    report.append("\n" + "─" * 70)
    report.append("DATASET OVERVIEW")
    report.append("─" * 70)
    report.append(f"Total Records: {len(df):,}")
    report.append(f"Total Features: {len(df.columns)}")
    report.append(f"Numeric Columns: {len(numeric_cols)}")
    report.append(f"Categorical Columns: {len(categorical_cols)}")
    report.append(f"Missing Values: {df.isna().sum().sum()}")
    
    # Numeric Statistics
    if numeric_cols:
        report.append("\n" + "─" * 70)
        report.append("NUMERIC COLUMNS - DETAILED STATISTICS")
        report.append("─" * 70)
        for col in numeric_cols[:10]:
            report.append(f"\n• {col}")
            report.append(f"  Mean: {df[col].mean():.4f}")
            report.append(f"  Median: {df[col].median():.4f}")
            report.append(f"  Std Dev: {df[col].std():.4f}")
            report.append(f"  Min: {df[col].min():.4f}")
            report.append(f"  Max: {df[col].max():.4f}")
            report.append(f"  Missing: {df[col].isna().sum()}")
    
    # Categorical Statistics
    if categorical_cols:
        report.append("\n" + "─" * 70)
        report.append("CATEGORICAL COLUMNS - VALUE DISTRIBUTION")
        report.append("─" * 70)
        for col in categorical_cols[:5]:
            report.append(f"\n• {col}")
            value_counts = df[col].value_counts().head(5)
            for value, count in value_counts.items():
                pct = (count / len(df)) * 100
                report.append(f"  - {value}: {count:,} ({pct:.2f}%)")
    
    # Correlation Analysis
    if len(numeric_cols) > 1:
        report.append("\n" + "─" * 70)
        report.append("CORRELATION ANALYSIS")
        report.append("─" * 70)
        correlation = df[numeric_cols].corr().unstack()
        correlation = correlation[correlation != 1.0].sort_values(ascending=False)
        report.append("\nTop Correlations:")
        for idx, (pair, corr_value) in enumerate(correlation.head(10).items(), 1):
            if not pd.isna(corr_value):
                report.append(f"  {idx}. {pair[0]} ↔ {pair[1]}: {corr_value:.4f}")
    
    # Recommendations
    report.append("\n" + "─" * 70)
    report.append("PARKING MANAGEMENT RECOMMENDATIONS")
    report.append("─" * 70)
    report.append("\n✓ Data Quality:")
    report.append(f"  - Dataset contains {len(df):,} parking records")
    report.append(f"  - Data completeness: {((1 - df.isna().sum().sum()/(len(df)*len(df.columns)))*100):.1f}%")
    report.append("\n✓ Next Steps:")
    report.append("  - Review identified correlations for operational insights")
    report.append("  - Monitor outliers in numeric metrics")
    report.append("  - Implement category-based parking strategies")
    
    report.append("\n" + "=" * 70)
    return "\n".join(report)


# Routes
@app.route('/')
def index():
    """Home page - file upload interface."""
    return render_template('index.html', colors=PARKING_COLORS)


@app.route('/upload', methods=['POST'])
def upload():
    """Handle file upload and initial processing."""
    try:
        if 'file' not in request.files:
            return jsonify({'status': 'error', 'message': 'No file provided'}), 400
        
        file = request.files['file']
        if not file or file.filename == '':
            return jsonify({'status': 'error', 'message': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'status': 'error', 'message': 'Invalid file type. Use CSV or Excel'}), 400
        
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Load dataset
        df, error = load_dataset(filepath)
        if error:
            return jsonify({'status': 'error', 'message': f'Failed to load file: {error}'}), 400
        
        # Store in session-like storage
        upload_info = {
            'filename': filename,
            'filepath': filepath,
            'rows': len(df),
            'cols': len(df.columns),
            'columns': df.columns.tolist(),
            'dtypes': df.dtypes.astype(str).to_dict(),
            'missing': df.isna().sum().to_dict(),
            'preview': df.head(5).to_html(classes='table table-sm', index=False)
        }
        
        return jsonify({
            'status': 'success',
            'message': 'File uploaded successfully',
            'upload_info': upload_info
        })
    
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Server error: {str(e)}'}), 500


@app.route('/process', methods=['POST'])
def process():
    """Process dataset with preprocessing options."""
    try:
        data = request.get_json()
        filepath = data.get('filepath')
        
        if not filepath or not os.path.exists(filepath):
            return jsonify({'status': 'error', 'message': 'Invalid file path'}), 400
        
        # Load dataset
        df, error = load_dataset(filepath)
        if error:
            return jsonify({'status': 'error', 'message': f'Failed to load file: {error}'}), 400
        
        # Extract preprocessing options
        preprocess_options = {
            'remove_duplicates': data.get('remove_duplicates', False),
            'fill_missing_numeric': data.get('fill_missing_numeric', False),
            'numeric_strategy': data.get('numeric_strategy', 'mean'),
            'fill_missing_categorical': data.get('fill_missing_categorical', False),
            'categorical_strategy': data.get('categorical_strategy', 'mode'),
            'handle_outliers': data.get('handle_outliers', False),
            'outlier_strategy': data.get('outlier_strategy', 'cap'),
            'encode_categorical': data.get('encode_categorical', False),
            'encoding_type': data.get('encoding_type', 'label'),
            'scale_numeric': data.get('scale_numeric', False),
            'scaling_type': data.get('scaling_type', 'minmax')
        }
        
        # Apply preprocessing
        df_processed, preprocess_log, error = preprocess_data(df, preprocess_options)
        if error:
            return jsonify({'status': 'error', 'message': f'Preprocessing error: {error}'}), 400
        
        # Create visualizations
        charts, viz_error = create_visualizations(df_processed)
        if viz_error:
            charts = {}
        
        # Generate analysis report
        analysis_report = generate_analysis_report(df_processed)
        
        # Save processed dataset
        output_filename = f"processed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
        df_processed.to_csv(output_path, index=False)
        
        return jsonify({
            'status': 'success',
            'message': 'Processing complete',
            'preprocess_log': preprocess_log,
            'charts': charts,
            'analysis_report': analysis_report,
            'processed_shape': f"{df_processed.shape[0]} rows × {df_processed.shape[1]} columns",
            'download_file': output_filename
        })
    
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Server error: {str(e)}'}), 500


@app.route('/download/<filename>')
def download(filename):
    """Download processed file."""
    try:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
        if not os.path.exists(filepath):
            return jsonify({'status': 'error', 'message': 'File not found'}), 404
        return send_file(filepath, as_attachment=True)
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
