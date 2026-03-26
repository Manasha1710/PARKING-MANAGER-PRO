"""
Parking Manager Pro - Commercial Web Application
Pure Python-based professional parking dataset management platform using Streamlit
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from datetime import datetime
from io import StringIO
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Parking Manager Pro - Professional Platform",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "Parking Manager Pro v1.0 - Enterprise Parking Data Solution"
    }
)

# ============================================================================
# CUSTOM STYLING
# ============================================================================
st.markdown("""
    <style>
        :root {
            --primary: #1e3a8a;
            --secondary: #dc2626;
            --success: #059669;
            --warning: #f59e0b;
            --info: #0ea5e9;
            --light: #f3f4f6;
            --dark: #1f2937;
        }
        
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(135deg, #f3f4f6 0%, #e5e7eb 100%);
        }
        
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1e3a8a 0%, #1e40af 100%);
        }
        
        .main-header {
            text-align: center;
            padding: 2rem 0;
            background: linear-gradient(135deg, #1e3a8a 0%, #dc2626 100%);
            color: white;
            border-radius: 10px;
            margin-bottom: 2rem;
        }
        
        .metric-card {
            background: white;
            padding: 1.5rem;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            border-left: 4px solid #dc2626;
        }
        
        .section-title {
            color: #1e3a8a;
            font-size: 1.5rem;
            font-weight: bold;
            margin-top: 1.5rem;
            margin-bottom: 1rem;
            padding-bottom: 0.5rem;
            border-bottom: 2px solid #dc2626;
        }
        
        .info-box {
            background: #dbeafe;
            border-left: 4px solid #0ea5e9;
            padding: 1rem;
            border-radius: 5px;
            margin: 1rem 0;
        }
        
        .success-box {
            background: #dcfce7;
            border-left: 4px solid #059669;
            padding: 1rem;
            border-radius: 5px;
            margin: 1rem 0;
        }
        
        .warning-box {
            background: #fed7aa;
            border-left: 4px solid #f59e0b;
            padding: 1rem;
            border-radius: 5px;
            margin: 1rem 0;
        }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# SIDEBAR CONFIGURATION
# ============================================================================
st.sidebar.markdown("""
    <div style='text-align: center; padding: 1rem; color: white;'>
        <h1>🅿️ PARKING MANAGER PRO</h1>
        <p style='font-size: 0.9rem; opacity: 0.9;'>Enterprise Platform v1.0</p>
    </div>
""", unsafe_allow_html=True)

# Session defaults for reliable button workflows across reruns
if 'df_original' not in st.session_state:
    st.session_state.df_original = None
if 'df_current' not in st.session_state:
    st.session_state.df_current = None
if 'file_name' not in st.session_state:
    st.session_state.file_name = ""
if 'preprocess_log' not in st.session_state:
    st.session_state.preprocess_log = []
if 'process_done' not in st.session_state:
    st.session_state.process_done = False

st.sidebar.markdown("---")

# Navigation
st.sidebar.markdown("<h3 style='color: white;'>📍 Navigation</h3>", unsafe_allow_html=True)
app_mode = st.sidebar.radio(
    "Select Mode:",
    ["🏠 Home", "📤 Upload Data", "⚙️ Preprocess", "📊 Analyze", "💾 Export"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
    <div style='background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 8px; color: white; font-size: 0.9rem;'>
        <h4>ℹ️ About This App</h4>
        <p>Professional parking dataset management with advanced preprocessing, analysis, and visualization capabilities.</p>
        <p><strong>Features:</strong></p>
        <ul>
            <li>🔄 Smart Data Preprocessing</li>
            <li>📈 Advanced Analytics</li>
            <li>📊 Rich Visualizations</li>
            <li>💾 Secure Export</li>
            <li>🎨 Professional UI</li>
        </ul>
    </div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.markdown("""
    <div style='color: white; font-size: 0.8rem; text-align: center;'>
        <p><strong>Support & Contact</strong></p>
        <p>📧 support@parkingmanager.com</p>
        <p>📞 +1-800-PARKING</p>
        <p>🌐 www.parkingmanager.com</p>
        <hr style='border-color: rgba(255,255,255,0.3);'>
        <p>&copy; 2026 Parking Manager Pro. All Rights Reserved.</p>
    </div>
""", unsafe_allow_html=True)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

@st.cache_data
def split_column_types(df):
    """Separate numeric and categorical columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
    return numeric_cols, categorical_cols, datetime_cols


def preprocess_data(df, options, progress_bar=None):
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
            log.append(f"✓ Filled missing numeric values ({strategy})")
        
        # Step 3: Fill missing categorical
        if options.get('fill_missing_categorical'):
            _, categorical_cols, _ = split_column_types(df)
            strategy = options.get('categorical_strategy', 'mode')
            for col in categorical_cols:
                if df[col].isna().any():
                    if strategy == 'mode':
                        mode_val = df[col].mode()[0] if not df[col].mode().empty else 'Unknown'
                        df[col].fillna(mode_val, inplace=True)
                    else:  # constant
                        df[col].fillna('Unknown', inplace=True)
            log.append(f"✓ Filled missing categorical values ({strategy})")
        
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
        
        log.append(f"✓ Final shape: {original_shape[0]} × {original_shape[1]} → {df.shape[0]} × {df.shape[1]}")
        return df, log, None
        
    except Exception as e:
        return None, log, str(e)


def create_visualizations(df):
    """Create professional parking-themed visualizations."""
    numeric_cols, categorical_cols, _ = split_column_types(df)
    figs = {}
    
    try:
        # Color palette
        park_colors = ['#dc2626', '#1e3a8a', '#059669', '#f59e0b', '#0ea5e9']
        
        # 1. Distribution plots for numeric columns
        if numeric_cols:
            fig, axes = plt.subplots(1, min(4, len(numeric_cols)), figsize=(16, 4))
            if len(numeric_cols) == 1:
                axes = [axes]
            
            for i, col in enumerate(numeric_cols[:4]):
                axes[i].hist(df[col].dropna(), bins=25, color=park_colors[0], alpha=0.8, edgecolor='black', linewidth=1.2)
                axes[i].set_title(f'{col}\nDistribution', fontsize=11, fontweight='bold', color='#1e3a8a')
                axes[i].set_xlabel(col, fontweight='bold')
                axes[i].set_ylabel('Frequency', fontweight='bold')
                axes[i].grid(axis='y', alpha=0.3, linestyle='--')
            
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
        
        # 2. Correlation heatmap
        if len(numeric_cols) > 1:
            fig, ax = plt.subplots(figsize=(10, 8))
            correlation = df[numeric_cols].corr()
            sns.heatmap(correlation, annot=True, cmap='RdBu_r', center=0, 
                       cbar_kws={'label': 'Correlation'}, fmt='.2f', linewidths=1,
                       linecolor='white', ax=ax, square=True)
            plt.title('Correlation Matrix - Parking Metrics', fontsize=14, fontweight='bold', pad=20)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
        
        # 3. Category value counts
        if categorical_cols:
            fig, axes = plt.subplots(1, min(2, len(categorical_cols)), figsize=(14, 5))
            if len(categorical_cols) == 1:
                axes = [axes]
            
            for i, col in enumerate(categorical_cols[:2]):
                value_counts = df[col].value_counts().head(10)
                axes[i].barh(range(len(value_counts)), value_counts.values, color=park_colors[1], edgecolor='black', linewidth=1.2)
                axes[i].set_yticks(range(len(value_counts)))
                axes[i].set_yticklabels(value_counts.index)
                axes[i].set_title(f'{col}\nTop 10 Categories', fontsize=11, fontweight='bold', color='#1e3a8a')
                axes[i].set_xlabel('Count', fontweight='bold')
                axes[i].grid(axis='x', alpha=0.3, linestyle='--')
            
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
        
        return True
        
    except Exception as e:
        st.error(f"Visualization error: {str(e)}")
        return False


def generate_analysis_report(df):
    """Generate comprehensive parking analysis report."""
    numeric_cols, categorical_cols, _ = split_column_types(df)
    
    report = []
    report.append("=" * 80)
    report.append("PARKING MANAGER PRO - COMPREHENSIVE DATA ANALYSIS REPORT")
    report.append("=" * 80)
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"Platform: Parking Manager Pro v1.0 - Enterprise Edition")
    
    # Dataset Overview
    report.append("\n" + "─" * 80)
    report.append("📊 DATASET OVERVIEW")
    report.append("─" * 80)
    report.append(f"Total Records: {len(df):,}")
    report.append(f"Total Features: {len(df.columns)}")
    report.append(f"Numeric Columns: {len(numeric_cols)}")
    report.append(f"Categorical Columns: {len(categorical_cols)}")
    report.append(f"Missing Values: {df.isna().sum().sum()}")
    report.append(f"Data Completeness: {((1 - df.isna().sum().sum()/(len(df)*len(df.columns)))*100):.2f}%")
    
    # Numeric Statistics
    if numeric_cols:
        report.append("\n" + "─" * 80)
        report.append("📈 NUMERIC COLUMNS - DETAILED STATISTICS")
        report.append("─" * 80)
        for col in numeric_cols[:12]:
            report.append(f"\n🔹 {col}")
            report.append(f"   Mean: {df[col].mean():.4f} | Median: {df[col].median():.4f}")
            report.append(f"   Std Dev: {df[col].std():.4f} | Variance: {df[col].var():.4f}")
            report.append(f"   Min: {df[col].min():.4f} | Max: {df[col].max():.4f}")
            report.append(f"   25th %ile: {df[col].quantile(0.25):.4f} | 75th %ile: {df[col].quantile(0.75):.4f}")
            report.append(f"   Missing: {df[col].isna().sum()} ({(df[col].isna().sum()/len(df)*100):.2f}%)")
    
    # Categorical Statistics
    if categorical_cols:
        report.append("\n" + "─" * 80)
        report.append("📋 CATEGORICAL COLUMNS - VALUE DISTRIBUTION")
        report.append("─" * 80)
        for col in categorical_cols[:8]:
            report.append(f"\n🔹 {col}")
            value_counts = df[col].value_counts().head(8)
            for idx, (value, count) in enumerate(value_counts.items(), 1):
                pct = (count / len(df)) * 100
                report.append(f"   {idx}. {value}: {count:,} ({pct:.2f}%)")
            if len(df[col].unique()) > 8:
                report.append(f"   ... and {len(df[col].unique()) - 8} more unique values")
    
    # Correlation Analysis
    if len(numeric_cols) > 1:
        report.append("\n" + "─" * 80)
        report.append("🔗 CORRELATION ANALYSIS")
        report.append("─" * 80)
        correlation = df[numeric_cols].corr().unstack()
        correlation = correlation[correlation != 1.0].sort_values(ascending=False)
        report.append("\n⭐ Top Positive Correlations:")
        for idx, (pair, corr_value) in enumerate(correlation.head(10).items(), 1):
            if not pd.isna(corr_value) and corr_value > 0:
                report.append(f"   {idx}. {pair[0]} ↔ {pair[1]}: {corr_value:+.4f}")
    
    # Recommendations
    report.append("\n" + "─" * 80)
    report.append("💡 PARKING MANAGEMENT INSIGHTS & RECOMMENDATIONS")
    report.append("─" * 80)
    report.append("\n✓ Data Quality Assessment:")
    report.append(f"  • Dataset contains {len(df):,} parking records")
    report.append(f"  • Data completeness: {((1 - df.isna().sum().sum()/(len(df)*len(df.columns)))*100):.2f}%")
    report.append(f"  • Columns analyzed: {len(df.columns)}")
    
    report.append("\n✓ Operational Insights:")
    if numeric_cols:
        report.append("  • Numeric metrics analyzed and standardized")
        high_var_cols = [col for col in numeric_cols if df[col].std() > df[col].mean() * 0.5]
        if high_var_cols:
            report.append(f"  • High variability detected in: {', '.join(high_var_cols[:3])}")
    
    if categorical_cols:
        report.append("  • Category distributions identified and documented")
        for col in categorical_cols[:3]:
            top_cat = df[col].value_counts().index[0]
            pct = df[col].value_counts().values[0] / len(df) * 100
            report.append(f"  • {col}: '{top_cat}' is dominant ({pct:.1f}%)")
    
    report.append("\n✓ Next Steps:")
    report.append("  • Review identified correlations for operational insights")
    report.append("  • Implement category-based parking management strategies")
    report.append("  • Monitor metrics with high variability for trend analysis")
    report.append("  • Use insights for capacity planning and resource allocation")
    
    report.append("\n" + "=" * 80)
    report.append("End of Report | Parking Manager Pro v1.0")
    report.append("=" * 80)
    
    return "\n".join(report)


# ============================================================================
# PAGE: HOME
# ============================================================================
if app_mode == "🏠 Home":
    st.markdown("""
        <div class='main-header'>
            <h1>🅿️ PARKING MANAGER PRO</h1>
            <h3>Enterprise-Grade Parking Data Management Platform</h3>
            <p style='font-size: 1.1rem; margin-top: 1rem;'>Comprehensive Dataset Analysis, Preprocessing & Visualization</p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
            <div class='metric-card'>
                <h3>🚀 Advanced Processing</h3>
                <p>Industry-leading data preprocessing with 6+ configurable strategies</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class='metric-card'>
                <h3>📊 Rich Analytics</h3>
                <p>Professional visualizations and deep statistical analysis</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
            <div class='metric-card'>
                <h3>💾 Secure Export</h3>
                <p>Download processed datasets and comprehensive reports</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("<h2 class='section-title'>✨ Key Features</h2>", unsafe_allow_html=True)
    
    feature_cols = st.columns(2)
    
    with feature_cols[0]:
        st.markdown("""
            <div class='info-box'>
                <h4>📤 Multi-Format Upload</h4>
                <p>Support for CSV and Excel files (.csv, .xlsx, .xls)</p>
            </div>
            
            <div class='info-box'>
                <h4>⚙️ Smart Preprocessing</h4>
                <p>6 preprocessing steps with customizable strategies</p>
            </div>
            
            <div class='info-box'>
                <h4>📈 Data Insights</h4>
                <p>Statistical analysis, correlations, and distribution patterns</p>
            </div>
        """, unsafe_allow_html=True)
    
    with feature_cols[1]:
        st.markdown("""
            <div class='success-box'>
                <h4>🎨 Professional UI</h4>
                <p>Commercial-grade interface with corporate branding</p>
            </div>
            
            <div class='success-box'>
                <h4>📊 Rich Visualizations</h4>
                <p>Heatmaps, distributions, correlations, and category analysis</p>
            </div>
            
            <div class='success-box'>
                <h4>📋 Detailed Reports</h4>
                <p>Comprehensive analysis reports with recommendations</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("<h2 class='section-title'>🎯 Getting Started</h2>", unsafe_allow_html=True)
    
    st.markdown("""
    1. **Upload Data** - Go to 📤 Upload Data section and select your parking dataset
    2. **Preview** - Review your data structure and statistics
    3. **Preprocess** - Choose preprocessing steps tailored to your data
    4. **Analyze** - Explore visualizations and statistical insights
    5. **Export** - Download processed data and analysis reports
    
    Simply navigate using the left sidebar menu to get started!
    """)

# ============================================================================
# PAGE: UPLOAD
# ============================================================================
elif app_mode == "📤 Upload Data":
    st.markdown("<h2 class='section-title'>📤 Upload Your Parking Dataset</h2>", unsafe_allow_html=True)
    
    st.markdown("""
        <div class='info-box'>
            <strong>ℹ️ Supported Formats:</strong> CSV (.csv), Excel (.xlsx, .xls) | Max File Size: 50MB
        </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choose a file:",
        type=['csv', 'xlsx', 'xls'],
        help="Upload your parking dataset in CSV or Excel format"
    )
    
    if uploaded_file is not None:
        try:
            # Load file
            if uploaded_file.name.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(uploaded_file)
            else:
                df = pd.read_csv(uploaded_file)
            
            # Store in session
            st.session_state.df_original = df.copy()
            st.session_state.df_current = df.copy()
            st.session_state.file_name = uploaded_file.name
            
            st.markdown("""
                <div class='success-box'>
                    ✓ File uploaded successfully!
                </div>
            """, unsafe_allow_html=True)
            
            # Display overview
            st.markdown("<h3 style='color: #1e3a8a; margin-top: 2rem;'>📊 Data Preview</h3>", unsafe_allow_html=True)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("📋 Rows", f"{len(df):,}")
            with col2:
                st.metric("📌 Columns", len(df.columns))
            with col3:
                st.metric("❌ Missing", df.isna().sum().sum())
            with col4:
                pct_complete = (1 - df.isna().sum().sum()/(len(df)*len(df.columns)))*100
                st.metric("✓ Completeness", f"{pct_complete:.1f}%")
            
            # Column info
            st.markdown("<h4 style='color: #1e3a8a; margin-top: 1.5rem;'>📋 Column Information</h4>", unsafe_allow_html=True)
            col_info = pd.DataFrame({
                'Column': df.columns,
                'Type': df.dtypes.astype(str),
                'Missing': [df[col].isna().sum() for col in df.columns],
                'Missing %': [(df[col].isna().sum()/len(df)*100) for col in df.columns]
            })
            st.dataframe(col_info, use_container_width=True, hide_index=True)
            
            # Sample data
            st.markdown("<h4 style='color: #1e3a8a; margin-top: 1.5rem;'>👀 First 10 Rows</h4>", unsafe_allow_html=True)
            st.dataframe(df.head(10), use_container_width=True)
            
        except Exception as e:
            st.error(f"❌ Error loading file: {str(e)}")
    else:
        st.info("👆 Upload a dataset to get started")

# ============================================================================
# PAGE: PREPROCESS
# ============================================================================
elif app_mode == "⚙️ Preprocess":
    st.markdown("<h2 class='section-title'>⚙️ Data Preprocessing Pipeline</h2>", unsafe_allow_html=True)
    
    if st.session_state.df_original is None:
        st.warning("⚠️ Please upload a dataset first in the 📤 Upload Data section")
    else:
        df = st.session_state.df_original.copy()
        
        st.markdown("""
            <div class='info-box'>
                Select which preprocessing steps to apply to your dataset. Each step is optional and can be configured independently.
            </div>
        """, unsafe_allow_html=True)

        with st.form("preprocess_form"):
            # Preprocessing options
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("🔧 Preprocessing Steps")

                remove_duplicates = st.checkbox(
                    "🔄 Remove Duplicates",
                    value=False,
                    help="Remove completely identical rows"
                )

                fill_missing_numeric = st.checkbox(
                    "📊 Fill Missing Numeric Values",
                    value=False,
                    help="Fill missing values in numeric columns"
                )

                numeric_strategy = "mean"
                if fill_missing_numeric:
                    numeric_strategy = st.selectbox(
                        "Strategy for numeric:",
                        ["mean", "median", "zero"],
                        help="How to fill missing numeric values"
                    )

                fill_missing_categorical = st.checkbox(
                    "📋 Fill Missing Categorical Values",
                    value=False,
                    help="Fill missing values in categorical columns"
                )

                categorical_strategy = "mode"
                if fill_missing_categorical:
                    categorical_strategy = st.selectbox(
                        "Strategy for categorical:",
                        ["mode", "constant"],
                        help="How to fill missing categorical values"
                    )

            with col2:
                st.subheader("🎯 Advanced Options")

                handle_outliers = st.checkbox(
                    "⚠️ Handle Outliers",
                    value=False,
                    help="Detect and handle outliers using IQR method"
                )

                outlier_strategy = "cap"
                if handle_outliers:
                    outlier_strategy = st.selectbox(
                        "Outlier strategy:",
                        ["cap", "remove"],
                        help="Cap (clip) or remove outliers"
                    )

                encode_categorical = st.checkbox(
                    "🔤 Encode Categorical Variables",
                    value=False,
                    help="Convert categorical variables to numeric"
                )

                encoding_type = "label"
                if encode_categorical:
                    encoding_type = st.selectbox(
                        "Encoding type:",
                        ["label", "onehot"],
                        help="Label encoding or one-hot encoding"
                    )

                scale_numeric = st.checkbox(
                    "📏 Scale Numeric Features",
                    value=False,
                    help="Normalize or standardize numeric columns"
                )

                scaling_type = "minmax"
                if scale_numeric:
                    scaling_type = st.selectbox(
                        "Scaling type:",
                        ["minmax", "standard"],
                        help="MinMax (0-1) or Standard (Z-score) scaling"
                    )

            submitted = st.form_submit_button("🚀 Process Data", use_container_width=True, type="primary")

        if submitted:
            options = {
                'remove_duplicates': remove_duplicates,
                'fill_missing_numeric': fill_missing_numeric,
                'numeric_strategy': numeric_strategy,
                'fill_missing_categorical': fill_missing_categorical,
                'categorical_strategy': categorical_strategy,
                'handle_outliers': handle_outliers,
                'outlier_strategy': outlier_strategy,
                'encode_categorical': encode_categorical,
                'encoding_type': encoding_type,
                'scale_numeric': scale_numeric,
                'scaling_type': scaling_type,
            }

            with st.spinner("🔄 Processing dataset..."):
                df_processed, log, error = preprocess_data(df, options)

            if error:
                st.error(f"❌ Error: {error}")
                st.session_state.process_done = False
                st.session_state.preprocess_log = []
            else:
                st.session_state.df_current = df_processed
                st.session_state.process_done = True
                st.session_state.preprocess_log = log

        if st.session_state.process_done:
            st.markdown("""
                <div class='success-box'>
                    ✓ Processing complete!
                </div>
            """, unsafe_allow_html=True)

            st.markdown("<h4 style='color: #1e3a8a;'>📝 Processing Log</h4>", unsafe_allow_html=True)
            for item in st.session_state.preprocess_log:
                st.text(item)

            st.markdown("<h4 style='color: #1e3a8a; margin-top: 1.2rem;'>📋 Processed Dataset Table</h4>", unsafe_allow_html=True)
            st.caption("Showing the processed dataset after selected preprocessing steps.")

            processed_df = st.session_state.df_current
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Processed Rows", f"{len(processed_df):,}")
            with col_b:
                st.metric("Processed Columns", len(processed_df.columns))

            st.dataframe(processed_df, use_container_width=True, height=420)

# ============================================================================
# PAGE: ANALYZE
# ============================================================================
elif app_mode == "📊 Analyze":
    st.markdown("<h2 class='section-title'>📊 Data Analysis & Visualizations</h2>", unsafe_allow_html=True)
    
    if 'df_current' not in st.session_state:
        st.warning("⚠️ Please upload and process a dataset first")
    else:
        df = st.session_state.df_current
        numeric_cols, categorical_cols, _ = split_column_types(df)
        
        # Summary statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📋 Records", f"{len(df):,}")
        with col2:
            st.metric("📌 Features", len(df.columns))
        with col3:
            st.metric("📊 Numeric", len(numeric_cols))
        with col4:
            st.metric("🏷️ Categorical", len(categorical_cols))
        
        st.markdown("---")
        
        # Visualizations
        st.markdown("<h3 style='color: #1e3a8a;'>📈 Visualizations</h3>", unsafe_allow_html=True)
        
        create_visualizations(df)
        
        st.markdown("---")
        
        # Detailed statistics
        st.markdown("<h3 style='color: #1e3a8a;'>📊 Detailed Statistics</h3>", unsafe_allow_html=True)
        
        if numeric_cols:
            st.markdown("<h4>Numeric Columns</h4>", unsafe_allow_html=True)
            st.dataframe(df[numeric_cols].describe().round(4), use_container_width=True)
        
        if categorical_cols:
            st.markdown("<h4>Categorical Columns</h4>", unsafe_allow_html=True)
            st.dataframe(df[categorical_cols].describe(), use_container_width=True)

# ============================================================================
# PAGE: EXPORT
# ============================================================================
elif app_mode == "💾 Export":
    st.markdown("<h2 class='section-title'>💾 Export Results</h2>", unsafe_allow_html=True)
    
    if 'df_current' not in st.session_state:
        st.warning("⚠️ Please process a dataset first")
    else:
        df = st.session_state.df_current
        
        # Generate analysis report
        st.markdown("<h3 style='color: #1e3a8a;'>📋 Analysis Report</h3>", unsafe_allow_html=True)
        
        report = generate_analysis_report(df)
        
        # Display report
        st.text_area(
            "Full Analysis Report:",
            value=report,
            height=400,
            disabled=True
        )
        
        # Export buttons
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Download processed CSV
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Processed CSV",
                data=csv,
                file_name=f"processed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        with col2:
            # Download report as text
            st.download_button(
                label="📄 Download Report (TXT)",
                data=report.encode('utf-8'),
                file_name=f"analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )
        
        with col3:
            # Summary info
            st.metric("✓ Ready to Export", f"{len(df):,} records")

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.markdown("""
    <div style='text-align: center; padding: 1rem; color: #666; font-size: 0.9rem;'>
        <p><strong>Parking Manager Pro v1.0</strong> | Enterprise Edition</p>
        <p>© 2026 Parking Manager Pro. All Rights Reserved.</p>
        <p>📧 support@parkingmanager.com | 📞 +1-800-PARKING | 🌐 www.parkingmanager.com</p>
    </div>
""", unsafe_allow_html=True)
