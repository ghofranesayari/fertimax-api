import argparse
import os
import sys
import warnings
import joblib
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import cross_val_score

import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns

# --- CONFIGURATION ---
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid')

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, default='./artifacts')
    return parser.parse_args()

def save_artifact(obj, name, output_dir):
    path = os.path.join(output_dir, name)
    joblib.dump(obj, path)
    print(f"   [ARTIFACT] Saved: {path}")

def load_data_smart(filepath):
    """Hunts for the real header row by looking for keywords."""
    print("🕵️‍♂️ Hunting for the correct Header Row...")
    df_raw = pd.read_excel(filepath, header=None, nrows=10)
    
    header_row_index = 0
    keywords = ['fert', 'conc', 'num', 'collecte', 'vol', 'mob']
    
    for i, row in df_raw.iterrows():
        row_str = row.astype(str).str.lower().tolist()
        if any(k in " ".join(row_str) for k in keywords):
            header_row_index = i
            print(f"✅ Found Header at Row {i}: {row_str[:5]}...")
            break
            
    if filepath.endswith('.csv'):
        return pd.read_csv(filepath, header=header_row_index)
    else:
        return pd.read_excel(filepath, header=header_row_index)

def run_pipeline():
    args = parse_arguments()
    os.makedirs(args.output, exist_ok=True)
    
    print(f"--- Starting Pipeline ---")
    
    # 1. Load Data
    try:
        df_full = load_data_smart(args.input)
        print(f"✅ Loaded Shape: {df_full.shape}")
    except Exception as e:
        print(f"❌ Read Error: {e}")
        sys.exit(1)

    # 2. Intelligent Filtering (C2)
    collecte_col = None
    for col in df_full.columns[:30]:
        if "collecte" in str(col).lower():
            collecte_col = col
            break
    
    if not collecte_col:
         for col in df_full.columns[:30]:
            vals = df_full[col].astype(str).unique()
            if len(vals) < 20 and ('C2' in vals or '2' in vals):
                collecte_col = col
                break

    if collecte_col:
        df = df_full[df_full[collecte_col].astype(str).isin(['2', '2.0', 'C2'])].copy()
        print(f"✅ Filtered C2 using column '{collecte_col}'. Remaining: {len(df)}")
    else:
        print("⚠️ 'Collecte' column not found. Using full dataset.")
        df = df_full.copy()

    # 3. Target Detection
    target_col_name = None
    possible_names = [c for c in df.columns if "fert" in str(c).lower() or "taux" in str(c).lower()]
    
    if possible_names:
        target_col_name = possible_names[0]
        print(f"🎯 Auto-Detected Target: '{target_col_name}'")
    else:
        # Fallback: Last numeric column in metadata
        for col in reversed(df.columns[:30]):
            if pd.api.types.is_numeric_dtype(df[col]) and df[col].mean() > 10:
                target_col_name = col
                print(f"🎯 Guessed Target (Numeric): '{target_col_name}'")
                break
    
    if not target_col_name:
        print("❌ CRITICAL: Could not determine target.")
        sys.exit(1)

    # 4. Clean Data
    df = df.dropna(subset=[target_col_name])
    df[target_col_name] = pd.to_numeric(df[target_col_name], errors='coerce')
    df = df.dropna(subset=[target_col_name])
    y = df[target_col_name].values
    
    # Clean X (Spectral data usually starts after col 25)
    spectral_start = 25
    X_clean = df.iloc[:, spectral_start:].apply(pd.to_numeric, errors='coerce').fillna(0).values
    spectral_cols = df.columns[spectral_start:]

    # 5. Feature Engineering (Log-Ratios)
    print("\n--- Computing Log-Ratios ---")
    X_log = np.log1p(X_clean)
    
    top_ratios = []
    # Fast Scan (Limit to 50 features for speed in this demo)
    limit = min(50, X_log.shape[1])
    
    for i in range(limit):
        for j in range(i + 1, limit):
            ratio = X_log[:, i] - X_log[:, j]
            corr, _ = spearmanr(ratio, y)
            if abs(corr) > 0.1:
                top_ratios.append({'Name': f"{spectral_cols[i]}/{spectral_cols[j]}", 
                                   'Idx_A': i, 'Idx_B': j, 'Abs_Corr': abs(corr)})
    
    if not top_ratios:
        top_ratios.append({'Name': 'Dummy', 'Idx_A': 0, 'Idx_B': 1, 'Abs_Corr': 0})

    ratios_df = pd.DataFrame(top_ratios).sort_values(by='Abs_Corr', ascending=False).head(50)
    print(f"✅ Selected Top {len(ratios_df)} Features.")

    # 6. Train Regressor
    idx_A = ratios_df['Idx_A'].values.astype(int)
    idx_B = ratios_df['Idx_B'].values.astype(int)
    X_elite = X_log[:, idx_A] - X_log[:, idx_B]
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    scores = cross_val_score(model, X_elite, y, cv=5, scoring='neg_mean_absolute_error')
    mae = -scores.mean()
    print(f"\n🚀 Final MAE: {mae:.4f}")
    
    # Save Artifacts
    save_artifact(model.fit(X_elite, y), "model.pkl", args.output)
    save_artifact(ratios_df['Name'].tolist(), "feature_names.pkl", args.output)

    # --- 7. THE COOL GRAPH (Risk Stratification) ---
    print("\n🎨 Generating Risk Graph...")
    
    # We create "Zones" based on the data
    # High Fertility vs Low Fertility (Split by median)
    threshold = np.median(y)
    y_bin = (y > threshold).astype(int)
    
    # Train a Classifier just for the visualization
    clf_risk = RandomForestClassifier(n_estimators=50, max_depth=3, random_state=42)
    clf_risk.fit(X_elite, y_bin)
    probs = clf_risk.predict_proba(X_elite)[:, 1]
    
    df_risk = pd.DataFrame({'Real_Fertility': y, 'AI_Score': probs})
    
    def get_zone(p):
        if p > 0.66: return 'A - Green Zone (Safe)'
        if p < 0.33: return 'C - Red Zone (Risk)'
        return 'B - Orange Zone'

    df_risk['Zone'] = df_risk['AI_Score'].apply(get_zone)
    
    plt.figure(figsize=(10, 6))
    colors = {'A - Green Zone (Safe)': '#2ecc71', 'B - Orange Zone': '#f1c40f', 'C - Red Zone (Risk)': '#e74c3c'}
    
    # Only use colors for zones that actually exist in the data
    existing_zones = df_risk['Zone'].unique()
    palette = {k: v for k, v in colors.items() if k in existing_zones}
    
    sns.boxplot(data=df_risk.sort_values('Zone'), x='Zone', y='Real_Fertility', palette=palette)
    plt.title(f"AI Risk Stratification (Target: {target_col_name})")
    plt.ylabel(f"Real {target_col_name}")
    
    graph_path = os.path.join(args.output, "risk_stratification.png")
    plt.savefig(graph_path)
    print(f"✅ Graph Saved: {graph_path}")
    print("🎉 Pipeline Finished.")

if __name__ == "__main__":
    run_pipeline()
