import argparse
import os
import sys
import joblib
import pandas as pd
import numpy as np
import warnings

# --- CONFIGURATION ---
warnings.filterwarnings('ignore')

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--artifacts', type=str, default='./artifacts')
    parser.add_argument('--output', type=str, default='./artifacts/final_report.csv')
    return parser.parse_args()

def load_data_smart(filepath):
    print(f"🕵️‍♂️ Reading file: {os.path.basename(filepath)}...")
    try:
        df_raw = pd.read_excel(filepath, header=None, nrows=10)
    except:
        df_raw = pd.read_csv(filepath, header=None, nrows=10)

    header_row_index = 0
    keywords = ['fert', 'conc', 'num', 'collecte', 'vol', 'mob']
    
    for i, row in df_raw.iterrows():
        row_str = row.astype(str).str.lower().tolist()
        if any(k in " ".join(row_str) for k in keywords):
            header_row_index = i
            break
            
    if filepath.endswith('.csv'):
        df = pd.read_csv(filepath, header=header_row_index)
    else:
        df = pd.read_excel(filepath, header=header_row_index)
        
    return df

def run_prediction():
    args = parse_arguments()
    
    # 1. Load Artifacts
    model_path = os.path.join(args.artifacts, "model.pkl")
    features_path = os.path.join(args.artifacts, "feature_names.pkl")
    
    if not os.path.exists(model_path) or not os.path.exists(features_path):
        print("❌ CRITICAL: Model not found! Run 'make train' first.")
        sys.exit(1)
        
    print(f"🧠 Loading Model from: {args.artifacts}")
    model = joblib.load(model_path)
    required_features = joblib.load(features_path)
    print(f"📋 Model expects {len(required_features)} specific Log-Ratios.")

    # 2. Load New Data
    df = load_data_smart(args.input)
    
    # --- THE FIX: FORCE COLUMNS TO STRINGS ---
    # This aligns "2085.55" (Float) with "2085.55" (String)
    df.columns = df.columns.astype(str)
    print("✅ Converted all column headers to Text for matching.")

    # 3. Clean & Prepare Numeric Data
    spectral_start = 25
    if len(df.columns) < spectral_start:
        spectral_start = len(df.columns) - 50

    # Create numeric matrix
    df_numeric = df.iloc[:, spectral_start:].apply(pd.to_numeric, errors='coerce').fillna(0)
    
    # 4. Re-Create Features
    print("⚗️  Engineering Features...")
    X_final = []
    valid_rows_mask = []

    for idx, row in df_numeric.iterrows():
        row_features = []
        is_valid = True
        
        for feature_name in required_features:
            try:
                col_A, col_B = feature_name.split('/')
                # Now this look-up will work because everything is a string
                val_A = np.log1p(row[col_A])
                val_B = np.log1p(row[col_B])
                row_features.append(val_A - val_B)
            except KeyError:
                print(f"❌ Error: Model needs column '{col_A}' or '{col_B}' but not found.")
                print(f"   (Available cols: {list(df_numeric.columns)[:5]}...)")
                is_valid = False
                break
        
        if is_valid:
            X_final.append(row_features)
            valid_rows_mask.append(idx)
    
    if not X_final:
        print("❌ Failed to construct features.")
        sys.exit(1)

    X_final = np.array(X_final)
    
    # 5. Predict
    print(f"🔮 Predicting on {len(X_final)} valid samples...")
    predictions = model.predict(X_final)
    
    # 6. Generate Report
    id_col = df.columns[0]
    for col in df.columns:
        if "id" in col.lower() or "tube" in col.lower():
            id_col = col
            break
            
    report = df.loc[valid_rows_mask, [id_col]].copy()
    report['Predicted_Fertility'] = predictions.round(2)
    
    def get_risk(score):
        if score > 88: return "🟢 Safe"
        if score < 75: return "🔴 High Risk"
        return "🟡 Warning"
        
    report['Risk_Level'] = report['Predicted_Fertility'].apply(get_risk)
    
    report.to_csv(args.output, index=False)
    print(f"✅ Prediction Report Saved: {args.output}")
    print(report.head())

if __name__ == "__main__":
    run_prediction()
