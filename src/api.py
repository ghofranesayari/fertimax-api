from fastapi import FastAPI, File, UploadFile
import joblib
import pandas as pd
import numpy as np
import io

app = FastAPI(title="Fertimax API")

# Load model globally
print("🧠 Loading Model...")
model = joblib.load("/app/artifacts/model.pkl")
features = joblib.load("/app/artifacts/feature_names.pkl")
print("✅ Model Loaded!")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    content = await file.read()
    
    # --- STEP 1: SMART HEADER SEARCH ---
    # We read the first 30 rows just to look for the real header
    # (The row that contains words like 'fert', 'conc', 'num')
    temp_df = pd.read_excel(io.BytesIO(content), header=None, nrows=30)
    
    header_idx = 0 # Default to first row
    keywords = ['fert', 'conc', 'num', 'collecte', 'vol', 'mob']
    
    for i, row in temp_df.iterrows():
        # Convert row to text and check for keywords
        row_text = " ".join(row.astype(str)).lower()
        if any(k in row_text for k in keywords):
            header_idx = i
            print(f"🔎 Found Header at Row {i}")
            break
            
    # --- STEP 2: RELOAD WITH CORRECT HEADER ---
    df = pd.read_excel(io.BytesIO(content), header=header_idx)
    
    # Force all columns to be strings (fixes the '2085.55' error)
    df.columns = df.columns.astype(str)

    # --- STEP 3: PREPARE DATA ---
    try:
        data_rows = []
        
        # Helper: Find columns by name (handles whitespace/case issues)
        # We create a map of {clean_name: real_name}
        col_map = {c.strip(): c for c in df.columns}
        
        # We iterate through the rows
        # (Assuming spectral data starts after column 25, similar to your script)
        spectral_start = 25 
        if len(df.columns) < 25: spectral_start = 0
            
        # Convert spectral part to numeric
        df_numeric = df.iloc[:, spectral_start:].apply(pd.to_numeric, errors='coerce').fillna(0)
        
        # align indexes to make sure we grab the right row data
        # We loop through the dataframe index
        for idx in df.index:
            row_vals = df.loc[idx] # Get the full row
            
            row_feats = []
            is_valid_row = True
            
            for feat in features:
                try:
                    col_A_name, col_B_name = feat.split('/')
                    
                    # We need the values from the row. 
                    # Note: We must be careful if the column names in 'features' 
                    # exactly match the Excel columns.
                    
                    val_A = row_vals[col_A_name]
                    val_B = row_vals[col_B_name]
                    
                    # Log-Ratio
                    diff = np.log1p(float(val_A)) - np.log1p(float(val_B))
                    row_feats.append(diff)
                except Exception:
                    is_valid_row = False
                    break
            
            if is_valid_row:
                data_rows.append(row_feats)

        if not data_rows:
            return {"error": "No valid data rows found", "details": "Could not calculate features for any row."}

        # --- STEP 4: PREDICT ---
        predictions = model.predict(data_rows)
        
        results = []
        for p in predictions:
            risk = "🟢 Safe" if p > 88 else ("🔴 High Risk" if p < 75 else "🟡 Warning")
            results.append({"fertility": round(p, 2), "risk": risk})
            
        return {
            "filename": file.filename, 
            "samples_processed": len(results),
            "predictions": results
        }

    except Exception as e:
        return {"error": str(e), "message": "Error during processing. Check column names."}
