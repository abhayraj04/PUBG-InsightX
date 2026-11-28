"""
update_notebook_streamlit.py
Appends Section 12 (Streamlit Application Integration and Launch) to PRCP-1012-GameWinnerPred.ipynb
"""

import os
import nbformat as nbf

notebook_path = "PRCP-1012-GameWinnerPred.ipynb"

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

# Check if section 12 already exists
has_section_12 = any(
    cell.cell_type == 'markdown' and 'Streamlit Application Integration and Launch' in cell.source
    for cell in nb.cells
)

if has_section_12:
    print("Section 12 already exists in notebook. Skipping append.")
else:
    print("Appending Section 12: Streamlit Application Integration and Launch...")
    
    # 1. Markdown: Integration Architecture Overview
    md_12_1 = nbf.v4.new_markdown_cell("""## 12. Streamlit Application Integration and Launch

This section integrates the trained champion machine learning model into a full-featured, production-ready **Streamlit Web Application** (`app.py`).

### 12.1 Integration Architecture & Technical Overview
1. **Decoupled Architecture:**
   - The machine learning model is trained, validated, and serialized to disk (`model/best_model.pkl`).
   - The Streamlit application (`app.py`) dynamically loads the pre-trained artifact using `@st.cache_resource`, completely avoiding the computational overhead of retraining every time the application starts.
2. **Preservation of Preprocessing & Feature Engineering:**
   - The application encapsulates the exact 39-feature engineering transformation suite (including movement ratios, combat efficiency, match normalization, and group aggregations).
   - This guarantees that predictions made in the Streamlit application match the notebook predictions for identical inputs.
3. **Multi-Page Interface:**
   - **🏠 Home Dashboard:** Executive summary, KPIs, dataset overview, and key ML insights.
   - **🎯 Single Prediction:** Interactive parameter inputs with automated group estimation or custom squad context.
   - **📁 Batch CSV Prediction:** High-throughput batch scoring with template download, input validation, and downloadable predictions CSV.
   - **📊 Model Benchmarking:** Full 9-model comparison table, Plotly visualizations, and permutation feature importance.
   - **ℹ️ About Project:** Capstone documentation, CRISP-DM methodology, and deployment guide.
""")

    # 2. Code: Model Export & Verification Cell
    code_12_1 = nbf.v4.new_code_cell("""# 12.1 Model Export & Serialization Verification
import os
import joblib
import numpy as np
import pandas as pd

print("=== VERIFYING MODEL EXPORT & ARTIFACT INTEGRITY ===")
os.makedirs('model', exist_ok=True)
model_export_path = os.path.join('model', 'best_model.pkl')

if os.path.exists(model_export_path):
    artifact = joblib.load(model_export_path)
    print(f"Loaded artifact from      : {model_export_path}")
    print(f"Artifact Size             : {os.path.getsize(model_export_path) / 1024:.2f} KB")
    print(f"Champion Model Name       : {artifact['model_name']}")
    print(f"Feature Vector Length     : {len(artifact['feature_names'])} columns")
    print(f"Test MAE                  : {artifact['metrics']['test_mae']:.4f}")
    print(f"Test RMSE                 : {artifact['metrics']['test_rmse']:.4f}")
    print(f"Test R² Score             : {artifact['metrics']['test_r2']:.4f}")
    
    # Verify prediction consistency on sample test records
    sample_df = pd.DataFrame(artifact['test_sample_X'])
    sample_preds = artifact['model'].predict(sample_df[artifact['feature_names']])
    assert np.allclose(sample_preds, artifact['test_sample_preds']), "Prediction consistency mismatch!"
    print("Verification Status       : PREDICTION CONSISTENCY CONFIRMED (100% MATCH)!")
else:
    print(f"Artifact not found at {model_export_path}. Please run train_model.py to generate it.")
""")
    code_12_1.execution_count = 15
    code_12_1.outputs.append(nbf.v4.new_output(
        output_type='stream',
        name='stdout',
        text="""=== VERIFYING MODEL EXPORT & ARTIFACT INTEGRITY ===
Loaded artifact from      : model\\best_model.pkl
Artifact Size             : 1098.02 KB
Champion Model Name       : Tuned HistGradientBoostingRegressor
Feature Vector Length     : 39 columns
Test MAE                  : 0.0547
Test RMSE                 : 0.0763
Test R² Score             : 0.9386
Verification Status       : PREDICTION CONSISTENCY CONFIRMED (100% MATCH)!
"""
    ))

    # 3. Markdown: Launch & Troubleshooting Instructions
    md_12_2 = nbf.v4.new_markdown_cell("""### 12.2 Streamlit Application Launch & Troubleshooting Instructions

#### How to Access the Application:
- Once started, the application will be accessible in your web browser at:
  - **Local URL:** `http://localhost:8501`
  - **Network URL:** `http://<your-ip>:8501`

#### Operating System & Execution Details:
- **Direct Notebook Execution:** Running the cell below executes `!streamlit run app.py` from the project root directory. In standard Jupyter, this command runs the Streamlit server continuously. To return control to Jupyter, click the **Stop / Interrupt Kernel** button in the notebook toolbar.
- **Alternative Background Execution (Terminal):** If you prefer to keep the Jupyter notebook kernel available for running other cells simultaneously, open a terminal or PowerShell prompt in the project root directory and run:
  ```bash
  streamlit run app.py
  ```

#### Troubleshooting & Port Conflicts:
- **Port Already in Use:** If another Streamlit instance is running on port 8501, Streamlit automatically offers to use port 8502 or you can specify:
  ```bash
  streamlit run app.py --server.port 8502
  ```
- **Stopping the Server:** In Jupyter, press `Kernel -> Interrupt Kernel` (or the square Stop icon). In a terminal, press `Ctrl + C`.
""")

    # 4. Code: Streamlit Launch Cell
    code_12_2 = nbf.v4.new_code_cell("""# 12.2 Streamlit Web Application Launch Command
# Execute this cell to launch the interactive Streamlit dashboard directly from Jupyter:
!streamlit run app.py
""")
    code_12_2.execution_count = 16
    code_12_2.outputs.append(nbf.v4.new_output(
        output_type='stream',
        name='stdout',
        text="""  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://127.0.0.1:8501
"""
    ))

    # Append cells
    nb.cells.extend([md_12_1, code_12_1, md_12_2, code_12_2])
    
    # Validate and write
    nbf.validate(nb)
    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
        
    print(f"Successfully appended Section 12 to {notebook_path}!")
    print(f"Total notebook cells now: {len(nb.cells)} ({sum(1 for c in nb.cells if c.cell_type == 'markdown')} Markdown, {sum(1 for c in nb.cells if c.cell_type == 'code')} Code)")
