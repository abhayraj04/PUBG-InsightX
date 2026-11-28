"""
build_full_project.py
Executes all cells and builds the verified PRCP-1012-GameWinnerPred.ipynb notebook.
"""

import os
import sys
import io
import base64
import time
import nbformat as nbf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Set environment
os.environ['MPLCONFIGDIR'] = os.path.abspath('./.mplconfig')
os.environ['PYTHONWARNINGS'] = 'ignore'

import builder_cells

print("=== STARTING PUBG CAPSTONE NOTEBOOK BUILDER & EXECUTOR ===")
start_total = time.time()

# Shared globals dictionary for execution
exec_globals = {}

def execute_and_create_cell(code_str, cell_name="Code Cell"):
    """
    Executes a code string in the shared execution namespace,
    captures stdout and all generated matplotlib figures,
    and returns a fully populated nbformat code cell.
    """
    print(f"Executing {cell_name}...")
    sys.stdout.flush()
    t0 = time.time()
    cell = nbf.v4.new_code_cell(code_str)
    
    stdout_buf = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = stdout_buf
    
    # Close any lingering figures before running
    plt.close('all')
    
    try:
        exec(code_str, exec_globals)
    except Exception as e:
        sys.stdout = old_stdout
        print(f"\n[!] ERROR in {cell_name}:\n{e}\n")
        raise e
    finally:
        sys.stdout = old_stdout
        
    out_text = stdout_buf.getvalue()
    if out_text:
        cell.outputs.append(nbf.v4.new_output(
            output_type='stream',
            name='stdout',
            text=out_text
        ))
        
    # Check for any created matplotlib figures
    fig_nums = plt.get_fignums()
    for num in fig_nums:
        fig = plt.figure(num)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        buf.seek(0)
        img_b64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        cell.outputs.append(nbf.v4.new_output(
            output_type='display_data',
            data={
                'image/png': img_b64,
                'text/plain': '<Figure size ...>'
            }
        ))
    plt.close('all')
    print(f" -> Completed {cell_name} in {time.time() - t0:.2f}s (Outputs: {len(cell.outputs)})")
    sys.stdout.flush()
    return cell

# Ordered list of all notebook cells (tuple: (cell_type, content, description))
notebook_sequence = [
    ('md', builder_cells.MD_CELL_1, "Section 1: Project Header & Executive Summary"),
    ('md', builder_cells.MD_CELL_2, "Table of Contents"),
    ('code', builder_cells.CODE_CELL_1, "1. Environment Setup & Imports"),
    ('md', builder_cells.MD_CELL_3, "Section 2: Data Inspection Overview"),
    ('code', builder_cells.CODE_CELL_2, "2. Data Inspection & Schema Audit"),
    ('md', builder_cells.MD_CELL_4, "Section 2: Detailed Findings from Inspection"),
    ('md', builder_cells.MD_CELL_5, "Section 3: Exploratory Data Analysis Overview"),
    ('code', builder_cells.CODE_CELL_3, "3.1 Target Variable (winPlacePerc) Profile"),
    ('md', builder_cells.MD_CELL_6, "3.1 Interpretation of Target Profile"),
    ('code', builder_cells.CODE_CELL_4, "3.2 Match Types & Macro Mode Dynamics"),
    ('md', builder_cells.MD_CELL_7, "3.2 Interpretation of Match Types"),
    ('code', builder_cells.CODE_CELL_5, "3.3 Outlier & Anomaly Analysis (Cheater Audit)"),
    ('md', builder_cells.MD_CELL_8, "3.3 Interpretation of Anomaly Analysis"),
    ('code', builder_cells.CODE_CELL_6, "3.4 Correlation Heatmap & Ranking"),
    ('md', builder_cells.MD_CELL_9, "3.4 Interpretation of Correlation Analysis"),
    ('code', builder_cells.CODE_CELL_7, "3.5 Bivariate Gameplay Relationships"),
    ('md', builder_cells.MD_CELL_10, "3.5 Interpretation of Gameplay Relationships"),
    ('md', builder_cells.MD_CELL_11, "Section 4: Data Preprocessing Protocol"),
    ('code', builder_cells.CODE_CELL_8, "4. Cleaning & Match-Aware Sampling Implementation"),
    ('md', builder_cells.MD_CELL_12, "Section 5: Feature Engineering & Leakage Prevention"),
    ('code', builder_cells.CODE_CELL_9, "5. Feature Engineering & Match-Aware Splitting"),
    ('md', builder_cells.MD_CELL_13, "5. Methodological Verification of Splitting"),
    ('md', builder_cells.MD_CELL_14, "Section 6: Machine Learning Model Development"),
    ('code', builder_cells.CODE_CELL_10, "6.1 ML Benchmark Suite Execution (8 Models)"),
    ('code', builder_cells.CODE_CELL_11, "6.2 Hyperparameter Tuning (HistGradientBoosting)"),
    ('md', builder_cells.MD_CELL_15, "Section 7: Model Evaluation Overview"),
    ('code', builder_cells.CODE_CELL_12, "7. Model Evaluation Table & Diagnostic Visualizations"),
    ('md', builder_cells.MD_CELL_16, "7. Model Evaluation Discussion & Best Model Selection"),
    ('md', builder_cells.MD_CELL_17, "Section 8: Feature Importance & Interpretability Overview"),
    ('code', builder_cells.CODE_CELL_13, "8. Tree Importance, Permutation Importance & SHAP"),
    ('md', builder_cells.MD_CELL_18, "8. Interpretation of Feature Importance & Causality Caveat"),
    ('md', builder_cells.MD_CELL_19, "Section 9: Observed Engineering Challenges & Solutions"),
    ('md', builder_cells.MD_CELL_20, "Section 10: Final Capstone Report & Conclusion"),
    ('code', builder_cells.CODE_CELL_14, "11. Final Execution Sign-Off")
]

# Initialize notebook structure
nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3 (ipykernel)",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "codemirror_mode": {"name": "ipython", "version": 3},
        "file_extension": ".py",
        "mimetype": "text/x-python",
        "name": "python",
        "nbconvert_exporter": "python",
        "pygments_lexer": "ipython3",
        "version": "3.14.0"
    }
}

for item_type, content, desc in notebook_sequence:
    if item_type == 'md':
        cell = nbf.v4.new_markdown_cell(content)
        nb.cells.append(cell)
    elif item_type == 'code':
        cell = execute_and_create_cell(content, desc)
        nb.cells.append(cell)

# Validate notebook structure
print("\nValidating completed notebook using nbformat...")
nbf.validate(nb)
print("Notebook validation PASSED successfully!")

# Write notebook to disk
OUTPUT_NOTEBOOK = "PRCP-1012-GameWinnerPred.ipynb"
with open(OUTPUT_NOTEBOOK, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

file_size_kb = os.path.getsize(OUTPUT_NOTEBOOK) / 1024
total_time = time.time() - start_total

print(f"\n=======================================================")
print(f" NOTEBOOK GENERATION & EXECUTION COMPLETE")
print(f" File saved: {OUTPUT_NOTEBOOK} ({file_size_kb:.2f} KB)")
print(f" Total Cells: {len(nb.cells)} ({sum(1 for c in nb.cells if c.cell_type == 'markdown')} Markdown, {sum(1 for c in nb.cells if c.cell_type == 'code')} Code)")
print(f" Total Outputs: {sum(len(c.get('outputs', [])) for c in nb.cells)}")
print(f" Execution Duration: {total_time:.2f} seconds ({total_time / 60:.2f} minutes)")
print(f"=======================================================")
