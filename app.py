from flask import Flask, render_template, request, jsonify
import pandas as pd
import os
import numpy as np
import traceback

from data_pipeline import transform_user_input, run_data_pipeline
from explainability import explain_instance

app = Flask(__name__)

# -------------------------------------------------
# Load reference columns once
# -------------------------------------------------
print("Loading reference columns...")
X_ref, _ = run_data_pipeline(show_overview=False)
REFERENCE_COLUMNS = X_ref.columns.tolist()
print(f"✓ Loaded {len(REFERENCE_COLUMNS)} columns")


@app.route('/')
def home():
    return render_template('index.html')


# -------------------------------------------------
# Utility: numpy → native Python
# -------------------------------------------------
def convert_to_native_types(obj):
    if isinstance(obj, dict):
        return {k: convert_to_native_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native_types(i) for i in obj]
    elif isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# -------------------------------------------------
# Prediction Endpoint
# -------------------------------------------------
@app.route('/predict', methods=['POST'])
def predict():
    print("\n" + "=" * 60)
    print("NEW PREDICTION REQUEST")
    print("=" * 60)

    try:
        # -------------------------------------------------
        # 1. Parse & normalize form data
        # -------------------------------------------------
        print("[1] Parsing and normalizing form data...")

        def normalize_yes_no(val):
            return val.strip().title()

        data = {
            'Age': [int(request.form['age'])],
            'Income': [float(request.form['income'])],
            'LoanAmount': [float(request.form['loan_amount'])],
            'CreditScore': [int(request.form['credit_score'])],
            'MonthsEmployed': [int(request.form['months_employed'])],
            'NumCreditLines': [int(request.form['num_credit_lines'])],
            'InterestRate': [float(request.form['interest_rate']) / 100],
            'LoanTerm': [int(request.form['loan_term'])],
            'DTIRatio': [float(request.form['dti_ratio']) / 100],
            'Education': [request.form['education'].strip()],
            'EmploymentType': [request.form['employment_type'].strip()],
            'MaritalStatus': [request.form['marital_status'].strip()],
            'HasMortgage': [normalize_yes_no(request.form['has_mortgage'])],
            'HasDependents': [normalize_yes_no(request.form['has_dependents'])],
            'LoanPurpose': [request.form['loan_purpose'].strip()],
            'HasCoSigner': [normalize_yes_no(request.form['has_cosigner'])]
        }

        print("✓ Parsed & normalized successfully")

        # -------------------------------------------------
        # 2. Create DataFrame
        # -------------------------------------------------
        print("[2] Creating DataFrame...")
        user_df = pd.DataFrame(data)
        print(user_df)
        print("✓ DataFrame created")

        # -------------------------------------------------
        # 3. Transform using training pipeline
        # -------------------------------------------------
        print("[3] Transforming features...")
        transformed_df = transform_user_input(user_df, REFERENCE_COLUMNS)
        print(f"✓ Transformed shape: {transformed_df.shape}")

        # -------------------------------------------------
        # 4. DEBUG: Verify co-signer encoding
        # -------------------------------------------------
        cosigner_cols = transformed_df.filter(like="HasCoSigner")
        if not cosigner_cols.empty:
            print("[DEBUG] Encoded HasCoSigner columns:")
            print(cosigner_cols.iloc[0].to_dict())
        else:
            print("[DEBUG] No HasCoSigner columns found in encoded data")

        # -------------------------------------------------
        # 5. Explain prediction
        # -------------------------------------------------
        print("[4] Generating explanation...")
        result = explain_instance(transformed_df)
        print("✓ Explanation complete")

        # -------------------------------------------------
        # 6. Convert numpy types
        # -------------------------------------------------
        print("[5] Converting numpy types...")
        result = convert_to_native_types(result)
        print("✓ Conversion complete")

        print("=" * 60)
        print("SUCCESS - Returning response")
        print("=" * 60 + "\n")

        return jsonify({
            'success': True,
            'result': result
        })

    except Exception as e:
        print(f"\n✗ ERROR: {type(e).__name__}")
        print(f"Message: {str(e)}")
        traceback.print_exc()
        print("=" * 60 + "\n")

        return jsonify({
            'success': False,
            'error': f'{type(e).__name__}: {str(e)}'
        }), 500


# -------------------------------------------------
# App Entry
# -------------------------------------------------
if __name__ == '__main__':
    os.makedirs('static/plots', exist_ok=True)

    print("\n" + "=" * 60)
    print("FLASK SERVER STARTING")
    print("URL: http://127.0.0.1:5000")
    print("=" * 60 + "\n")

    app.run(debug=True, port=5000)
