import pickle
from flask import Flask, render_template, request
import pandas as pd

app = Flask(__name__)

# Load trained artifacts
Ridge_model = pickle.load(open('Models/RidgeModel.pkl', 'rb'))
standard_scaler = pickle.load(open('Models/StandardModel.pkl', 'rb'))
ohe = pickle.load(open('Models/OneHotEncoder.pkl', 'rb'))

@app.route("/", methods=['GET', 'POST'])
def predict_datapoint():

    if request.method == 'GET':
        return render_template('home.html', result=None)

    # -----------------------------
    # 1. Get form data and Preaparing the dataframe
    # -----------------------------
    df = pd.DataFrame({
       'age': [request.form.get('age')],
       'sex': [request.form.get('sex')],
       'bmi': [request.form.get('bmi')],
       'children': [request.form.get('children')],
       'smoker': [request.form.get('smoker')],
       'region': [request.form.get('region')],
    })
    # -----------------------------
    # 3. Label Encoding manually
    # -----------------------------
    df['sex'] = df['sex'].map({'Male': 1, 'Female': 0})
    df['smoker'] = df['smoker'].map({'Yes': 1, 'No': 0})
    # -----------------------------
    # 5. One-Hot Encoding
    # -----------------------------
    cat_cols = ['region']
    encoded = ohe.transform(df[cat_cols])
    encoded_df = pd.DataFrame(
        encoded,
        columns=ohe.get_feature_names_out(cat_cols)
    ).astype(int)

    df = pd.concat([df.drop(columns=cat_cols), encoded_df], axis=1)

    # -----------------------------
    # 6. Enforce column order (CRITICAL)
    # -----------------------------
    df = df.reindex(
        columns=standard_scaler.feature_names_in_,
        fill_value=0
    )
    # Handling for missing values
    df = df.fillna(0)
    # -----------------------------
    # 7. Feature Scaling (ONCE)
    # -----------------------------
    X_scaled = standard_scaler.transform(df)

    # -----------------------------
    # 8. Prediction
    # -----------------------------
    prediction = Ridge_model.predict(X_scaled)[0]
    return render_template('home.html', result=prediction)

