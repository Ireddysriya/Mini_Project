import numpy as np
from flask import Flask, request, jsonify, render_template
import pickle
import pandas as pd
import sys
import matplotlib.pyplot as plt 

app = Flask(__name__)
# model = pickle.load(open('model.pkl', 'rb'))

def predict_aqi(data: dict, filename: str) -> float:
    df = pd.DataFrame([data])
    model = pickle.load(open(filename, 'rb'))
    print("Model",model)
    return model.predict(df)[0]

@app.route('/Details')
def Details():
    return render_template('sample.html')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict',methods=['POST'])
def predict():
    '''
    For rendering results on HTML GUI
    '''
    print(request.form.to_dict(flat=True))
    # int_features = [int(x) for x in request.form.values()]
    # final_features = [np.array(int_features)]
    # prediction = model.predict(final_features)
    # # {'T': 20, 'TM': 40, 'Tm': 20, 'H': 0.05, 'PP': 0.01, 'VV': 0.02, 'V': 0.01, 'VM': 0.01}
    # output = round(prediction[0], 2)
    lasso_result=""
    linreg_result=""
    random_forest_result=""
    d_tree_result=""
    ridge_result=""
    try:
        # formData = request.json
        # print(formData)
        random_forest_result = round(float(str(predict_aqi(request.form.to_dict(flat=True), 'random-forest.pkl'))),2)
        print("randomforest",random_forest_result)
        lasso_result = round(float(str(predict_aqi(request.form.to_dict(flat=True), 'lasso.pkl'))),2)
        print("lasso_result",lasso_result)
        d_tree_result = round(float(str(predict_aqi(request.form.to_dict(flat=True), 'd-tree.pkl'))),2)
        print("d-tree_result",d_tree_result)
        ridge_result = round(float(str(predict_aqi(request.form.to_dict(flat=True), 'ridge.pkl'))),2)
        print("ridge",ridge_result)
        linreg_result = round(float(str(predict_aqi(request.form.to_dict(flat=True), 'linreg.pkl'))),2)
        print("linreg_result",linreg_result)

    except:
        print("Server Error: ",sys.exc_info())
        result = 'Server error'
    # return jsonify(result)

    return render_template('index.html', 
                           random_forest_result_txt='Predicted Air Quality Index : {}'.format(random_forest_result),
                           lasso_result_txt='Predicted Air Quality Index : {}'.format(lasso_result),
                           d_tree_result_txt='Predicted Air Quality Index : {}'.format(d_tree_result),
                            ridge_result_txt='Predicted Air Quality Index : {}'.format(ridge_result),
                           linreg_result_txt='Predicted Air Quality Index : {}'.format(linreg_result),

                           )

@app.route('/predict_api',methods=['POST'])
def predict_api():
    '''
    For direct API calls trought request
    '''
    data = request.get_json(force=True)
    prediction = model.predict([np.array(list(data.values()))])

    output = prediction[0]
    return jsonify(output)

if __name__ == "__main__":
    app.run(debug=True)

{'T': 20, 'TM': 40, 'Tm': 20, 'H': 0.05, 'PP': 0.01, 'VV': 0.02, 'V': 0.01, 'VM': 0.01}