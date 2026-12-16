from pathlib import Path
from flask import Flask, render_template, request, jsonify
from src.inference import Predictor

ROOT = Path(__file__).resolve().parent

def create_app(model_dir=None):
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 32 * 1024
    predictor = Predictor(model_dir or ROOT/'model')
    @app.get('/')
    def index():
        return render_template('index.html', config=predictor.config, values={}, result=None, error=None)
    @app.post('/predict')
    def predict():
        raw = request.form.to_dict()
        try:
            result = predictor.predict(raw)
            return render_template('index.html', config=predictor.config, values=raw, result=result, error=None)
        except ValueError as exc:
            return render_template('index.html', config=predictor.config, values=raw, result=None, error=str(exc)), 400
    @app.post('/api/predict')
    def api_predict():
        try:
            return jsonify(predictor.predict(request.get_json(silent=True)))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
    @app.get('/health')
    def health():
        return jsonify(status='ready', model=predictor.config['model_name'], device='cpu')
    return app

if __name__ == '__main__':
    create_app().run(host='127.0.0.1', port=5000, debug=False)
