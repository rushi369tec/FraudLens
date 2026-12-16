import json
from pathlib import Path
from time import perf_counter
import joblib
import torch
from .model import FraudMLP
from .preprocessing import prepare

class Predictor:
    def __init__(self, folder):
        folder = Path(folder)
        required = ['config.json','classes.json','best_model.pth','preprocessor.joblib']
        missing = [name for name in required if not (folder/name).is_file()]
        if missing:
            raise RuntimeError('Missing exported model files: ' + ', '.join(missing) + '. Follow README Step 1.')
        self.config = json.loads((folder/'config.json').read_text())
        self.classes = json.loads((folder/'classes.json').read_text())
        self.processor = joblib.load(folder/'preprocessor.joblib')
        if list(self.processor.get_feature_names_out()) != self.config['encoded_features']:
            raise RuntimeError('Preprocessing feature order does not match export.')
        self.model = FraudMLP(self.config['input_dim'], self.config['hidden'], self.config['dropout'])
        self.model.load_state_dict(torch.load(folder/'best_model.pth', map_location='cpu', weights_only=True))
        self.model.eval()

    def predict(self, raw):
        start = perf_counter()
        features = prepare(raw, self.config, self.processor)
        with torch.inference_mode():
            score = float(torch.sigmoid(self.model(torch.from_numpy(features))).item())
        prediction = int(score >= self.config['threshold'])
        return {'score': score, 'prediction': prediction, 'label': self.classes[str(prediction)],
                'threshold': self.config['threshold'], 'latency_ms': (perf_counter()-start)*1000}
