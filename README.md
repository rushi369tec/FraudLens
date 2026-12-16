# FraudLens — Milestone 3 application
Local Flask/PyTorch educational prototype for synthetic Sparkov transaction screening. Based on the supplied Milestone 2 notebook, with AI-assisted deployment code. Review and adapt the code, and acknowledge assistance in the README and assessment declaration.

## 1. Model files included
This package includes the student's actual Colab export in `model/`: weights, fitted preprocessing, configuration, class labels, validation comparison and three notebook parity references. No retraining or additional export is necessary to run this package. The original export is preserved unchanged. If you later retrain, replace all exported files together and repeat parity testing. The official test set remains reserved. Dataset source: https://www.kaggle.com/datasets/kartik2112/fraud-detection — verify and record the dataset licence. No dataset is bundled.

## 2. Run locally on Windows
Open this extracted folder in VS Code, then Terminal > New Terminal. Use a Python version compatible with the Colab export (see model/config.json). Run:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe app.py
```

Python 3.13 is recommended because the export used Python 3.13.18. Keep scikit-learn at 1.6.1, which is required by the fitted preprocessing object. If the exact exported PyTorch version is unavailable for your Windows/Python combination, install a compatible CPU PyTorch version and record the change; do not change the saved scikit-learn version casually. Verify parity before proceeding. Installation needs internet; inference does not. Open http://127.0.0.1:5000 in your browser. Keep server running. Use Ctrl+C to stop it.

## 3. Actual testing
The model weights were checked against the architecture on CPU. Full application testing must be run locally with the pinned dependencies.
In another VS Code terminal run:

```powershell
.venv\Scripts\python.exe -m tests.run_checks
```

This exercises the real Flask API, checks three notebook predictions to three decimals, submits three independently constructed synthetic examples, tests negative amount handling in the HTML route, and measures preprocessing + inference CPU time. It writes `evidence/test_results.csv`, `unseen_inputs.json` and `machine.json`. A PASS for a synthetic example means the route worked, not that a fraud label was verified. For manual browser evidence, use inputs from `evidence/unseen_inputs.json`; enter the negative amount to see the error. Also disconnect from the internet after installing dependencies to verify local operation. Never claim a test passed without executing it.

## 4. Evidence and submission
Capture actual Colab export output, input form, result, parity test terminal, unseen results, invalid input message and offline execution. Use `evidence/Milestone_3_document_outline.md` to prepare the 3–5-page PDF. Create a private GitHub repository, upload the project excluding .venv and datasets, and follow the brief's access instructions. Keep the official test dataset for final evaluation. If the final report evaluates XGBoost, evaluate deployed MLP A separately as well.

## Model choice and limitations
The original retained validation outputs show MLP A AP 0.7226 and F1 0.5655, compared with XGBoost AP 0.8001 and F1 0.5280. MLP A is the proposed deployment model because the brief requires a PyTorch deep learning application. These historical results are not new test results. The score from weighted BCE is not a calibrated probability. Synthetic data, demographic features, temporal drift and missed fraud limit real-world use. No genuine customer details should be entered. Only load trusted, locally exported joblib artefacts.

## Credits
Architecture and feature engineering reproduced from the supplied Milestone 2 notebook. Export, Flask integration, tests, interface and documentation were AI-assisted; the student must understand, test, adapt and declare them. No real-world payment decisions are supported.
