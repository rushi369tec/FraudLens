# Run from project root: python -m tests.run_checks
import csv, json, platform
from pathlib import Path
from app import create_app

root = Path(__file__).resolve().parents[1]
model_dir = root/'model'
config = json.loads((model_dir/'config.json').read_text())
records = json.loads((model_dir/'parity_samples.json').read_text())
app = create_app()
client = app.test_client()
assert client.get('/').status_code == 200
assert client.get('/health').status_code == 200
rows=[]
for item in records:
    response=client.post('/api/predict',json=item['transaction'])
    assert response.status_code == 200, response.get_json()
    actual=response.get_json()
    delta=abs(actual['score']-item['notebook_score'])
    passed=round(actual['score'],3)==round(item['notebook_score'],3) and actual['prediction']==item['notebook_prediction']
    rows.append(dict(test=item['test_id'], kind='parity', expected_score=item['notebook_score'], score=actual['score'], prediction=actual['prediction'], latency_ms=actual['latency_ms'], status='PASS' if passed else 'FAIL', note=f'Absolute difference {delta:.9g}'))
# Independently constructed fictional records, not copied from the dataset.
# Select supported categories from the actual fitted encoder.
cat=config['category_values']
def supported(key, preferred):
    return preferred if preferred in cat[key] else cat[key][0]
base=dict(trans_date_trans_time='2020-08-14T14:23:09',dob='1984-03-12',amt=23.47,category=supported('category','grocery_pos'),gender=supported('gender','F'),state=supported('state','NY'),lat=40.7128,long=-74.0060,city_pop=8400000,merch_lat=40.7306,merch_long=-73.9352)
examples=[base,dict(base,amt=947.82,category=supported('category','shopping_net'),trans_date_trans_time='2020-09-08T02:17:33',merch_lat=34.0522,merch_long=-118.2437),dict(base,amt=74.19,category=supported('category','gas_transport'),trans_date_trans_time='2020-10-21T18:41:26',lat=41.8781,long=-87.6298,merch_lat=41.9,merch_long=-87.7,state=supported('state','IL'),city_pop=2700000)]
for i,raw in enumerate(examples,1):
    response=client.post('/api/predict',json=raw)
    assert response.status_code == 200, response.get_json()
    actual=response.get_json()
    rows.append(dict(test=f'UNSEEN_{i:02d}',kind='synthetic smoke test',expected_score='',score=actual['score'],prediction=actual['prediction'],latency_ms=actual['latency_ms'],status='PASS',note='Output returned; no ground-truth label'))
invalid=dict(base,amt=-10)
response=client.post('/predict',data=invalid)
passed=response.status_code==400 and b'cannot be negative' in response.data
rows.append(dict(test='INVALID_01',kind='invalid form',expected_score='',score='',prediction='',latency_ms='',status='PASS' if passed else 'FAIL',note=f'HTTP {response.status_code}'))
evidence=root/'evidence'; evidence.mkdir(exist_ok=True)
with (evidence/'test_results.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(evidence/'unseen_inputs.json').write_text(json.dumps(examples,indent=2))
(evidence/'machine.json').write_text(json.dumps({'platform':platform.platform(),'processor':platform.processor(),'python':platform.python_version()},indent=2))
for row in rows: print(row)
print('Evidence saved in evidence/.')
assert all(r['status']=='PASS' for r in rows), 'One or more checks failed. Investigate before submission.'
