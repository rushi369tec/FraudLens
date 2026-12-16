import numpy as np
import pandas as pd
from datetime import datetime
import math

# Feature engineering copied from the supplied Milestone 2 notebook.
def create_features(frame):
    out = pd.DataFrame(index=frame.index)
    ts = frame['trans_date_trans_time']
    born = pd.to_datetime(frame['dob'],errors='coerce')
    out['amount'] = pd.to_numeric(frame['amt'],errors='coerce')
    out['log_amount'] = np.log1p(out['amount'].clip(lower=0))
    out['hour'] = ts.dt.hour.astype(float)
    out['weekday'] = ts.dt.dayofweek.astype(float)
    out['age'] = (ts-born).dt.days/365.25
    out['city_population'] = pd.to_numeric(frame['city_pop'], errors='coerce')
    out['log_city_population'] = np.log1p(out['city_population'].clip(lower=0))
    # Calculating great-circle distance between cardholder and merchant
    lat1 = np.radians(pd.to_numeric(frame['lat'],errors='coerce'))
    lon1 = np.radians(pd.to_numeric(frame['long'],errors='coerce'))
    lat2 = np.radians(pd.to_numeric(frame['merch_lat'],errors='coerce'))
    lon2 = np.radians(pd.to_numeric(frame['merch_long'],errors='coerce'))
    dlat = lat2-lat1; dlon = lon2-lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    out['merchant_distance_km'] = 6371.0*2*np.arcsin(np.sqrt(np.clip(a,0,1)))
    for col in ['category','state','gender']:
        out[col] = frame[col].fillna('Unknown').astype(str)
    return out


def prepare(raw, config, processor):
    if not isinstance(raw, dict):
        raise ValueError('Provide a transaction object.')
    record = {}
    for key in config['raw_fields']:
        value = raw.get(key)
        if value is None or str(value).strip() == '':
            raise ValueError(f'Missing field: {key}')
        if key in config['category_values']:
            if value not in config['category_values'][key]:
                raise ValueError(f'Unsupported value for {key}.')
            record[key] = value
        elif key in ('trans_date_trans_time', 'dob'):
            try:
                stamp = pd.Timestamp(value)
                if pd.isna(stamp) or stamp.tzinfo is not None:
                    raise ValueError()
                record[key] = stamp
            except (ValueError, TypeError, OverflowError):
                raise ValueError(f'Invalid date or time: {key}') from None
        else:
            try:
                number = float(value)
            except (ValueError, TypeError, OverflowError):
                raise ValueError(f'Invalid number: {key}') from None
            if not math.isfinite(number):
                raise ValueError(f'Invalid number: {key}')
            if key in ('lat','merch_lat') and abs(number) > 90:
                raise ValueError(f'{key} must be between -90 and 90.')
            if key in ('long','merch_long') and abs(number) > 180:
                raise ValueError(f'{key} must be between -180 and 180.')
            if key in ('amt','city_pop') and number < 0:
                raise ValueError(f'{key} cannot be negative.')
            if key == 'city_pop' and not number.is_integer():
                raise ValueError('City population must be a whole number.')
            record[key] = number
    if record['dob'] > record['trans_date_trans_time']:
        raise ValueError('Birth date must precede the transaction.')
    frame = pd.DataFrame([record])
    frame['trans_date_trans_time'] = pd.to_datetime(frame['trans_date_trans_time'])
    frame['dob'] = pd.to_datetime(frame['dob'])
    features = processor.transform(create_features(frame)).astype(np.float32)
    if features.shape != (1, config['input_dim']) or not np.isfinite(features).all():
        raise ValueError('Invalid encoded features.')
    return features
