import pandas as pd
import numpy as np

TYPE_MAPPING = {
    'L': 0,
    'M': 1,
    'H': 2
}

FEATURE_COLUMNS = [
    'Air temperature [K]',
    'Process temperature [K]',
    'Rotational speed [rpm]',
    'Torque [Nm]',
    'Tool wear [min]',
    'type_encoded',
    'temp_diff',
    'power',
    'overstrain'
]

def preprocess_input(data):
    df = pd.DataFrame([data])

    df['type_encoded'] = df['Type'].map(TYPE_MAPPING)

    df['temp_diff'] = (
        df['Process temperature [K]'] -
        df['Air temperature [K]']
    )

    df['power'] = (
        df['Torque [Nm]'] *
        df['Rotational speed [rpm]'] *
        (2 * np.pi / 60)
    )

    df['overstrain'] = (
        df['Tool wear [min]'] *
        df['Torque [Nm]']
    )

    return df[FEATURE_COLUMNS]
