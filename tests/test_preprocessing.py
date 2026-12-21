import pytest
import numpy as np

from preprocessing import preprocess_input, FEATURE_COLUMNS


SAMPLE_INPUT = {
    "Air temperature [K]": 298.1,
    "Process temperature [K]": 308.6,
    "Rotational speed [rpm]": 1551,
    "Torque [Nm]": 42.8,
    "Tool wear [min]": 10,
    "Type": "M"
}


def test_output_shape():
    result = preprocess_input(SAMPLE_INPUT)

    assert result.shape == (1, 9)


def test_feature_order():
    result = preprocess_input(SAMPLE_INPUT)

    assert list(result.columns) == FEATURE_COLUMNS


def test_type_encoding():
    result = preprocess_input(SAMPLE_INPUT)

    assert result["type_encoded"].iloc[0] == 1


def test_temperature_difference():
    result = preprocess_input(SAMPLE_INPUT)

    assert result["temp_diff"].iloc[0] == pytest.approx(10.5)


def test_power_calculation():
    result = preprocess_input(SAMPLE_INPUT)

    expected = 42.8 * 1551 * (2 * np.pi / 60)

    assert result["power"].iloc[0] == pytest.approx(expected)


def test_overstrain_calculation():
    result = preprocess_input(SAMPLE_INPUT)

    assert result["overstrain"].iloc[0] == pytest.approx(428)