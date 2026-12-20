import os

import pytest
from hypothesis import settings

settings.register_profile("default", deadline=None)
settings.register_profile("dev", deadline=None)
if os.environ.get("HYPOTHESIS_PROFILE"):
    settings.load_profile(os.environ["HYPOTHESIS_PROFILE"])

from src.model import load_sc_data
from src.predict_optimize import HISTORY_PATH, SYNTHETIC_HISTORY_PATH, load_retail_history, run_live_plan, run_predict_then_optimize
from src.stress_test import run_stress_suite


@pytest.fixture(scope="session")
def default_sc_data() -> dict:
    return load_sc_data()


@pytest.fixture(scope="session")
def pto_synthetic() -> dict:
    return run_predict_then_optimize(service_level=0.95, mip_rel_gap=5e-3, history_df=load_retail_history(SYNTHETIC_HISTORY_PATH))


@pytest.fixture(scope="session")
def pto_uci(default_sc_data) -> dict:
    df = load_retail_history(HISTORY_PATH)
    return run_predict_then_optimize(service_level=0.95, mip_rel_gap=5e-3, history_df=df, base_data=default_sc_data)


@pytest.fixture(scope="session")
def live_default(default_sc_data) -> dict:
    return run_live_plan(service_level=0.95, mip_rel_gap=5e-3, base_data=default_sc_data)


@pytest.fixture(scope="session")
def stress_default(default_sc_data) -> dict:
    return run_stress_suite(default_sc_data)
