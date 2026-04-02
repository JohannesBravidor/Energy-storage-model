from energy_storage_model.config import StorageConfig
from energy_storage_model.data import build_sample_price_series
from energy_storage_model.model import run_storage_dispatch
import pandas as pd

def test_run_storage_dispatch():
    config = StorageConfig(
        power_mw=50.0,
        energy_mwh=100.0,
        round_trip_efficiency=0.88,
        max_cycles_per_day=1.5,
        initial_soc_mwh=50.0,
    )
    
    prices = build_sample_price_series(hours=24, seed=42)
    results = run_storage_dispatch(prices=prices, config=config)

    assert isinstance(results, pd.DataFrame), "Results should be a DataFrame"
    assert "cashflow_eur" in results.columns, "Results should contain cashflow_eur column"
    assert results["cashflow_eur"].sum() >= 0, "Gross margin should be non-negative"

def test_run_storage_dispatch_with_different_config():
    config = StorageConfig(
        power_mw=100.0,
        energy_mwh=200.0,
        round_trip_efficiency=0.9,
        max_cycles_per_day=2.0,
        initial_soc_mwh=100.0,
    )
    
    prices = build_sample_price_series(hours=48, seed=24)
    results = run_storage_dispatch(prices=prices, config=config)

    assert isinstance(results, pd.DataFrame), "Results should be a DataFrame"
    assert "cashflow_eur" in results.columns, "Results should contain cashflow_eur column"
    assert results["cashflow_eur"].sum() >= 0, "Gross margin should be non-negative"