from __future__ import annotations

import pandas as pd

from energy_storage_model.notebook_imports import run_asset_study


def _configure_pandas_display() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.width", 220)
    pd.set_option("display.expand_frame_repr", False)
    pd.set_option("display.max_colwidth", 40)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")


def main() -> None:
    _configure_pandas_display()

    user_run_config = {
        "timeline": {
            "start": "2025-04-01 06:00:00",
            "end": "2026-03-31 06:00:00",
            "freq": "1D",
            "day_start_hour": 6,
        },
        "market": {
            "asset_type": "gas_storage",
            "curve_type": "gas_seasonal",
            "price_model": "log_ou",
            "allow_negative_prices": False,
            "alpha": 12.0,
            "sigma": 0.90,
            "average_price_level": 42.0,
            "summer_winter_spread": 18.0,
            "weekday_weekend_spread": 1.5,
            "morning_peak_height": 0.0,
            "morning_peak_center_hour": 8.0,
            "morning_peak_width_hours": 1.5,
            "duck_depth": 0.0,
            "duck_center_hour": 13.0,
            "duck_width_hours": 2.0,
            "evening_peak_height": 0.0,
            "evening_peak_center_hour": 19.0,
            "evening_peak_width_hours": 2.0,
        },
        "monte_carlo": {
            "n_train_paths": 100,
            "n_eval_paths": 100,
            "rng": "sobol",
            "antithetic": True,
            "seed_train": 42,
            "seed_eval": 43,
        },
        "contracts": {
            "no_min_fill": {
                "asset_type": "gas_storage",
                "start": "2025-04-01 06:00:00",
                "end": "2026-03-31 06:00:00",
                "start_inventory": 0.0,
                "end_inventory": 0.0,
                "min_inventory": 0.0,
                "max_inventory": 250000.0,
                "inventory_grid_step": 2500.0,
                "max_injection_rate": 2500.0,
                "max_withdrawal_rate": 7500.0,
                "rate_unit": "per_day",
                "inj_cost_pct": 0.0,
                "wd_cost_pct": 0.0,
                "inj_cost_fixed": 0.0,
                "wd_cost_fixed": 0.0,
                "interest_rate": 0.0,
                "terminal_penalty_per_unit": 100000.0,
                "min_fill_schedule": {},
                "charge_efficiency": 1.0,
                "discharge_efficiency": 1.0,
                "degradation_model": "none",
                "throughput_cost_per_mwh": 0.0,
                "power_stress_cost_per_mwh": 0.0,
                "power_stress_exponent": 2.0,
                "soc_stress_cost_per_mwh": 0.0,
                "soc_stress_exponent": 2.0,
                "calendar_high_soc_cost_per_mwh_per_hour": 0.0,
                "high_soc_threshold": 0.80,
                "gas_financing_enabled": True,
                "gas_financing_rate": 0.08,
                "tolling_fee_enabled": True,
                "tolling_fee_mode": "fixed_monthly",
                "tolling_fee_value": 150000.0,
            },
            "min_fill": {
                "asset_type": "gas_storage",
                "start": "2025-04-01 06:00:00",
                "end": "2026-03-31 06:00:00",
                "start_inventory": 0.0,
                "end_inventory": 0.0,
                "min_inventory": 0.0,
                "max_inventory": 250000.0,
                "inventory_grid_step": 2500.0,
                "max_injection_rate": 2500.0,
                "max_withdrawal_rate": 7500.0,
                "rate_unit": "per_day",
                "inj_cost_pct": 0.0,
                "wd_cost_pct": 0.0,
                "inj_cost_fixed": 0.0,
                "wd_cost_fixed": 0.0,
                "interest_rate": 0.0,
                "terminal_penalty_per_unit": 100000.0,
                "min_fill_schedule": {
                    "2025-11-01 06:00:00": 0.90,
                    "2026-02-01 06:00:00": 0.60,
                },
                "charge_efficiency": 1.0,
                "discharge_efficiency": 1.0,
                "degradation_model": "none",
                "throughput_cost_per_mwh": 0.0,
                "power_stress_cost_per_mwh": 0.0,
                "power_stress_exponent": 2.0,
                "soc_stress_cost_per_mwh": 0.0,
                "soc_stress_exponent": 2.0,
                "calendar_high_soc_cost_per_mwh_per_hour": 0.0,
                "high_soc_threshold": 0.80,
                "gas_financing_enabled": True,
                "gas_financing_rate": 0.08,
                "tolling_fee_enabled": True,
                "tolling_fee_mode": "fixed_monthly",
                "tolling_fee_value": 150000.0,
            },
        },
        "outputs": {
            "directory": "outputs_gas_storage",
            "save_charts": True,
            "show_charts": True,
            "inventory_charts": True,
            "delta_charts": True,
            "histograms": True,
            "value_comparison": True,
            "crosscheck_tables": True,
            "parameter_sensitivities": False,
            "spot_path_charts": True,
            "accounting_enabled": True,
            "fifo_valuation_charts": True,
            "cumulative_cashflow_charts": True,
            "include_degradation_in_fifo_cost": False,
            "progress": True,
        },
        "execution": {
            "scenarios": {
                "low_vol": {"sigma": 0.60},
                "high_vol": {"sigma": 1.20},
            },
            "compare_contracts": ["no_min_fill", "min_fill"],
            "reuse_market_paths": True,
            "mode": "dev",
            "sensitivity_grids": {
                "alpha": [6.0, 12.0, 18.0],
                "sigma": [0.60, 0.90, 1.20],
                "summer_winter_spread": [10.0, 18.0, 26.0],
            },
        },
        "rolling_valuation": {
            "enabled": True,
            "valuation_date": "2025-11-15 06:00:00",
            "scenario_name": "high_vol",
            "realized_path_index": 0,
            "future_n_train_paths": 100,
            "future_n_eval_paths": 100,
            "mode": "reoptimize",
            "show_future_sample_paths": True,
            "future_sample_count": 20,
        },
    }

    study = run_asset_study(user_run_config)
    print("Notebook study executed.")
    print("Keys:", list(study.keys()))


if __name__ == "__main__":
    main()