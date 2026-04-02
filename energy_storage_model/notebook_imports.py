# Auto-generated from LSMC_storage_dynamic_20260402_JBR.ipynb

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import copy
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import erfinv
from scipy.stats import qmc
from tqdm.auto import tqdm
from cycler import cycler

Array = np.ndarray


@dataclass(frozen=True)
class TimelineConfig:
    start: pd.Timestamp
    end: pd.Timestamp
    freq: str
    day_start_hour: int
    dt: Array
    inventory_datetimes: list[pd.Timestamp]


@dataclass
class InventoryState:
    active_step_indices: Array
    active_inventory_indices: Array
    event_min_inventory: Array
    min_inventory_by_step: Array

    @property
    def n_steps(self) -> int:
        return len(self.active_step_indices)

    @property
    def n_inventory_points(self) -> int:
        return len(self.active_inventory_indices)

    def active_inventory_datetimes(self) -> Array:
        return self.active_inventory_indices


@dataclass
class MarketConfig:
    asset_type: str
    curve_type: str
    price_model: str
    allow_negative_prices: bool

    alpha: float
    sigma: float

    average_price_level: float
    summer_winter_spread: float
    weekday_weekend_spread: float

    morning_peak_height: float
    morning_peak_center_hour: float
    morning_peak_width_hours: float

    duck_depth: float
    duck_center_hour: float
    duck_width_hours: float

    evening_peak_height: float
    evening_peak_center_hour: float
    evening_peak_width_hours: float


@dataclass
class MonteCarloConfig:
    n_train_paths: int
    n_eval_paths: int
    rng: str
    antithetic: bool
    seed_train: int
    seed_eval: int


@dataclass
class ContractConfig:
    name: str
    asset_type: str

    start: pd.Timestamp
    end: pd.Timestamp

    start_inventory: float
    end_inventory: float

    min_inventory: float
    max_inventory: float
    inventory_grid_step: float

    max_injection_rate: float
    max_withdrawal_rate: float
    rate_unit: str

    inj_cost_pct: float
    wd_cost_pct: float
    inj_cost_fixed: float
    wd_cost_fixed: float

    interest_rate: float
    terminal_penalty_per_unit: float

    min_fill_schedule: dict[pd.Timestamp, float]

    charge_efficiency: float
    discharge_efficiency: float

    degradation_model: str
    throughput_cost_per_mwh: float
    power_stress_cost_per_mwh: float
    power_stress_exponent: float
    soc_stress_cost_per_mwh: float
    soc_stress_exponent: float
    calendar_high_soc_cost_per_mwh_per_hour: float
    high_soc_threshold: float

    gas_financing_enabled: bool
    gas_financing_rate: float

    tolling_fee_enabled: bool
    tolling_fee_mode: str
    tolling_fee_value: float


@dataclass
class OutputConfig:
    directory: str
    save_charts: bool
    show_charts: bool

    inventory_charts: bool
    delta_charts: bool
    histograms: bool
    value_comparison: bool
    crosscheck_tables: bool
    parameter_sensitivities: bool
    spot_path_charts: bool

    accounting_enabled: bool
    fifo_valuation_charts: bool
    cumulative_cashflow_charts: bool
    include_degradation_in_fifo_cost: bool

    progress: bool


@dataclass
class ExecutionConfig:
    scenarios: dict[str, dict]
    compare_contracts: list[str]
    reuse_market_paths: bool
    mode: str
    sensitivity_grids: dict[str, list[float]] | None


@dataclass
class RollingValuationConfig:
    enabled: bool
    valuation_date: pd.Timestamp
    scenario_name: str
    realized_path_index: int
    future_n_train_paths: int
    future_n_eval_paths: int
    mode: str
    show_future_sample_paths: bool
    future_sample_count: int


@dataclass
class RunConfig:
    timeline: TimelineConfig
    market: MarketConfig
    monte_carlo: MonteCarloConfig
    contracts: dict[str, ContractConfig]
    outputs: OutputConfig
    execution: ExecutionConfig
    rolling_valuation: RollingValuationConfig | None


@dataclass(frozen=True)
class MarketScenario:
    name: str
    timeline: TimelineConfig
    market_config: MarketConfig
    monte_carlo_config: MonteCarloConfig
    forward_curve: Array
    train_spot_paths: Array
    eval_spot_paths: Array


@dataclass(frozen=True)
class ContractGrid:
    name: str
    contract: ContractConfig
    timeline: TimelineConfig

    step_mask: Array
    inventory_mask: Array

    step_injection_caps: Array
    step_withdrawal_caps: Array

    active_step_indices: Array
    active_inventory_indices: Array

    inventory_grid: Array

    event_min_inventory: Array
    min_inventory_by_step: Array

    @property
    def n_steps(self) -> int:
        return len(self.active_step_indices)

    @property
    def n_inventory_points(self) -> int:
        return len(self.active_inventory_indices)

    def active_inventory_datetimes(self) -> Array:
        return np.array(self.timeline.inventory_datetimes, dtype="datetime64[ns]")[self.active_inventory_indices]

    def active_step_datetimes(self) -> Array:
        return np.array(self.timeline.inventory_datetimes[:-1], dtype="datetime64[ns]")[self.active_step_indices]


@dataclass(frozen=True)
class DegradationBreakdown:
    throughput: float
    power_stress: float
    soc_stress: float
    calendar_high_soc: float

    @property
    def total(self) -> float:
        return self.throughput + self.power_stress + self.soc_stress + self.calendar_high_soc


@dataclass
class Policy:
    continuation_betas: list[list[Array]]


@dataclass
class StorageValuationResult:
    name: str
    value: float
    inventory_paths: Array
    exercise_paths: Array
    cashflows: Array
    policy: Policy | None
    intrinsic_inventory: Array | None = None
    intrinsic_exercise: Array | None = None


@dataclass
class RollingValuationState:
    valuation_date: pd.Timestamp
    valuation_index_full: int

    contract_name: str
    scenario_name: str
    realized_path_index: int

    realized_spot_full: Array
    realized_inventory_full: Array
    realized_exercise_full: Array

    realized_spot_to_date: Array
    realized_inventory_to_date: Array
    realized_exercise_to_date: Array

    current_spot: float
    current_inventory: float

    realized_accounting_df: pd.DataFrame


@dataclass
class ResidualValuationSetup:
    residual_timeline: TimelineConfig
    residual_market: MarketConfig
    residual_mc: MonteCarloConfig

    residual_contract: ContractConfig
    residual_contract_grid: ContractGrid

    conditional_forward_curve: Array


@dataclass
class RollingValuationResult:
    state: RollingValuationState
    setup: ResidualValuationSetup

    residual_intrinsic: StorageValuationResult
    residual_extrinsic: StorageValuationResult
    residual_market_scenario: MarketScenario

    stitched_price_df: pd.DataFrame
    stitched_inventory_df: pd.DataFrame
    stitched_delta_df: pd.DataFrame
    stitched_cashflow_df: pd.DataFrame

    fifo_valuation_df: pd.DataFrame | None = None
    cumulative_cashflow_df: pd.DataFrame | None = None


class ProgressTracker:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._bar = None

    def start_pipeline(self, total_steps: int, desc: str = "Progress") -> None:
        if self.enabled:
            self._bar = tqdm(total=total_steps, desc=desc, leave=True)

    def finish_pipeline(self) -> None:
        if self._bar is not None:
            remaining = self._bar.total - self._bar.n
            if remaining > 0:
                self._bar.update(remaining)
            self._bar.close()
            self._bar = None

    def stage(self, text: str) -> None:
        if self.enabled:
            print(text)
            if self._bar is not None and self._bar.n < self._bar.total:
                self._bar.update(1)

    def iterator(self, iterable: Iterable[Any], desc: str | None = None, total: int | None = None):
        if not self.enabled:
            return iterable
        return tqdm(iterable, desc=desc, total=total, leave=True)


def build_timeline(cfg: dict) -> TimelineConfig:
    start = pd.Timestamp(cfg["start"])
    end = pd.Timestamp(cfg["end"])
    freq = str(cfg["freq"]).lower()
    day_start_hour = int(cfg.get("day_start_hour", 0))

    if start >= end:
        raise ValueError("timeline start must be before end")

    dates = list(pd.date_range(start=start, end=end, freq=freq))
    if len(dates) < 2:
        raise ValueError("timeline must have at least 2 points")
    if dates[-1] != end:
        dates.append(end)

    dt = np.diff(pd.Series(dates).astype("int64") / 1e9) / (365.0 * 24.0 * 3600.0)

    return TimelineConfig(
        start=start,
        end=end,
        freq=freq,
        day_start_hour=day_start_hour,
        dt=np.asarray(dt, dtype=float),
        inventory_datetimes=dates,
    )

def build_market_config(cfg: dict) -> MarketConfig:
    return MarketConfig(
        asset_type=str(cfg["asset_type"]),
        curve_type=str(cfg["curve_type"]),
        price_model=str(cfg.get("price_model", "log_ou")),
        allow_negative_prices=bool(cfg.get("allow_negative_prices", False)),
        alpha=float(cfg["alpha"]),
        sigma=float(cfg["sigma"]),
        average_price_level=float(cfg.get("average_price_level", 0.0)),
        summer_winter_spread=float(cfg.get("summer_winter_spread", 0.0)),
        weekday_weekend_spread=float(cfg.get("weekday_weekend_spread", 0.0)),
        morning_peak_height=float(cfg.get("morning_peak_height", 0.0)),
        morning_peak_center_hour=float(cfg.get("morning_peak_center_hour", 8.0)),
        morning_peak_width_hours=float(cfg.get("morning_peak_width_hours", 1.5)),
        duck_depth=float(cfg.get("duck_depth", 0.0)),
        duck_center_hour=float(cfg.get("duck_center_hour", 13.0)),
        duck_width_hours=float(cfg.get("duck_width_hours", 2.0)),
        evening_peak_height=float(cfg.get("evening_peak_height", 0.0)),
        evening_peak_center_hour=float(cfg.get("evening_peak_center_hour", 19.0)),
        evening_peak_width_hours=float(cfg.get("evening_peak_width_hours", 2.0)),
    )

def build_mc_config(cfg: dict) -> MonteCarloConfig:
    return MonteCarloConfig(
        n_train_paths=int(cfg["n_train_paths"]),
        n_eval_paths=int(cfg["n_eval_paths"]),
        rng=str(cfg["rng"]),
        antithetic=bool(cfg["antithetic"]),
        seed_train=int(cfg["seed_train"]),
        seed_eval=int(cfg["seed_eval"]),
    )

def build_contracts(cfg: dict) -> dict[str, ContractConfig]:
    out: dict[str, ContractConfig] = {}

    for name, c in cfg.items():
        schedule = {
            pd.Timestamp(k): float(v)
            for k, v in c.get("min_fill_schedule", {}).items()
        }

        out[name] = ContractConfig(
            name=name,
            asset_type=str(c["asset_type"]),
            start=pd.Timestamp(c["start"]),
            end=pd.Timestamp(c["end"]),
            start_inventory=float(c["start_inventory"]),
            end_inventory=float(c["end_inventory"]),
            min_inventory=float(c["min_inventory"]),
            max_inventory=float(c["max_inventory"]),
            inventory_grid_step=float(c["inventory_grid_step"]),
            max_injection_rate=float(c["max_injection_rate"]),
            max_withdrawal_rate=float(c["max_withdrawal_rate"]),
            rate_unit=str(c["rate_unit"]),
            inj_cost_pct=float(c.get("inj_cost_pct", 0.0)),
            wd_cost_pct=float(c.get("wd_cost_pct", 0.0)),
            inj_cost_fixed=float(c.get("inj_cost_fixed", 0.0)),
            wd_cost_fixed=float(c.get("wd_cost_fixed", 0.0)),
            interest_rate=float(c.get("interest_rate", 0.0)),
            terminal_penalty_per_unit=float(c.get("terminal_penalty_per_unit", 0.0)),
            min_fill_schedule=schedule,
            charge_efficiency=float(c.get("charge_efficiency", 1.0)),
            discharge_efficiency=float(c.get("discharge_efficiency", 1.0)),
            degradation_model=str(c.get("degradation_model", "none")),
            throughput_cost_per_mwh=float(c.get("throughput_cost_per_mwh", 0.0)),
            power_stress_cost_per_mwh=float(c.get("power_stress_cost_per_mwh", 0.0)),
            power_stress_exponent=float(c.get("power_stress_exponent", 2.0)),
            soc_stress_cost_per_mwh=float(c.get("soc_stress_cost_per_mwh", 0.0)),
            soc_stress_exponent=float(c.get("soc_stress_exponent", 2.0)),
            calendar_high_soc_cost_per_mwh_per_hour=float(c.get("calendar_high_soc_cost_per_mwh_per_hour", 0.0)),
            high_soc_threshold=float(c.get("high_soc_threshold", 0.80)),
            gas_financing_enabled=bool(c.get("gas_financing_enabled", False)),
            gas_financing_rate=float(c.get("gas_financing_rate", 0.0)),
            tolling_fee_enabled=bool(c.get("tolling_fee_enabled", False)),
            tolling_fee_mode=str(c.get("tolling_fee_mode", "fixed_monthly")),
            tolling_fee_value=float(c.get("tolling_fee_value", 0.0)),
        )

    return out

def build_output_config(cfg: dict) -> OutputConfig:
    return OutputConfig(
        directory=str(cfg["directory"]),
        save_charts=bool(cfg["save_charts"]),
        show_charts=bool(cfg["show_charts"]),
        inventory_charts=bool(cfg["inventory_charts"]),
        delta_charts=bool(cfg["delta_charts"]),
        histograms=bool(cfg["histograms"]),
        value_comparison=bool(cfg["value_comparison"]),
        crosscheck_tables=bool(cfg["crosscheck_tables"]),
        parameter_sensitivities=bool(cfg["parameter_sensitivities"]),
        spot_path_charts=bool(cfg["spot_path_charts"]),
        accounting_enabled=bool(cfg.get("accounting_enabled", False)),
        fifo_valuation_charts=bool(cfg.get("fifo_valuation_charts", False)),
        cumulative_cashflow_charts=bool(cfg.get("cumulative_cashflow_charts", False)),
        include_degradation_in_fifo_cost=bool(cfg.get("include_degradation_in_fifo_cost", False)),
        progress=bool(cfg["progress"]),
    )

def build_execution_config(cfg: dict) -> ExecutionConfig:
    return ExecutionConfig(
        scenarios=cfg["scenarios"],
        compare_contracts=cfg["compare_contracts"],
        reuse_market_paths=bool(cfg["reuse_market_paths"]),
        mode=str(cfg["mode"]),
        sensitivity_grids=cfg.get("sensitivity_grids"),
    )

def build_rolling_valuation_config(cfg: dict | None) -> RollingValuationConfig | None:
    if cfg is None:
        return None

    return RollingValuationConfig(
        enabled=bool(cfg.get("enabled", False)),
        valuation_date=pd.Timestamp(cfg["valuation_date"]),
        scenario_name=str(cfg["scenario_name"]),
        realized_path_index=int(cfg.get("realized_path_index", 0)),
        future_n_train_paths=int(cfg.get("future_n_train_paths", 100)),
        future_n_eval_paths=int(cfg.get("future_n_eval_paths", 100)),
        mode=str(cfg.get("mode", "reoptimize")),
        show_future_sample_paths=bool(cfg.get("show_future_sample_paths", True)),
        future_sample_count=int(cfg.get("future_sample_count", 20)),
    )

def normalize_run_config(user_cfg: dict) -> RunConfig:
    timeline = build_timeline(user_cfg["timeline"])
    market = build_market_config(user_cfg["market"])
    mc = build_mc_config(user_cfg["monte_carlo"])
    contracts = build_contracts(user_cfg["contracts"])
    outputs = build_output_config(user_cfg["outputs"])
    execution = build_execution_config(user_cfg["execution"])
    rolling = build_rolling_valuation_config(user_cfg.get("rolling_valuation"))

    if market.price_model not in {"log_ou", "ou"}:
        raise ValueError("price_model must be 'log_ou' or 'ou'")
    if market.price_model == "log_ou" and market.allow_negative_prices:
        raise ValueError("allow_negative_prices=True is incompatible with price_model='log_ou'")

    for name, c in contracts.items():
        if c.start < timeline.start or c.end > timeline.end:
            raise ValueError(f"Contract '{name}' must lie within master timeline")
        if not (0.0 < c.charge_efficiency <= 1.0):
            raise ValueError(f"Contract '{name}' has invalid charge_efficiency")
        if not (0.0 < c.discharge_efficiency <= 1.0):
            raise ValueError(f"Contract '{name}' has invalid discharge_efficiency")
        if c.min_inventory > c.max_inventory:
            raise ValueError(f"Contract '{name}' has min_inventory > max_inventory")
        if c.start_inventory < c.min_inventory or c.start_inventory > c.max_inventory:
            raise ValueError(f"Contract '{name}' has invalid start_inventory")
        if c.end_inventory < c.min_inventory or c.end_inventory > c.max_inventory:
            raise ValueError(f"Contract '{name}' has invalid end_inventory")
        if c.degradation_model not in {"none", "throughput", "stress_aware"}:
            raise ValueError(f"Contract '{name}' has invalid degradation_model")
        if c.gas_financing_rate < 0.0:
            raise ValueError(f"Contract '{name}' has negative gas_financing_rate")
        if c.tolling_fee_mode not in {"fixed_daily", "fixed_monthly", "fixed_annual"}:
            raise ValueError(f"Contract '{name}' has invalid tolling_fee_mode")
        if c.tolling_fee_value < 0.0:
            raise ValueError(f"Contract '{name}' has negative tolling_fee_value")
        if c.asset_type != "gas_storage" and c.gas_financing_enabled:
            raise ValueError(f"Contract '{name}' enables gas financing but is not a gas_storage")

    for name in execution.compare_contracts:
        if name not in contracts:
            raise ValueError(f"Unknown contract '{name}' in execution config")

    if not execution.scenarios:
        raise ValueError("At least one scenario must be defined")

    if rolling is not None and rolling.enabled:
        if rolling.valuation_date < timeline.start or rolling.valuation_date > timeline.end:
            raise ValueError("rolling valuation date must lie inside master timeline")
        if rolling.scenario_name not in execution.scenarios:
            raise ValueError("rolling scenario_name not found in execution scenarios")
        if rolling.mode not in {"reoptimize"}:
            raise ValueError("unsupported rolling mode")

    return RunConfig(
        timeline=timeline,
        market=market,
        monte_carlo=mc,
        contracts=contracts,
        outputs=outputs,
        execution=execution,
        rolling_valuation=rolling,
    )

def global_min_max(arrays: list[Array]) -> tuple[float, float]:
    mins = [float(np.min(np.asarray(a, dtype=float))) for a in arrays]
    maxs = [float(np.max(np.asarray(a, dtype=float))) for a in arrays]
    return min(mins), max(maxs)

def choose_display_scale(values: Array) -> tuple[float, str]:
    vmax = float(np.max(np.abs(np.asarray(values, dtype=float))))
    if vmax >= 1e6:
        return 1e6, "million"
    if vmax >= 1e3:
        return 1e3, "thousand"
    return 1.0, "unit"

def _ensure_output_dir(cfg: RunConfig) -> Path:
    outdir = Path(cfg.outputs.directory)
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir

BASF_PALETTE = {
    "dark_blue": "#003B6F",
    "blue": "#004A96",
    "light_blue": "#009FDA",
    "green": "#00793A",
    "lime": "#65AC1E",
    "orange": "#F39500",
    "yellow": "#FDC300",
    "red": "#C5003E",
    "charcoal": "#2F3B45",
    "gray": "#6E7B8B",
    "light_gray": "#D9E2E8",
}

BASF_CYCLE = [
    BASF_PALETTE["blue"],
    BASF_PALETTE["light_blue"],
    BASF_PALETTE["green"],
    BASF_PALETTE["orange"],
    BASF_PALETTE["lime"],
    BASF_PALETTE["red"],
    BASF_PALETTE["gray"],
    BASF_PALETTE["dark_blue"],
]

BASF_METRIC_COLORS = {
    "spot": BASF_PALETTE["blue"],
    "forward": BASF_PALETTE["light_blue"],
    "mean": BASF_PALETTE["gray"],
    "inventory": BASF_PALETTE["green"],
    "lower": BASF_PALETTE["blue"],
    "upper": BASF_PALETTE["orange"],
    "envelope_fill": BASF_PALETTE["light_gray"],
    "future_fill": BASF_PALETTE["lime"],
    "inj": BASF_PALETTE["orange"],
    "wd": BASF_PALETTE["red"],
    "net": BASF_PALETTE["charcoal"],
    "trade": BASF_PALETTE["blue"],
    "gross_pnl": BASF_PALETTE["green"],
    "financing": BASF_PALETTE["gray"],
    "tolling": BASF_PALETTE["orange"],
    "degradation": BASF_PALETTE["yellow"],
    "net_pnl": BASF_PALETTE["light_blue"],
    "net_cashflow": BASF_PALETTE["dark_blue"],
    "fifo_qty": BASF_PALETTE["blue"],
    "fifo_value": BASF_PALETTE["blue"],
    "mtm_value": BASF_PALETTE["light_blue"],
}


def _metric_color(name: str) -> str:
    return BASF_METRIC_COLORS[name]


def _period_linestyle(period: str, alternate: bool = False) -> str:
    if period == "past":
        return "-"
    return ":" if alternate else "--"


def _finite_concat(*arrays: Array) -> Array:
    parts: list[Array] = []
    for arr in arrays:
        a = np.asarray(arr, dtype=float).reshape(-1)
        a = a[np.isfinite(a)]
        if a.size > 0:
            parts.append(a)
    if not parts:
        return np.array([0.0], dtype=float)
    return np.concatenate(parts)


def _plot_metric(
    ax,
    x,
    y,
    *,
    label: str,
    metric: str,
    period: str = "past",
    linewidth: float = 2.0,
    alpha: float = 1.0,
    alternate_future: bool = False,
    **kwargs,
):
    return ax.plot(
        x,
        y,
        color=_metric_color(metric),
        linestyle=_period_linestyle(period, alternate_future),
        linewidth=linewidth,
        alpha=alpha,
        label=label,
        **kwargs,
    )[0]


def _contract_palette_color(idx: int) -> str:
    return BASF_CYCLE[idx % len(BASF_CYCLE)]


def _rolling_label(rolling_result: RollingValuationResult) -> str:
    return (
        f"{rolling_result.state.contract_name} / "
        f"{rolling_result.state.scenario_name} / "
        f"{pd.Timestamp(rolling_result.state.valuation_date).strftime('%Y-%m-%d')}"
    )


def set_paper_plot_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "cm",
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 12,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "axes.prop_cycle": cycler(color=BASF_CYCLE),
        "savefig.dpi": 180,
        "figure.dpi": 140,
    })

def set_report_plot_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "cm",
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 8,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "figure.titlesize": 12,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "axes.prop_cycle": cycler(color=BASF_CYCLE),
        "savefig.dpi": 180,
        "figure.dpi": 140,
    })

def _uniform_to_normal(u: Array) -> Array:
    uu = np.clip(np.asarray(u, dtype=float), 1e-12, 1.0 - 1e-12)
    return np.sqrt(2.0) * erfinv(2.0 * uu - 1.0)

def generate_uniforms_random(n_paths: int, n_steps: int, seed: int) -> Array:
    rng = np.random.default_rng(seed)
    return rng.uniform(1e-12, 1.0 - 1e-12, size=(n_paths, n_steps))

def generate_uniforms_sobol(n_paths: int, n_steps: int, seed: int) -> Array:
    if n_steps <= 0:
        return np.empty((n_paths, 0), dtype=float)
    engine = qmc.Sobol(d=n_steps, scramble=True, seed=seed)
    m = int(math.ceil(math.log2(max(1, n_paths))))
    u = engine.random_base2(m=m)
    return np.clip(u[:n_paths], 1e-12, 1.0 - 1e-12)

def generate_uniforms_halton(n_paths: int, n_steps: int, seed: int) -> Array:
    if n_steps <= 0:
        return np.empty((n_paths, 0), dtype=float)
    engine = qmc.Halton(d=n_steps, scramble=True, seed=seed)
    u = engine.random(n=n_paths)
    return np.clip(u, 1e-12, 1.0 - 1e-12)

def generate_standard_normals(
    n_paths: int,
    n_steps: int,
    rng_name: str,
    seed: int,
    antithetic: bool = False,
) -> Array:
    base_n = (n_paths + 1) // 2 if antithetic and n_paths > 1 else n_paths

    if rng_name == "random":
        u = generate_uniforms_random(base_n, n_steps, seed)
    elif rng_name == "sobol":
        u = generate_uniforms_sobol(base_n, n_steps, seed)
    elif rng_name == "halton":
        u = generate_uniforms_halton(base_n, n_steps, seed)
    else:
        raise ValueError(f"Unsupported rng: {rng_name}")

    z = _uniform_to_normal(u)
    if antithetic and n_paths > 1:
        z = np.vstack([z, -z])[:n_paths]
    return z

def power_basis(order: int = 3) -> Callable[[Array], Array]:
    def basis(x: Array) -> Array:
        xx = np.asarray(x, dtype=float).reshape(-1)
        cols = [np.ones_like(xx)]
        for p in range(1, order + 1):
            cols.append(xx ** p)
        return np.column_stack(cols)
    return basis

def fit_ols(x: Array, y: Array, basis_fn: Callable[[Array], Array], ridge: float = 1e-8) -> Array:
    X = basis_fn(np.asarray(x, dtype=float).reshape(-1))
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    XtX = X.T @ X + ridge * np.eye(X.shape[1], dtype=float)
    Xty = X.T @ y_arr
    beta, *_ = np.linalg.lstsq(XtX, Xty, rcond=None)
    return beta

def predict_ols(x: Array, beta: Array, basis_fn: Callable[[Array], Array]) -> Array:
    return basis_fn(np.asarray(x, dtype=float).reshape(-1)) @ np.asarray(beta, dtype=float)

def interp_rowwise(xp: Array, fp2d: Array, x: float | Array) -> Array:
    xp_arr = np.asarray(xp, dtype=float).reshape(-1)
    fp_arr = np.asarray(fp2d, dtype=float)

    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim == 0:
        x_arr = np.full(fp_arr.shape[0], float(x_arr), dtype=float)

    out = np.empty(fp_arr.shape[0], dtype=float)
    for i in range(fp_arr.shape[0]):
        out[i] = np.interp(x_arr[i], xp_arr, fp_arr[i])
    return out

def _rate_unit_hours(rate_unit: str) -> float:
    mapping = {
        "per_year": 365.0 * 24.0,
        "per_day": 24.0,
        "per_hour": 1.0,
        "per_minute": 1.0 / 60.0,
        "per_15min": 0.25,
    }
    if rate_unit not in mapping:
        raise ValueError(f"Unsupported rate unit: {rate_unit}")
    return mapping[rate_unit]

def step_rate_capacity(rate_value: float, rate_unit: str, dt: pd.Timedelta) -> float:
    dt_hours = dt.total_seconds() / 3600.0
    base_hours = _rate_unit_hours(rate_unit)
    return float(rate_value) * dt_hours / base_hours

def build_residual_market_scenario(
    name: str,
    setup: ResidualValuationSetup,
) -> MarketScenario:
    train_paths = simulate_spot_paths(
        forward_curve=setup.conditional_forward_curve,
        timeline=setup.residual_timeline,
        market_cfg=setup.residual_market,
        n_paths=setup.residual_mc.n_train_paths,
        rng_name=setup.residual_mc.rng,
        seed=setup.residual_mc.seed_train,
        antithetic=setup.residual_mc.antithetic,
    )

    eval_paths = simulate_spot_paths(
        forward_curve=setup.conditional_forward_curve,
        timeline=setup.residual_timeline,
        market_cfg=setup.residual_market,
        n_paths=setup.residual_mc.n_eval_paths,
        rng_name=setup.residual_mc.rng,
        seed=setup.residual_mc.seed_eval,
        antithetic=setup.residual_mc.antithetic,
    )

    return MarketScenario(
        name=name,
        timeline=setup.residual_timeline,
        market_config=setup.residual_market,
        monte_carlo_config=setup.residual_mc,
        forward_curve=setup.conditional_forward_curve,
        train_spot_paths=train_paths,
        eval_spot_paths=eval_paths,
    )

def _stitch_full_length_series(full_length: int, start_idx: int, values: Array) -> Array:
    out = np.full(full_length, np.nan, dtype=float)
    values_arr = np.asarray(values, dtype=float)
    out[start_idx:start_idx + len(values_arr)] = values_arr
    return out

def _stitch_sample_paths(full_length: int, start_idx: int, sample_paths: Array) -> Array:
    arr = np.asarray(sample_paths, dtype=float)
    out = np.full((arr.shape[0], full_length), np.nan, dtype=float)
    out[:, start_idx:start_idx + arr.shape[1]] = arr
    return out

def stitch_price_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_market_scenario: MarketScenario,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes)
    val_idx = state.valuation_index_full

    base_mean_full = build_forward_curve(cfg.timeline, cfg.market)
    future_avg = np.mean(residual_market_scenario.eval_spot_paths, axis=0)

    return pd.DataFrame({
        "time": full_dates,
        "realized_spot": _stitch_full_length_series(len(full_dates), 0, state.realized_spot_to_date),
        "conditional_forward": _stitch_full_length_series(len(full_dates), val_idx, setup.conditional_forward_curve),
        "future_avg_spot": _stitch_full_length_series(len(full_dates), val_idx, future_avg),
        "long_term_mean": base_mean_full,
    })

def stitch_price_sample_paths(
    cfg: RunConfig,
    state: RollingValuationState,
    residual_market_scenario: MarketScenario,
) -> Array:
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.show_future_sample_paths:
        return np.empty((0, len(cfg.timeline.inventory_datetimes)), dtype=float)

    n = min(rolling.future_sample_count, residual_market_scenario.eval_spot_paths.shape[0])
    future_samples = residual_market_scenario.eval_spot_paths[:n]
    return _stitch_sample_paths(
        full_length=len(cfg.timeline.inventory_datetimes),
        start_idx=state.valuation_index_full,
        sample_paths=future_samples,
    )

def stitch_inventory_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_extrinsic: StorageValuationResult,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes)
    val_idx = state.valuation_index_full

    full_contract = cfg.contracts[state.contract_name]
    full_grid = build_contract_grid(state.contract_name, full_contract, cfg.timeline)
    full_env = envelope_components(full_grid)

    future_env = envelope_components(setup.residual_contract_grid)
    proj_inv = average_inventory_path_for_result(residual_extrinsic)

    return pd.DataFrame({
        "time": full_dates,
        "realized_inventory": _stitch_full_length_series(len(full_dates), 0, state.realized_inventory_to_date),
        "projected_inventory": _stitch_full_length_series(len(full_dates), val_idx, proj_inv),
        "full_lower": full_env["lower"],
        "full_upper": full_env["upper"],
        "future_lower_from_start": _stitch_full_length_series(len(full_dates), val_idx, future_env["lower_from_start"]),
        "future_lower": _stitch_full_length_series(len(full_dates), val_idx, future_env["lower"]),
        "future_upper": _stitch_full_length_series(len(full_dates), val_idx, future_env["upper"]),
    })

def stitch_delta_series(
    cfg: RunConfig,
    state: RollingValuationState,
    residual_extrinsic: StorageValuationResult,
    setup: ResidualValuationSetup,
) -> pd.DataFrame:
    full_step_dates = pd.to_datetime(cfg.timeline.inventory_datetimes[:-1])
    val_idx = state.valuation_index_full

    realized = np.full(len(full_step_dates), np.nan, dtype=float)
    projected = np.full(len(full_step_dates), np.nan, dtype=float)

    if val_idx > 0:
        realized[:val_idx] = state.realized_exercise_to_date

    proj = average_exercise_path_for_result(residual_extrinsic)
    projected[val_idx:val_idx + len(proj)] = proj

    return pd.DataFrame({
        "time": full_step_dates,
        "realized_delta": realized,
        "projected_delta": projected,
    })

def stitch_cashflow_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_extrinsic: StorageValuationResult,
    residual_market_scenario: MarketScenario,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes[:-1])
    val_idx = state.valuation_index_full
    n_full = len(full_dates)

    cols = [
        "cumulative_injection_cashflow",
        "cumulative_withdrawal_cashflow",
        "cumulative_trade_cashflow",
        "cumulative_realized_fifo_pnl",
        "cumulative_financing_cashflow",
        "cumulative_tolling_cashflow",
        "cumulative_degradation_cashflow",
        "cumulative_net_realized_pnl",
        "cumulative_net_cashflow",
    ]

    data: dict[str, Any] = {"time": full_dates}

    for col in cols:
        data[f"realized_{col}"] = np.full(n_full, np.nan, dtype=float)
        data[f"projected_{col}"] = np.full(n_full, np.nan, dtype=float)

    if cfg.outputs.accounting_enabled and not state.realized_accounting_df.empty:
        realized_len = len(state.realized_accounting_df)
        for col in cols:
            data[f"realized_{col}"][:realized_len] = state.realized_accounting_df[col].to_numpy(dtype=float)

    if cfg.outputs.accounting_enabled:
        opening_state = build_accounting_state_from_df(state.realized_accounting_df)
        residual_df

def build_gas_forward_curve(timeline: TimelineConfig, market: MarketConfig) -> Array:
    dates = pd.to_datetime(timeline.inventory_datetimes)
    shifted = dates - pd.to_timedelta(timeline.day_start_hour, unit="h")

    day_of_year = shifted.dayofyear.to_numpy(dtype=float)
    day_of_week = shifted.dayofweek.to_numpy(dtype=int)

    seasonal = market.average_price_level + 0.5 * market.summer_winter_spread * np.cos(
        2.0 * np.pi * (day_of_year - 15.0) / 365.0
    )
    weekday_adj = np.where(day_of_week < 5, 0.5, -0.5) * market.weekday_weekend_spread

    curve = np.asarray(seasonal + weekday_adj, dtype=float)

    if not market.allow_negative_prices and np.any(curve <= 0.0):
        raise ValueError("Forward curve must stay positive")

    return curve

def build_bess_forward_curve(timeline: TimelineConfig, market: MarketConfig) -> Array:
    dates = pd.to_datetime(timeline.inventory_datetimes)
    hour = dates.hour.to_numpy(dtype=float) + dates.minute.to_numpy(dtype=float) / 60.0

    base = np.full(len(dates), market.average_price_level, dtype=float)

    morning_peak = market.morning_peak_height * np.exp(
        -0.5 * ((hour - market.morning_peak_center_hour) / market.morning_peak_width_hours) ** 2
    )

    duck = market.duck_depth * np.exp(
        -0.5 * ((hour - market.duck_center_hour) / market.duck_width_hours) ** 2
    )

    evening_peak = market.evening_peak_height * np.exp(
        -0.5 * ((hour - market.evening_peak_center_hour) / market.evening_peak_width_hours) ** 2
    )

    curve = np.asarray(base + morning_peak - duck + evening_peak, dtype=float)

    if not market.allow_negative_prices:
        curve = np.maximum(curve, 1.0)

    return curve

def build_forward_curve(timeline: TimelineConfig, market: MarketConfig) -> Array:
    if market.curve_type == "gas_seasonal":
        return build_gas_forward_curve(timeline, market)
    if market.curve_type == "bess_duck":
        return build_bess_forward_curve(timeline, market)
    raise ValueError(f"Unsupported curve_type: {market.curve_type}")

def simulate_log_ou_spot_paths(
    forward_curve: Array,
    timeline: TimelineConfig,
    alpha: float,
    sigma: float,
    n_paths: int,
    rng_name: str,
    seed: int,
    antithetic: bool = False,
) -> Array:
    """
    log-OU / GOU style simulation around a deterministic mean curve.
    """
    fwd = np.asarray(forward_curve, dtype=float).reshape(-1)
    n_steps = len(timeline.dt)

    z = generate_standard_normals(
        n_paths=n_paths,
        n_steps=n_steps,
        rng_name=rng_name,
        seed=seed,
        antithetic=antithetic,
    )

    spot = np.empty((n_paths, n_steps + 1), dtype=float)
    spot[:, 0] = fwd[0]

    y = np.zeros(n_paths, dtype=float)
    var_y = 0.0

    for t in range(n_steps):
        dt = float(timeline.dt[t])

        if np.isclose(alpha, 0.0):
            phi = 1.0
            vol_dt = sigma * math.sqrt(dt)
        else:
            phi = math.exp(-alpha * dt)
            vol_dt = sigma * math.sqrt((1.0 - math.exp(-2.0 * alpha * dt)) / (2.0 * alpha))

        y = phi * y + vol_dt * z[:, t]
        var_y = (phi ** 2) * var_y + vol_dt ** 2

        spot[:, t + 1] = fwd[t + 1] * np.exp(y - 0.5 * var_y)

    return spot

def simulate_ou_spot_paths(
    forward_curve: Array,
    timeline: TimelineConfig,
    alpha: float,
    sigma: float,
    n_paths: int,
    rng_name: str,
    seed: int,
    antithetic: bool = False,
) -> Array:
    """
    Arithmetic OU around a deterministic mean curve.
    """
    fwd = np.asarray(forward_curve, dtype=float).reshape(-1)
    n_steps = len(timeline.dt)

    z = generate_standard_normals(
        n_paths=n_paths,
        n_steps=n_steps,
        rng_name=rng_name,
        seed=seed,
        antithetic=antithetic,
    )

    spot = np.empty((n_paths, n_steps + 1), dtype=float)
    x = np.zeros(n_paths, dtype=float)
    spot[:, 0] = fwd[0] + x

    for t in range(n_steps):
        dt = float(timeline.dt[t])

        if np.isclose(alpha, 0.0):
            phi = 1.0
            vol_dt = sigma * math.sqrt(dt)
        else:
            phi = math.exp(-alpha * dt)
            vol_dt = sigma * math.sqrt((1.0 - math.exp(-2.0 * alpha * dt)) / (2.0 * alpha))

        x = phi * x + vol_dt * z[:, t]
        spot[:, t + 1] = fwd[t + 1] + x

    return spot

def simulate_spot_paths(
    forward_curve: Array,
    timeline: TimelineConfig,
    market_cfg: MarketConfig,
    n_paths: int,
    rng_name: str,
    seed: int,
    antithetic: bool = False,
) -> Array:
    if market_cfg.price_model == "log_ou":
        return simulate_log_ou_spot_paths(
            forward_curve=forward_curve,
            timeline=timeline,
            alpha=market_cfg.alpha,
            sigma=market_cfg.sigma,
            n_paths=n_paths,
            rng_name=rng_name,
            seed=seed,
            antithetic=antithetic,
        )

    if market_cfg.price_model == "ou":
        return simulate_ou_spot_paths(
            forward_curve=forward_curve,
            timeline=timeline,
            alpha=market_cfg.alpha,
            sigma=market_cfg.sigma,
            n_paths=n_paths,
            rng_name=rng_name,
            seed=seed,
            antithetic=antithetic,
        )

    raise ValueError(f"Unsupported price_model: {market_cfg.price_model}")

def build_single_market_scenario(
    name: str,
    timeline: TimelineConfig,
    base_market: MarketConfig,
    monte_carlo: MonteCarloConfig,
    overrides: dict[str, Any] | None = None,
    progress: Any = None,
) -> MarketScenario:
    tracker = progress or type("Dummy", (), {"stage": lambda self, x: None})()
    overrides = overrides or {}

    market_cfg = MarketConfig(
        asset_type=str(overrides.get("asset_type", base_market.asset_type)),
        curve_type=str(overrides.get("curve_type", base_market.curve_type)),
        price_model=str(overrides.get("price_model", base_market.price_model)),
        allow_negative_prices=bool(overrides.get("allow_negative_prices", base_market.allow_negative_prices)),
        alpha=float(overrides.get("alpha", base_market.alpha)),
        sigma=float(overrides.get("sigma", base_market.sigma)),
        average_price_level=float(overrides.get("average_price_level", base_market.average_price_level)),
        summer_winter_spread=float(overrides.get("summer_winter_spread", base_market.summer_winter_spread)),
        weekday_weekend_spread=float(overrides.get("weekday_weekend_spread", base_market.weekday_weekend_spread)),
        morning_peak_height=float(overrides.get("morning_peak_height", base_market.morning_peak_height)),
        morning_peak_center_hour=float(overrides.get("morning_peak_center_hour", base_market.morning_peak_center_hour)),
        morning_peak_width_hours=float(overrides.get("morning_peak_width_hours", base_market.morning_peak_width_hours)),
        duck_depth=float(overrides.get("duck_depth", base_market.duck_depth)),
        duck_center_hour=float(overrides.get("duck_center_hour", base_market.duck_center_hour)),
        duck_width_hours=float(overrides.get("duck_width_hours", base_market.duck_width_hours)),
        evening_peak_height=float(overrides.get("evening_peak_height", base_market.evening_peak_height)),
        evening_peak_center_hour=float(overrides.get("evening_peak_center_hour", base_market.evening_peak_center_hour)),
        evening_peak_width_hours=float(overrides.get("evening_peak_width_hours", base_market.evening_peak_width_hours)),
    )

    tracker.stage(f"Building market scenario: {name}")
    forward_curve = build_forward_curve(timeline, market_cfg)

    tracker.stage(f"  Simulating training paths for: {name}")
    train_spot_paths = simulate_spot_paths(
        forward_curve=forward_curve,
        timeline=timeline,
        market_cfg=market_cfg,
        n_paths=monte_carlo.n_train_paths,
        rng_name=monte_carlo.rng,
        seed=monte_carlo.seed_train,
        antithetic=monte_carlo.antithetic,
    )

    tracker.stage(f"  Simulating evaluation paths for: {name}")
    eval_spot_paths = simulate_spot_paths(
        forward_curve=forward_curve,
        timeline=timeline,
        market_cfg=market_cfg,
        n_paths=monte_carlo.n_eval_paths,
        rng_name=monte_carlo.rng,
        seed=monte_carlo.seed_eval,
        antithetic=monte_carlo.antithetic,
    )

    return MarketScenario(
        name=name,
        timeline=timeline,
        market_config=market_cfg,
        monte_carlo_config=monte_carlo,
        forward_curve=forward_curve,
        train_spot_paths=train_spot_paths,
        eval_spot_paths=eval_spot_paths,
    )

def build_market_scenarios_from_config(cfg: RunConfig, progress: Any = None) -> dict[str, MarketScenario]:
    tracker = progress or type("Dummy", (), {"stage": lambda self, x: None})()
    scenarios: dict[str, MarketScenario] = {}

    for name, overrides in cfg.execution.scenarios.items():
        scenarios[name] = build_single_market_scenario(
            name=name,
            timeline=cfg.timeline,
            base_market=cfg.market,
            monte_carlo=cfg.monte_carlo,
            overrides=overrides,
            progress=tracker,
        )

    return scenarios

def summarize_market_scenario(name: str, scenario: MarketScenario) -> None:
    avg_spot = np.mean(scenario.eval_spot_paths, axis=0)
    print(f"Scenario: {name}")
    print(f"  price_model: {scenario.market_config.price_model}")
    print(f"  allow_negative_prices: {scenario.market_config.allow_negative_prices}")
    print(f"  alpha: {scenario.market_config.alpha}")
    print(f"  sigma: {scenario.market_config.sigma}")
    print(f"  forward min/max: {scenario.forward_curve.min():.4f} / {scenario.forward_curve.max():.4f}")
    print(f"  avg simulated spot min/max: {avg_spot.min():.4f} / {avg_spot.max():.4f}")
    print(f"  train paths shape: {scenario.train_spot_paths.shape}")
    print(f"  eval paths shape:  {scenario.eval_spot_paths.shape}")

def find_valuation_index(timeline: TimelineConfig, valuation_date: pd.Timestamp) -> int:
    dates = pd.to_datetime(timeline.inventory_datetimes)
    idx = np.where(dates == valuation_date)[0]
    if len(idx) != 1:
        raise ValueError("valuation_date must lie exactly on the timeline grid")
    return int(idx[0])

def conditional_forward_curve_ou(
    full_timeline: TimelineConfig,
    base_mean_curve: Array,
    valuation_idx: int,
    current_spot: float,
    alpha: float,
) -> Array:
    """
    Arithmetic OU:
        S_t = m(t) + X_t
        E[S_T | F_t] = m(T) + exp(-alpha (T-t)) * X_t
    """
    dates = pd.to_datetime(full_timeline.inventory_datetimes)
    t_val = dates[valuation_idx]

    m = np.asarray(base_mean_curve, dtype=float)
    x_t = float(current_spot - m[valuation_idx])

    out = np.empty(len(dates) - valuation_idx, dtype=float)

    for j, k in enumerate(range(valuation_idx, len(dates))):
        dt_years = (dates[k] - t_val).total_seconds() / (365.0 * 24.0 * 3600.0)
        out[j] = m[k] + math.exp(-alpha * dt_years) * x_t

    out[0] = current_spot
    return out

def _log_ou_unconditional_variance_to_index(
    timeline: TimelineConfig,
    valuation_idx: int,
    alpha: float,
    sigma: float,
) -> float:
    """
    Rebuild unconditional variance of the latent log factor up to valuation_idx
    using the same recursion as the simulator.
    """
    var_y = 0.0

    for k in range(valuation_idx):
        dt = float(timeline.dt[k])

        if np.isclose(alpha, 0.0):
            phi = 1.0
            vol_dt = sigma * math.sqrt(dt)
        else:
            phi = math.exp(-alpha * dt)
            vol_dt = sigma * math.sqrt((1.0 - math.exp(-2.0 * alpha * dt)) / (2.0 * alpha))

        var_y = (phi ** 2) * var_y + vol_dt ** 2

    return float(var_y)

def conditional_forward_curve_log_ou(
    full_timeline: TimelineConfig,
    base_mean_curve: Array,
    valuation_idx: int,
    current_spot: float,
    alpha: float,
    sigma: float,
) -> Array:
    """
    Model-consistent forward update for the current log-OU simulation convention.

    Static simulator uses:
        S_t = m(t) * exp(Y_t - 0.5 Var[Y_t])

    At valuation time, infer Y_t from realized spot and unconditional variance,
    then project conditional expectation with exponential mean reversion of Y.
    """
    dates = pd.to_datetime(full_timeline.inventory_datetimes)
    m = np.asarray(base_mean_curve, dtype=float)
    t_val = dates[valuation_idx]

    var_t = _log_ou_unconditional_variance_to_index(
        timeline=full_timeline,
        valuation_idx=valuation_idx,
        alpha=alpha,
        sigma=sigma,
    )

    if m[valuation_idx] <= 0.0 or current_spot <= 0.0:
        raise ValueError("log-OU conditional forward requires positive mean curve and positive current spot")

    y_t = math.log(current_spot / m[valuation_idx]) + 0.5 * var_t

    out = np.empty(len(dates) - valuation_idx, dtype=float)
    out[0] = current_spot

    for j, k in enumerate(range(valuation_idx + 1, len(dates)), start=1):
        dt_years = (dates[k] - t_val).total_seconds() / (365.0 * 24.0 * 3600.0)
        out[j] = m[k] * math.exp(math.exp(-alpha * dt_years) * y_t)

    return out

def conditional_forward_curve_from_realized_spot(
    full_timeline: TimelineConfig,
    market_cfg: MarketConfig,
    base_mean_curve: Array,
    valuation_idx: int,
    current_spot: float,
) -> Array:
    if market_cfg.price_model == "ou":
        return conditional_forward_curve_ou(
            full_timeline=full_timeline,
            base_mean_curve=base_mean_curve,
            valuation_idx=valuation_idx,
            current_spot=current_spot,
            alpha=market_cfg.alpha,
        )

    if market_cfg.price_model == "log_ou":
        return conditional_forward_curve_log_ou(
            full_timeline=full_timeline,
            base_mean_curve=base_mean_curve,
            valuation_idx=valuation_idx,
            current_spot=current_spot,
            alpha=market_cfg.alpha,
            sigma=market_cfg.sigma,
        )

    raise ValueError("unsupported price model for conditional forward curve")

def build_residual_market_scenario(
    name: str,
    setup: ResidualValuationSetup,
) -> MarketScenario:
    train_paths = simulate_spot_paths(
        forward_curve=setup.conditional_forward_curve,
        timeline=setup.residual_timeline,
        market_cfg=setup.residual_market,
        n_paths=setup.residual_mc.n_train_paths,
        rng_name=setup.residual_mc.rng,
        seed=setup.residual_mc.seed_train,
        antithetic=setup.residual_mc.antithetic,
    )

    eval_paths = simulate_spot_paths(
        forward_curve=setup.conditional_forward_curve,
        timeline=setup.residual_timeline,
        market_cfg=setup.residual_market,
        n_paths=setup.residual_mc.n_eval_paths,
        rng_name=setup.residual_mc.rng,
        seed=setup.residual_mc.seed_eval,
        antithetic=setup.residual_mc.antithetic,
    )

    return MarketScenario(
        name=name,
        timeline=setup.residual_timeline,
        market_config=setup.residual_market,
        monte_carlo_config=setup.residual_mc,
        forward_curve=setup.conditional_forward_curve,
        train_spot_paths=train_paths,
        eval_spot_paths=eval_paths,
    )

def _stitch_full_length_series(full_length: int, start_idx: int, values: Array) -> Array:
    out = np.full(full_length, np.nan, dtype=float)
    values_arr = np.asarray(values, dtype=float)
    out[start_idx:start_idx + len(values_arr)] = values_arr
    return out

def _stitch_sample_paths(full_length: int, start_idx: int, sample_paths: Array) -> Array:
    arr = np.asarray(sample_paths, dtype=float)
    out = np.full((arr.shape[0], full_length), np.nan, dtype=float)
    out[:, start_idx:start_idx + arr.shape[1]] = arr
    return out

def stitch_price_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_market_scenario: MarketScenario,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes)
    val_idx = state.valuation_index_full

    base_mean_full = build_forward_curve(cfg.timeline, cfg.market)
    future_avg = np.mean(residual_market_scenario.eval_spot_paths, axis=0)

    return pd.DataFrame({
        "time": full_dates,
        "realized_spot": _stitch_full_length_series(len(full_dates), 0, state.realized_spot_to_date),
        "conditional_forward": _stitch_full_length_series(len(full_dates), val_idx, setup.conditional_forward_curve),
        "future_avg_spot": _stitch_full_length_series(len(full_dates), val_idx, future_avg),
        "long_term_mean": base_mean_full,
    })

def stitch_price_sample_paths(
    cfg: RunConfig,
    state: RollingValuationState,
    residual_market_scenario: MarketScenario,
) -> Array:
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.show_future_sample_paths:
        return np.empty((0, len(cfg.timeline.inventory_datetimes)), dtype=float)

    n = min(rolling.future_sample_count, residual_market_scenario.eval_spot_paths.shape[0])
    future_samples = residual_market_scenario.eval_spot_paths[:n]
    return _stitch_sample_paths(
        full_length=len(cfg.timeline.inventory_datetimes),
        start_idx=state.valuation_index_full,
        sample_paths=future_samples,
    )

def stitch_inventory_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_extrinsic: StorageValuationResult,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes)
    val_idx = state.valuation_index_full

    full_contract = cfg.contracts[state.contract_name]
    full_grid = build_contract_grid(state.contract_name, full_contract, cfg.timeline)
    full_env = envelope_components(full_grid)

    future_env = envelope_components(setup.residual_contract_grid)
    proj_inv = average_inventory_path_for_result(residual_extrinsic)

    return pd.DataFrame({
        "time": full_dates,
        "realized_inventory": _stitch_full_length_series(len(full_dates), 0, state.realized_inventory_to_date),
        "projected_inventory": _stitch_full_length_series(len(full_dates), val_idx, proj_inv),
        "full_lower": full_env["lower"],
        "full_upper": full_env["upper"],
        "future_lower_from_start": _stitch_full_length_series(len(full_dates), val_idx, future_env["lower_from_start"]),
        "future_lower": _stitch_full_length_series(len(full_dates), val_idx, future_env["lower"]),
        "future_upper": _stitch_full_length_series(len(full_dates), val_idx, future_env["upper"]),
    })

def stitch_delta_series(
    cfg: RunConfig,
    state: RollingValuationState,
    residual_extrinsic: StorageValuationResult,
    setup: ResidualValuationSetup,
) -> pd.DataFrame:
    full_step_dates = pd.to_datetime(cfg.timeline.inventory_datetimes[:-1])
    val_idx = state.valuation_index_full

    realized = np.full(len(full_step_dates), np.nan, dtype=float)
    projected = np.full(len(full_step_dates), np.nan, dtype=float)

    if val_idx > 0:
        realized[:val_idx] = state.realized_exercise_to_date

    proj = average_exercise_path_for_result(residual_extrinsic)
    projected[val_idx:val_idx + len(proj)] = proj

    return pd.DataFrame({
        "time": full_step_dates,
        "realized_delta": realized,
        "projected_delta": projected,
    })

def stitch_cashflow_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_extrinsic: StorageValuationResult,
    residual_market_scenario: MarketScenario,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes[:-1])
    val_idx = state.valuation_index_full
    n_full = len(full_dates)

    cols = [
        "cumulative_injection_cashflow",
        "cumulative_withdrawal_cashflow",
        "cumulative_trade_cashflow",
        "cumulative_realized_fifo_pnl",
        "cumulative_financing_cashflow",
        "cumulative_tolling_cashflow",
        "cumulative_degradation_cashflow",
        "cumulative_net_realized_pnl",
        "cumulative_net_cashflow",
    ]

    data: dict[str, Any] = {"time": full_dates}

    for col in cols:
        data[f"realized_{col}"] = np.full(n_full, np.nan, dtype=float)
        data[f"projected_{col}"] = np.full(n_full, np.nan, dtype=float)

    if cfg.outputs.accounting_enabled and not state.realized_accounting_df.empty:
        realized_len = len(state.realized_accounting_df)
        for col in cols:
            data[f"realized_{col}"][:realized_len] = state.realized_accounting_df[col].to_numpy(dtype=float)

    if cfg.outputs.accounting_enabled:
        opening_state = build_accounting_state_from_df(state.realized_accounting_df)
        residual_df = build_mc_pathwise_accounting_for_result(
            cfg=cfg,
            grid=setup.residual_contract_grid,
            result=residual_extrinsic,
            market_scenario=residual_market_scenario,
            opening_state=opening_state,
        )

        if not residual_df.empty:
            for col in cols:
                fut = residual_df[col].to_numpy(dtype=float)
                data[f"projected_{col}"][val_idx:val_idx + len(fut)] = fut

    return pd.DataFrame(data)

def stitch_fifo_valuation_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_extrinsic: StorageValuationResult,
    residual_market_scenario: MarketScenario,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes[:-1])
    val_idx = state.valuation_index_full
    n_full = len(full_dates)

    cols = [
        "fifo_inventory_qty",
        "fifo_inventory_value",
        "mtm_inventory_value",
    ]

    data: dict[str, Any] = {"time": full_dates}

    for col in cols:
        data[f"realized_{col}"] = np.full(n_full, np.nan, dtype=float)
        data[f"projected_{col}"] = np.full(n_full, np.nan, dtype=float)

    if cfg.outputs.accounting_enabled and not state.realized_accounting_df.empty:
        realized_len = len(state.realized_accounting_df)
        for col in cols:
            data[f"realized_{col}"][:realized_len] = state.realized_accounting_df[col].to_numpy(dtype=float)

    if cfg.outputs.accounting_enabled:
        opening_state = build_accounting_state_from_df(state.realized_accounting_df)
        residual_df = build_mc_pathwise_accounting_for_result(
            cfg=cfg,
            grid=setup.residual_contract_grid,
            result=residual_extrinsic,
            market_scenario=residual_market_scenario,
            opening_state=opening_state,
        )

        if not residual_df.empty:
            for col in cols:
                fut = residual_df[col].to_numpy(dtype=float)
                data[f"projected_{col}"][val_idx:val_idx + len(fut)] = fut

    return pd.DataFrame(data)

def run_single_date_rolling_valuation(
    cfg: RunConfig,
    contract_name: str,
    results: dict[str, dict[str, StorageValuationResult]],
    market_scenarios: dict[str, MarketScenario],
) -> RollingValuationResult:
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.enabled:
        raise ValueError("rolling valuation not enabled")

    state = build_rolling_valuation_state(
        cfg=cfg,
        contract_name=contract_name,
        scenario_name=rolling.scenario_name,
        realized_path_index=rolling.realized_path_index,
        results=results,
        market_scenarios=market_scenarios,
    )

    setup = build_residual_valuation_setup(cfg, state)
    residual_market_scenario = build_residual_market_scenario(
        name=f"{contract_name}/rolling_future",
        setup=setup,
    )

    engine = StorageValuationEngine(setup.residual_contract_grid, basis_fn=power_basis(3))
    residual_intrinsic = engine.intrinsic_value(
        setup.conditional_forward_curve,
        progress=ProgressTracker(False),
    )
    residual_extrinsic = engine.extrinsic_value(
        residual_market_scenario,
        progress=ProgressTracker(False),
    )

    stitched_price_df = stitch_price_series(cfg, state, setup, residual_market_scenario)
    stitched_inventory_df = stitch_inventory_series(cfg, state, setup, residual_extrinsic)
    stitched_delta_df = stitch_delta_series(cfg, state, residual_extrinsic, setup)
    stitched_cashflow_df = stitch_cashflow_series(
        cfg,
        state,
        setup,
        residual_extrinsic,
        residual_market_scenario,
    )

    fifo_valuation_df = stitch_fifo_valuation_series(
        cfg,
        state,
        setup,
        residual_extrinsic,
        residual_market_scenario,
    )

    return RollingValuationResult(
        state=state,
        setup=setup,
        residual_intrinsic=residual_intrinsic,
        residual_extrinsic=residual_extrinsic,
        residual_market_scenario=residual_market_scenario,
        stitched_price_df=stitched_price_df,
        stitched_inventory_df=stitched_inventory_df,
        stitched_delta_df=stitched_delta_df,
        stitched_cashflow_df=stitched_cashflow_df,
        fifo_valuation_df=fifo_valuation_df,
    )

def _quarter_end_valuation_dates(cfg: RunConfig, contract_name: str) -> list[pd.Timestamp]:
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.enabled:
        return []

    contract = cfg.contracts[contract_name]

    # exclude final endpoint: residual valuation still needs future time left
    dates = pd.DatetimeIndex(pd.to_datetime(cfg.timeline.inventory_datetimes[:-1]))
    active = dates[(dates >= contract.start) & (dates < contract.end)]

    shifted = active - pd.to_timedelta(cfg.timeline.day_start_hour, unit="h")
    is_quarter_end = shifted == (shifted + pd.offsets.QuarterEnd(0))

    out = [pd.Timestamp(ts) for ts in active[is_quarter_end]]

    # fallback to configured single date if no quarter-end is available
    if not out and contract.start <= rolling.valuation_date < contract.end:
        out = [pd.Timestamp(rolling.valuation_date)]

    return sorted(set(out))


def _rolling_result_tag(rolling_result: RollingValuationResult) -> str:
    return pd.Timestamp(rolling_result.state.valuation_date).strftime("%Y%m%d")


def _rolling_plot_cfg(cfg: RunConfig, rolling_result: RollingValuationResult) -> RunConfig:
    cfg_plot = copy.deepcopy(cfg)
    tag = _rolling_result_tag(rolling_result)
    cfg_plot.outputs.directory = str(
        Path(cfg.outputs.directory) / "rolling" / tag / rolling_result.state.contract_name
    )
    return cfg_plot


def _rolling_result_tag(rolling_result: RollingValuationResult) -> str:
    return pd.Timestamp(rolling_result.state.valuation_date).strftime("%Y%m%d")


def _rolling_plot_cfg(cfg: RunConfig, rolling_result: RollingValuationResult) -> RunConfig:
    cfg_plot = copy.deepcopy(cfg)
    cfg_plot.outputs.directory = str(
        Path(cfg.outputs.directory)
        / "rolling"
        / _rolling_result_tag(rolling_result)
        / rolling_result.state.contract_name
    )
    return cfg_plot


def run_rolling_extension(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    market_scenarios: dict[str, MarketScenario],
    results: dict[str, dict[str, StorageValuationResult]],
) -> dict[str, RollingValuationResult]:
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.enabled:
        return {}

    out: dict[str, RollingValuationResult] = {}

    for contract_name in cfg.execution.compare_contracts:
        for valuation_date in _quarter_end_valuation_dates(cfg, contract_name):
            cfg_i = copy.deepcopy(cfg)
            assert cfg_i.rolling_valuation is not None
            cfg_i.rolling_valuation.valuation_date = pd.Timestamp(valuation_date)

            key = f"{contract_name}@{pd.Timestamp(valuation_date).strftime('%Y%m%d')}"
            out[key] = run_single_date_rolling_valuation(
                cfg=cfg_i,
                contract_name=contract_name,
                results=results,
                market_scenarios=market_scenarios,
            )

    return out


def plot_all_rolling_results(cfg: RunConfig, rolling_results: dict[str, RollingValuationResult]) -> None:
    if not rolling_results:
        return

    for key in sorted(rolling_results):
        rr = rolling_results[key]
        cfg_plot = _rolling_plot_cfg(cfg, rr)

        plot_rolling_price_chart(cfg_plot, rr)
        plot_rolling_inventory_chart(cfg_plot, rr)
        plot_rolling_delta_chart(cfg_plot, rr)
        plot_rolling_fifo_valuation_chart(cfg_plot, rr)
        plot_rolling_cashflow_chart(cfg_plot, rr)
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.enabled:
        return {}

    out: dict[str, RollingValuationResult] = {}
    for contract_name in cfg.execution.compare_contracts:
        out[contract_name] = run_single_date_rolling_valuation(
            cfg=cfg,
            contract_name=contract_name,
            results=results,
            market_scenarios=market_scenarios,
        )
    return out
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.enabled:
        return {}

    out: dict[str, RollingValuationResult] = {}

    for contract_name in cfg.execution.compare_contracts:
        valuation_dates = _quarter_end_valuation_dates(cfg, contract_name)

        for valuation_date in valuation_dates:
            if cfg.outputs.progress:
                print(
                    f"Rolling valuation: {contract_name} @ "
                    f"{pd.Timestamp(valuation_date).strftime('%Y-%m-%d %H:%M')}"
                )

            cfg_i = copy.deepcopy(cfg)
            assert cfg_i.rolling_valuation is not None
            cfg_i.rolling_valuation.valuation_date = pd.Timestamp(valuation_date)

            tag = pd.Timestamp(valuation_date).strftime("%Y%m%d")
            key = f"{contract_name}@{tag}"

            out[key] = run_single_date_rolling_valuation(
                cfg=cfg_i,
                contract_name=contract_name,
                results=results,
                market_scenarios=market_scenarios,
            )

    return out
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.enabled:
        return {}

    out: dict[str, RollingValuationResult] = {}
    for contract_name in cfg.execution.compare_contracts:
        out[contract_name] = run_single_date_rolling_valuation(
            cfg=cfg,
            contract_name=contract_name,
            results=results,
            market_scenarios=market_scenarios,
        )
    return out

def _monthly_bucket_from_step_series_split(
    step_times: pd.DatetimeIndex,
    values: Array,
    day_start_hour: int,
) -> tuple[list[str], Array, Array, Array]:
    vals = np.asarray(values, dtype=float)
    shifted = step_times - pd.to_timedelta(day_start_hour, unit="h")

    month_map: dict[tuple[int, int], int] = {}
    labels: list[str] = []
    inj: list[float] = []
    wd: list[float] = []
    net: list[float] = []

    for ts, v in zip(shifted, vals):
        if not np.isfinite(v):
            continue
        key = (ts.year, ts.month)
        if key not in month_map:
            month_map[key] = len(labels)
            labels.append(ts.strftime("%b %Y"))
            inj.append(0.0)
            wd.append(0.0)
            net.append(0.0)

        j = month_map[key]
        vv = float(v)
        if vv > 0.0:
            inj[j] += vv
        elif vv < 0.0:
            wd[j] += vv
        net[j] += vv

    return labels, np.asarray(inj, dtype=float), np.asarray(wd, dtype=float), np.asarray(net, dtype=float)

def plot_rolling_price_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.stitched_price_df
    x = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    samples = stitch_price_sample_paths(cfg, rolling_result.state, rolling_result.residual_market_scenario)

    vals = []
    for c in ["realized_spot", "conditional_forward", "future_avg_spot", "long_term_mean"]:
        arr = df[c].to_numpy(dtype=float)
        vals.append(arr[np.isfinite(arr)])
    if samples.size > 0:
        vals.append(samples[np.isfinite(samples)])
    scale, scale_label = choose_display_scale(np.concatenate(vals))

    scenario_name = rolling_result.state.scenario_name

    fig, ax = plt.subplots(figsize=(13, 5))

    if samples.size > 0:
        for i in range(samples.shape[0]):
            ax.plot(x, samples[i] / scale, linewidth=0.8, alpha=0.18)

    ax.plot(x, df["long_term_mean"].to_numpy(dtype=float) / scale, linewidth=1.8, linestyle=":", label="Long-term mean")
    ax.plot(x, df["realized_spot"].to_numpy(dtype=float) / scale, linewidth=2.2, linestyle="-", label="Realized spot")
    ax.plot(x, df["future_avg_spot"].to_numpy(dtype=float) / scale, linewidth=2.0, linestyle="--", label="Future average spot")
    ax.plot(x, df["conditional_forward"].to_numpy(dtype=float) / scale, linewidth=2.0, linestyle="--", label="Conditional forward")

    if cfg.rolling_valuation is not None:
        ax.axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", label="Valuation date")

    style = "datetime"
    if len(x) >= 2:
        step = x[1] - x[0]
        horizon = x[-1] - x[0]
        if step > pd.Timedelta(hours=1):
            style = "date" if horizon <= pd.Timedelta(days=45) else "month"
    _apply_time_axis_format(ax, x, style)

    ax.set_title(f"Rolling price view: {rolling_result.state.contract_name} / {scenario_name}")
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Price [{scale_label}]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_price_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_rolling_inventory_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.stitched_inventory_df
    x = pd.DatetimeIndex(pd.to_datetime(df["time"]))

    vals = []
    for c in [
        "realized_inventory",
        "projected_inventory",
        "full_lower",
        "full_upper",
        "future_lower",
        "future_upper",
    ]:
        arr = df[c].to_numpy(dtype=float)
        vals.append(arr[np.isfinite(arr)])
    scale, scale_label = choose_display_scale(np.concatenate(vals))

    scenario_name = rolling_result.state.scenario_name

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.fill_between(
        x,
        df["full_lower"].to_numpy(dtype=float) / scale,
        df["full_upper"].to_numpy(dtype=float) / scale,
        color="lightgrey",
        alpha=0.25,
        label="Original full envelope",
    )

    ax.fill_between(
        x,
        df["future_lower"].to_numpy(dtype=float) / scale,
        df["future_upper"].to_numpy(dtype=float) / scale,
        alpha=0.20,
        label="Future feasible envelope",
    )

    ax.plot(
        x,
        df["future_lower_from_start"].to_numpy(dtype=float) / scale,
        linewidth=1.4,
        linestyle="--",
        color="tab:blue",
        label="Future lower from start",
    )
    ax.plot(
        x,
        df["future_lower"].to_numpy(dtype=float) / scale,
        linewidth=1.4,
        linestyle="--",
        color="tab:blue",
        label="Future lower envelope",
    )
    ax.plot(
        x,
        df["future_upper"].to_numpy(dtype=float) / scale,
        linewidth=1.4,
        linestyle="--",
        color="tab:orange",
        label="Future upper envelope",
    )

    ax.plot(
        x,
        df["realized_inventory"].to_numpy(dtype=float) / scale,
        linewidth=2.0,
        linestyle="-",
        color="tab:green",
        label="Realized inventory",
    )
    ax.plot(
        x,
        df["projected_inventory"].to_numpy(dtype=float) / scale,
        linewidth=2.0,
        linestyle="--",
        color="tab:green",
        label="Projected inventory",
    )

    if cfg.rolling_valuation is not None:
        ax.axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", label="Valuation date")

    _apply_time_axis_format(ax, x, _time_axis_style(rolling_result.setup.residual_contract_grid))

    ax.set_title(f"Inventory profile: {rolling_result.state.contract_name} / {scenario_name}")
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Inventory [{scale_label}]")
    ax.legend(ncol=2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_inventory_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_rolling_delta_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.stitched_delta_df
    contract = cfg.contracts[rolling_result.state.contract_name]
    scenario_name = rolling_result.state.scenario_name

    if contract.asset_type == "bess":
        x = pd.DatetimeIndex(pd.to_datetime(df["time"]))
        realized = df["realized_delta"].to_numpy(dtype=float)
        projected = df["projected_delta"].to_numpy(dtype=float)

        realized_inj = np.where(realized > 0.0, realized, 0.0)
        realized_wd = np.where(realized < 0.0, realized, 0.0)
        realized_net = realized.copy()

        projected_inj = np.where(projected > 0.0, projected, 0.0)
        projected_wd = np.where(projected < 0.0, projected, 0.0)
        projected_net = projected.copy()

        vals = []
        for arr in [realized_inj, realized_wd, realized_net, projected_inj, projected_wd, projected_net]:
            vals.append(arr[np.isfinite(arr)])
        scale, scale_label = choose_display_scale(np.concatenate(vals))

        fig, ax = plt.subplots(figsize=(13, 5))

        ax.bar(x, realized_inj / scale, width=0.55, label="Realized injection")
        ax.bar(x, realized_wd / scale, width=0.55, label="Realized withdrawal")
        ax.plot(x, realized_net / scale, linewidth=2.0, linestyle="-", color="black", label="Realized net")

        ax.bar(x, projected_inj / scale, width=0.55, hatch="//", fill=False, edgecolor="tab:blue", label="Projected injection")
        ax.bar(x, projected_wd / scale, width=0.55, hatch="//", fill=False, edgecolor="tab:orange", label="Projected withdrawal")
        ax.plot(x, projected_net / scale, linewidth=2.0, linestyle="--", color="black", label="Projected net")

        if cfg.rolling_valuation is not None:
            ax.axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", label="Valuation date")

        _apply_time_axis_format(ax, x, "datetime")
        ax.set_title(f"Deltas from inventory path: {rolling_result.state.contract_name} / {scenario_name}")
        ax.set_xlabel("Time")
        ax.set_ylabel(f"Delta [{scale_label}]")
        ax.legend(ncol=2)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        if cfg.outputs.save_charts:
            fig.savefig(outdir / f"rolling_delta_{rolling_result.state.contract_name}.png", bbox_inches="tight")
        if cfg.outputs.show_charts:
            plt.show()
        plt.close(fig)
        return

    step_times = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    realized = df["realized_delta"].to_numpy(dtype=float)
    projected = df["projected_delta"].to_numpy(dtype=float)

    labels_r, r_inj, r_wd, r_net = _monthly_bucket_from_step_series_split(
        step_times, realized, cfg.timeline.day_start_hour
    )
    labels_p, p_inj, p_wd, p_net = _monthly_bucket_from_step_series_split(
        step_times, projected, cfg.timeline.day_start_hour
    )

    all_labels = []
    seen = set()
    for lab in labels_r + labels_p:
        if lab not in seen:
            seen.add(lab)
            all_labels.append(lab)

    def _map_series(labels_src: list[str], vals_src: Array) -> Array:
        mp = {lab: 0.0 for lab in all_labels}
        for lab, val in zip(labels_src, vals_src):
            mp[lab] = float(val)
        return np.array([mp[lab] for lab in all_labels], dtype=float)

    r_inj_f = _map_series(labels_r, r_inj)
    r_wd_f = _map_series(labels_r, r_wd)
    r_net_f = _map_series(labels_r, r_net)

    p_inj_f = _map_series(labels_p, p_inj)
    p_wd_f = _map_series(labels_p, p_wd)
    p_net_f = _map_series(labels_p, p_net)

    scale, scale_label = choose_display_scale(
        np.concatenate([r_inj_f, r_wd_f, r_net_f, p_inj_f, p_wd_f, p_net_f])
    )

    x = np.arange(len(all_labels), dtype=float)
    width = 0.55

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.bar(x, r_inj_f / scale, width=width, color="tab:blue", label="Realized injection")
    ax.bar(x, r_wd_f / scale, width=width, color="tab:orange", label="Realized withdrawal")
    _plot_net_segments(ax, x, r_net_f / scale, seg_width=width * 0.55, color="black", lw=2.6)

    ax.bar(
        x,
        p_inj_f / scale,
        width=width * 0.75,
        hatch="//",
        fill=False,
        edgecolor="tab:blue",
        linewidth=1.8,
        label="Projected injection",
    )
    ax.bar(
        x,
        p_wd_f / scale,
        width=width * 0.75,
        hatch="//",
        fill=False,
        edgecolor="tab:orange",
        linewidth=1.8,
        label="Projected withdrawal",
    )
    for x0, y0 in zip(x, p_net_f / scale):
        ax.hlines(
            y0,
            x0 - width * 0.28,
            x0 + width * 0.28,
            linewidth=2.6,
            linestyles="--",
            colors="black",
        )

    ax.axhline(0.0, color="black", linewidth=0.8)

    if cfg.rolling_valuation is not None:
        val_month_label = (cfg.rolling_valuation.valuation_date - pd.to_timedelta(cfg.timeline.day_start_hour, unit="h")).strftime("%b %Y")
        if val_month_label in all_labels:
            idx = all_labels.index(val_month_label)
            ax.axvline(idx, linewidth=1.2, linestyle="-", color="tab:blue", label="Valuation date")

    ax.set_xticks(x)
    ax.set_xticklabels(all_labels, rotation=45, ha="right")
    ax.set_title(f"Deltas from inventory path: {rolling_result.state.contract_name} / {scenario_name}")
    ax.set_xlabel("Month")
    ax.set_ylabel(f"Delta [{scale_label}]")
    ax.legend(ncol=2)
    ax.grid(True, axis="both", alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_delta_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_rolling_fifo_valuation_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    if not cfg.outputs.accounting_enabled or not cfg.outputs.fifo_valuation_charts:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.fifo_valuation_df
    if df.empty:
        return

    x = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    scenario_name = rolling_result.state.scenario_name

    qty_vals = np.concatenate([
        df["realized_fifo_inventory_qty"].to_numpy(dtype=float)[np.isfinite(df["realized_fifo_inventory_qty"].to_numpy(dtype=float))],
        df["projected_fifo_inventory_qty"].to_numpy(dtype=float)[np.isfinite(df["projected_fifo_inventory_qty"].to_numpy(dtype=float))],
    ])
    qty_scale, qty_label = choose_display_scale(qty_vals if len(qty_vals) > 0 else np.array([0.0]))

    val_vals = np.concatenate([
        df["realized_fifo_inventory_value"].to_numpy(dtype=float)[np.isfinite(df["realized_fifo_inventory_value"].to_numpy(dtype=float))],
        df["projected_fifo_inventory_value"].to_numpy(dtype=float)[np.isfinite(df["projected_fifo_inventory_value"].to_numpy(dtype=float))],
        df["realized_mtm_inventory_value"].to_numpy(dtype=float)[np.isfinite(df["realized_mtm_inventory_value"].to_numpy(dtype=float))],
        df["projected_mtm_inventory_value"].to_numpy(dtype=float)[np.isfinite(df["projected_mtm_inventory_value"].to_numpy(dtype=float))],
    ])
    val_scale, val_label = choose_display_scale(val_vals if len(val_vals) > 0 else np.array([0.0]))

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

    axes[0].plot(
        x,
        df["realized_fifo_inventory_qty"].to_numpy(dtype=float) / qty_scale,
        linewidth=2.0,
        linestyle="-",
        color="tab:blue",
        label="Realized FIFO inventory quantity",
    )
    axes[0].plot(
        x,
        df["projected_fifo_inventory_qty"].to_numpy(dtype=float) / qty_scale,
        linewidth=2.0,
        linestyle="--",
        color="tab:blue",
        label="Projected FIFO inventory quantity",
    )
    if cfg.rolling_valuation is not None:
        axes[0].axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", color="tab:blue", label="Valuation date")
    axes[0].set_ylabel(f"Quantity [{qty_label}]")
    axes[0].set_title(f"FIFO inventory valuation: {rolling_result.state.contract_name} / {scenario_name}")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        x,
        df["realized_fifo_inventory_value"].to_numpy(dtype=float) / val_scale,
        linewidth=2.0,
        linestyle="-",
        color="tab:blue",
        label="Realized FIFO book value",
    )
    axes[1].plot(
        x,
        df["projected_fifo_inventory_value"].to_numpy(dtype=float) / val_scale,
        linewidth=2.0,
        linestyle="--",
        color="tab:blue",
        label="Projected FIFO book value",
    )
    axes[1].plot(
        x,
        df["realized_mtm_inventory_value"].to_numpy(dtype=float) / val_scale,
        linewidth=2.0,
        linestyle="-",
        color="tab:orange",
        label="Realized MTM value",
    )
    axes[1].plot(
        x,
        df["projected_mtm_inventory_value"].to_numpy(dtype=float) / val_scale,
        linewidth=2.0,
        linestyle="--",
        color="tab:orange",
        label="Projected MTM value",
    )
    if cfg.rolling_valuation is not None:
        axes[1].axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", color="tab:blue", label="Valuation date")
    axes[1].set_ylabel(f"Value [{val_label}]")
    axes[1].set_xlabel("Time")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    _apply_time_axis_format(axes[1], x, _time_axis_style(rolling_result.setup.residual_contract_grid))

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_fifo_valuation_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_rolling_cashflow_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    if not cfg.outputs.accounting_enabled:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.stitched_cashflow_df
    x = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    scenario_name = rolling_result.state.scenario_name

    metric_specs = [
        ("injection cashflow", "cumulative_injection_cashflow"),
        ("withdrawal cashflow", "cumulative_withdrawal_cashflow"),
        ("trade cashflow", "cumulative_trade_cashflow"),
        ("gross realized PnL", "cumulative_realized_fifo_pnl"),
        ("financing cashflow", "cumulative_financing_cashflow"),
        ("tolling cashflow", "cumulative_tolling_cashflow"),
        ("degradation cashflow", "cumulative_degradation_cashflow"),
        ("net realized PnL", "cumulative_net_realized_pnl"),
        ("net cashflow", "cumulative_net_cashflow"),
    ]

    vals = []
    for _, col in metric_specs:
        for prefix in ["realized", "projected"]:
            arr = df[f"{prefix}_{col}"].to_numpy(dtype=float)
            vals.append(arr[np.isfinite(arr)])
    non_empty = [v for v in vals if len(v) > 0]
    if len(non_empty) == 0:
        return

    scale, scale_label = choose_display_scale(np.concatenate(non_empty))

    fig, ax = plt.subplots(figsize=(13, 5))

    for label, col in metric_specs:
        realized_arr = df[f"realized_{col}"].to_numpy(dtype=float) / scale
        projected_arr = df[f"projected_{col}"].to_numpy(dtype=float) / scale

        line_realized, = ax.plot(
            x,
            realized_arr,
            linewidth=2.2 if "net" in label else 2.0,
            linestyle="-",
            label=f"Realized cumulative {label}",
        )
        ax.plot(
            x,
            projected_arr,
            linewidth=2.2 if "net" in label else 2.0,
            linestyle="--",
            color=line_realized.get_color(),
            label=f"Projected cumulative {label}",
        )

    if cfg.rolling_valuation is not None:
        ax.axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", label="Valuation date")

    _apply_time_axis_format(ax, x, _time_axis_style(rolling_result.setup.residual_contract_grid))

    ax.set_title(f"Rolling cashflow view: {rolling_result.state.contract_name} / {scenario_name}")
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Cashflow / PnL [{scale_label}]")
    ax.legend(ncol=2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_cashflow_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_all_rolling_results(cfg: RunConfig, rolling_results: dict[str, RollingValuationResult]) -> None:
    if not rolling_results:
        return

    for _, rr in rolling_results.items():
        plot_rolling_price_chart(cfg, rr)
        plot_rolling_inventory_chart(cfg, rr)
        plot_rolling_delta_chart(cfg, rr)
        plot_rolling_fifo_valuation_chart(cfg, rr)
        plot_rolling_cashflow_chart(cfg, rr)
    if not rolling_results:
        return

    for key in sorted(rolling_results):
        rr = rolling_results[key]
        cfg_plot = _rolling_plot_cfg(cfg, rr)

        if cfg.outputs.progress:
            print(
                f"Plotting rolling outputs: {rr.state.contract_name} / "
                f"{rr.state.scenario_name} / "
                f"{pd.Timestamp(rr.state.valuation_date).strftime('%Y-%m-%d')}"
            )

        plot_rolling_price_chart(cfg_plot, rr)
        plot_rolling_inventory_chart(cfg_plot, rr)
        plot_rolling_delta_chart(cfg_plot, rr)
        plot_rolling_fifo_valuation_chart(cfg_plot, rr)
        plot_rolling_cashflow_chart(cfg_plot, rr)
    if not rolling_results:
        return

    for _, rr in rolling_results.items():
        plot_rolling_price_chart(cfg, rr)
        plot_rolling_inventory_chart(cfg, rr)
        plot_rolling_delta_chart(cfg, rr)
        plot_rolling_fifo_valuation_chart(cfg, rr)
        plot_rolling_cashflow_chart(cfg, rr)

def build_parameter_sensitivities(user_run_config: dict, base_cfg: RunConfig) -> dict[str, pd.DataFrame]:
    if not base_cfg.outputs.parameter_sensitivities:
        return {}

    grids = base_cfg.execution.sensitivity_grids
    if grids is None or len(grids) == 0:
        return {}

    tracker = ProgressTracker(enabled=base_cfg.outputs.progress)
    contract_names = base_cfg.execution.compare_contracts
    results_by_param: dict[str, list[dict]] = {}

    for param_name, values in grids.items():
        tracker.stage(f"Sensitivity analysis: {param_name}")
        param_records: list[dict] = []

        for val in tracker.iterator(values, desc=f"Sensitivity {param_name}", total=len(values)):
            cfg_dict = copy.deepcopy(user_run_config)

            cfg_dict["outputs"].update({
                "inventory_charts": False,
                "delta_charts": False,
                "histograms": False,
                "value_comparison": False,
                "crosscheck_tables": False,
                "spot_path_charts": False,
                "parameter_sensitivities": False,
                "show_charts": False,
                "save_charts": False,
                "fifo_valuation_charts": False,
                "cumulative_cashflow_charts": False,
            })

            if param_name not in cfg_dict["market"]:
                raise ValueError(f"Sensitivity parameter '{param_name}' not found in market config")

            cfg_dict["market"][param_name] = float(val)

            sens_cfg = normalize_run_config(cfg_dict)
            sens_market = build_market_scenarios_from_config(sens_cfg, progress=ProgressTracker(False))
            sens_grids = build_contract_grids_from_config(sens_cfg, progress=ProgressTracker(False))
            sens_results = value_contracts_across_scenarios(
                cfg=sens_cfg,
                contract_grids=sens_grids,
                market_scenarios=sens_market,
                basis_order=3,
                progress=ProgressTracker(False),
            )

            for contract in contract_names:
                for scenario, r in sens_results[contract].items():
                    param_records.append({
                        "parameter": param_name,
                        "parameter_value": float(val),
                        "contract": contract,
                        "scenario": scenario,
                        "value": float(r.value),
                    })

        results_by_param[param_name] = param_records

    return {k: pd.DataFrame(v) for k, v in results_by_param.items()}

def print_parameter_sensitivities(sensitivity_results: dict[str, pd.DataFrame]) -> None:
    for param_name, df in sensitivity_results.items():
        print()
        print(f"Sensitivity results: {param_name}")
        out = df.copy()
        out["value"] = out["value"].round(4)
        print(out.to_string(index=False))

def plot_parameter_sensitivities(cfg: RunConfig, sensitivity_results: dict[str, pd.DataFrame]) -> None:
    if not cfg.outputs.parameter_sensitivities:
        return

    if not sensitivity_results:
        print("No sensitivity results found.")
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    params = list(sensitivity_results.keys())
    all_vals = np.concatenate([df["value"].to_numpy(dtype=float) for df in sensitivity_results.values()])
    scale, scale_label = choose_display_scale(all_vals)

    fig, axes = plt.subplots(len(params), 1, figsize=(11, 4 * len(params)))
    if len(params) == 1:
        axes = [axes]

    for ax, param_name in zip(axes, params):
        df = sensitivity_results[param_name].copy()
        df["value_scaled"] = df["value"] / scale

        for (contract, scenario), sub in df.groupby(["contract", "scenario"]):
            sub = sub.sort_values("parameter_value")
            ax.plot(
                sub["parameter_value"],
                sub["value_scaled"],
                marker="o",
                linewidth=2,
                label=f"{contract} / {scenario}",
            )

        ax.set_title(f"Sensitivity: {param_name}")
        ax.set_xlabel(param_name)
        ax.set_ylabel(f"Gross value [{scale_label}]")
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / "parameter_sensitivities.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def _build_inventory_grid(contract: ContractConfig) -> Array:
    width = contract.max_inventory - contract.min_inventory
    n = int(np.floor(width / contract.inventory_grid_step + 1e-12)) + 1
    grid = contract.min_inventory + contract.inventory_grid_step * np.arange(n, dtype=float)

    if grid[-1] < contract.max_inventory - 1e-12:
        grid = np.append(grid, contract.max_inventory)
    else:
        grid[-1] = contract.max_inventory

    return grid

def _build_contract_masks(contract: ContractConfig, timeline: TimelineConfig) -> tuple[Array, Array]:
    dates = pd.to_datetime(timeline.inventory_datetimes)

    step_mask = np.zeros(len(dates) - 1, dtype=bool)
    inventory_mask = np.zeros(len(dates), dtype=bool)

    for i in range(len(dates) - 1):
        t0 = dates[i]
        t1 = dates[i + 1]
        if t0 >= contract.start and t1 <= contract.end:
            step_mask[i] = True

    for i, ts in enumerate(dates):
        if contract.start <= ts <= contract.end:
            inventory_mask[i] = True

    if not np.any(step_mask):
        raise ValueError(f"Contract '{contract.name}' has no active steps on the timeline")

    if np.sum(inventory_mask) != np.sum(step_mask) + 1:
        raise ValueError(f"Contract '{contract.name}' has inconsistent step/inventory masks")

    return step_mask, inventory_mask

def _build_step_capacities(contract: ContractConfig, timeline: TimelineConfig, step_mask: Array) -> tuple[Array, Array]:
    dates = pd.to_datetime(timeline.inventory_datetimes)

    step_injection_caps = np.zeros(len(dates) - 1, dtype=float)
    step_withdrawal_caps = np.zeros(len(dates) - 1, dtype=float)

    for i in np.where(step_mask)[0]:
        dt = dates[i + 1] - dates[i]
        step_injection_caps[i] = step_rate_capacity(contract.max_injection_rate, contract.rate_unit, dt)
        step_withdrawal_caps[i] = step_rate_capacity(contract.max_withdrawal_rate, contract.rate_unit, dt)

    return step_injection_caps, step_withdrawal_caps

def _map_min_fill_schedule(contract: ContractConfig, timeline: TimelineConfig, inventory_mask: Array) -> Array:
    dates = pd.to_datetime(timeline.inventory_datetimes)
    mins = np.full(len(dates), contract.min_inventory, dtype=float)

    for ts, frac in contract.min_fill_schedule.items():
        idx = np.where(dates == ts)[0]
        if len(idx) != 1:
            raise ValueError(f"Minimum fill timestamp {ts} is not on the timeline grid")
        mins[idx[0]] = max(mins[idx[0]], contract.max_inventory * float(frac))

    mins[~inventory_mask] = contract.min_inventory
    return mins

def _build_min_inventory_by_step(
    contract: ContractConfig,
    active_step_indices: Array,
    active_inventory_indices: Array,
    event_min_inventory: Array,
    step_injection_caps: Array,
) -> Array:
    mins = np.array(event_min_inventory, copy=True)

    terminal_idx = int(active_inventory_indices[-1])
    mins[terminal_idx] = max(mins[terminal_idx], contract.end_inventory)

    for i in range(len(active_step_indices) - 1, -1, -1):
        step_idx = int(active_step_indices[i])
        inv_idx = int(active_inventory_indices[i])
        next_inv_idx = int(active_inventory_indices[i + 1])

        mins[inv_idx] = max(
            mins[inv_idx],
            mins[next_inv_idx] - step_injection_caps[step_idx] * contract.charge_efficiency,
        )

    return mins

def build_contract_grid(name: str, contract: ContractConfig, timeline: TimelineConfig) -> ContractGrid:
    step_mask, inventory_mask = _build_contract_masks(contract, timeline)
    active_step_indices = np.where(step_mask)[0]
    active_inventory_indices = np.where(inventory_mask)[0]

    step_injection_caps, step_withdrawal_caps = _build_step_capacities(contract, timeline, step_mask)
    inventory_grid = _build_inventory_grid(contract)
    event_min_inventory = _map_min_fill_schedule(contract, timeline, inventory_mask)
    min_inventory_by_step = _build_min_inventory_by_step(
        contract=contract,
        active_step_indices=active_step_indices,
        active_inventory_indices=active_inventory_indices,
        event_min_inventory=event_min_inventory,
        step_injection_caps=step_injection_caps,
    )

    return ContractGrid(
        name=name,
        contract=contract,
        timeline=timeline,
        step_mask=step_mask,
        inventory_mask=inventory_mask,
        step_injection_caps=step_injection_caps,
        step_withdrawal_caps=step_withdrawal_caps,
        active_step_indices=active_step_indices,
        active_inventory_indices=active_inventory_indices,
        inventory_grid=inventory_grid,
        event_min_inventory=event_min_inventory,
        min_inventory_by_step=min_inventory_by_step,
    )

def build_contract_grids_from_config(cfg: RunConfig, progress: Any = None) -> dict[str, ContractGrid]:
    tracker = progress or ProgressTracker(False)
    out: dict[str, ContractGrid] = {}

    for name, contract in cfg.contracts.items():
        tracker.stage(f"Building contract grid: {name}")
        out[name] = build_contract_grid(name, contract, cfg.timeline)

    return out

def contract_i_min(grid: ContractGrid, t_local: int, inventory: float) -> float:
    step_idx = int(grid.active_step_indices[t_local])
    next_inv_idx = int(grid.active_inventory_indices[t_local + 1])

    technical = -grid.step_withdrawal_caps[step_idx] / grid.contract.discharge_efficiency
    scheduled = (grid.min_inventory_by_step[next_inv_idx] - inventory) / grid.contract.charge_efficiency
    return max(technical, scheduled)

def contract_i_max(grid: ContractGrid, t_local: int, inventory: float) -> float:
    step_idx = int(grid.active_step_indices[t_local])

    technical = grid.step_injection_caps[step_idx]
    headroom = (grid.contract.max_inventory - inventory) / grid.contract.charge_efficiency
    return min(technical, headroom)

def inventory_transition(grid: ContractGrid, inventory: float | Array, dv: float | Array) -> float | Array:
    inv_arr, dv_arr = np.broadcast_arrays(np.asarray(inventory, dtype=float), np.asarray(dv, dtype=float))
    out = np.array(inv_arr, copy=True)

    inj = dv_arr >= 0.0
    wd = dv_arr < 0.0

    out[inj] = inv_arr[inj] + grid.contract.charge_efficiency * dv_arr[inj]
    out[wd] = inv_arr[wd] + dv_arr[wd] / grid.contract.discharge_efficiency

    if out.ndim == 0:
        return float(out)
    return out

def lower_inventory_from_start(grid: ContractGrid) -> Array:
    lower = np.empty(grid.n_inventory_points, dtype=float)
    lower[0] = grid.contract.start_inventory

    for k in range(grid.n_steps):
        step_idx = int(grid.active_step_indices[k])
        next_inv_idx = int(grid.active_inventory_indices[k + 1])

        lower[k + 1] = max(
            grid.min_inventory_by_step[next_inv_idx],
            lower[k] - grid.step_withdrawal_caps[step_idx] / grid.contract.discharge_efficiency,
        )

    return lower

def upper_inventory_from_start(grid: ContractGrid) -> Array:
    upper = np.empty(grid.n_inventory_points, dtype=float)
    upper[0] = grid.contract.start_inventory

    for k in range(grid.n_steps):
        step_idx = int(grid.active_step_indices[k])
        upper[k + 1] = min(
            grid.contract.max_inventory,
            upper[k] + grid.contract.charge_efficiency * grid.step_injection_caps[step_idx],
        )

    return upper

def lower_inventory_viable_to_end(grid: ContractGrid) -> Array:
    lower = np.full(grid.n_inventory_points, grid.contract.min_inventory, dtype=float)
    lower[-1] = max(grid.min_inventory_by_step[grid.active_inventory_indices[-1]], grid.contract.end_inventory)

    for k in range(grid.n_steps - 1, -1, -1):
        step_idx = int(grid.active_step_indices[k])
        inv_idx = int(grid.active_inventory_indices[k])

        lower[k] = max(
            grid.min_inventory_by_step[inv_idx],
            lower[k + 1] - grid.contract.charge_efficiency * grid.step_injection_caps[step_idx],
        )

    return lower

def upper_inventory_viable_to_end(grid: ContractGrid) -> Array:
    upper = np.empty(grid.n_inventory_points, dtype=float)
    upper[-1] = grid.contract.end_inventory

    for k in range(grid.n_steps - 1, -1, -1):
        step_idx = int(grid.active_step_indices[k])

        upper[k] = min(
            grid.contract.max_inventory,
            upper[k + 1] + grid.step_withdrawal_caps[step_idx] / grid.contract.discharge_efficiency,
        )

    return upper

def feasible_envelope(grid: ContractGrid) -> tuple[Array, Array]:
    lower_start = lower_inventory_from_start(grid)
    upper_start = upper_inventory_from_start(grid)
    lower_end = lower_inventory_viable_to_end(grid)
    upper_end = upper_inventory_viable_to_end(grid)

    lower = np.maximum(lower_start, lower_end)
    upper = np.minimum(upper_start, upper_end)

    if np.any(lower > upper + 1e-10):
        bad = int(np.argmax(lower > upper + 1e-10))
        raise ValueError(f"Envelope infeasible for contract '{grid.name}' at local step {bad}")

    return lower, upper

def envelope_components(grid: ContractGrid) -> dict[str, Array]:
    lower_start = lower_inventory_from_start(grid)
    upper_start = upper_inventory_from_start(grid)
    lower_end = lower_inventory_viable_to_end(grid)
    upper_end = upper_inventory_viable_to_end(grid)
    lower, upper = feasible_envelope(grid)

    return {
        "lower_from_start": lower_start,
        "upper_from_start": upper_start,
        "lower_to_end": lower_end,
        "upper_to_end": upper_end,
        "lower": lower,
        "upper": upper,
    }

def normalized_soc(grid: ContractGrid, inventory: float) -> float:
    width = grid.contract.max_inventory - grid.contract.min_inventory
    if width <= 0.0:
        return 0.0
    return float((inventory - grid.contract.min_inventory) / width)

def step_duration_hours(grid: ContractGrid, t_local: int) -> float:
    step_idx = int(grid.active_step_indices[t_local])
    return float(grid.timeline.dt[step_idx]) * 365.0 * 24.0

def degradation_breakdown(grid: ContractGrid, t_local: int, inventory: float, dv: float) -> DegradationBreakdown:
    c = grid.contract

    if c.asset_type != "bess":
        return DegradationBreakdown(0.0, 0.0, 0.0, 0.0)

    if c.degradation_model == "none":
        return DegradationBreakdown(0.0, 0.0, 0.0, 0.0)

    throughput = abs(float(dv))
    step_idx = int(grid.active_step_indices[t_local])
    max_step_energy = max(grid.step_injection_caps[step_idx], grid.step_withdrawal_caps[step_idx], 1e-12)
    power_ratio = throughput / max_step_energy
    soc = normalized_soc(grid, inventory)
    hours = step_duration_hours(grid, t_local)

    base_throughput = c.throughput_cost_per_mwh * throughput

    if c.degradation_model == "throughput":
        return DegradationBreakdown(base_throughput, 0.0, 0.0, 0.0)

    power_stress = c.power_stress_cost_per_mwh * (power_ratio ** c.power_stress_exponent) * throughput
    soc_stress = c.soc_stress_cost_per_mwh * (abs(soc - 0.5) ** c.soc_stress_exponent) * throughput
    high_soc_excess = max(0.0, soc - c.high_soc_threshold)
    calendar_high_soc = c.calendar_high_soc_cost_per_mwh_per_hour * high_soc_excess * hours * c.max_inventory

    return DegradationBreakdown(
        throughput=base_throughput,
        power_stress=power_stress,
        soc_stress=soc_stress,
        calendar_high_soc=calendar_high_soc,
    )

def degradation_cost(grid: ContractGrid, t_local: int, inventory: float | Array, dv: float | Array) -> float | Array:
    inv_arr, dv_arr = np.broadcast_arrays(np.asarray(inventory, dtype=float), np.asarray(dv, dtype=float))
    out = np.empty_like(inv_arr, dtype=float)

    it = np.nditer([inv_arr, dv_arr, out], op_flags=[["readonly"], ["readonly"], ["writeonly"]])
    for inv_i, dv_i, out_i in it:
        out_i[...] = degradation_breakdown(grid, t_local, float(inv_i), float(dv_i)).total

    if out.ndim == 0:
        return float(out)
    return out

def contract_trade_cashflow(contract: ContractConfig, price: float | Array, dv: float | Array) -> float | Array:
    p_arr, dv_arr = np.broadcast_arrays(np.asarray(price, dtype=float), np.asarray(dv, dtype=float))
    out = np.zeros_like(p_arr, dtype=float)

    inj_mask = dv_arr > 0.0
    wd_mask = dv_arr < 0.0

    if np.any(inj_mask):
        out[inj_mask] = -((1.0 + contract.inj_cost_pct) * p_arr[inj_mask] + contract.inj_cost_fixed) * dv_arr[inj_mask]
    if np.any(wd_mask):
        out[wd_mask] = -((1.0 - contract.wd_cost_pct) * p_arr[wd_mask] - contract.wd_cost_fixed) * dv_arr[wd_mask]

    if out.ndim == 0:
        return float(out)
    return out

def contract_terminal_penalty(grid: ContractGrid, terminal_inventory: float | Array) -> float | Array:
    out = -grid.contract.terminal_penalty_per_unit * np.abs(
        np.asarray(terminal_inventory, dtype=float) - grid.contract.end_inventory
    )
    if np.asarray(out).ndim == 0:
        return float(out)
    return out

def candidate_actions(grid: ContractGrid, t_local: int, inventory: float) -> Array:
    lo = contract_i_min(grid, t_local, inventory)
    hi = contract_i_max(grid, t_local, inventory)

    if lo > hi + 1e-12:
        return np.empty(0, dtype=float)

    actions = {0.0, float(lo), float(hi)}
    for inv_next in grid.inventory_grid:
        if inv_next >= inventory:
            dv = (inv_next - inventory) / grid.contract.charge_efficiency
        else:
            dv = (inv_next - inventory) * grid.contract.discharge_efficiency

        if lo - 1e-12 <= dv <= hi + 1e-12:
            actions.add(float(dv))

    out = np.array(sorted(actions), dtype=float)
    out = out[(out >= lo - 1e-12) & (out <= hi + 1e-12)]
    return out

def build_residual_timeline(full_timeline: TimelineConfig, valuation_date: pd.Timestamp) -> TimelineConfig:
    dates = pd.to_datetime(full_timeline.inventory_datetimes)
    idx = np.where(dates == valuation_date)[0]
    if len(idx) != 1:
        raise ValueError("valuation_date must lie on timeline grid")

    residual_dates = list(dates[idx[0]:])
    if len(residual_dates) < 2:
        raise ValueError("Residual timeline must have at least two points")

    dt = np.diff(pd.Series(residual_dates).astype("int64") / 1e9) / (365.0 * 24.0 * 3600.0)

    return TimelineConfig(
        start=residual_dates[0],
        end=residual_dates[-1],
        freq=full_timeline.freq,
        day_start_hour=full_timeline.day_start_hour,
        dt=np.asarray(dt, dtype=float),
        inventory_datetimes=residual_dates,
    )

def build_residual_contract_config(
    contract: ContractConfig,
    valuation_date: pd.Timestamp,
    current_inventory: float,
) -> ContractConfig:
    future_schedule = {
        ts: v for ts, v in contract.min_fill_schedule.items()
        if ts >= valuation_date
    }

    return ContractConfig(
        name=contract.name,
        asset_type=contract.asset_type,
        start=valuation_date,
        end=contract.end,
        start_inventory=float(current_inventory),
        end_inventory=contract.end_inventory,
        min_inventory=contract.min_inventory,
        max_inventory=contract.max_inventory,
        inventory_grid_step=contract.inventory_grid_step,
        max_injection_rate=contract.max_injection_rate,
        max_withdrawal_rate=contract.max_withdrawal_rate,
        rate_unit=contract.rate_unit,
        inj_cost_pct=contract.inj_cost_pct,
        wd_cost_pct=contract.wd_cost_pct,
        inj_cost_fixed=contract.inj_cost_fixed,
        wd_cost_fixed=contract.wd_cost_fixed,
        interest_rate=contract.interest_rate,
        terminal_penalty_per_unit=contract.terminal_penalty_per_unit,
        min_fill_schedule=future_schedule,
        charge_efficiency=contract.charge_efficiency,
        discharge_efficiency=contract.discharge_efficiency,
        degradation_model=contract.degradation_model,
        throughput_cost_per_mwh=contract.throughput_cost_per_mwh,
        power_stress_cost_per_mwh=contract.power_stress_cost_per_mwh,
        power_stress_exponent=contract.power_stress_exponent,
        soc_stress_cost_per_mwh=contract.soc_stress_cost_per_mwh,
        soc_stress_exponent=contract.soc_stress_exponent,
        calendar_high_soc_cost_per_mwh_per_hour=contract.calendar_high_soc_cost_per_mwh_per_hour,
        high_soc_threshold=contract.high_soc_threshold,
        gas_financing_enabled=contract.gas_financing_enabled,
        gas_financing_rate=contract.gas_financing_rate,
        tolling_fee_enabled=contract.tolling_fee_enabled,
        tolling_fee_mode=contract.tolling_fee_mode,
        tolling_fee_value=contract.tolling_fee_value,
    )

class StorageValuationEngine:
    def __init__(self, contract_grid: ContractGrid, basis_fn: Callable[[Array], Array] | None = None) -> None:
        self.grid = contract_grid
        self.basis_fn = basis_fn or power_basis(3)
        self.inventory_grid = contract_grid.inventory_grid
        self._env_low, self._env_high = feasible_envelope(contract_grid)
        self._action_cache: dict[tuple[int, int], Array] = {}

    def _local_inventory_point_index(self, inventory: float) -> int:
        return int(np.argmin(np.abs(self.inventory_grid - inventory)))

    def candidate_actions(self, t_local: int, inventory: float) -> Array:
        idx = self._local_inventory_point_index(inventory)
        key = (t_local, idx)

        if abs(self.inventory_grid[idx] - inventory) < 1e-10 and key in self._action_cache:
            return self._action_cache[key]

        next_lo = self._env_low[t_local + 1]
        next_hi = self._env_high[t_local + 1]

        admissible = []
        for dv in candidate_actions(self.grid, t_local, inventory):
            inv_next = float(inventory_transition(self.grid, inventory, dv))
            if next_lo - 1e-12 <= inv_next <= next_hi + 1e-12:
                admissible.append(float(dv))

        out = np.array(sorted(set(admissible)), dtype=float)

        if abs(self.inventory_grid[idx] - inventory) < 1e-10:
            self._action_cache[key] = out

        return out

    def _extract_active_prices(self, full_paths: Array) -> Array:
        arr = np.asarray(full_paths, dtype=float)
        return arr[:, self.grid.active_inventory_indices]

    def immediate_value(
        self,
        prices: float | Array,
        t_local: int,
        inventory: float | Array,
        dv: float | Array,
    ) -> float | Array:
        trade_cf = contract_trade_cashflow(self.grid.contract, prices, dv)
        deg = degradation_cost(self.grid, t_local, inventory, dv)
        return np.asarray(trade_cf, dtype=float) - np.asarray(deg, dtype=float)

    def fit_policy_on_spot_paths(
        self,
        train_spot_paths: Array,
        progress: ProgressTracker | None = None,
    ) -> Policy:
        tracker = progress or ProgressTracker(False)
        spot_active = self._extract_active_prices(train_spot_paths)

        n_paths = spot_active.shape[0]
        n_steps = self.grid.n_steps
        n_grid = len(self.inventory_grid)

        env_low, env_high = self._env_low, self._env_high

        Y_next = np.repeat(
            np.asarray(contract_terminal_penalty(self.grid, self.inventory_grid), dtype=float)[None, :],
            n_paths,
            axis=0,
        )
        Y_next[:, self.inventory_grid < env_low[-1] - 1e-12] = -np.inf
        Y_next[:, self.inventory_grid > env_high[-1] + 1e-12] = -np.inf

        continuation_betas_rev: list[list[Array]] = []

        for t_local in tracker.iterator(
            range(n_steps - 1, -1, -1),
            desc=f"Fitting policy {self.grid.name}",
            total=n_steps,
        ):
            prices_t = spot_active[:, t_local]
            step_idx = int(self.grid.active_step_indices[t_local])
            discount = float(np.exp(-self.grid.contract.interest_rate * self.grid.timeline.dt[step_idx]))

            discounted = discount * Y_next
            cont_hat_grid = np.empty((n_paths, n_grid), dtype=float)
            betas_t: list[Array] = []

            n_basis = self.basis_fn(np.array([1.0])).shape[1]

            for j in range(n_grid):
                y_col = discounted[:, j]
                finite = np.isfinite(y_col)

                if np.sum(finite) < n_basis:
                    beta_j = np.zeros(n_basis, dtype=float)
                    cont_hat_grid[:, j] = np.nanmean(y_col[finite]) if np.any(finite) else -1e18
                else:
                    beta_j = fit_ols(prices_t[finite], y_col[finite], self.basis_fn)
                    cont_hat_grid[:, j] = predict_ols(prices_t, beta_j, self.basis_fn)

                betas_t.append(beta_j)

            continuation_betas_rev.append(betas_t)
            Y_curr = np.full((n_paths, n_grid), -np.inf, dtype=float)

            for i, inv in enumerate(self.inventory_grid):
                if inv < env_low[t_local] - 1e-12 or inv > env_high[t_local] + 1e-12:
                    continue

                actions = self.candidate_actions(t_local, float(inv))
                if actions.size == 0:
                    continue

                best_val = np.full(n_paths, -np.inf, dtype=float)

                for dv in actions:
                    inv_next = float(inventory_transition(self.grid, inv, dv))
                    cont = interp_rowwise(self.inventory_grid, cont_hat_grid, inv_next)
                    immediate = np.asarray(self.immediate_value(prices_t, t_local, inv, dv), dtype=float)
                    total = immediate + cont
                    best_val = np.maximum(best_val, total)

                Y_curr[:, i] = best_val

            Y_next = Y_curr

        return Policy(continuation_betas=continuation_betas_rev[::-1])

    def apply_policy(
        self,
        spot_paths: Array,
        policy: Policy,
        progress: ProgressTracker | None = None,
    ) -> tuple[Array, Array]:
        tracker = progress or ProgressTracker(False)
        spot_active = self._extract_active_prices(spot_paths)

        n_paths = spot_active.shape[0]
        n_steps = self.grid.n_steps
        n_grid = len(self.inventory_grid)

        inventory = np.full((n_paths, n_steps + 1), np.nan, dtype=float)
        exercise = np.zeros((n_paths, n_steps), dtype=float)
        inventory[:, 0] = self.grid.contract.start_inventory

        for t_local in tracker.iterator(
            range(n_steps),
            desc=f"Applying policy {self.grid.name}",
            total=n_steps,
        ):
            prices_t = spot_active[:, t_local]
            cont_hat_grid = np.empty((n_paths, n_grid), dtype=float)

            for j, beta_j in enumerate(policy.continuation_betas[t_local]):
                cont_hat_grid[:, j] = predict_ols(prices_t, beta_j, self.basis_fn)

            for m in range(n_paths):
                inv = float(inventory[m, t_local])
                actions = self.candidate_actions(t_local, inv)

                best_value = -np.inf
                best_dv = None

                for dv in actions:
                    inv_next = float(inventory_transition(self.grid, inv, dv))
                    cont = float(np.interp(inv_next, self.inventory_grid, cont_hat_grid[m]))
                    immediate = float(self.immediate_value(float(prices_t[m]), t_local, inv, dv))
                    total = immediate + cont

                    if total > best_value:
                        best_value = total
                        best_dv = float(dv)

                if best_dv is None:
                    raise ValueError(
                        f"No admissible action found for contract={self.grid.name}, path={m}, t={t_local}"
                    )

                exercise[m, t_local] = best_dv
                inventory[m, t_local + 1] = float(inventory_transition(self.grid, inv, best_dv))

        return exercise, inventory

    def path_cashflows(
        self,
        full_spot_paths: Array,
        exercise_paths: Array,
        inventory_paths: Array,
    ) -> Array:
        spot_active = self._extract_active_prices(full_spot_paths)
        ex_arr = np.asarray(exercise_paths, dtype=float)
        inv_arr = np.asarray(inventory_paths, dtype=float)

        out = np.zeros(ex_arr.shape[0], dtype=float)
        cumulative_time = 0.0

        for t_local in range(self.grid.n_steps):
            step_idx = int(self.grid.active_step_indices[t_local])
            cumulative_time += float(self.grid.timeline.dt[step_idx])
            discount = float(np.exp(-self.grid.contract.interest_rate * cumulative_time))

            cf = np.asarray(
                self.immediate_value(
                    spot_active[:, t_local],
                    t_local,
                    inv_arr[:, t_local],
                    ex_arr[:, t_local],
                ),
                dtype=float,
            )
            out += discount * cf

        terminal_discount = float(np.exp(-self.grid.contract.interest_rate * cumulative_time))
        out += terminal_discount * np.asarray(contract_terminal_penalty(self.grid, inv_arr[:, -1]), dtype=float)

        return out

    def intrinsic_value(
        self,
        forward_curve: Array,
        progress: ProgressTracker | None = None,
    ) -> StorageValuationResult:
        tracker = progress or ProgressTracker(False)

        fwd = np.asarray(forward_curve, dtype=float).reshape(-1)
        fwd_active = fwd[self.grid.active_inventory_indices]

        n_steps = self.grid.n_steps
        n_grid = len(self.inventory_grid)
        env_low, env_high = self._env_low, self._env_high

        V = np.full((n_steps + 1, n_grid), -np.inf, dtype=float)
        A = np.full((n_steps, n_grid), np.nan, dtype=float)

        V[-1] = np.asarray(contract_terminal_penalty(self.grid, self.inventory_grid), dtype=float)
        V[-1, self.inventory_grid < env_low[-1] - 1e-12] = -np.inf
        V[-1, self.inventory_grid > env_high[-1] + 1e-12] = -np.inf

        for t_local in tracker.iterator(
            range(n_steps - 1, -1, -1),
            desc=f"Intrinsic DP {self.grid.name}",
            total=n_steps,
        ):
            price_t = float(fwd_active[t_local])
            step_idx = int(self.grid.active_step_indices[t_local])
            discount = float(np.exp(-self.grid.contract.interest_rate * self.grid.timeline.dt[step_idx]))

            for i, inv in enumerate(self.inventory_grid):
                if inv < env_low[t_local] - 1e-12 or inv > env_high[t_local] + 1e-12:
                    continue

                actions = self.candidate_actions(t_local, float(inv))
                if actions.size == 0:
                    continue

                best_val = -np.inf
                best_dv = None

                for dv in actions:
                    inv_next = float(inventory_transition(self.grid, inv, dv))
                    cont = float(np.interp(inv_next, self.inventory_grid, V[t_local + 1]))
                    total = float(self.immediate_value(price_t, t_local, inv, dv)) + discount * cont

                    if total > best_val:
                        best_val = total
                        best_dv = float(dv)

                if best_dv is not None:
                    V[t_local, i] = best_val
                    A[t_local, i] = best_dv

        value0 = float(np.interp(self.grid.contract.start_inventory, self.inventory_grid, V[0]))

        inventory = np.zeros(n_steps + 1, dtype=float)
        exercise = np.zeros(n_steps, dtype=float)
        inventory[0] = self.grid.contract.start_inventory

        for t_local in range(n_steps):
            actions = self.candidate_actions(t_local, inventory[t_local])
            suggested = float(
                np.interp(
                    inventory[t_local],
                    self.inventory_grid,
                    np.nan_to_num(A[t_local], nan=0.0),
                )
            )
            dv = float(actions[np.argmin(np.abs(actions - suggested))])
            inventory[t_local + 1] = float(inventory_transition(self.grid, inventory[t_local], dv))
            exercise[t_local] = dv

        return StorageValuationResult(
            name=f"{self.grid.name}/intrinsic",
            value=value0,
            inventory_paths=inventory.reshape(1, -1),
            exercise_paths=exercise.reshape(1, -1),
            cashflows=np.array([value0], dtype=float),
            policy=None,
            intrinsic_inventory=inventory,
            intrinsic_exercise=exercise,
        )

    def extrinsic_value(
        self,
        market_scenario: MarketScenario,
        progress: ProgressTracker | None = None,
    ) -> StorageValuationResult:
        tracker = progress or ProgressTracker(False)
        tracker.stage(f"Valuing contract '{self.grid.name}' on scenario '{market_scenario.name}'")

        policy = self.fit_policy_on_spot_paths(market_scenario.train_spot_paths, progress=tracker)
        exercise_paths, inventory_paths = self.apply_policy(market_scenario.eval_spot_paths, policy, progress=tracker)
        cashflows = self.path_cashflows(market_scenario.eval_spot_paths, exercise_paths, inventory_paths)

        return StorageValuationResult(
            name=f"{self.grid.name}/{market_scenario.name}",
            value=float(np.mean(cashflows)),
            inventory_paths=inventory_paths,
            exercise_paths=exercise_paths,
            cashflows=cashflows,
            policy=policy,
        )

def value_contracts_across_scenarios(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    market_scenarios: dict[str, MarketScenario],
    basis_order: int = 3,
    progress: ProgressTracker | None = None,
) -> dict[str, dict[str, StorageValuationResult]]:
    tracker = progress or ProgressTracker(False)
    results: dict[str, dict[str, StorageValuationResult]] = {}

    first_scenario = next(iter(market_scenarios.values()))

    for contract_name in cfg.execution.compare_contracts:
        grid = contract_grids[contract_name]
        engine = StorageValuationEngine(grid, basis_fn=power_basis(basis_order))

        tracker.stage(f"Running intrinsic valuation for '{contract_name}'")
        intrinsic = engine.intrinsic_value(first_scenario.forward_curve, progress=tracker)
        results[contract_name] = {"intrinsic": intrinsic}

        for scenario_name, market_scenario in market_scenarios.items():
            extrinsic = engine.extrinsic_value(market_scenario, progress=tracker)
            results[contract_name][scenario_name] = extrinsic

    return results

def summarize_valuation_results(results: dict[str, dict[str, StorageValuationResult]]) -> None:
    for contract_name, block in results.items():
        print()
        print(f"Contract: {contract_name}")
        for scenario_name, res in block.items():
            print(f"  {scenario_name}: EUR {res.value:,.2f}")

import matplotlib.dates as mdates

def average_inventory_path_for_result(result: StorageValuationResult) -> Array:
    arr = np.asarray(result.inventory_paths, dtype=float)
    if arr.ndim == 1:
        return arr
    return np.mean(arr, axis=0)

def average_exercise_path_for_result(result: StorageValuationResult) -> Array:
    arr = np.asarray(result.exercise_paths, dtype=float)
    if arr.ndim == 1:
        return arr
    return np.mean(arr, axis=0)

def average_spot_path_for_scenario(scenario: MarketScenario) -> Array:
    arr = np.asarray(scenario.eval_spot_paths, dtype=float)
    if arr.ndim == 1:
        return arr
    return np.mean(arr, axis=0)

def interval_delta_profile_from_inventory_path(inventory_path: Array) -> dict[str, Array]:
    inv = np.asarray(inventory_path, dtype=float).reshape(-1)
    changes = np.diff(inv)

    injection = np.where(changes > 0.0, changes, 0.0)
    withdrawal = np.where(changes < 0.0, changes, 0.0)
    net = changes.copy()

    return {
        "injection": injection,
        "withdrawal": withdrawal,
        "net": net,
    }

def _time_axis_style(grid: ContractGrid) -> str:
    dates = pd.to_datetime(grid.active_step_datetimes())
    if len(dates) < 2:
        return "datetime"

    step = dates[1] - dates[0]
    horizon = dates[-1] - dates[0]

    if step <= pd.Timedelta(hours=1):
        return "datetime"
    if step <= pd.Timedelta(days=1):
        if horizon <= pd.Timedelta(days=45):
            return "date"
        return "month"
    return "month"

def _apply_time_axis_format(ax, datetimes: Array | pd.DatetimeIndex | list[pd.Timestamp], style: str) -> None:
    x = pd.DatetimeIndex(pd.to_datetime(datetimes))

    if style == "datetime":
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=12))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d %H:%M"))
        ax.tick_params(axis="x", rotation=45)
        return

    if style == "date":
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=12))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        ax.tick_params(axis="x", rotation=45)
        return

    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(axis="x", rotation=45)

def _bess_step_tick_positions_and_labels(grid: ContractGrid, max_labels: int = 16) -> tuple[Array, list[str]]:
    dt = pd.to_datetime(grid.active_step_datetimes())
    labels = [ts.strftime("%Y-%m-%d %H:%M") for ts in dt]
    step = max(1, len(labels) // max_labels)
    idx = np.arange(0, len(labels), step)
    return idx, [labels[i] for i in idx]

def _contract_month_index_for_grid(grid: ContractGrid) -> Array:
    dates = pd.to_datetime(grid.active_step_datetimes())
    shifted = dates - pd.to_timedelta(grid.timeline.day_start_hour, unit="h")

    month_map: dict[tuple[int, int], int] = {}
    idx = np.empty(len(shifted), dtype=int)
    counter = 0

    for i, ts in enumerate(shifted):
        key = (ts.year, ts.month)
        if key not in month_map:
            month_map[key] = counter
            counter += 1
        idx[i] = month_map[key]

    return idx

def _contract_month_labels_for_grid(grid: ContractGrid) -> list[str]:
    dates = pd.to_datetime(grid.active_step_datetimes())
    shifted = dates - pd.to_timedelta(grid.timeline.day_start_hour, unit="h")

    labels: list[str] = []
    seen: set[tuple[int, int]] = set()

    for ts in shifted:
        key = (ts.year, ts.month)
        if key not in seen:
            seen.add(key)
            labels.append(ts.strftime("%b %Y"))

    return labels

def bucketed_delta_profile_from_inventory_path(inventory_path: Array, grid: ContractGrid) -> dict[str, Array]:
    if grid.contract.asset_type == "bess":
        return interval_delta_profile_from_inventory_path(inventory_path)

    inv = np.asarray(inventory_path, dtype=float).reshape(-1)
    if inv.shape[0] != grid.n_steps + 1:
        raise ValueError("inventory_path length mismatch")

    changes = np.diff(inv)
    month_idx = _contract_month_index_for_grid(grid)
    n_months = int(month_idx.max()) + 1

    injection = np.zeros(n_months, dtype=float)
    withdrawal = np.zeros(n_months, dtype=float)
    net = np.zeros(n_months, dtype=float)

    for m in range(n_months):
        sel = month_idx == m
        month_changes = changes[sel]
        injection[m] = float(np.sum(month_changes[month_changes > 0.0]))
        withdrawal[m] = float(np.sum(month_changes[month_changes < 0.0]))
        net[m] = float(np.sum(month_changes))

    return {
        "injection": injection,
        "withdrawal": withdrawal,
        "net": net,
    }

def build_delta_crosscheck_table(name: str, result: StorageValuationResult, grid: ContractGrid) -> pd.DataFrame:
    avg_inv = average_inventory_path_for_result(result)
    prof = bucketed_delta_profile_from_inventory_path(avg_inv, grid)

    if grid.contract.asset_type == "bess":
        dt = pd.to_datetime(grid.active_step_datetimes())
        return pd.DataFrame({
            "scenario": name,
            "time": [ts.strftime("%Y-%m-%d %H:%M") for ts in dt],
            "gross_injection": prof["injection"],
            "gross_withdrawal": prof["withdrawal"],
            "net_delta": prof["net"],
        })

    labels = _contract_month_labels_for_grid(grid)
    month_idx = _contract_month_index_for_grid(grid)
    n_months = len(labels)

    periods_per_month = np.zeros(n_months, dtype=int)
    max_inj = np.zeros(n_months, dtype=float)
    max_wd = np.zeros(n_months, dtype=float)

    avg_inv_arr = np.asarray(avg_inv, dtype=float)
    opening = np.zeros(n_months, dtype=float)
    closing = np.zeros(n_months, dtype=float)

    for m in range(n_months):
        sel = month_idx == m
        step_ids = grid.active_step_indices[sel]
        periods_per_month[m] = int(np.sum(sel))
        max_inj[m] = float(np.sum(grid.step_injection_caps[step_ids]))
        max_wd[m] = -float(np.sum(grid.step_withdrawal_caps[step_ids]))

        day_idx = np.where(sel)[0]
        start_i = int(day_idx[0])
        end_i = int(day_idx[-1] + 1)
        opening[m] = avg_inv_arr[start_i]
        closing[m] = avg_inv_arr[end_i]

    return pd.DataFrame({
        "scenario": name,
        "month": labels,
        "periods": periods_per_month,
        "opening_inventory": opening,
        "closing_inventory": closing,
        "gross_injection": prof["injection"],
        "gross_withdrawal": prof["withdrawal"],
        "net_delta": prof["net"],
        "closing_minus_opening": closing - opening,
        "reconciliation_error": prof["net"] - (closing - opening),
        "max_possible_injection": max_inj,
        "max_possible_withdrawal": max_wd,
    })

def print_crosscheck_tables(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    results: dict[str, dict[str, StorageValuationResult]],
) -> None:
    if not cfg.outputs.crosscheck_tables:
        return

    for contract_name, block in results.items():
        grid = contract_grids[contract_name]
        for scenario_name, res in block.items():
            df = build_delta_crosscheck_table(
                name=f"{contract_name}/{scenario_name}",
                result=res,
                grid=grid,
            )
            print()
            print(f"{contract_name}/{scenario_name}")
            print(df.round(4).to_string(index=False))

def plot_market_scenarios(cfg: RunConfig, market_scenarios: dict[str, MarketScenario]) -> None:
    if not cfg.outputs.spot_path_charts:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    for scenario_name, scenario in market_scenarios.items():
        x = pd.DatetimeIndex(pd.to_datetime(scenario.timeline.inventory_datetimes))
        fwd = scenario.forward_curve
        spot = scenario.eval_spot_paths
        avg_spot = average_spot_path_for_scenario(scenario)

        scale, scale_label = choose_display_scale(np.concatenate([fwd, avg_spot]))

        fig, ax = plt.subplots(figsize=(12, 5))
        n_show = min(20, spot.shape[0])

        for i in range(n_show):
            ax.plot(x, spot[i] / scale, linewidth=0.8, alpha=0.20)

        ax.plot(x, avg_spot / scale, linewidth=2.0, label="Average simulated spot")
        ax.plot(x, fwd / scale, linestyle="--", linewidth=2.0, label="Forward curve")

        style = "datetime"
        if len(x) >= 2:
            step = x[1] - x[0]
            horizon = x[-1] - x[0]
            if step > pd.Timedelta(hours=1):
                style = "date" if horizon <= pd.Timedelta(days=45) else "month"

        _apply_time_axis_format(ax, x, style)

        ax.set_title(f"Simulated spot paths vs forward curve ({scenario_name})")
        ax.set_xlabel("Time")
        ax.set_ylabel(f"Price [{scale_label}]")
        ax.legend()

        fig.tight_layout()
        if cfg.outputs.save_charts:
            fig.savefig(outdir / f"market_scenario_{scenario_name}.png", bbox_inches="tight")
        if cfg.outputs.show_charts:
            plt.show()
        plt.close(fig)

def plot_value_comparison(cfg: RunConfig, results: dict[str, dict[str, StorageValuationResult]]) -> None:
    if not cfg.outputs.value_comparison:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    contract_names = list(results.keys())
    scenario_names = list(next(iter(results.values())).keys())

    raw_vals = []
    for contract_name in contract_names:
        for sc in scenario_names:
            raw_vals.append(results[contract_name][sc].value)

    scale, scale_label = choose_display_scale(np.array(raw_vals, dtype=float))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(scenario_names), dtype=float)
    width = 0.8 / max(1, len(contract_names))

    for j, contract_name in enumerate(contract_names):
        vals = np.array([results[contract_name][sc].value for sc in scenario_names], dtype=float) / scale
        xpos = x - 0.4 + width / 2 + j * width
        ax.bar(xpos, vals, width=width, label=contract_name)

    ax.set_xticks(x)
    ax.set_xticklabels(scenario_names)
    ax.set_ylabel(f"Value [{scale_label}]")
    ax.set_title("Gross contract value comparison")
    ax.legend()

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / "value_comparison.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_inventory_comparison(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    results: dict[str, dict[str, StorageValuationResult]],
) -> None:
    if not cfg.outputs.inventory_charts:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)
    scenario_keys = list(next(iter(results.values())).keys())

    for scenario_key in scenario_keys:
        fig, axes = plt.subplots(len(results), 1, figsize=(13, 4.5 * len(results)), sharex=False)
        if len(results) == 1:
            axes = [axes]

        for ax, (contract_name, block) in zip(axes, results.items()):
            grid = contract_grids[contract_name]
            xdt = pd.DatetimeIndex(pd.to_datetime(grid.active_inventory_datetimes()))
            env = envelope_components(grid)
            avg_inv = average_inventory_path_for_result(block[scenario_key])

            scale, scale_label = choose_display_scale(np.concatenate([env["lower"], env["upper"], avg_inv]))

            ax.fill_between(
                xdt,
                env["lower"] / scale,
                env["upper"] / scale,
                alpha=0.20,
                label="Feasible envelope",
            )
            ax.plot(xdt, env["lower"] / scale, linewidth=1.4, linestyle="--", label="Lower envelope")
            ax.plot(xdt, env["upper"] / scale, linewidth=1.4, linestyle="-", label="Upper envelope")
            ax.plot(xdt, avg_inv / scale, linewidth=2.0, label=contract_name)

            _apply_time_axis_format(ax, xdt, _time_axis_style(grid))

            ax.set_title(f"Inventory profile: {contract_name} / {scenario_key}")
            ax.set_ylabel(f"Inventory [{scale_label}]")
            ax.legend()
            ax.grid(True, axis="both", alpha=0.3)

        axes[-1].set_xlabel("Time")

        fig.tight_layout()
        if cfg.outputs.save_charts:
            fig.savefig(outdir / f"inventory_comparison_{scenario_key}.png", bbox_inches="tight")
        if cfg.outputs.show_charts:
            plt.show()
        plt.close(fig)

def _plot_net_segments(ax, xpos: Array, net: Array, seg_width: float, color: str = "black", lw: float = 2.0) -> None:
    for x0, y0 in zip(xpos, net):
        ax.hlines(y0, x0 - seg_width / 2, x0 + seg_width / 2, colors=color, linewidth=lw)

def plot_delta_comparison(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    results: dict[str, dict[str, StorageValuationResult]],
) -> None:
    if not cfg.outputs.delta_charts:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)
    contract_names = list(results.keys())
    scenario_keys = list(next(iter(results.values())).keys())

    for scenario_key in scenario_keys:
        fig, axes = plt.subplots(len(contract_names), 1, figsize=(14, 4.6 * len(contract_names)), sharex=False)
        if len(contract_names) == 1:
            axes = [axes]

        for ax, contract_name in zip(axes, contract_names):
            grid = contract_grids[contract_name]
            avg_inv = average_inventory_path_for_result(results[contract_name][scenario_key])
            prof = bucketed_delta_profile_from_inventory_path(avg_inv, grid)

            all_vals = [prof["injection"], prof["withdrawal"], prof["net"]]
            scale, scale_label = choose_display_scale(np.concatenate(all_vals))
            ymin, ymax = global_min_max([a / scale for a in all_vals])
            pad = 0.10 * max(1.0, ymax - ymin)

            if grid.contract.asset_type == "bess":
                x = np.arange(grid.n_steps, dtype=float)

                ax.bar(x, prof["injection"] / scale, width=0.55, label="Injection")
                ax.bar(x, prof["withdrawal"] / scale, width=0.55, label="Withdrawal")
                _plot_net_segments(ax, x, prof["net"] / scale, seg_width=0.36)

                tick_idx, tick_labels = _bess_step_tick_positions_and_labels(grid, max_labels=16)
                ax.set_xticks(tick_idx)
                ax.set_xticklabels(tick_labels, rotation=45, ha="right")
                ax.set_xlabel("Time")
            else:
                x = np.arange(len(_contract_month_labels_for_grid(grid)), dtype=float)
                labels = _contract_month_labels_for_grid(grid)

                ax.bar(x, prof["injection"] / scale, width=0.55, label="Injection")
                ax.bar(x, prof["withdrawal"] / scale, width=0.55, label="Withdrawal")
                _plot_net_segments(ax, x, prof["net"] / scale, seg_width=0.36)

                ax.set_xticks(x)
                ax.set_xticklabels(labels, rotation=45, ha="right")
                ax.set_xlabel("Month")

            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.set_ylim(ymin - pad, ymax + pad)
            ax.set_ylabel(f"Delta [{scale_label}]")
            ax.set_title(f"Deltas from inventory path: {contract_name} / {scenario_key}")
            ax.legend()
            ax.grid(True, axis="both", alpha=0.3)

        fig.tight_layout()
        if cfg.outputs.save_charts:
            fig.savefig(outdir / f"delta_comparison_{scenario_key}.png", bbox_inches="tight")
        if cfg.outputs.show_charts:
            plt.show()
        plt.close(fig)

def _energy_added_to_inventory(grid: ContractGrid, dv: float) -> float:
    return max(0.0, grid.contract.charge_efficiency * dv)

def _energy_removed_from_inventory(grid: ContractGrid, dv: float) -> float:
    if dv >= 0.0:
        return 0.0
    return -float(dv) / grid.contract.discharge_efficiency

def _cashflow_components(grid: ContractGrid, t_local: int, price: float, inventory: float, dv: float) -> dict[str, float]:
    trade_cf = float(contract_trade_cashflow(grid.contract, price, dv))
    deg = degradation_breakdown(grid, t_local, inventory, dv)
    total_deg = deg.total

    inj_cf = trade_cf if dv > 0.0 else 0.0
    wd_cf = trade_cf if dv < 0.0 else 0.0

    return {
        "trade_cashflow": trade_cf,
        "injection_cashflow": inj_cf,
        "withdrawal_cashflow": wd_cf,
        "degradation_cost": total_deg,
        "deg_throughput": deg.throughput,
        "deg_power_stress": deg.power_stress,
        "deg_soc_stress": deg.soc_stress,
        "deg_calendar_high_soc": deg.calendar_high_soc,
    }

def _tolling_fee_for_step(grid: ContractGrid, t_local: int) -> float:
    c = grid.contract
    if not c.tolling_fee_enabled or c.tolling_fee_value == 0.0:
        return 0.0

    dt_years = float(grid.timeline.dt[int(grid.active_step_indices[t_local])])
    dt_days = dt_years * 365.0

    if c.tolling_fee_mode == "fixed_daily":
        return c.tolling_fee_value * dt_days
    if c.tolling_fee_mode == "fixed_monthly":
        return c.tolling_fee_value * 12.0 * dt_years
    if c.tolling_fee_mode == "fixed_annual":
        return c.tolling_fee_value * dt_years

    raise ValueError(f"Unsupported tolling_fee_mode: {c.tolling_fee_mode}")

def _gas_financing_cost_for_step(grid: ContractGrid, t_local: int, balance_before_financing: float) -> float:
    c = grid.contract
    if c.asset_type != "gas_storage":
        return 0.0
    if not c.gas_financing_enabled or c.gas_financing_rate == 0.0:
        return 0.0

    dt_years = float(grid.timeline.dt[int(grid.active_step_indices[t_local])])
    funded_amount = max(-balance_before_financing, 0.0)
    return funded_amount * c.gas_financing_rate * dt_years

def build_path_accounting_diagnostics(
    cfg: RunConfig,
    grid: ContractGrid,
    prices: Array,
    inventory_path: Array,
    exercise_path: Array,
) -> pd.DataFrame:
    if not cfg.outputs.accounting_enabled:
        return pd.DataFrame()

    px = np.asarray(prices, dtype=float).reshape(-1)
    inv = np.asarray(inventory_path, dtype=float).reshape(-1)
    ex = np.asarray(exercise_path, dtype=float).reshape(-1)

    if len(px) != grid.n_steps + 1:
        raise ValueError("prices length mismatch")
    if len(inv) != grid.n_steps + 1:
        raise ValueError("inventory_path length mismatch")
    if len(ex) != grid.n_steps:
        raise ValueError("exercise_path length mismatch")

    fifo_layers: list[list[float]] = []
    rows: list[dict[str, float | str]] = []

    cum_inj_cf = 0.0
    cum_wd_cf = 0.0
    cum_trade_cf = 0.0
    cum_net_cf = 0.0
    cum_realized_fifo_pnl = 0.0
    cum_net_realized_pnl = 0.0

    cum_deg = 0.0
    cum_tolling = 0.0
    cum_financing = 0.0

    cum_charge = 0.0
    cum_discharge = 0.0
    cum_throughput = 0.0

    outstanding_cash_balance = 0.0

    step_datetimes = pd.to_datetime(grid.active_step_datetimes())
    hours_per_step = np.array([step_duration_hours(grid, t) for t in range(grid.n_steps)], dtype=float)

    for t_local in range(grid.n_steps):
        dt = step_datetimes[t_local]
        p = float(px[t_local])
        v_open = float(inv[t_local])
        dv = float(ex[t_local])

        flow = _cashflow_components(grid, t_local, p, v_open, dv)
        trade_cf = float(flow["trade_cashflow"])
        deg_total = float(flow["degradation_cost"])
        tolling_cost = _tolling_fee_for_step(grid, t_local)

        cum_deg += deg_total
        cum_tolling += tolling_cost
        cum_throughput += abs(dv)
        cum_charge += max(dv, 0.0)
        cum_discharge += max(-dv, 0.0)

        inj_energy = _energy_added_to_inventory(grid, dv)
        wd_energy = _energy_removed_from_inventory(grid, dv)

        realized_fifo_cost = 0.0
        realized_fifo_pnl = 0.0

        if inj_energy > 1e-12:
            cash_paid = -float(flow["injection_cashflow"])
            if cfg.outputs.include_degradation_in_fifo_cost:
                cash_paid += deg_total
            unit_cost = cash_paid / max(inj_energy, 1e-12)
            fifo_layers.append([inj_energy, unit_cost])

        if wd_energy > 1e-12:
            remaining = wd_energy
            while remaining > 1e-12 and fifo_layers:
                qty0, unit0 = fifo_layers[0]
                take = min(qty0, remaining)
                realized_fifo_cost += take * unit0
                qty0 -= take
                remaining -= take
                if qty0 <= 1e-12:
                    fifo_layers.pop(0)
                else:
                    fifo_layers[0][0] = qty0

            proceeds = float(flow["withdrawal_cashflow"])
            realized_fifo_pnl = proceeds - realized_fifo_cost
            cum_realized_fifo_pnl += realized_fifo_pnl

        fifo_qty = float(sum(q for q, _ in fifo_layers))
        fifo_value = float(sum(q * u for q, u in fifo_layers))
        fifo_unit_cost = fifo_value / fifo_qty if fifo_qty > 1e-12 else 0.0
        mtm_value = fifo_qty * p

        outstanding_before_step = outstanding_cash_balance
        outstanding_after_trade = outstanding_before_step + trade_cf
        balance_before_financing = outstanding_after_trade - tolling_cost - deg_total
        financing_cost = _gas_financing_cost_for_step(grid, t_local, balance_before_financing)
        outstanding_after_all_costs = balance_before_financing - financing_cost
        outstanding_cash_balance = outstanding_after_all_costs

        cum_financing += financing_cost
        cum_inj_cf += float(flow["injection_cashflow"])
        cum_wd_cf += float(flow["withdrawal_cashflow"])
        cum_trade_cf += trade_cf

        net_after_all_costs = trade_cf - deg_total - tolling_cost - financing_cost
        cum_net_cf += net_after_all_costs

        cum_net_realized_pnl = (
            cum_realized_fifo_pnl
            - cum_financing
            - cum_tolling
            - cum_deg
        )

        efc = cum_throughput / max(2.0 * grid.contract.max_inventory, 1e-12)

        rows.append({
            "time": dt.strftime("%Y-%m-%d %H:%M"),
            "price": p,
            "inventory_open": v_open,
            "action": dv,
            "inventory_close": float(inv[t_local + 1]),
            "charge_energy": inj_energy,
            "discharge_energy": wd_energy,
            "trade_cashflow": trade_cf,
            "injection_cashflow": float(flow["injection_cashflow"]),
            "withdrawal_cashflow": float(flow["withdrawal_cashflow"]),
            "degradation_cost": deg_total,
            "tolling_fee_cost": tolling_cost,
            "financing_cost": financing_cost,
            "net_cashflow_after_all_costs": net_after_all_costs,
            "cumulative_injection_cashflow": cum_inj_cf,
            "cumulative_withdrawal_cashflow": cum_wd_cf,
            "cumulative_trade_cashflow": cum_trade_cf,
            "cumulative_net_cashflow": cum_net_cf,
            "cumulative_degradation_cost": cum_deg,
            "cumulative_tolling_fee_cost": cum_tolling,
            "cumulative_financing_cost": cum_financing,
            "cumulative_degradation_cashflow": -cum_deg,
            "cumulative_tolling_cashflow": -cum_tolling,
            "cumulative_financing_cashflow": -cum_financing,
            "outstanding_cash_balance_before_step": outstanding_before_step,
            "outstanding_cash_balance_after_trade": outstanding_after_trade,
            "balance_before_financing": balance_before_financing,
            "outstanding_cash_balance_after_all_costs": outstanding_after_all_costs,
            "fifo_inventory_qty": fifo_qty,
            "fifo_inventory_value": fifo_value,
            "fifo_inventory_unit_cost": fifo_unit_cost,
            "mtm_inventory_value": mtm_value,
            "realized_fifo_cost": realized_fifo_cost,
            "realized_fifo_pnl": realized_fifo_pnl,
            "cumulative_realized_fifo_pnl": cum_realized_fifo_pnl,
            "cumulative_net_realized_pnl": cum_net_realized_pnl,
            "cumulative_charge_throughput": cum_charge,
            "cumulative_discharge_throughput": cum_discharge,
            "cumulative_total_throughput": cum_throughput,
            "equivalent_full_cycles": efc,
            "deg_throughput": float(flow["deg_throughput"]),
            "deg_power_stress": float(flow["deg_power_stress"]),
            "deg_soc_stress": float(flow["deg_soc_stress"]),
            "deg_calendar_high_soc": float(flow["deg_calendar_high_soc"]),
            "hours_in_step": hours_per_step[t_local],
        })

    return pd.DataFrame(rows)

def build_intrinsic_accounting(
    cfg: RunConfig,
    grid: ContractGrid,
    result: StorageValuationResult,
    forward_curve: Array,
) -> pd.DataFrame:
    if not cfg.outputs.accounting_enabled:
        return pd.DataFrame()

    inv = result.intrinsic_inventory
    ex = result.intrinsic_exercise
    if inv is None or ex is None:
        return pd.DataFrame()

    fwd = np.asarray(forward_curve, dtype=float).reshape(-1)
    active_fwd = fwd[grid.active_inventory_indices]

    return build_path_accounting_diagnostics(
        cfg=cfg,
        grid=grid,
        prices=active_fwd,
        inventory_path=inv,
        exercise_path=ex,
    )

def _average_numeric_dataframes(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    if len(dfs) == 0:
        return pd.DataFrame()

    base = dfs[0].copy()
    numeric_cols = base.select_dtypes(include=[np.number]).columns.tolist()
    non_numeric_cols = [c for c in base.columns if c not in numeric_cols]

    out = pd.DataFrame(index=base.index)

    for col in non_numeric_cols:
        out[col] = base[col]

    for col in numeric_cols:
        stacked = np.vstack([df[col].to_numpy(dtype=float) for df in dfs])
        out[col] = np.mean(stacked, axis=0)

    return out

def build_mc_pathwise_accounting_for_result(
    cfg: RunConfig,
    grid: ContractGrid,
    result: StorageValuationResult,
    market_scenario: MarketScenario,
) -> pd.DataFrame:
    if not cfg.outputs.accounting_enabled:
        return pd.DataFrame()

    inv_paths = np.asarray(result.inventory_paths, dtype=float)
    ex_paths = np.asarray(result.exercise_paths, dtype=float)
    spot_paths_full = np.asarray(market_scenario.eval_spot_paths, dtype=float)

    if inv_paths.ndim != 2 or ex_paths.ndim != 2 or spot_paths_full.ndim != 2:
        raise ValueError("Expected 2D arrays for MC pathwise accounting")

    n_paths = inv_paths.shape[0]
    if ex_paths.shape[0] != n_paths or spot_paths_full.shape[0] != n_paths:
        raise ValueError("Path count mismatch in MC accounting")

    spot_paths_active = spot_paths_full[:, grid.active_inventory_indices]

    dfs: list[pd.DataFrame] = []
    for m in range(n_paths):
        df_m = build_path_accounting_diagnostics(
            cfg=cfg,
            grid=grid,
            prices=spot_paths_active[m],
            inventory_path=inv_paths[m],
            exercise_path=ex_paths[m],
        )
        dfs.append(df_m)

    return _average_numeric_dataframes(dfs)

def build_mc_pathwise_final_net_cashflows(
    cfg: RunConfig,
    grid: ContractGrid,
    result: StorageValuationResult,
    market_scenario: MarketScenario,
) -> Array:
    if not cfg.outputs.accounting_enabled:
        return np.array([], dtype=float)

    inv_paths = np.asarray(result.inventory_paths, dtype=float)
    ex_paths = np.asarray(result.exercise_paths, dtype=float)
    spot_paths_full = np.asarray(market_scenario.eval_spot_paths, dtype=float)

    if inv_paths.ndim != 2 or ex_paths.ndim != 2 or spot_paths_full.ndim != 2:
        raise ValueError("Expected 2D arrays for MC pathwise net cashflows")

    n_paths = inv_paths.shape[0]
    if ex_paths.shape[0] != n_paths or spot_paths_full.shape[0] != n_paths:
        raise ValueError("Path count mismatch in MC net cashflow calculation")

    spot_paths_active = spot_paths_full[:, grid.active_inventory_indices]
    finals = np.empty(n_paths, dtype=float)

    for m in range(n_paths):
        df_m = build_path_accounting_diagnostics(
            cfg=cfg,
            grid=grid,
            prices=spot_paths_active[m],
            inventory_path=inv_paths[m],
            exercise_path=ex_paths[m],
        )
        finals[m] = float(df_m["cumulative_net_cashflow"].iloc[-1])

    return finals

def plot_fifo_valuation_chart(
    cfg: RunConfig,
    title: str,
    accounting_df: pd.DataFrame,
    outname: Path,
    grid: ContractGrid,
) -> None:
    if not cfg.outputs.accounting_enabled or not cfg.outputs.fifo_valuation_charts or accounting_df.empty:
        return

    set_report_plot_style()
    x = pd.DatetimeIndex(pd.to_datetime(accounting_df["time"]))

    raw_vals = np.concatenate([
        accounting_df["fifo_inventory_value"].to_numpy(dtype=float),
        accounting_df["mtm_inventory_value"].to_numpy(dtype=float),
        accounting_df["fifo_inventory_qty"].to_numpy(dtype=float),
    ])
    val_scale, val_label = choose_display_scale(raw_vals)
    qty_scale, qty_label = choose_display_scale(accounting_df["fifo_inventory_qty"].to_numpy(dtype=float))

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

    axes[0].plot(x, accounting_df["fifo_inventory_qty"] / qty_scale, linewidth=2, label="FIFO inventory quantity")
    axes[0].set_ylabel(f"Quantity [{qty_label}]")
    axes[0].set_title(title)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x, accounting_df["fifo_inventory_value"] / val_scale, linewidth=2, label="FIFO book value")
    axes[1].plot(x, accounting_df["mtm_inventory_value"] / val_scale, linewidth=2, linestyle="--", label="MTM value")
    axes[1].set_ylabel(f"Value [{val_label}]")
    axes[1].set_xlabel("Time")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    _apply_time_axis_format(axes[1], x, _time_axis_style(grid))

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outname, bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_cumulative_cashflow_chart(
    cfg: RunConfig,
    title: str,
    accounting_df: pd.DataFrame,
    outname: Path,
    grid: ContractGrid,
) -> None:
    if not cfg.outputs.accounting_enabled or not cfg.outputs.cumulative_cashflow_charts or accounting_df.empty:
        return

    set_report_plot_style()
    x = pd.DatetimeIndex(pd.to_datetime(accounting_df["time"]))

    raw_vals = np.concatenate([
        accounting_df["cumulative_trade_cashflow"].to_numpy(dtype=float),
        accounting_df["cumulative_net_cashflow"].to_numpy(dtype=float),
        accounting_df["cumulative_realized_fifo_pnl"].to_numpy(dtype=float),
        accounting_df["cumulative_net_realized_pnl"].to_numpy(dtype=float),
        accounting_df["cumulative_degradation_cashflow"].to_numpy(dtype=float),
        accounting_df["cumulative_tolling_cashflow"].to_numpy(dtype=float),
        accounting_df["cumulative_financing_cashflow"].to_numpy(dtype=float),
    ])
    scale, scale_label = choose_display_scale(raw_vals)

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(x, accounting_df["cumulative_injection_cashflow"] / scale, linewidth=2, label="Cumulative injection cashflow")
    ax.plot(x, accounting_df["cumulative_withdrawal_cashflow"] / scale, linewidth=2, label="Cumulative withdrawal cashflow")
    ax.plot(x, accounting_df["cumulative_trade_cashflow"] / scale, linewidth=2, label="Cumulative trade cashflow")
    ax.plot(x, accounting_df["cumulative_realized_fifo_pnl"] / scale, linewidth=2, linestyle="--", label="Cumulative gross realized PnL")
    ax.plot(x, accounting_df["cumulative_financing_cashflow"] / scale, linewidth=2, linestyle=":", label="Cumulative financing cashflow")
    ax.plot(x, accounting_df["cumulative_tolling_cashflow"] / scale, linewidth=2, linestyle="-.", label="Cumulative tolling cashflow")
    ax.plot(x, accounting_df["cumulative_degradation_cashflow"] / scale, linewidth=2, linestyle=(0, (3, 2, 1, 2)), label="Cumulative degradation cashflow")
    ax.plot(x, accounting_df["cumulative_net_realized_pnl"] / scale, linewidth=2.2, linestyle=(0, (6, 2)), label="Cumulative net realized PnL")
    ax.plot(x, accounting_df["cumulative_net_cashflow"] / scale, linewidth=2.6, label="Cumulative net cashflow")

    _apply_time_axis_format(ax, x, _time_axis_style(grid))

    ax.set_title(title)
    ax.set_ylabel(f"Cashflow / PnL [{scale_label}]")
    ax.set_xlabel("Time")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outname, bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_histograms(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    market_scenarios: dict[str, MarketScenario],
    results: dict[str, dict[str, StorageValuationResult]],
) -> None:
    if not cfg.outputs.histograms:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    panels: list[tuple[str, str, Array, Array, float, float]] = []
    all_vals_raw: list[Array] = []

    for contract_name, block in results.items():
        grid = contract_grids[contract_name]

        intrinsic_gross = float(block["intrinsic"].value)

        if cfg.outputs.accounting_enabled:
            first_scenario = next(iter(market_scenarios.values()))
            intrinsic_df = build_intrinsic_accounting(
                cfg=cfg,
                grid=grid,
                result=block["intrinsic"],
                forward_curve=first_scenario.forward_curve,
            )
            intrinsic_net = float(intrinsic_df["cumulative_net_cashflow"].iloc[-1]) if not intrinsic_df.empty else intrinsic_gross
        else:
            intrinsic_net = intrinsic_gross

        for scenario_name, res in block.items():
            if scenario_name == "intrinsic":
                continue

            gross_vals = np.asarray(res.cashflows, dtype=float)

            if cfg.outputs.accounting_enabled:
                net_vals = build_mc_pathwise_final_net_cashflows(
                    cfg=cfg,
                    grid=grid,
                    result=res,
                    market_scenario=market_scenarios[scenario_name],
                )
            else:
                net_vals = gross_vals.copy()

            panels.append((
                contract_name,
                scenario_name,
                gross_vals,
                net_vals,
                intrinsic_gross,
                intrinsic_net,
            ))

            all_vals_raw.append(gross_vals)
            all_vals_raw.append(net_vals)
            all_vals_raw.append(np.array([intrinsic_gross], dtype=float))
            all_vals_raw.append(np.array([intrinsic_net], dtype=float))

    if not panels:
        return

    all_concat_raw = np.concatenate(all_vals_raw)
    scale, scale_label = choose_display_scale(all_concat_raw)
    all_concat = all_concat_raw / scale
    bins = np.linspace(float(np.min(all_concat)), float(np.max(all_concat)), 25)

    nrows = len(panels)
    fig, axes = plt.subplots(nrows, 2, figsize=(14, 4.0 * nrows), sharex=True, sharey=True)
    if nrows == 1:
        axes = np.array([axes])

    all_counts = []
    for _, _, gross_vals, net_vals, _, _ in panels:
        cg, _ = np.histogram(gross_vals / scale, bins=bins)
        cn, _ = np.histogram(net_vals / scale, bins=bins)
        all_counts.extend([cg, cn])

    y_max = max(float(np.max(c)) for c in all_counts) if all_counts else 1.0

    for row_ax, (contract_name, scenario_name, gross_vals, net_vals, intrinsic_gross, intrinsic_net) in zip(axes, panels):
        ax_gross, ax_net = row_ax

        ax_gross.hist(gross_vals / scale, bins=bins)
        ax_gross.axvline(intrinsic_gross / scale, linestyle="--", linewidth=2, label="Intrinsic gross")
        ax_gross.axvline(float(np.mean(gross_vals)) / scale, linewidth=2, label="Mean gross")
        ax_gross.set_ylim(0.0, y_max * 1.05)
        ax_gross.set_title(f"Gross distribution: {contract_name} / {scenario_name}")
        ax_gross.set_ylabel("Count")
        ax_gross.legend()
        ax_gross.grid(True, axis="both", alpha=0.3)

        ax_net.hist(net_vals / scale, bins=bins)
        ax_net.axvline(intrinsic_net / scale, linestyle="--", linewidth=2, label="Intrinsic net")
        ax_net.axvline(float(np.mean(net_vals)) / scale, linewidth=2, label="Mean net")
        ax_net.set_ylim(0.0, y_max * 1.05)
        ax_net.set_title(f"Net distribution: {contract_name} / {scenario_name}")
        ax_net.legend()
        ax_net.grid(True, axis="both", alpha=0.3)

    axes[-1, 0].set_xlabel(f"Gross value [{scale_label}]")
    axes[-1, 1].set_xlabel(f"Net value [{scale_label}]")

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / "value_histograms_gross_vs_net.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def summarize_accounting_results(accounting: dict[str, dict[str, pd.DataFrame]]) -> None:
    if not accounting:
        return

    print()
    print("Net accounting summary:")
    for contract_name, block in accounting.items():
        print(f"Contract: {contract_name}")
        for scenario_name, df in block.items():
            if df.empty:
                continue
            final_row = df.iloc[-1]
            print(
                f"  {scenario_name}: "
                f"net_cf={final_row['cumulative_net_cashflow']:,.2f}, "
                f"net_pnl={final_row['cumulative_net_realized_pnl']:,.2f}, "
                f"trade={final_row['cumulative_trade_cashflow']:,.2f}, "
                f"gross_pnl={final_row['cumulative_realized_fifo_pnl']:,.2f}, "
                f"financing={final_row['cumulative_financing_cost']:,.2f}, "
                f"tolling={final_row['cumulative_tolling_fee_cost']:,.2f}, "
                f"degradation={final_row['cumulative_degradation_cost']:,.2f}"
            )

def run_accounting_suite(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    market_scenarios: dict[str, MarketScenario],
    results: dict[str, dict[str, StorageValuationResult]],
) -> dict[str, dict[str, pd.DataFrame]]:
    outdir = _ensure_output_dir(cfg)
    accounting: dict[str, dict[str, pd.DataFrame]] = {}

    if not cfg.outputs.accounting_enabled:
        return accounting

    first_scenario = next(iter(market_scenarios.values()))

    for contract_name, block in results.items():
        accounting[contract_name] = {}
        grid = contract_grids[contract_name]

        intrinsic_df = build_intrinsic_accounting(
            cfg=cfg,
            grid=grid,
            result=block["intrinsic"],
            forward_curve=first_scenario.forward_curve,
        )
        accounting[contract_name]["intrinsic"] = intrinsic_df

        plot_fifo_valuation_chart(
            cfg,
            title=f"FIFO inventory valuation: {contract_name} / intrinsic",
            accounting_df=intrinsic_df,
            outname=outdir / f"fifo_valuation_{contract_name}_intrinsic.png",
            grid=grid,
        )
        plot_cumulative_cashflow_chart(
            cfg,
            title=f"Cumulative cashflow: {contract_name} / intrinsic",
            accounting_df=intrinsic_df,
            outname=outdir / f"cumulative_cashflow_{contract_name}_intrinsic.png",
            grid=grid,
        )

        for scenario_name, res in block.items():
            if scenario_name == "intrinsic":
                continue

            market_scenario = market_scenarios[scenario_name]

            df = build_mc_pathwise_accounting_for_result(
                cfg=cfg,
                grid=grid,
                result=res,
                market_scenario=market_scenario,
            )
            accounting[contract_name][scenario_name] = df

            plot_fifo_valuation_chart(
                cfg,
                title=f"FIFO inventory valuation: {contract_name} / {scenario_name}",
                accounting_df=df,
                outname=outdir / f"fifo_valuation_{contract_name}_{scenario_name}.png",
                grid=grid,
            )
            plot_cumulative_cashflow_chart(
                cfg,
                title=f"Cumulative cashflow: {contract_name} / {scenario_name}",
                accounting_df=df,
                outname=outdir / f"cumulative_cashflow_{contract_name}_{scenario_name}.png",
                grid=grid,
            )

    summarize_accounting_results(accounting)
    return accounting

def build_rolling_valuation_state(
    cfg: RunConfig,
    contract_name: str,
    scenario_name: str,
    realized_path_index: int,
    results: dict[str, dict[str, StorageValuationResult]],
    market_scenarios: dict[str, MarketScenario],
) -> RollingValuationState:
    rolling = cfg.rolling_valuation
    if rolling is None:
        raise ValueError("rolling valuation config missing")

    valuation_idx = find_valuation_index(cfg.timeline, rolling.valuation_date)

    res = results[contract_name][scenario_name]
    scenario = market_scenarios[scenario_name]

    spot_full = np.asarray(scenario.eval_spot_paths[realized_path_index], dtype=float)
    inv_full = np.asarray(res.inventory_paths[realized_path_index], dtype=float)
    ex_full = np.asarray(res.exercise_paths[realized_path_index], dtype=float)

    realized_spot_to_date = spot_full[:valuation_idx + 1]
    realized_inventory_to_date = inv_full[:valuation_idx + 1]
    realized_exercise_to_date = ex_full[:valuation_idx]

    realized_accounting_df = pd.DataFrame()

    if cfg.outputs.accounting_enabled and valuation_idx > 0:
        original_contract = cfg.contracts[contract_name]

        realized_schedule = {
            ts: v
            for ts, v in original_contract.min_fill_schedule.items()
            if ts <= rolling.valuation_date
        }

        realized_contract = ContractConfig(
            name=original_contract.name,
            asset_type=original_contract.asset_type,
            start=original_contract.start,
            end=rolling.valuation_date,
            start_inventory=original_contract.start_inventory,
            end_inventory=float(realized_inventory_to_date[-1]),
            min_inventory=original_contract.min_inventory,
            max_inventory=original_contract.max_inventory,
            inventory_grid_step=original_contract.inventory_grid_step,
            max_injection_rate=original_contract.max_injection_rate,
            max_withdrawal_rate=original_contract.max_withdrawal_rate,
            rate_unit=original_contract.rate_unit,
            inj_cost_pct=original_contract.inj_cost_pct,
            wd_cost_pct=original_contract.wd_cost_pct,
            inj_cost_fixed=original_contract.inj_cost_fixed,
            wd_cost_fixed=original_contract.wd_cost_fixed,
            interest_rate=original_contract.interest_rate,
            terminal_penalty_per_unit=0.0,
            min_fill_schedule=realized_schedule,
            charge_efficiency=original_contract.charge_efficiency,
            discharge_efficiency=original_contract.discharge_efficiency,
            degradation_model=original_contract.degradation_model,
            throughput_cost_per_mwh=original_contract.throughput_cost_per_mwh,
            power_stress_cost_per_mwh=original_contract.power_stress_cost_per_mwh,
            power_stress_exponent=original_contract.power_stress_exponent,
            soc_stress_cost_per_mwh=original_contract.soc_stress_cost_per_mwh,
            soc_stress_exponent=original_contract.soc_stress_exponent,
            calendar_high_soc_cost_per_mwh_per_hour=original_contract.calendar_high_soc_cost_per_mwh_per_hour,
            high_soc_threshold=original_contract.high_soc_threshold,
            gas_financing_enabled=original_contract.gas_financing_enabled,
            gas_financing_rate=original_contract.gas_financing_rate,
            tolling_fee_enabled=original_contract.tolling_fee_enabled,
            tolling_fee_mode=original_contract.tolling_fee_mode,
            tolling_fee_value=original_contract.tolling_fee_value,
        )

        realized_grid = build_contract_grid(contract_name, realized_contract, cfg.timeline)

        realized_accounting_df = build_path_accounting_diagnostics(
            cfg=cfg,
            grid=realized_grid,
            prices=realized_spot_to_date,
            inventory_path=realized_inventory_to_date,
            exercise_path=realized_exercise_to_date,
        )

    return RollingValuationState(
        valuation_date=rolling.valuation_date,
        valuation_index_full=valuation_idx,
        contract_name=contract_name,
        scenario_name=scenario_name,
        realized_path_index=realized_path_index,
        realized_spot_full=spot_full,
        realized_inventory_full=inv_full,
        realized_exercise_full=ex_full,
        realized_spot_to_date=realized_spot_to_date,
        realized_inventory_to_date=realized_inventory_to_date,
        realized_exercise_to_date=realized_exercise_to_date,
        current_spot=float(spot_full[valuation_idx]),
        current_inventory=float(inv_full[valuation_idx]),
        realized_accounting_df=realized_accounting_df,
    )

def build_residual_valuation_setup(
    cfg: RunConfig,
    state: RollingValuationState,
) -> ResidualValuationSetup:
    rolling = cfg.rolling_valuation
    if rolling is None:
        raise ValueError("rolling valuation config missing")

    residual_timeline = build_residual_timeline(cfg.timeline, state.valuation_date)

    residual_contract = build_residual_contract_config(
        contract=cfg.contracts[state.contract_name],
        valuation_date=state.valuation_date,
        current_inventory=state.current_inventory,
    )
    residual_grid = build_contract_grid(state.contract_name, residual_contract, residual_timeline)

    base_mean_curve_full = build_forward_curve(cfg.timeline, cfg.market)
    cond_curve = conditional_forward_curve_from_realized_spot(
        full_timeline=cfg.timeline,
        market_cfg=cfg.market,
        base_mean_curve=base_mean_curve_full,
        valuation_idx=state.valuation_index_full,
        current_spot=state.current_spot,
    )

    residual_mc = MonteCarloConfig(
        n_train_paths=rolling.future_n_train_paths,
        n_eval_paths=rolling.future_n_eval_paths,
        rng=cfg.monte_carlo.rng,
        antithetic=cfg.monte_carlo.antithetic,
        seed_train=cfg.monte_carlo.seed_train,
        seed_eval=cfg.monte_carlo.seed_eval,
    )

    return ResidualValuationSetup(
        residual_timeline=residual_timeline,
        residual_market=cfg.market,
        residual_mc=residual_mc,
        residual_contract=residual_contract,
        residual_contract_grid=residual_grid,
        conditional_forward_curve=np.asarray(cond_curve, dtype=float),
    )

def build_residual_market_scenario(
    name: str,
    setup: ResidualValuationSetup,
) -> MarketScenario:
    train_paths = simulate_spot_paths(
        forward_curve=setup.conditional_forward_curve,
        timeline=setup.residual_timeline,
        market_cfg=setup.residual_market,
        n_paths=setup.residual_mc.n_train_paths,
        rng_name=setup.residual_mc.rng,
        seed=setup.residual_mc.seed_train,
        antithetic=setup.residual_mc.antithetic,
    )

    eval_paths = simulate_spot_paths(
        forward_curve=setup.conditional_forward_curve,
        timeline=setup.residual_timeline,
        market_cfg=setup.residual_market,
        n_paths=setup.residual_mc.n_eval_paths,
        rng_name=setup.residual_mc.rng,
        seed=setup.residual_mc.seed_eval,
        antithetic=setup.residual_mc.antithetic,
    )

    return MarketScenario(
        name=name,
        timeline=setup.residual_timeline,
        market_config=setup.residual_market,
        monte_carlo_config=setup.residual_mc,
        forward_curve=setup.conditional_forward_curve,
        train_spot_paths=train_paths,
        eval_spot_paths=eval_paths,
    )

def _stitch_full_length_series(full_length: int, start_idx: int, values: Array) -> Array:
    out = np.full(full_length, np.nan, dtype=float)
    values_arr = np.asarray(values, dtype=float)
    out[start_idx:start_idx + len(values_arr)] = values_arr
    return out

def _stitch_sample_paths(full_length: int, start_idx: int, sample_paths: Array) -> Array:
    arr = np.asarray(sample_paths, dtype=float)
    out = np.full((arr.shape[0], full_length), np.nan, dtype=float)
    out[:, start_idx:start_idx + arr.shape[1]] = arr
    return out

def stitch_price_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_market_scenario: MarketScenario,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes)
    val_idx = state.valuation_index_full

    base_mean_full = build_forward_curve(cfg.timeline, cfg.market)
    future_avg = np.mean(residual_market_scenario.eval_spot_paths, axis=0)

    return pd.DataFrame({
        "time": full_dates,
        "realized_spot": _stitch_full_length_series(len(full_dates), 0, state.realized_spot_to_date),
        "conditional_forward": _stitch_full_length_series(len(full_dates), val_idx, setup.conditional_forward_curve),
        "future_avg_spot": _stitch_full_length_series(len(full_dates), val_idx, future_avg),
        "long_term_mean": base_mean_full,
    })

def stitch_price_sample_paths(
    cfg: RunConfig,
    state: RollingValuationState,
    residual_market_scenario: MarketScenario,
) -> Array:
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.show_future_sample_paths:
        return np.empty((0, len(cfg.timeline.inventory_datetimes)), dtype=float)

    n = min(rolling.future_sample_count, residual_market_scenario.eval_spot_paths.shape[0])
    future_samples = residual_market_scenario.eval_spot_paths[:n]
    return _stitch_sample_paths(
        full_length=len(cfg.timeline.inventory_datetimes),
        start_idx=state.valuation_index_full,
        sample_paths=future_samples,
    )

def stitch_inventory_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_extrinsic: StorageValuationResult,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes)
    val_idx = state.valuation_index_full

    env = envelope_components(setup.residual_contract_grid)
    proj_inv = average_inventory_path_for_result(residual_extrinsic)

    return pd.DataFrame({
        "time": full_dates,
        "realized_inventory": _stitch_full_length_series(len(full_dates), 0, state.realized_inventory_to_date),
        "projected_inventory": _stitch_full_length_series(len(full_dates), val_idx, proj_inv),
        "future_lower_from_start": _stitch_full_length_series(len(full_dates), val_idx, env["lower_from_start"]),
        "future_upper_from_start": _stitch_full_length_series(len(full_dates), val_idx, env["upper_from_start"]),
        "future_lower_to_end": _stitch_full_length_series(len(full_dates), val_idx, env["lower_to_end"]),
        "future_upper_to_end": _stitch_full_length_series(len(full_dates), val_idx, env["upper_to_end"]),
        "future_lower": _stitch_full_length_series(len(full_dates), val_idx, env["lower"]),
        "future_upper": _stitch_full_length_series(len(full_dates), val_idx, env["upper"]),
    })

def stitch_delta_series(
    cfg: RunConfig,
    state: RollingValuationState,
    residual_extrinsic: StorageValuationResult,
) -> pd.DataFrame:
    full_step_dates = pd.to_datetime(cfg.timeline.inventory_datetimes[:-1])
    val_idx = state.valuation_index_full

    realized = np.full(len(full_step_dates), np.nan, dtype=float)
    projected = np.full(len(full_step_dates), np.nan, dtype=float)

    if val_idx > 0:
        realized[:val_idx] = state.realized_exercise_to_date

    proj = average_exercise_path_for_result(residual_extrinsic)
    projected[val_idx:val_idx + len(proj)] = proj

    return pd.DataFrame({
        "time": full_step_dates,
        "realized_delta": realized,
        "projected_delta": projected,
    })

def _build_realized_step_accounting_prefix(
    state: RollingValuationState,
    full_n_steps: int,
    col: str,
) -> Array:
    out = np.full(full_n_steps, np.nan, dtype=float)
    if state.realized_accounting_df.empty:
        return out
    vals = state.realized_accounting_df[col].to_numpy(dtype=float)
    out[:len(vals)] = vals
    return out

def stitch_cashflow_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_extrinsic: StorageValuationResult,
    residual_market_scenario: MarketScenario,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes[:-1])
    val_idx = state.valuation_index_full
    n_full = len(full_dates)

    cols = [
        "cumulative_injection_cashflow",
        "cumulative_withdrawal_cashflow",
        "cumulative_trade_cashflow",
        "cumulative_realized_fifo_pnl",
        "cumulative_financing_cashflow",
        "cumulative_tolling_cashflow",
        "cumulative_degradation_cashflow",
        "cumulative_net_realized_pnl",
        "cumulative_net_cashflow",
    ]

    data: dict[str, Any] = {"time": full_dates}

    for col in cols:
        data[f"realized_{col}"] = _build_realized_step_accounting_prefix(state, n_full, col)
        data[f"projected_{col}"] = np.full(n_full, np.nan, dtype=float)

    if cfg.outputs.accounting_enabled:
        residual_df = build_mc_pathwise_accounting_for_result(
            cfg=cfg,
            grid=setup.residual_contract_grid,
            result=residual_extrinsic,
            market_scenario=residual_market_scenario,
        )

        if not residual_df.empty:
            anchor: dict[str, float] = {}
            if state.realized_accounting_df.empty:
                for col in cols:
                    anchor[col] = 0.0
            else:
                for col in cols:
                    anchor[col] = float(state.realized_accounting_df[col].iloc[-1])

            for col in cols:
                fut = residual_df[col].to_numpy(dtype=float)
                stitched = np.full(n_full, np.nan, dtype=float)
                stitched[val_idx:val_idx + len(fut)] = anchor[col] + fut
                data[f"projected_{col}"] = stitched

    return pd.DataFrame(data)

def run_single_date_rolling_valuation(
    cfg: RunConfig,
    contract_name: str,
    results: dict[str, dict[str, StorageValuationResult]],
    market_scenarios: dict[str, MarketScenario],
) -> RollingValuationResult:
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.enabled:
        raise ValueError("rolling valuation not enabled")

    state = build_rolling_valuation_state(
        cfg=cfg,
        contract_name=contract_name,
        scenario_name=rolling.scenario_name,
        realized_path_index=rolling.realized_path_index,
        results=results,
        market_scenarios=market_scenarios,
    )

    setup = build_residual_valuation_setup(cfg, state)
    residual_market_scenario = build_residual_market_scenario(
        name=f"{contract_name}/rolling_future",
        setup=setup,
    )

    engine = StorageValuationEngine(setup.residual_contract_grid, basis_fn=power_basis(3))
    residual_intrinsic = engine.intrinsic_value(
        setup.conditional_forward_curve,
        progress=ProgressTracker(False),
    )
    residual_extrinsic = engine.extrinsic_value(
        residual_market_scenario,
        progress=ProgressTracker(False),
    )

    stitched_price_df = stitch_price_series(cfg, state, setup, residual_market_scenario)
    stitched_inventory_df = stitch_inventory_series(cfg, state, setup, residual_extrinsic)
    stitched_delta_df = stitch_delta_series(cfg, state, residual_extrinsic)
    stitched_cashflow_df = stitch_cashflow_series(
        cfg,
        state,
        setup,
        residual_extrinsic,
        residual_market_scenario,
    )

    return RollingValuationResult(
        state=state,
        setup=setup,
        residual_intrinsic=residual_intrinsic,
        residual_extrinsic=residual_extrinsic,
        residual_market_scenario=residual_market_scenario,
        stitched_price_df=stitched_price_df,
        stitched_inventory_df=stitched_inventory_df,
        stitched_delta_df=stitched_delta_df,
        stitched_cashflow_df=stitched_cashflow_df,
    )

def run_rolling_extension(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    market_scenarios: dict[str, MarketScenario],
    results: dict[str, dict[str, StorageValuationResult]],
) -> dict[str, RollingValuationResult]:
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.enabled:
        return {}

    out: dict[str, RollingValuationResult] = {}
    for contract_name in cfg.execution.compare_contracts:
        out[contract_name] = run_single_date_rolling_valuation(
            cfg=cfg,
            contract_name=contract_name,
            results=results,
            market_scenarios=market_scenarios,
        )
    return out

def _monthly_bucket_from_step_series(
    step_times: pd.DatetimeIndex,
    values: Array,
    day_start_hour: int,
) -> tuple[list[str], Array]:
    vals = np.asarray(values, dtype=float)
    shifted = step_times - pd.to_timedelta(day_start_hour, unit="h")

    month_map: dict[tuple[int, int], int] = {}
    labels: list[str] = []
    bucket_vals: list[float] = []

    for ts, v in zip(shifted, vals):
        if not np.isfinite(v):
            continue
        key = (ts.year, ts.month)
        if key not in month_map:
            month_map[key] = len(bucket_vals)
            labels.append(ts.strftime("%b %Y"))
            bucket_vals.append(0.0)
        bucket_vals[month_map[key]] += float(v)

    return labels, np.asarray(bucket_vals, dtype=float)

def plot_rolling_price_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.stitched_price_df
    x = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    samples = stitch_price_sample_paths(cfg, rolling_result.state, rolling_result.residual_market_scenario)

    vals = []
    for c in ["realized_spot", "conditional_forward", "future_avg_spot", "long_term_mean"]:
        arr = df[c].to_numpy(dtype=float)
        vals.append(arr[np.isfinite(arr)])
    if samples.size > 0:
        vals.append(samples[np.isfinite(samples)])
    scale, scale_label = choose_display_scale(np.concatenate(vals))

    fig, ax = plt.subplots(figsize=(13, 5))

    if samples.size > 0:
        for i in range(samples.shape[0]):
            ax.plot(x, samples[i] / scale, linewidth=0.8, alpha=0.18)

    ax.plot(x, df["long_term_mean"].to_numpy(dtype=float) / scale, linewidth=1.8, linestyle=":", label="Long-term mean")
    ax.plot(x, df["realized_spot"].to_numpy(dtype=float) / scale, linewidth=2.2, label="Realized spot")
    ax.plot(x, df["future_avg_spot"].to_numpy(dtype=float) / scale, linewidth=2.0, linestyle="-", label="Future average spot")
    ax.plot(x, df["conditional_forward"].to_numpy(dtype=float) / scale, linewidth=2.0, linestyle="--", label="Conditional forward")

    if cfg.rolling_valuation is not None:
        ax.axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", label="Valuation date")

    style = "datetime"
    if len(x) >= 2:
        step = x[1] - x[0]
        horizon = x[-1] - x[0]
        if step > pd.Timedelta(hours=1):
            style = "date" if horizon <= pd.Timedelta(days=45) else "month"
    _apply_time_axis_format(ax, x, style)

    ax.set_title(f"Rolling price view: {rolling_result.state.contract_name}")
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Price [{scale_label}]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_price_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_rolling_inventory_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.stitched_inventory_df
    x = pd.DatetimeIndex(pd.to_datetime(df["time"]))

    vals = []
    for c in [
        "realized_inventory",
        "projected_inventory",
        "future_lower",
        "future_upper",
    ]:
        arr = df[c].to_numpy(dtype=float)
        vals.append(arr[np.isfinite(arr)])
    scale, scale_label = choose_display_scale(np.concatenate(vals))

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.fill_between(
        x,
        df["future_lower"].to_numpy(dtype=float) / scale,
        df["future_upper"].to_numpy(dtype=float) / scale,
        alpha=0.20,
        label="Future feasible envelope",
    )
    ax.plot(x, df["future_lower_from_start"].to_numpy(dtype=float) / scale, linewidth=1.2, linestyle="--", label="Future lower from start")
    ax.plot(x, df["future_upper_from_start"].to_numpy(dtype=float) / scale, linewidth=1.2, linestyle="--", label="Future upper from start")
    ax.plot(x, df["future_lower_to_end"].to_numpy(dtype=float) / scale, linewidth=1.2, linestyle=":", label="Future lower to end")
    ax.plot(x, df["future_upper_to_end"].to_numpy(dtype=float) / scale, linewidth=1.2, linestyle=":", label="Future upper to end")
    ax.plot(x, df["future_lower"].to_numpy(dtype=float) / scale, linewidth=1.5, linestyle="--", label="Future lower envelope")
    ax.plot(x, df["future_upper"].to_numpy(dtype=float) / scale, linewidth=1.5, linestyle="-", label="Future upper envelope")
    ax.plot(x, df["realized_inventory"].to_numpy(dtype=float) / scale, linewidth=2.2, label="Realized inventory")
    ax.plot(x, df["projected_inventory"].to_numpy(dtype=float) / scale, linewidth=2.0, linestyle="-", label="Projected inventory")

    if cfg.rolling_valuation is not None:
        ax.axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", label="Valuation date")

    _apply_time_axis_format(ax, x, _time_axis_style(rolling_result.setup.residual_contract_grid))

    ax.set_title(f"Rolling inventory view: {rolling_result.state.contract_name}")
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Inventory [{scale_label}]")
    ax.legend(ncol=2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_inventory_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_rolling_delta_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.stitched_delta_df
    contract = cfg.contracts[rolling_result.state.contract_name]

    if contract.asset_type == "bess":
        x = pd.DatetimeIndex(pd.to_datetime(df["time"]))
        realized = df["realized_delta"].to_numpy(dtype=float)
        projected = df["projected_delta"].to_numpy(dtype=float)

        vals = []
        for arr in [realized, projected]:
            vals.append(arr[np.isfinite(arr)])
        scale, scale_label = choose_display_scale(np.concatenate(vals))

        fig, ax = plt.subplots(figsize=(13, 5))
        ax.bar(x, realized / scale, width=0.55, label="Realized delta")
        ax.plot(x, projected / scale, linewidth=2.0, linestyle="--", label="Projected delta")

        if cfg.rolling_valuation is not None:
            ax.axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", label="Valuation date")

        _apply_time_axis_format(ax, x, "datetime")
        ax.set_title(f"Rolling delta view: {rolling_result.state.contract_name}")
        ax.set_xlabel("Time")
        ax.set_ylabel(f"Delta [{scale_label}]")
        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        if cfg.outputs.save_charts:
            fig.savefig(outdir / f"rolling_delta_{rolling_result.state.contract_name}.png", bbox_inches="tight")
        if cfg.outputs.show_charts:
            plt.show()
        plt.close(fig)
        return

    step_times = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    realized = df["realized_delta"].to_numpy(dtype=float)
    projected = df["projected_delta"].to_numpy(dtype=float)

    labels_r, realized_b = _monthly_bucket_from_step_series(step_times, realized, cfg.timeline.day_start_hour)
    labels_p, projected_b = _monthly_bucket_from_step_series(step_times, projected, cfg.timeline.day_start_hour)

    all_labels = []
    seen = set()
    for lab in labels_r + labels_p:
        if lab not in seen:
            seen.add(lab)
            all_labels.append(lab)

    realized_map = {lab: 0.0 for lab in all_labels}
    projected_map = {lab: 0.0 for lab in all_labels}

    for lab, val in zip(labels_r, realized_b):
        realized_map[lab] = float(val)
    for lab, val in zip(labels_p, projected_b):
        projected_map[lab] = float(val)

    realized_full = np.array([realized_map[lab] for lab in all_labels], dtype=float)
    projected_full = np.array([projected_map[lab] for lab in all_labels], dtype=float)

    scale, scale_label = choose_display_scale(np.concatenate([realized_full, projected_full]))

    x = np.arange(len(all_labels), dtype=float)
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x - width / 2, realized_full / scale, width=width, label="Realized delta")
    ax.bar(x + width / 2, projected_full / scale, width=width, label="Projected delta")
    ax.axhline(0.0, color="black", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(all_labels, rotation=45, ha="right")
    ax.set_title(f"Rolling delta view: {rolling_result.state.contract_name}")
    ax.set_xlabel("Month")
    ax.set_ylabel(f"Delta [{scale_label}]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_delta_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_rolling_cashflow_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    if not cfg.outputs.accounting_enabled:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.stitched_cashflow_df
    x = pd.DatetimeIndex(pd.to_datetime(df["time"]))

    cols = [
        "realized_cumulative_injection_cashflow",
        "projected_cumulative_injection_cashflow",
        "realized_cumulative_withdrawal_cashflow",
        "projected_cumulative_withdrawal_cashflow",
        "realized_cumulative_trade_cashflow",
        "projected_cumulative_trade_cashflow",
        "realized_cumulative_realized_fifo_pnl",
        "projected_cumulative_realized_fifo_pnl",
        "realized_cumulative_financing_cashflow",
        "projected_cumulative_financing_cashflow",
        "realized_cumulative_tolling_cashflow",
        "projected_cumulative_tolling_cashflow",
        "realized_cumulative_degradation_cashflow",
        "projected_cumulative_degradation_cashflow",
        "realized_cumulative_net_realized_pnl",
        "projected_cumulative_net_realized_pnl",
        "realized_cumulative_net_cashflow",
        "projected_cumulative_net_cashflow",
    ]

    vals = []
    for c in cols:
        arr = df[c].to_numpy(dtype=float)
        vals.append(arr[np.isfinite(arr)])
    non_empty = [v for v in vals if len(v) > 0]
    if len(non_empty) == 0:
        return

    scale, scale_label = choose_display_scale(np.concatenate(non_empty))

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(x, df["realized_cumulative_injection_cashflow"].to_numpy(dtype=float) / scale, linewidth=2, label="Realized cumulative injection cashflow")
    ax.plot(x, df["projected_cumulative_injection_cashflow"].to_numpy(dtype=float) / scale, linewidth=2, linestyle="--", label="Projected cumulative injection cashflow")
    ax.plot(x, df["realized_cumulative_withdrawal_cashflow"].to_numpy(dtype=float) / scale, linewidth=2, label="Realized cumulative withdrawal cashflow")
    ax.plot(x, df["projected_cumulative_withdrawal_cashflow"].to_numpy(dtype=float) / scale, linewidth=2, linestyle="--", label="Projected cumulative withdrawal cashflow")
    ax.plot(x, df["realized_cumulative_trade_cashflow"].to_numpy(dtype=float) / scale, linewidth=2, label="Realized cumulative trade cashflow")
    ax.plot(x, df["projected_cumulative_trade_cashflow"].to_numpy(dtype=float) / scale, linewidth=2, linestyle="--", label="Projected cumulative trade cashflow")
    ax.plot(x, df["realized_cumulative_realized_fifo_pnl"].to_numpy(dtype=float) / scale, linewidth=2, linestyle="-.", label="Realized cumulative gross realized PnL")
    ax.plot(x, df["projected_cumulative_realized_fifo_pnl"].to_numpy(dtype=float) / scale, linewidth=2, linestyle="--", label="Projected cumulative gross realized PnL")
    ax.plot(x, df["realized_cumulative_financing_cashflow"].to_numpy(dtype=float) / scale, linewidth=2, linestyle=":", label="Realized cumulative financing cashflow")
    ax.plot(x, df["projected_cumulative_financing_cashflow"].to_numpy(dtype=float) / scale, linewidth=2, linestyle="--", label="Projected cumulative financing cashflow")
    ax.plot(x, df["realized_cumulative_tolling_cashflow"].to_numpy(dtype=float) / scale, linewidth=2, linestyle=(0, (6, 2)), label="Realized cumulative tolling cashflow")
    ax.plot(x, df["projected_cumulative_tolling_cashflow"].to_numpy(dtype=float) / scale, linewidth=2, linestyle="--", label="Projected cumulative tolling cashflow")
    ax.plot(x, df["realized_cumulative_degradation_cashflow"].to_numpy(dtype=float) / scale, linewidth=2, linestyle=(0, (3, 2, 1, 2)), label="Realized cumulative degradation cashflow")
    ax.plot(x, df["projected_cumulative_degradation_cashflow"].to_numpy(dtype=float) / scale, linewidth=2, linestyle="--", label="Projected cumulative degradation cashflow")
    ax.plot(x, df["realized_cumulative_net_realized_pnl"].to_numpy(dtype=float) / scale, linewidth=2.2, linestyle=(0, (5, 2)), label="Realized cumulative net realized PnL")
    ax.plot(x, df["projected_cumulative_net_realized_pnl"].to_numpy(dtype=float) / scale, linewidth=2.2, linestyle="--", label="Projected cumulative net realized PnL")
    ax.plot(x, df["realized_cumulative_net_cashflow"].to_numpy(dtype=float) / scale, linewidth=2.6, label="Realized cumulative net cashflow")
    ax.plot(x, df["projected_cumulative_net_cashflow"].to_numpy(dtype=float) / scale, linewidth=2.6, linestyle="--", label="Projected cumulative net cashflow")

    if cfg.rolling_valuation is not None:
        ax.axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", label="Valuation date")

    _apply_time_axis_format(ax, x, _time_axis_style(rolling_result.setup.residual_contract_grid))

    ax.set_title(f"Rolling cashflow view: {rolling_result.state.contract_name}")
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Cashflow / PnL [{scale_label}]")
    ax.legend(ncol=2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_cashflow_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_all_rolling_results(cfg: RunConfig, rolling_results: dict[str, RollingValuationResult]) -> None:
    if not rolling_results:
        return

    for _, rr in rolling_results.items():
        plot_rolling_price_chart(cfg, rr)
        plot_rolling_inventory_chart(cfg, rr)
        plot_rolling_delta_chart(cfg, rr)
        plot_rolling_cashflow_chart(cfg, rr)

def build_parameter_sensitivities(user_run_config: dict, base_cfg: RunConfig) -> dict[str, pd.DataFrame]:
    if not base_cfg.outputs.parameter_sensitivities:
        return {}

    grids = base_cfg.execution.sensitivity_grids
    if grids is None or len(grids) == 0:
        return {}

    tracker = ProgressTracker(enabled=base_cfg.outputs.progress)
    contract_names = base_cfg.execution.compare_contracts
    results_by_param: dict[str, list[dict]] = {}

    for param_name, values in grids.items():
        tracker.stage(f"Sensitivity analysis: {param_name}")
        param_records: list[dict] = []

        for val in tracker.iterator(values, desc=f"Sensitivity {param_name}", total=len(values)):
            cfg_dict = copy.deepcopy(user_run_config)

            cfg_dict["outputs"].update({
                "inventory_charts": False,
                "delta_charts": False,
                "histograms": False,
                "value_comparison": False,
                "crosscheck_tables": False,
                "spot_path_charts": False,
                "parameter_sensitivities": False,
                "show_charts": False,
                "save_charts": False,
                "fifo_valuation_charts": False,
                "cumulative_cashflow_charts": False,
            })

            if param_name not in cfg_dict["market"]:
                raise ValueError(f"Sensitivity parameter '{param_name}' not found in market config")

            cfg_dict["market"][param_name] = float(val)

            sens_cfg = normalize_run_config(cfg_dict)
            sens_market = build_market_scenarios_from_config(sens_cfg, progress=ProgressTracker(False))
            sens_grids = build_contract_grids_from_config(sens_cfg, progress=ProgressTracker(False))
            sens_results = value_contracts_across_scenarios(
                cfg=sens_cfg,
                contract_grids=sens_grids,
                market_scenarios=sens_market,
                basis_order=3,
                progress=ProgressTracker(False),
            )

            for contract in contract_names:
                for scenario, r in sens_results[contract].items():
                    param_records.append({
                        "parameter": param_name,
                        "parameter_value": float(val),
                        "contract": contract,
                        "scenario": scenario,
                        "value": float(r.value),
                    })

        results_by_param[param_name] = param_records

    return {k: pd.DataFrame(v) for k, v in results_by_param.items()}

def print_parameter_sensitivities(sensitivity_results: dict[str, pd.DataFrame]) -> None:
    for param_name, df in sensitivity_results.items():
        print()
        print(f"Sensitivity results: {param_name}")
        out = df.copy()
        out["value"] = out["value"].round(4)
        print(out.to_string(index=False))

def plot_parameter_sensitivities(cfg: RunConfig, sensitivity_results: dict[str, pd.DataFrame]) -> None:
    if not cfg.outputs.parameter_sensitivities:
        return

    if not sensitivity_results:
        print("No sensitivity results found.")
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    params = list(sensitivity_results.keys())
    all_vals = np.concatenate([df["value"].to_numpy(dtype=float) for df in sensitivity_results.values()])
    scale, scale_label = choose_display_scale(all_vals)

    fig, axes = plt.subplots(len(params), 1, figsize=(11, 4 * len(params)))
    if len(params) == 1:
        axes = [axes]

    for ax, param_name in zip(axes, params):
        df = sensitivity_results[param_name].copy()
        df["value_scaled"] = df["value"] / scale

        for (contract, scenario), sub in df.groupby(["contract", "scenario"]):
            sub = sub.sort_values("parameter_value")
            ax.plot(
                sub["parameter_value"],
                sub["value_scaled"],
                marker="o",
                linewidth=2,
                label=f"{contract} / {scenario}",
            )

        ax.set_title(f"Sensitivity: {param_name}")
        ax.set_xlabel(param_name)
        ax.set_ylabel(f"Gross value [{scale_label}]")
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / "parameter_sensitivities.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def run_asset_study(user_run_config: dict) -> dict[str, Any]:
    cfg = normalize_run_config(user_run_config)
    set_paper_plot_style()

    tracker = ProgressTracker(cfg.outputs.progress)
    tracker.start_pipeline(total_steps=8, desc="Asset study")

    try:
        tracker.stage("[1/8] Building market scenarios")
        def _ensure_output_dir(cfg: RunConfig) -> Path:
            outdir = Path(cfg.outputs.directory)
            outdir.mkdir(parents=True, exist_ok=True)
            return outdir

        tracker.stage("[2/8] Building contract grids")
        # ...existing code...

        tracker.stage("[3/8] Valuing contracts")
        # ...existing code...

        tracker.stage("[4/8] Producing diagnostics and tables")
        # ...existing code...

        tracker.stage("[5/8] Producing static charts")
        # ...existing code...

        tracker.stage("[6/8] Producing accounting outputs")
        # ...existing code...

        tracker.stage("[7/8] Producing sensitivities")
        # ...existing code...

        tracker.stage("[8/8] Finalizing outputs")
        # ...existing code...

        return study
    finally:
        tracker.finish_pipeline()

import matplotlib.dates as mdates

def average_inventory_path_for_result(result: StorageValuationResult) -> Array:
    arr = np.asarray(result.inventory_paths, dtype=float)
    if arr.ndim == 1:
        return arr
    return np.mean(arr, axis=0)

def average_exercise_path_for_result(result: StorageValuationResult) -> Array:
    arr = np.asarray(result.exercise_paths, dtype=float)
    if arr.ndim == 1:
        return arr
    return np.mean(arr, axis=0)

def average_spot_path_for_scenario(scenario: MarketScenario) -> Array:
    arr = np.asarray(scenario.eval_spot_paths, dtype=float)
    if arr.ndim == 1:
        return arr
    return np.mean(arr, axis=0)

def interval_delta_profile_from_inventory_path(inventory_path: Array) -> dict[str, Array]:
    inv = np.asarray(inventory_path, dtype=float).reshape(-1)
    changes = np.diff(inv)

    injection = np.where(changes > 0.0, changes, 0.0)
    withdrawal = np.where(changes < 0.0, changes, 0.0)
    net = changes.copy()

    return {
        "injection": injection,
        "withdrawal": withdrawal,
        "net": net,
    }

def _time_axis_style(grid: ContractGrid) -> str:
    dates = pd.to_datetime(grid.active_step_datetimes())
    if len(dates) < 2:
        return "datetime"

    step = dates[1] - dates[0]
    horizon = dates[-1] - dates[0]

    if step <= pd.Timedelta(hours=1):
        return "datetime"
    if step <= pd.Timedelta(days=1):
        if horizon <= pd.Timedelta(days=45):
            return "date"
        return "month"
    return "month"

def _apply_time_axis_format(ax, datetimes: Array | pd.DatetimeIndex | list[pd.Timestamp], style: str) -> None:
    x = pd.DatetimeIndex(pd.to_datetime(datetimes))

    if style == "datetime":
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=12))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d %H:%M"))
        ax.tick_params(axis="x", rotation=45)
        return

    if style == "date":
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=12))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        ax.tick_params(axis="x", rotation=45)
        return

    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(axis="x", rotation=45)

def _bess_step_tick_positions_and_labels(grid: ContractGrid, max_labels: int = 16) -> tuple[Array, list[str]]:
    dt = pd.to_datetime(grid.active_step_datetimes())
    labels = [ts.strftime("%Y-%m-%d %H:%M") for ts in dt]
    step = max(1, len(labels) // max_labels)
    idx = np.arange(0, len(labels), step)
    return idx, [labels[i] for i in idx]

def _contract_month_index_for_grid(grid: ContractGrid) -> Array:
    dates = pd.to_datetime(grid.active_step_datetimes())
    shifted = dates - pd.to_timedelta(grid.timeline.day_start_hour, unit="h")

    month_map: dict[tuple[int, int], int] = {}
    idx = np.empty(len(shifted), dtype=int)
    counter = 0

    for i, ts in enumerate(shifted):
        key = (ts.year, ts.month)
        if key not in month_map:
            month_map[key] = counter
            counter += 1
        idx[i] = month_map[key]

    return idx

def _contract_month_labels_for_grid(grid: ContractGrid) -> list[str]:
    dates = pd.to_datetime(grid.active_step_datetimes())
    shifted = dates - pd.to_timedelta(grid.timeline.day_start_hour, unit="h")

    labels: list[str] = []
    seen: set[tuple[int, int]] = set()

    for ts in shifted:
        key = (ts.year, ts.month)
        if key not in seen:
            seen.add(key)
            labels.append(ts.strftime("%b %Y"))

    return labels

def bucketed_delta_profile_from_inventory_path(inventory_path: Array, grid: ContractGrid) -> dict[str, Array]:
    if grid.contract.asset_type == "bess":
        return interval_delta_profile_from_inventory_path(inventory_path)

    inv = np.asarray(inventory_path, dtype=float).reshape(-1)
    if inv.shape[0] != grid.n_steps + 1:
        raise ValueError("inventory_path length mismatch")

    changes = np.diff(inv)
    month_idx = _contract_month_index_for_grid(grid)
    n_months = int(month_idx.max()) + 1

    injection = np.zeros(n_months, dtype=float)
    withdrawal = np.zeros(n_months, dtype=float)
    net = np.zeros(n_months, dtype=float)

    for m in range(n_months):
        sel = month_idx == m
        month_changes = changes[sel]
        injection[m] = float(np.sum(month_changes[month_changes > 0.0]))
        withdrawal[m] = float(np.sum(month_changes[month_changes < 0.0]))
        net[m] = float(np.sum(month_changes))

    return {
        "injection": injection,
        "withdrawal": withdrawal,
        "net": net,
    }

def build_delta_crosscheck_table(name: str, result: StorageValuationResult, grid: ContractGrid) -> pd.DataFrame:
    avg_inv = average_inventory_path_for_result(result)
    prof = bucketed_delta_profile_from_inventory_path(avg_inv, grid)

    if grid.contract.asset_type == "bess":
        dt = pd.to_datetime(grid.active_step_datetimes())
        return pd.DataFrame({
            "scenario": name,
            "time": [ts.strftime("%Y-%m-%d %H:%M") for ts in dt],
            "gross_injection": prof["injection"],
            "gross_withdrawal": prof["withdrawal"],
            "net_delta": prof["net"],
        })

    labels = _contract_month_labels_for_grid(grid)
    month_idx = _contract_month_index_for_grid(grid)
    n_months = len(labels)

    periods_per_month = np.zeros(n_months, dtype=int)
    max_inj = np.zeros(n_months, dtype=float)
    max_wd = np.zeros(n_months, dtype=float)

    avg_inv_arr = np.asarray(avg_inv, dtype=float)
    opening = np.zeros(n_months, dtype=float)
    closing = np.zeros(n_months, dtype=float)

    for m in range(n_months):
        sel = month_idx == m
        step_ids = grid.active_step_indices[sel]
        periods_per_month[m] = int(np.sum(sel))
        max_inj[m] = float(np.sum(grid.step_injection_caps[step_ids]))
        max_wd[m] = -float(np.sum(grid.step_withdrawal_caps[step_ids]))

        day_idx = np.where(sel)[0]
        start_i = int(day_idx[0])
        end_i = int(day_idx[-1] + 1)
        opening[m] = avg_inv_arr[start_i]
        closing[m] = avg_inv_arr[end_i]

    return pd.DataFrame({
        "scenario": name,
        "month": labels,
        "periods": periods_per_month,
        "opening_inventory": opening,
        "closing_inventory": closing,
        "gross_injection": prof["injection"],
        "gross_withdrawal": prof["withdrawal"],
        "net_delta": prof["net"],
        "closing_minus_opening": closing - opening,
        "reconciliation_error": prof["net"] - (closing - opening),
        "max_possible_injection": max_inj,
        "max_possible_withdrawal": max_wd,
    })

def print_crosscheck_tables(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    results: dict[str, dict[str, StorageValuationResult]],
) -> None:
    if not cfg.outputs.crosscheck_tables:
        return

    for contract_name, block in results.items():
        grid = contract_grids[contract_name]
        for scenario_name, res in block.items():
            df = build_delta_crosscheck_table(
                name=f"{contract_name}/{scenario_name}",
                result=res,
                grid=grid,
            )
            print()
            print(f"{contract_name}/{scenario_name}")
            print(df.round(4).to_string(index=False))

def plot_market_scenarios(cfg: RunConfig, market_scenarios: dict[str, MarketScenario]) -> None:
    if not cfg.outputs.spot_path_charts:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    for scenario_name, scenario in market_scenarios.items():
        x = pd.DatetimeIndex(pd.to_datetime(scenario.timeline.inventory_datetimes))
        fwd = scenario.forward_curve
        spot = scenario.eval_spot_paths
        avg_spot = average_spot_path_for_scenario(scenario)

        scale, scale_label = choose_display_scale(np.concatenate([fwd, avg_spot]))

        fig, ax = plt.subplots(figsize=(12, 5))
        n_show = min(20, spot.shape[0])

        for i in range(n_show):
            ax.plot(x, spot[i] / scale, linewidth=0.8, alpha=0.20)

        ax.plot(x, avg_spot / scale, linewidth=2.0, label="Average simulated spot")
        ax.plot(x, fwd / scale, linestyle="--", linewidth=2.0, label="Forward curve")

        style = "datetime"
        if len(x) >= 2:
            step = x[1] - x[0]
            horizon = x[-1] - x[0]
            if step > pd.Timedelta(hours=1):
                style = "date" if horizon <= pd.Timedelta(days=45) else "month"

        _apply_time_axis_format(ax, x, style)

        ax.set_title(f"Simulated spot paths vs forward curve ({scenario_name})")
        ax.set_xlabel("Time")
        ax.set_ylabel(f"Price [{scale_label}]")
        ax.legend()

        fig.tight_layout()
        if cfg.outputs.save_charts:
            fig.savefig(outdir / f"market_scenario_{scenario_name}.png", bbox_inches="tight")
        if cfg.outputs.show_charts:
            plt.show()
        plt.close(fig)

def plot_value_comparison(cfg: RunConfig, results: dict[str, dict[str, StorageValuationResult]]) -> None:
    if not cfg.outputs.value_comparison:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    contract_names = list(results.keys())
    scenario_names = list(next(iter(results.values())).keys())

    raw_vals = []
    for contract_name in contract_names:
        for sc in scenario_names:
            raw_vals.append(results[contract_name][sc].value)

    scale, scale_label = choose_display_scale(np.array(raw_vals, dtype=float))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(scenario_names), dtype=float)
    width = 0.8 / max(1, len(contract_names))

    for j, contract_name in enumerate(contract_names):
        vals = np.array([results[contract_name][sc].value for sc in scenario_names], dtype=float) / scale
        xpos = x - 0.4 + width / 2 + j * width
        ax.bar(xpos, vals, width=width, label=contract_name)

    ax.set_xticks(x)
    ax.set_xticklabels(scenario_names)
    ax.set_ylabel(f"Value [{scale_label}]")
    ax.set_title("Gross contract value comparison")
    ax.legend()

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / "value_comparison.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_inventory_comparison(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    results: dict[str, dict[str, StorageValuationResult]],
) -> None:
    if not cfg.outputs.inventory_charts:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)
    scenario_keys = list(next(iter(results.values())).keys())

    for scenario_key in scenario_keys:
        fig, axes = plt.subplots(len(results), 1, figsize=(13, 4.5 * len(results)), sharex=False)
        if len(results) == 1:
            axes = [axes]

        for ax, (contract_name, block) in zip(axes, results.items()):
            grid = contract_grids[contract_name]
            xdt = pd.DatetimeIndex(pd.to_datetime(grid.active_inventory_datetimes()))
            env = envelope_components(grid)
            avg_inv = average_inventory_path_for_result(block[scenario_key])

            scale, scale_label = choose_display_scale(np.concatenate([env["lower"], env["upper"], avg_inv]))

            ax.fill_between(
                xdt,
                env["lower"] / scale,
                env["upper"] / scale,
                alpha=0.20,
                label="Feasible envelope",
            )
            ax.plot(xdt, env["lower"] / scale, linewidth=1.4, linestyle="--", label="Lower envelope")
            ax.plot(xdt, env["upper"] / scale, linewidth=1.4, linestyle="-", label="Upper envelope")
            ax.plot(xdt, avg_inv / scale, linewidth=2.0, label=contract_name)

            _apply_time_axis_format(ax, xdt, _time_axis_style(grid))

            ax.set_title(f"Inventory profile: {contract_name} / {scenario_key}")
            ax.set_ylabel(f"Inventory [{scale_label}]")
            ax.legend()
            ax.grid(True, axis="both", alpha=0.3)

        axes[-1].set_xlabel("Time")

        fig.tight_layout()
        if cfg.outputs.save_charts:
            fig.savefig(outdir / f"inventory_comparison_{scenario_key}.png", bbox_inches="tight")
        if cfg.outputs.show_charts:
            plt.show()
        plt.close(fig)

def _plot_net_segments(ax, xpos: Array, net: Array, seg_width: float, color: str = "black", lw: float = 2.0) -> None:
    for x0, y0 in zip(xpos, net):
        ax.hlines(y0, x0 - seg_width / 2, x0 + seg_width / 2, colors=color, linewidth=lw)

def plot_delta_comparison(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    results: dict[str, dict[str, StorageValuationResult]],
) -> None:
    if not cfg.outputs.delta_charts:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)
    contract_names = list(results.keys())
    scenario_keys = list(next(iter(results.values())).keys())

    for scenario_key in scenario_keys:
        fig, axes = plt.subplots(len(contract_names), 1, figsize=(14, 4.6 * len(contract_names)), sharex=False)
        if len(contract_names) == 1:
            axes = [axes]

        for ax, contract_name in zip(axes, contract_names):
            grid = contract_grids[contract_name]
            avg_inv = average_inventory_path_for_result(results[contract_name][scenario_key])
            prof = bucketed_delta_profile_from_inventory_path(avg_inv, grid)

            all_vals = [prof["injection"], prof["withdrawal"], prof["net"]]
            scale, scale_label = choose_display_scale(np.concatenate(all_vals))
            ymin, ymax = global_min_max([a / scale for a in all_vals])
            pad = 0.10 * max(1.0, ymax - ymin)

            if grid.contract.asset_type == "bess":
                x = np.arange(grid.n_steps, dtype=float)

                ax.bar(x, prof["injection"] / scale, width=0.55, label="Injection")
                ax.bar(x, prof["withdrawal"] / scale, width=0.55, label="Withdrawal")
                _plot_net_segments(ax, x, prof["net"] / scale, seg_width=0.36)

                tick_idx, tick_labels = _bess_step_tick_positions_and_labels(grid, max_labels=16)
                ax.set_xticks(tick_idx)
                ax.set_xticklabels(tick_labels, rotation=45, ha="right")
                ax.set_xlabel("Time")
            else:
                x = np.arange(len(_contract_month_labels_for_grid(grid)), dtype=float)
                labels = _contract_month_labels_for_grid(grid)

                ax.bar(x, prof["injection"] / scale, width=0.55, label="Injection")
                ax.bar(x, prof["withdrawal"] / scale, width=0.55, label="Withdrawal")
                _plot_net_segments(ax, x, prof["net"] / scale, seg_width=0.36)

                ax.set_xticks(x)
                ax.set_xticklabels(labels, rotation=45, ha="right")
                ax.set_xlabel("Month")

            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.set_ylim(ymin - pad, ymax + pad)
            ax.set_ylabel(f"Delta [{scale_label}]")
            ax.set_title(f"Deltas from inventory path: {contract_name} / {scenario_key}")
            ax.legend()
            ax.grid(True, axis="both", alpha=0.3)

        fig.tight_layout()
        if cfg.outputs.save_charts:
            fig.savefig(outdir / f"delta_comparison_{scenario_key}.png", bbox_inches="tight")
        if cfg.outputs.show_charts:
            plt.show()
        plt.close(fig)

def _energy_added_to_inventory(grid: ContractGrid, dv: float) -> float:
    return max(0.0, grid.contract.charge_efficiency * dv)

def _energy_removed_from_inventory(grid: ContractGrid, dv: float) -> float:
    if dv >= 0.0:
        return 0.0
    return -float(dv) / grid.contract.discharge_efficiency

def _cashflow_components(grid: ContractGrid, t_local: int, price: float, inventory: float, dv: float) -> dict[str, float]:
    trade_cf = float(contract_trade_cashflow(grid.contract, price, dv))
    deg = degradation_breakdown(grid, t_local, inventory, dv)
    total_deg = deg.total

    inj_cf = trade_cf if dv > 0.0 else 0.0
    wd_cf = trade_cf if dv < 0.0 else 0.0

    return {
        "trade_cashflow": trade_cf,
        "injection_cashflow": inj_cf,
        "withdrawal_cashflow": wd_cf,
        "degradation_cost": total_deg,
        "deg_throughput": deg.throughput,
        "deg_power_stress": deg.power_stress,
        "deg_soc_stress": deg.soc_stress,
        "deg_calendar_high_soc": deg.calendar_high_soc,
    }

def _tolling_fee_for_step(grid: ContractGrid, t_local: int) -> float:
    c = grid.contract
    if not c.tolling_fee_enabled or c.tolling_fee_value == 0.0:
        return 0.0

    dt_years = float(grid.timeline.dt[int(grid.active_step_indices[t_local])])
    dt_days = dt_years * 365.0

    if c.tolling_fee_mode == "fixed_daily":
        return c.tolling_fee_value * dt_days
    if c.tolling_fee_mode == "fixed_monthly":
        return c.tolling_fee_value * 12.0 * dt_years
    if c.tolling_fee_mode == "fixed_annual":
        return c.tolling_fee_value * dt_years

    raise ValueError(f"Unsupported tolling_fee_mode: {c.tolling_fee_mode}")

def _gas_financing_cost_for_step(grid: ContractGrid, t_local: int, balance_before_financing: float) -> float:
    c = grid.contract
    if c.asset_type != "gas_storage":
        return 0.0
    if not c.gas_financing_enabled or c.gas_financing_rate == 0.0:
        return 0.0

    dt_years = float(grid.timeline.dt[int(grid.active_step_indices[t_local])])
    funded_amount = max(-balance_before_financing, 0.0)
    return funded_amount * c.gas_financing_rate * dt_years

@dataclass
class AccountingState:
    fifo_layers: list[list[float]]
    outstanding_cash_balance: float

    cum_inj_cf: float
    cum_wd_cf: float
    cum_trade_cf: float
    cum_net_cf: float
    cum_realized_fifo_pnl: float
    cum_net_realized_pnl: float
    cum_deg: float
    cum_tolling: float
    cum_financing: float
    cum_charge: float
    cum_discharge: float
    cum_throughput: float

def _empty_accounting_state() -> AccountingState:
    return AccountingState(
        fifo_layers=[],
        outstanding_cash_balance=0.0,
        cum_inj_cf=0.0,
        cum_wd_cf=0.0,
        cum_trade_cf=0.0,
        cum_net_cf=0.0,
        cum_realized_fifo_pnl=0.0,
        cum_net_realized_pnl=0.0,
        cum_deg=0.0,
        cum_tolling=0.0,
        cum_financing=0.0,
        cum_charge=0.0,
        cum_discharge=0.0,
        cum_throughput=0.0,
    )

def build_accounting_state_from_df(accounting_df: pd.DataFrame) -> AccountingState:
    if accounting_df.empty:
        return _empty_accounting_state()

    last = accounting_df.iloc[-1]

    fifo_qty = float(last["fifo_inventory_qty"])
    fifo_unit_cost = float(last["fifo_inventory_unit_cost"])
    fifo_layers: list[list[float]] = []
    if fifo_qty > 1e-12:
        fifo_layers.append([fifo_qty, fifo_unit_cost])

    return AccountingState(
        fifo_layers=fifo_layers,
        outstanding_cash_balance=float(last["outstanding_cash_balance_after_all_costs"]),
        cum_inj_cf=float(last["cumulative_injection_cashflow"]),
        cum_wd_cf=float(last["cumulative_withdrawal_cashflow"]),
        cum_trade_cf=float(last["cumulative_trade_cashflow"]),
        cum_net_cf=float(last["cumulative_net_cashflow"]),
        cum_realized_fifo_pnl=float(last["cumulative_realized_fifo_pnl"]),
        cum_net_realized_pnl=float(last["cumulative_net_realized_pnl"]),
        cum_deg=float(last["cumulative_degradation_cost"]),
        cum_tolling=float(last["cumulative_tolling_fee_cost"]),
        cum_financing=float(last["cumulative_financing_cost"]),
        cum_charge=float(last["cumulative_charge_throughput"]),
        cum_discharge=float(last["cumulative_discharge_throughput"]),
        cum_throughput=float(last["cumulative_total_throughput"]),
    )

def build_path_accounting_diagnostics(
    cfg: RunConfig,
    grid: ContractGrid,
    prices: Array,
    inventory_path: Array,
    exercise_path: Array,
    opening_state: AccountingState | None = None,
) -> pd.DataFrame:
    if not cfg.outputs.accounting_enabled:
        return pd.DataFrame()

    px = np.asarray(prices, dtype=float).reshape(-1)
    inv = np.asarray(inventory_path, dtype=float).reshape(-1)
    ex = np.asarray(exercise_path, dtype=float).reshape(-1)

    if len(px) != grid.n_steps + 1:
        raise ValueError("prices length mismatch")
    if len(inv) != grid.n_steps + 1:
        raise ValueError("inventory_path length mismatch")
    if len(ex) != grid.n_steps:
        raise ValueError("exercise_path length mismatch")

    state = _empty_accounting_state() if opening_state is None else AccountingState(
        fifo_layers=[[float(q), float(u)] for q, u in opening_state.fifo_layers],
        outstanding_cash_balance=float(opening_state.outstanding_cash_balance),
        cum_inj_cf=float(opening_state.cum_inj_cf),
        cum_wd_cf=float(opening_state.cum_wd_cf),
        cum_trade_cf=float(opening_state.cum_trade_cf),
        cum_net_cf=float(opening_state.cum_net_cf),
        cum_realized_fifo_pnl=float(opening_state.cum_realized_fifo_pnl),
        cum_net_realized_pnl=float(opening_state.cum_net_realized_pnl),
        cum_deg=float(opening_state.cum_deg),
        cum_tolling=float(opening_state.cum_tolling),
        cum_financing=float(opening_state.cum_financing),
        cum_charge=float(opening_state.cum_charge),
        cum_discharge=float(opening_state.cum_discharge),
        cum_throughput=float(opening_state.cum_throughput),
    )

    rows: list[dict[str, float | str]] = []
    step_datetimes = pd.to_datetime(grid.active_step_datetimes())
    hours_per_step = np.array([step_duration_hours(grid, t) for t in range(grid.n_steps)], dtype=float)

    for t_local in range(grid.n_steps):
        dt = step_datetimes[t_local]
        p = float(px[t_local])
        v_open = float(inv[t_local])
        dv = float(ex[t_local])

        flow = _cashflow_components(grid, t_local, p, v_open, dv)
        trade_cf = float(flow["trade_cashflow"])
        deg_total = float(flow["degradation_cost"])
        tolling_cost = _tolling_fee_for_step(grid, t_local)

        state.cum_deg += deg_total
        state.cum_tolling += tolling_cost
        state.cum_throughput += abs(dv)
        state.cum_charge += max(dv, 0.0)
        state.cum_discharge += max(-dv, 0.0)

        inj_energy = _energy_added_to_inventory(grid, dv)
        wd_energy = _energy_removed_from_inventory(grid, dv)

        realized_fifo_cost = 0.0
        realized_fifo_pnl = 0.0

        if inj_energy > 1e-12:
            cash_paid = -float(flow["injection_cashflow"])
            if cfg.outputs.include_degradation_in_fifo_cost:
                cash_paid += deg_total
            unit_cost = cash_paid / max(inj_energy, 1e-12)
            state.fifo_layers.append([inj_energy, unit_cost])

        if wd_energy > 1e-12:
            remaining = wd_energy
            while remaining > 1e-12 and state.fifo_layers:
                qty0, unit0 = state.fifo_layers[0]
                take = min(qty0, remaining)
                realized_fifo_cost += take * unit0
                qty0 -= take
                remaining -= take
                if qty0 <= 1e-12:
                    state.fifo_layers.pop(0)
                else:
                    state.fifo_layers[0][0] = qty0

            proceeds = float(flow["withdrawal_cashflow"])
            realized_fifo_pnl = proceeds - realized_fifo_cost
            state.cum_realized_fifo_pnl += realized_fifo_pnl

        fifo_qty = float(sum(q for q, _ in state.fifo_layers))
        fifo_value = float(sum(q * u for q, u in state.fifo_layers))
        fifo_unit_cost = fifo_value / fifo_qty if fifo_qty > 1e-12 else 0.0
        mtm_value = fifo_qty * p

        outstanding_before_step = state.outstanding_cash_balance
        outstanding_after_trade = outstanding_before_step + trade_cf
        balance_before_financing = outstanding_after_trade - tolling_cost - deg_total
        financing_cost = _gas_financing_cost_for_step(grid, t_local, balance_before_financing)
        outstanding_after_all_costs = balance_before_financing - financing_cost
        state.outstanding_cash_balance = outstanding_after_all_costs

        state.cum_financing += financing_cost
        state.cum_inj_cf += float(flow["injection_cashflow"])
        state.cum_wd_cf += float(flow["withdrawal_cashflow"])
        state.cum_trade_cf += trade_cf

        net_after_all_costs = trade_cf - deg_total - tolling_cost - financing_cost
        state.cum_net_cf += net_after_all_costs

        state.cum_net_realized_pnl = (
            state.cum_realized_fifo_pnl
            - state.cum_financing
            - state.cum_tolling
            - state.cum_deg
        )

        efc = state.cum_throughput / max(2.0 * grid.contract.max_inventory, 1e-12)

        rows.append({
            "time": dt.strftime("%Y-%m-%d %H:%M"),
            "price": p,
            "inventory_open": v_open,
            "action": dv,
            "inventory_close": float(inv[t_local + 1]),
            "charge_energy": inj_energy,
            "discharge_energy": wd_energy,
            "trade_cashflow": trade_cf,
            "injection_cashflow": float(flow["injection_cashflow"]),
            "withdrawal_cashflow": float(flow["withdrawal_cashflow"]),
            "degradation_cost": deg_total,
            "tolling_fee_cost": tolling_cost,
            "financing_cost": financing_cost,
            "net_cashflow_after_all_costs": net_after_all_costs,
            "cumulative_injection_cashflow": state.cum_inj_cf,
            "cumulative_withdrawal_cashflow": state.cum_wd_cf,
            "cumulative_trade_cashflow": state.cum_trade_cf,
            "cumulative_net_cashflow": state.cum_net_cf,
            "cumulative_degradation_cost": state.cum_deg,
            "cumulative_tolling_fee_cost": state.cum_tolling,
            "cumulative_financing_cost": state.cum_financing,
            "cumulative_degradation_cashflow": -state.cum_deg,
            "cumulative_tolling_cashflow": -state.cum_tolling,
            "cumulative_financing_cashflow": -state.cum_financing,
            "outstanding_cash_balance_before_step": outstanding_before_step,
            "outstanding_cash_balance_after_trade": outstanding_after_trade,
            "balance_before_financing": balance_before_financing,
            "outstanding_cash_balance_after_all_costs": outstanding_after_all_costs,
            "fifo_inventory_qty": fifo_qty,
            "fifo_inventory_value": fifo_value,
            "fifo_inventory_unit_cost": fifo_unit_cost,
            "mtm_inventory_value": mtm_value,
            "realized_fifo_cost": realized_fifo_cost,
            "realized_fifo_pnl": realized_fifo_pnl,
            "cumulative_realized_fifo_pnl": state.cum_realized_fifo_pnl,
            "cumulative_net_realized_pnl": state.cum_net_realized_pnl,
            "cumulative_charge_throughput": state.cum_charge,
            "cumulative_discharge_throughput": state.cum_discharge,
            "cumulative_total_throughput": state.cum_throughput,
            "equivalent_full_cycles": efc,
            "deg_throughput": float(flow["deg_throughput"]),
            "deg_power_stress": float(flow["deg_power_stress"]),
            "deg_soc_stress": float(flow["deg_soc_stress"]),
            "deg_calendar_high_soc": float(flow["deg_calendar_high_soc"]),
            "hours_in_step": hours_per_step[t_local],
        })

    return pd.DataFrame(rows)

def build_intrinsic_accounting(
    cfg: RunConfig,
    grid: ContractGrid,
    result: StorageValuationResult,
    forward_curve: Array,
) -> pd.DataFrame:
    if not cfg.outputs.accounting_enabled:
        return pd.DataFrame()

    inv = result.intrinsic_inventory
    ex = result.intrinsic_exercise
    if inv is None or ex is None:
        return pd.DataFrame()

    fwd = np.asarray(forward_curve, dtype=float).reshape(-1)
    active_fwd = fwd[grid.active_inventory_indices]

    return build_path_accounting_diagnostics(
        cfg=cfg,
        grid=grid,
        prices=active_fwd,
        inventory_path=inv,
        exercise_path=ex,
    )

def _average_numeric_dataframes(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    if len(dfs) == 0:
        return pd.DataFrame()

    base = dfs[0].copy()
    numeric_cols = base.select_dtypes(include=[np.number]).columns.tolist()
    non_numeric_cols = [c for c in base.columns if c not in numeric_cols]

    out = pd.DataFrame(index=base.index)

    for col in non_numeric_cols:
        out[col] = base[col]

    for col in numeric_cols:
        stacked = np.vstack([df[col].to_numpy(dtype=float) for df in dfs])
        out[col] = np.mean(stacked, axis=0)

    return out

def build_mc_pathwise_accounting_for_result(
    cfg: RunConfig,
    grid: ContractGrid,
    result: StorageValuationResult,
    market_scenario: MarketScenario,
    opening_state: AccountingState | None = None,
) -> pd.DataFrame:
    if not cfg.outputs.accounting_enabled:
        return pd.DataFrame()

    inv_paths = np.asarray(result.inventory_paths, dtype=float)
    ex_paths = np.asarray(result.exercise_paths, dtype=float)
    spot_paths_full = np.asarray(market_scenario.eval_spot_paths, dtype=float)

    if inv_paths.ndim != 2 or ex_paths.ndim != 2 or spot_paths_full.ndim != 2:
        raise ValueError("Expected 2D arrays for MC pathwise accounting")

    n_paths = inv_paths.shape[0]
    if ex_paths.shape[0] != n_paths or spot_paths_full.shape[0] != n_paths:
        raise ValueError("Path count mismatch in MC accounting")

    spot_paths_active = spot_paths_full[:, grid.active_inventory_indices]

    dfs: list[pd.DataFrame] = []
    for m in range(n_paths):
        df_m = build_path_accounting_diagnostics(
            cfg=cfg,
            grid=grid,
            prices=spot_paths_active[m],
            inventory_path=inv_paths[m],
            exercise_path=ex_paths[m],
            opening_state=opening_state,
        )
        dfs.append(df_m)

    return _average_numeric_dataframes(dfs)

def build_mc_pathwise_final_net_cashflows(
    cfg: RunConfig,
    grid: ContractGrid,
    result: StorageValuationResult,
    market_scenario: MarketScenario,
) -> Array:
    if not cfg.outputs.accounting_enabled:
        return np.array([], dtype=float)

    inv_paths = np.asarray(result.inventory_paths, dtype=float)
    ex_paths = np.asarray(result.exercise_paths, dtype=float)
    spot_paths_full = np.asarray(market_scenario.eval_spot_paths, dtype=float)

    if inv_paths.ndim != 2 or ex_paths.ndim != 2 or spot_paths_full.ndim != 2:
        raise ValueError("Expected 2D arrays for MC pathwise net cashflows")

    n_paths = inv_paths.shape[0]
    if ex_paths.shape[0] != n_paths or spot_paths_full.shape[0] != n_paths:
        raise ValueError("Path count mismatch in MC net cashflow calculation")

    spot_paths_active = spot_paths_full[:, grid.active_inventory_indices]
    finals = np.empty(n_paths, dtype=float)

    for m in range(n_paths):
        df_m = build_path_accounting_diagnostics(
            cfg=cfg,
            grid=grid,
            prices=spot_paths_active[m],
            inventory_path=inv_paths[m],
            exercise_path=ex_paths[m],
        )
        finals[m] = float(df_m["cumulative_net_cashflow"].iloc[-1])

    return finals

def plot_fifo_valuation_chart(
    cfg: RunConfig,
    title: str,
    accounting_df: pd.DataFrame,
    outname: Path,
    grid: ContractGrid,
) -> None:
    if not cfg.outputs.accounting_enabled or not cfg.outputs.fifo_valuation_charts or accounting_df.empty:
        return

    set_report_plot_style()
    x = pd.DatetimeIndex(pd.to_datetime(accounting_df["time"]))

    raw_vals = np.concatenate([
        accounting_df["fifo_inventory_value"].to_numpy(dtype=float),
        accounting_df["mtm_inventory_value"].to_numpy(dtype=float),
        accounting_df["fifo_inventory_qty"].to_numpy(dtype=float),
    ])
    val_scale, val_label = choose_display_scale(raw_vals)
    qty_scale, qty_label = choose_display_scale(accounting_df["fifo_inventory_qty"].to_numpy(dtype=float))

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

    axes[0].plot(x, accounting_df["fifo_inventory_qty"] / qty_scale, linewidth=2, label="FIFO inventory quantity")
    axes[0].set_ylabel(f"Quantity [{qty_label}]")
    axes[0].set_title(title)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x, accounting_df["fifo_inventory_value"] / val_scale, linewidth=2, label="FIFO book value")
    axes[1].plot(x, accounting_df["mtm_inventory_value"] / val_scale, linewidth=2, linestyle="--", label="MTM value")
    axes[1].set_ylabel(f"Value [{val_label}]")
    axes[1].set_xlabel("Time")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    _apply_time_axis_format(axes[1], x, _time_axis_style(grid))

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outname, bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_cumulative_cashflow_chart(
    cfg: RunConfig,
    title: str,
    accounting_df: pd.DataFrame,
    outname: Path,
    grid: ContractGrid,
) -> None:
    if not cfg.outputs.accounting_enabled or not cfg.outputs.cumulative_cashflow_charts or accounting_df.empty:
        return

    set_report_plot_style()
    x = pd.DatetimeIndex(pd.to_datetime(accounting_df["time"]))

    raw_vals = np.concatenate([
        accounting_df["cumulative_trade_cashflow"].to_numpy(dtype=float),
        accounting_df["cumulative_net_cashflow"].to_numpy(dtype=float),
        accounting_df["cumulative_realized_fifo_pnl"].to_numpy(dtype=float),
        accounting_df["cumulative_net_realized_pnl"].to_numpy(dtype=float),
        accounting_df["cumulative_degradation_cashflow"].to_numpy(dtype=float),
        accounting_df["cumulative_tolling_cashflow"].to_numpy(dtype=float),
        accounting_df["cumulative_financing_cashflow"].to_numpy(dtype=float),
    ])
    scale, scale_label = choose_display_scale(raw_vals)

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(x, accounting_df["cumulative_injection_cashflow"] / scale, linewidth=2, label="Cumulative injection cashflow")
    ax.plot(x, accounting_df["cumulative_withdrawal_cashflow"] / scale, linewidth=2, label="Cumulative withdrawal cashflow")
    ax.plot(x, accounting_df["cumulative_trade_cashflow"] / scale, linewidth=2, label="Cumulative trade cashflow")
    ax.plot(x, accounting_df["cumulative_realized_fifo_pnl"] / scale, linewidth=2, linestyle="--", label="Cumulative gross realized PnL")
    ax.plot(x, accounting_df["cumulative_financing_cashflow"] / scale, linewidth=2, linestyle=":", label="Cumulative financing cashflow")
    ax.plot(x, accounting_df["cumulative_tolling_cashflow"] / scale, linewidth=2, linestyle="-.", label="Cumulative tolling cashflow")
    ax.plot(x, accounting_df["cumulative_degradation_cashflow"] / scale, linewidth=2, linestyle=(0, (3, 2, 1, 2)), label="Cumulative degradation cashflow")
    ax.plot(x, accounting_df["cumulative_net_realized_pnl"] / scale, linewidth=2.2, linestyle=(0, (6, 2)), label="Cumulative net realized PnL")
    ax.plot(x, accounting_df["cumulative_net_cashflow"] / scale, linewidth=2.6, label="Cumulative net cashflow")

    _apply_time_axis_format(ax, x, _time_axis_style(grid))

    ax.set_title(title)
    ax.set_ylabel(f"Cashflow / PnL [{scale_label}]")
    ax.set_xlabel("Time")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outname, bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_histograms(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    market_scenarios: dict[str, MarketScenario],
    results: dict[str, dict[str, StorageValuationResult]],
) -> None:
    if not cfg.outputs.histograms:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    panels: list[tuple[str, str, Array, Array, float, float]] = []
    all_vals_raw: list[Array] = []

    for contract_name, block in results.items():
        grid = contract_grids[contract_name]

        intrinsic_gross = float(block["intrinsic"].value)

        if cfg.outputs.accounting_enabled:
            first_scenario = next(iter(market_scenarios.values()))
            intrinsic_df = build_intrinsic_accounting(
                cfg=cfg,
                grid=grid,
                result=block["intrinsic"],
                forward_curve=first_scenario.forward_curve,
            )
            intrinsic_net = float(intrinsic_df["cumulative_net_cashflow"].iloc[-1]) if not intrinsic_df.empty else intrinsic_gross
        else:
            intrinsic_net = intrinsic_gross

        for scenario_name, res in block.items():
            if scenario_name == "intrinsic":
                continue

            gross_vals = np.asarray(res.cashflows, dtype=float)

            if cfg.outputs.accounting_enabled:
                net_vals = build_mc_pathwise_final_net_cashflows(
                    cfg=cfg,
                    grid=grid,
                    result=res,
                    market_scenario=market_scenarios[scenario_name],
                )
            else:
                net_vals = gross_vals.copy()

            panels.append((
                contract_name,
                scenario_name,
                gross_vals,
                net_vals,
                intrinsic_gross,
                intrinsic_net,
            ))

            all_vals_raw.append(gross_vals)
            all_vals_raw.append(net_vals)
            all_vals_raw.append(np.array([intrinsic_gross], dtype=float))
            all_vals_raw.append(np.array([intrinsic_net], dtype=float))

    if not panels:
        return

    all_concat_raw = np.concatenate(all_vals_raw)
    scale, scale_label = choose_display_scale(all_concat_raw)
    all_concat = all_concat_raw / scale
    bins = np.linspace(float(np.min(all_concat)), float(np.max(all_concat)), 25)

    nrows = len(panels)
    fig, axes = plt.subplots(nrows, 2, figsize=(14, 4.0 * nrows), sharex=True, sharey=True)
    if nrows == 1:
        axes = np.array([axes])

    all_counts = []
    for _, _, gross_vals, net_vals, _, _ in panels:
        cg, _ = np.histogram(gross_vals / scale, bins=bins)
        cn, _ = np.histogram(net_vals / scale, bins=bins)
        all_counts.extend([cg, cn])

    y_max = max(float(np.max(c)) for c in all_counts) if all_counts else 1.0

    for row_ax, (contract_name, scenario_name, gross_vals, net_vals, intrinsic_gross, intrinsic_net) in zip(axes, panels):
        ax_gross, ax_net = row_ax

        ax_gross.hist(gross_vals / scale, bins=bins)
        ax_gross.axvline(intrinsic_gross / scale, linestyle="--", linewidth=2, label="Intrinsic gross")
        ax_gross.axvline(float(np.mean(gross_vals)) / scale, linewidth=2, label="Mean gross")
        ax_gross.set_ylim(0.0, y_max * 1.05)
        ax_gross.set_title(f"Gross distribution: {contract_name} / {scenario_name}")
        ax_gross.set_ylabel("Count")
        ax_gross.legend()
        ax_gross.grid(True, axis="both", alpha=0.3)

        ax_net.hist(net_vals / scale, bins=bins)
        ax_net.axvline(intrinsic_net / scale, linestyle="--", linewidth=2, label="Intrinsic net")
        ax_net.axvline(float(np.mean(net_vals)) / scale, linewidth=2, label="Mean net")
        ax_net.set_ylim(0.0, y_max * 1.05)
        ax_net.set_title(f"Net distribution: {contract_name} / {scenario_name}")
        ax_net.legend()
        ax_net.grid(True, axis="both", alpha=0.3)

    axes[-1, 0].set_xlabel(f"Gross value [{scale_label}]")
    axes[-1, 1].set_xlabel(f"Net value [{scale_label}]")

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / "value_histograms_gross_vs_net.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def summarize_accounting_results(accounting: dict[str, dict[str, pd.DataFrame]]) -> None:
    if not accounting:
        return

    print()
    print("Net accounting summary:")
    for contract_name, block in accounting.items():
        print(f"Contract: {contract_name}")
        for scenario_name, df in block.items():
            if df.empty:
                continue
            final_row = df.iloc[-1]
            print(
                f"  {scenario_name}: "
                f"net_cf={final_row['cumulative_net_cashflow']:,.2f}, "
                f"net_pnl={final_row['cumulative_net_realized_pnl']:,.2f}, "
                f"trade={final_row['cumulative_trade_cashflow']:,.2f}, "
                f"gross_pnl={final_row['cumulative_realized_fifo_pnl']:,.2f}, "
                f"financing={final_row['cumulative_financing_cost']:,.2f}, "
                f"tolling={final_row['cumulative_tolling_fee_cost']:,.2f}, "
                f"degradation={final_row['cumulative_degradation_cost']:,.2f}"
            )

def run_accounting_suite(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    market_scenarios: dict[str, MarketScenario],
    results: dict[str, dict[str, StorageValuationResult]],
) -> dict[str, dict[str, pd.DataFrame]]:
    outdir = _ensure_output_dir(cfg)
    accounting: dict[str, dict[str, pd.DataFrame]] = {}

    if not cfg.outputs.accounting_enabled:
        return accounting

    first_scenario = next(iter(market_scenarios.values()))

    for contract_name, block in results.items():
        accounting[contract_name] = {}
        grid = contract_grids[contract_name]

        intrinsic_df = build_intrinsic_accounting(
            cfg=cfg,
            grid=grid,
            result=block["intrinsic"],
            forward_curve=first_scenario.forward_curve,
        )
        accounting[contract_name]["intrinsic"] = intrinsic_df

        plot_fifo_valuation_chart(
            cfg,
            title=f"FIFO inventory valuation: {contract_name} / intrinsic",
            accounting_df=intrinsic_df,
            outname=outdir / f"fifo_valuation_{contract_name}_intrinsic.png",
            grid=grid,
        )
        plot_cumulative_cashflow_chart(
            cfg,
            title=f"Cumulative cashflow: {contract_name} / intrinsic",
            accounting_df=intrinsic_df,
            outname=outdir / f"cumulative_cashflow_{contract_name}_intrinsic.png",
            grid=grid,
        )

        for scenario_name, res in block.items():
            if scenario_name == "intrinsic":
                continue

            market_scenario = market_scenarios[scenario_name]

            df = build_mc_pathwise_accounting_for_result(
                cfg=cfg,
                grid=grid,
                result=res,
                market_scenario=market_scenario,
            )
            accounting[contract_name][scenario_name] = df

            plot_fifo_valuation_chart(
                cfg,
                title=f"FIFO inventory valuation: {contract_name} / {scenario_name}",
                accounting_df=df,
                outname=outdir / f"fifo_valuation_{contract_name}_{scenario_name}.png",
                grid=grid,
            )
            plot_cumulative_cashflow_chart(
                cfg,
                title=f"Cumulative cashflow: {contract_name} / {scenario_name}",
                accounting_df=df,
                outname=outdir / f"cumulative_cashflow_{contract_name}_{scenario_name}.png",
                grid=grid,
            )

    summarize_accounting_results(accounting)
    return accounting

def build_rolling_valuation_state(
    cfg: RunConfig,
    contract_name: str,
    scenario_name: str,
    realized_path_index: int,
    results: dict[str, dict[str, StorageValuationResult]],
    market_scenarios: dict[str, MarketScenario],
) -> RollingValuationState:
    rolling = cfg.rolling_valuation
    if rolling is None:
        raise ValueError("rolling valuation config missing")

    valuation_idx = find_valuation_index(cfg.timeline, rolling.valuation_date)

    res = results[contract_name][scenario_name]
    scenario = market_scenarios[scenario_name]

    spot_full = np.asarray(scenario.eval_spot_paths[realized_path_index], dtype=float)
    inv_full = np.asarray(res.inventory_paths[realized_path_index], dtype=float)
    ex_full = np.asarray(res.exercise_paths[realized_path_index], dtype=float)

    realized_spot_to_date = spot_full[:valuation_idx + 1]
    realized_inventory_to_date = inv_full[:valuation_idx + 1]
    realized_exercise_to_date = ex_full[:valuation_idx]

    realized_accounting_df = pd.DataFrame()

    if cfg.outputs.accounting_enabled and valuation_idx > 0:
        original_contract = cfg.contracts[contract_name]

        realized_schedule = {
            ts: v
            for ts, v in original_contract.min_fill_schedule.items()
            if ts <= rolling.valuation_date
        }

        realized_contract = ContractConfig(
            name=original_contract.name,
            asset_type=original_contract.asset_type,
            start=original_contract.start,
            end=rolling.valuation_date,
            start_inventory=original_contract.start_inventory,
            end_inventory=float(realized_inventory_to_date[-1]),
            min_inventory=original_contract.min_inventory,
            max_inventory=original_contract.max_inventory,
            inventory_grid_step=original_contract.inventory_grid_step,
            max_injection_rate=original_contract.max_injection_rate,
            max_withdrawal_rate=original_contract.max_withdrawal_rate,
            rate_unit=original_contract.rate_unit,
            inj_cost_pct=original_contract.inj_cost_pct,
            wd_cost_pct=original_contract.wd_cost_pct,
            inj_cost_fixed=original_contract.inj_cost_fixed,
            wd_cost_fixed=original_contract.wd_cost_fixed,
            interest_rate=original_contract.interest_rate,
            terminal_penalty_per_unit=0.0,
            min_fill_schedule=realized_schedule,
            charge_efficiency=original_contract.charge_efficiency,
            discharge_efficiency=original_contract.discharge_efficiency,
            degradation_model=original_contract.degradation_model,
            throughput_cost_per_mwh=original_contract.throughput_cost_per_mwh,
            power_stress_cost_per_mwh=original_contract.power_stress_cost_per_mwh,
            power_stress_exponent=original_contract.power_stress_exponent,
            soc_stress_cost_per_mwh=original_contract.soc_stress_cost_per_mwh,
            soc_stress_exponent=original_contract.soc_stress_exponent,
            calendar_high_soc_cost_per_mwh_per_hour=original_contract.calendar_high_soc_cost_per_mwh_per_hour,
            high_soc_threshold=original_contract.high_soc_threshold,
            gas_financing_enabled=original_contract.gas_financing_enabled,
            gas_financing_rate=original_contract.gas_financing_rate,
            tolling_fee_enabled=original_contract.tolling_fee_enabled,
            tolling_fee_mode=original_contract.tolling_fee_mode,
            tolling_fee_value=original_contract.tolling_fee_value,
        )

        realized_grid = build_contract_grid(contract_name, realized_contract, cfg.timeline)

        realized_accounting_df = build_path_accounting_diagnostics(
            cfg=cfg,
            grid=realized_grid,
            prices=realized_spot_to_date,
            inventory_path=realized_inventory_to_date,
            exercise_path=realized_exercise_to_date,
        )

    return RollingValuationState(
        valuation_date=rolling.valuation_date,
        valuation_index_full=valuation_idx,
        contract_name=contract_name,
        scenario_name=scenario_name,
        realized_path_index=realized_path_index,
        realized_spot_full=spot_full,
        realized_inventory_full=inv_full,
        realized_exercise_full=ex_full,
        realized_spot_to_date=realized_spot_to_date,
        realized_inventory_to_date=realized_inventory_to_date,
        realized_exercise_to_date=realized_exercise_to_date,
        current_spot=float(spot_full[valuation_idx]),
        current_inventory=float(inv_full[valuation_idx]),
        realized_accounting_df=realized_accounting_df,
    )

def build_residual_valuation_setup(
    cfg: RunConfig,
    state: RollingValuationState,
) -> ResidualValuationSetup:
    rolling = cfg.rolling_valuation
    if rolling is None:
        raise ValueError("rolling valuation config missing")

    residual_timeline = build_residual_timeline(cfg.timeline, state.valuation_date)

    residual_contract = build_residual_contract_config(
        contract=cfg.contracts[state.contract_name],
        valuation_date=state.valuation_date,
        current_inventory=state.current_inventory,
    )
    residual_grid = build_contract_grid(state.contract_name, residual_contract, residual_timeline)

    base_mean_curve_full = build_forward_curve(cfg.timeline, cfg.market)
    cond_curve = conditional_forward_curve_from_realized_spot(
        full_timeline=cfg.timeline,
        market_cfg=cfg.market,
        base_mean_curve=base_mean_curve_full,
        valuation_idx=state.valuation_index_full,
        current_spot=state.current_spot,
    )

    residual_mc = MonteCarloConfig(
        n_train_paths=rolling.future_n_train_paths,
        n_eval_paths=rolling.future_n_eval_paths,
        rng=cfg.monte_carlo.rng,
        antithetic=cfg.monte_carlo.antithetic,
        seed_train=cfg.monte_carlo.seed_train,
        seed_eval=cfg.monte_carlo.seed_eval,
    )

    return ResidualValuationSetup(
        residual_timeline=residual_timeline,
        residual_market=cfg.market,
        residual_mc=residual_mc,
        residual_contract=residual_contract,
        residual_contract_grid=residual_grid,
        conditional_forward_curve=np.asarray(cond_curve, dtype=float),
    )

def build_residual_market_scenario(
    name: str,
    setup: ResidualValuationSetup,
) -> MarketScenario:
    train_paths = simulate_spot_paths(
        forward_curve=setup.conditional_forward_curve,
        timeline=setup.residual_timeline,
        market_cfg=setup.residual_market,
        n_paths=setup.residual_mc.n_train_paths,
        rng_name=setup.residual_mc.rng,
        seed=setup.residual_mc.seed_train,
        antithetic=setup.residual_mc.antithetic,
    )

    eval_paths = simulate_spot_paths(
        forward_curve=setup.conditional_forward_curve,
        timeline=setup.residual_timeline,
        market_cfg=setup.residual_market,
        n_paths=setup.residual_mc.n_eval_paths,
        rng_name=setup.residual_mc.rng,
        seed=setup.residual_mc.seed_eval,
        antithetic=setup.residual_mc.antithetic,
    )

    return MarketScenario(
        name=name,
        timeline=setup.residual_timeline,
        market_config=setup.residual_market,
        monte_carlo_config=setup.residual_mc,
        forward_curve=setup.conditional_forward_curve,
        train_spot_paths=train_paths,
        eval_spot_paths=eval_paths,
    )

def _stitch_full_length_series(full_length: int, start_idx: int, values: Array) -> Array:
    out = np.full(full_length, np.nan, dtype=float)
    values_arr = np.asarray(values, dtype=float)
    out[start_idx:start_idx + len(values_arr)] = values_arr
    return out

def _stitch_sample_paths(full_length: int, start_idx: int, sample_paths: Array) -> Array:
    arr = np.asarray(sample_paths, dtype=float)
    out = np.full((arr.shape[0], full_length), np.nan, dtype=float)
    out[:, start_idx:start_idx + arr.shape[1]] = arr
    return out

def stitch_price_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_market_scenario: MarketScenario,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes)
    val_idx = state.valuation_index_full

    base_mean_full = build_forward_curve(cfg.timeline, cfg.market)
    future_avg = np.mean(residual_market_scenario.eval_spot_paths, axis=0)

    return pd.DataFrame({
        "time": full_dates,
        "realized_spot": _stitch_full_length_series(len(full_dates), 0, state.realized_spot_to_date),
        "conditional_forward": _stitch_full_length_series(len(full_dates), val_idx, setup.conditional_forward_curve),
        "future_avg_spot": _stitch_full_length_series(len(full_dates), val_idx, future_avg),
        "long_term_mean": base_mean_full,
    })

def stitch_price_sample_paths(
    cfg: RunConfig,
    state: RollingValuationState,
    residual_market_scenario: MarketScenario,
) -> Array:
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.show_future_sample_paths:
        return np.empty((0, len(cfg.timeline.inventory_datetimes)), dtype=float)

    n = min(rolling.future_sample_count, residual_market_scenario.eval_spot_paths.shape[0])
    future_samples = residual_market_scenario.eval_spot_paths[:n]
    return _stitch_sample_paths(
        full_length=len(cfg.timeline.inventory_datetimes),
        start_idx=state.valuation_index_full,
        sample_paths=future_samples,
    )

def stitch_inventory_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_extrinsic: StorageValuationResult,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes)
    val_idx = state.valuation_index_full

    env = envelope_components(setup.residual_contract_grid)
    proj_inv = average_inventory_path_for_result(residual_extrinsic)

    return pd.DataFrame({
        "time": full_dates,
        "realized_inventory": _stitch_full_length_series(len(full_dates), 0, state.realized_inventory_to_date),
        "projected_inventory": _stitch_full_length_series(len(full_dates), val_idx, proj_inv),
        "future_lower_from_start": _stitch_full_length_series(len(full_dates), val_idx, env["lower_from_start"]),
        "future_upper_from_start": _stitch_full_length_series(len(full_dates), val_idx, env["upper_from_start"]),
        "future_lower_to_end": _stitch_full_length_series(len(full_dates), val_idx, env["lower_to_end"]),
        "future_upper_to_end": _stitch_full_length_series(len(full_dates), val_idx, env["upper_to_end"]),
        "future_lower": _stitch_full_length_series(len(full_dates), val_idx, env["lower"]),
        "future_upper": _stitch_full_length_series(len(full_dates), val_idx, env["upper"]),
    })

def stitch_delta_series(
    cfg: RunConfig,
    state: RollingValuationState,
    residual_extrinsic: StorageValuationResult,
) -> pd.DataFrame:
    full_step_dates = pd.to_datetime(cfg.timeline.inventory_datetimes[:-1])
    val_idx = state.valuation_index_full

    realized = np.full(len(full_step_dates), np.nan, dtype=float)
    projected = np.full(len(full_step_dates), np.nan, dtype=float)

    if val_idx > 0:
        realized[:val_idx] = state.realized_exercise_to_date

    proj = average_exercise_path_for_result(residual_extrinsic)
    projected[val_idx:val_idx + len(proj)] = proj

    return pd.DataFrame({
        "time": full_step_dates,
        "realized_delta": realized,
        "projected_delta": projected,
    })

def stitch_cashflow_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_extrinsic: StorageValuationResult,
    residual_market_scenario: MarketScenario,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes[:-1])
    val_idx = state.valuation_index_full
    n_full = len(full_dates)

    cols = [
        "cumulative_injection_cashflow",
        "cumulative_withdrawal_cashflow",
        "cumulative_trade_cashflow",
        "cumulative_realized_fifo_pnl",
        "cumulative_financing_cashflow",
        "cumulative_tolling_cashflow",
        "cumulative_degradation_cashflow",
        "cumulative_net_realized_pnl",
        "cumulative_net_cashflow",
    ]

    data: dict[str, Any] = {"time": full_dates}

    for col in cols:
        data[f"realized_{col}"] = np.full(n_full, np.nan, dtype=float)
        data[f"projected_{col}"] = np.full(n_full, np.nan, dtype=float)

    if cfg.outputs.accounting_enabled and not state.realized_accounting_df.empty:
        realized_len = len(state.realized_accounting_df)
        for col in cols:
            data[f"realized_{col}"][:realized_len] = state.realized_accounting_df[col].to_numpy(dtype=float)

    if cfg.outputs.accounting_enabled:
        opening_state = build_accounting_state_from_df(state.realized_accounting_df)
        residual_df = build_mc_pathwise_accounting_for_result(
            cfg=cfg,
            grid=setup.residual_contract_grid,
            result=residual_extrinsic,
            market_scenario=residual_market_scenario,
            opening_state=opening_state,
        )

        if not residual_df.empty:
            for col in cols:
                fut = residual_df[col].to_numpy(dtype=float)
                data[f"projected_{col}"][val_idx:val_idx + len(fut)] = fut

    return pd.DataFrame(data)

def run_single_date_rolling_valuation(
    cfg: RunConfig,
    contract_name: str,
    results: dict[str, dict[str, StorageValuationResult]],
    market_scenarios: dict[str, MarketScenario],
) -> RollingValuationResult:
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.enabled:
        raise ValueError("rolling valuation not enabled")

    state = build_rolling_valuation_state(
        cfg=cfg,
        contract_name=contract_name,
        scenario_name=rolling.scenario_name,
        realized_path_index=rolling.realized_path_index,
        results=results,
        market_scenarios=market_scenarios,
    )

    setup = build_residual_valuation_setup(cfg, state)
    residual_market_scenario = build_residual_market_scenario(
        name=f"{contract_name}/rolling_future",
        setup=setup,
    )

    engine = StorageValuationEngine(setup.residual_contract_grid, basis_fn=power_basis(3))
    residual_intrinsic = engine.intrinsic_value(
        setup.conditional_forward_curve,
        progress=ProgressTracker(False),
    )
    residual_extrinsic = engine.extrinsic_value(
        residual_market_scenario,
        progress=ProgressTracker(False),
    )

    stitched_price_df = stitch_price_series(cfg, state, setup, residual_market_scenario)
    stitched_inventory_df = stitch_inventory_series(cfg, state, setup, residual_extrinsic)
    stitched_delta_df = stitch_delta_series(cfg, state, residual_extrinsic)
    stitched_cashflow_df = stitch_cashflow_series(
        cfg,
        state,
        setup,
        residual_extrinsic,
        residual_market_scenario,
    )

    return RollingValuationResult(
        state=state,
        setup=setup,
        residual_intrinsic=residual_intrinsic,
        residual_extrinsic=residual_extrinsic,
        residual_market_scenario=residual_market_scenario,
        stitched_price_df=stitched_price_df,
        stitched_inventory_df=stitched_inventory_df,
        stitched_delta_df=stitched_delta_df,
        stitched_cashflow_df=stitched_cashflow_df,
    )

def run_rolling_extension(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    market_scenarios: dict[str, MarketScenario],
    results: dict[str, dict[str, StorageValuationResult]],
) -> dict[str, RollingValuationResult]:
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.enabled:
        return {}

    out: dict[str, RollingValuationResult] = {}
    for contract_name in cfg.execution.compare_contracts:
        out[contract_name] = run_single_date_rolling_valuation(
            cfg=cfg,
            contract_name=contract_name,
            results=results,
            market_scenarios=market_scenarios,
        )
    return out

def _monthly_bucket_from_step_series(
    step_times: pd.DatetimeIndex,
    values: Array,
    day_start_hour: int,
) -> tuple[list[str], Array]:
    vals = np.asarray(values, dtype=float)
    shifted = step_times - pd.to_timedelta(day_start_hour, unit="h")

    month_map: dict[tuple[int, int], int] = {}
    labels: list[str] = []
    bucket_vals: list[float] = []

    for ts, v in zip(shifted, vals):
        if not np.isfinite(v):
            continue
        key = (ts.year, ts.month)
        if key not in month_map:
            month_map[key] = len(bucket_vals)
            labels.append(ts.strftime("%b %Y"))
            bucket_vals.append(0.0)
        bucket_vals[month_map[key]] += float(v)

    return labels, np.asarray(bucket_vals, dtype=float)

def plot_rolling_price_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.stitched_price_df
    x = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    samples = stitch_price_sample_paths(cfg, rolling_result.state, rolling_result.residual_market_scenario)

    vals = []
    for c in ["realized_spot", "conditional_forward", "future_avg_spot", "long_term_mean"]:
        arr = df[c].to_numpy(dtype=float)
        vals.append(arr[np.isfinite(arr)])
    if samples.size > 0:
        vals.append(samples[np.isfinite(samples)])
    scale, scale_label = choose_display_scale(np.concatenate(vals))

    fig, ax = plt.subplots(figsize=(13, 5))

    if samples.size > 0:
        for i in range(samples.shape[0]):
            ax.plot(x, samples[i] / scale, linewidth=0.8, alpha=0.18)

    ax.plot(x, df["long_term_mean"].to_numpy(dtype=float) / scale, linewidth=1.8, linestyle=":", label="Long-term mean")
    ax.plot(x, df["realized_spot"].to_numpy(dtype=float) / scale, linewidth=2.2, label="Realized spot")
    ax.plot(x, df["future_avg_spot"].to_numpy(dtype=float) / scale, linewidth=2.0, linestyle="-", label="Future average spot")
    ax.plot(x, df["conditional_forward"].to_numpy(dtype=float) / scale, linewidth=2.0, linestyle="--", label="Conditional forward")

    if cfg.rolling_valuation is not None:
        ax.axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", label="Valuation date")

    style = "datetime"
    if len(x) >= 2:
        step = x[1] - x[0]
        horizon = x[-1] - x[0]
        if step > pd.Timedelta(hours=1):
            style = "date" if horizon <= pd.Timedelta(days=45) else "month"
    _apply_time_axis_format(ax, x, style)

    ax.set_title(f"Rolling price view: {rolling_result.state.contract_name}")
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Price [{scale_label}]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_price_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_rolling_inventory_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.stitched_inventory_df
    x = pd.DatetimeIndex(pd.to_datetime(df["time"]))

    vals = []
    for c in [
        "realized_inventory",
        "projected_inventory",
        "future_lower",
        "future_upper",
    ]:
        arr = df[c].to_numpy(dtype=float)
        vals.append(arr[np.isfinite(arr)])
    scale, scale_label = choose_display_scale(np.concatenate(vals))

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.fill_between(
        x,
        df["future_lower"].to_numpy(dtype=float) / scale,
        df["future_upper"].to_numpy(dtype=float) / scale,
        alpha=0.20,
        label="Future feasible envelope",
    )
    ax.plot(x, df["future_lower_from_start"].to_numpy(dtype=float) / scale, linewidth=1.2, linestyle="--", label="Future lower from start")
    ax.plot(x, df["future_upper_from_start"].to_numpy(dtype=float) / scale, linewidth=1.2, linestyle="--", label="Future upper from start")
    ax.plot(x, df["future_lower_to_end"].to_numpy(dtype=float) / scale, linewidth=1.2, linestyle=":", label="Future lower to end")
    ax.plot(x, df["future_upper_to_end"].to_numpy(dtype=float) / scale, linewidth=1.2, linestyle=":", label="Future upper to end")
    ax.plot(x, df["future_lower"].to_numpy(dtype=float) / scale, linewidth=1.5, linestyle="--", label="Future lower envelope")
    ax.plot(x, df["future_upper"].to_numpy(dtype=float) / scale, linewidth=1.5, linestyle="-", label="Future upper envelope")
    ax.plot(x, df["realized_inventory"].to_numpy(dtype=float) / scale, linewidth=2.2, label="Realized inventory")
    ax.plot(x, df["projected_inventory"].to_numpy(dtype=float) / scale, linewidth=2.0, linestyle="-", label="Projected inventory")

    if cfg.rolling_valuation is not None:
        ax.axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", label="Valuation date")

    _apply_time_axis_format(ax, x, _time_axis_style(rolling_result.setup.residual_contract_grid))

    ax.set_title(f"Rolling inventory view: {rolling_result.state.contract_name}")
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Inventory [{scale_label}]")
    ax.legend(ncol=2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_inventory_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_rolling_delta_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.stitched_delta_df
    contract = cfg.contracts[rolling_result.state.contract_name]

    if contract.asset_type == "bess":
        x = pd.DatetimeIndex(pd.to_datetime(df["time"]))
        realized = df["realized_delta"].to_numpy(dtype=float)
        projected = df["projected_delta"].to_numpy(dtype=float)

        vals = []
        for arr in [realized, projected]:
            vals.append(arr[np.isfinite(arr)])
        scale, scale_label = choose_display_scale(np.concatenate(vals))

        fig, ax = plt.subplots(figsize=(13, 5))
        ax.bar(x, realized / scale, width=0.55, label="Realized delta")
        ax.plot(x, projected / scale, linewidth=2.0, linestyle="--", label="Projected delta")

        if cfg.rolling_valuation is not None:
            ax.axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", label="Valuation date")

        _apply_time_axis_format(ax, x, "datetime")
        ax.set_title(f"Rolling delta view: {rolling_result.state.contract_name}")
        ax.set_xlabel("Time")
        ax.set_ylabel(f"Delta [{scale_label}]")
        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        if cfg.outputs.save_charts:
            fig.savefig(outdir / f"rolling_delta_{rolling_result.state.contract_name}.png", bbox_inches="tight")
        if cfg.outputs.show_charts:
            plt.show()
        plt.close(fig)
        return

    step_times = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    realized = df["realized_delta"].to_numpy(dtype=float)
    projected = df["projected_delta"].to_numpy(dtype=float)

    labels_r, realized_b = _monthly_bucket_from_step_series(step_times, realized, cfg.timeline.day_start_hour)
    labels_p, projected_b = _monthly_bucket_from_step_series(step_times, projected, cfg.timeline.day_start_hour)

    all_labels = []
    seen = set()
    for lab in labels_r + labels_p:
        if lab not in seen:
            seen.add(lab)
            all_labels.append(lab)

    realized_map = {lab: 0.0 for lab in all_labels}
    projected_map = {lab: 0.0 for lab in all_labels}

    for lab, val in zip(labels_r, realized_b):
        realized_map[lab] = float(val)
    for lab, val in zip(labels_p, projected_b):
        projected_map[lab] = float(val)

    realized_full = np.array([realized_map[lab] for lab in all_labels], dtype=float)
    projected_full = np.array([projected_map[lab] for lab in all_labels], dtype=float)

    scale, scale_label = choose_display_scale(np.concatenate([realized_full, projected_full]))

    x = np.arange(len(all_labels), dtype=float)
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x - width / 2, realized_full / scale, width=width, label="Realized delta")
    ax.bar(x + width / 2, projected_full / scale, width=width, label="Projected delta")
    ax.axhline(0.0, color="black", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(all_labels, rotation=45, ha="right")
    ax.set_title(f"Rolling delta view: {rolling_result.state.contract_name}")
    ax.set_xlabel("Month")
    ax.set_ylabel(f"Delta [{scale_label}]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_delta_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_rolling_cashflow_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    if not cfg.outputs.accounting_enabled:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.stitched_cashflow_df
    x = pd.DatetimeIndex(pd.to_datetime(df["time"]))

    # one color per metric, solid=realized, dashed=projected
    metric_specs = [
        ("injection", "cumulative_injection_cashflow"),
        ("withdrawal", "cumulative_withdrawal_cashflow"),
        ("trade", "cumulative_trade_cashflow"),
        ("gross realized PnL", "cumulative_realized_fifo_pnl"),
        ("financing", "cumulative_financing_cashflow"),
        ("tolling", "cumulative_tolling_cashflow"),
        ("degradation", "cumulative_degradation_cashflow"),
        ("net realized PnL", "cumulative_net_realized_pnl"),
        ("net cashflow", "cumulative_net_cashflow"),
    ]

    vals = []
    for _, col in metric_specs:
        for prefix in ["realized", "projected"]:
            arr = df[f"{prefix}_{col}"].to_numpy(dtype=float)
            vals.append(arr[np.isfinite(arr)])
    non_empty = [v for v in vals if len(v) > 0]
    if len(non_empty) == 0:
        return

    scale, scale_label = choose_display_scale(np.concatenate(non_empty))

    fig, ax = plt.subplots(figsize=(13, 5))

    # matplotlib default color cycle reused by plotting realized first, projected second
    for label, col in metric_specs:
        realized_arr = df[f"realized_{col}"].to_numpy(dtype=float) / scale
        projected_arr = df[f"projected_{col}"].to_numpy(dtype=float) / scale

        line_realized, = ax.plot(x, realized_arr, linewidth=2.2 if "net" in label else 2.0, label=f"Realized cumulative {label}")
        ax.plot(
            x,
            projected_arr,
            linewidth=2.2 if "net" in label else 2.0,
            linestyle="--",
            color=line_realized.get_color(),
            label=f"Projected cumulative {label}",
        )

    if cfg.rolling_valuation is not None:
        ax.axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", label="Valuation date")

    _apply_time_axis_format(ax, x, _time_axis_style(rolling_result.setup.residual_contract_grid))

    ax.set_title(f"Rolling cashflow view: {rolling_result.state.contract_name}")
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Cashflow / PnL [{scale_label}]")
    ax.legend(ncol=2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_cashflow_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_all_rolling_results(cfg: RunConfig, rolling_results: dict[str, RollingValuationResult]) -> None:
    if not rolling_results:
        return

    for _, rr in rolling_results.items():
        plot_rolling_price_chart(cfg, rr)
        plot_rolling_inventory_chart(cfg, rr)
        plot_rolling_delta_chart(cfg, rr)
        plot_rolling_cashflow_chart(cfg, rr)

def build_parameter_sensitivities(user_run_config: dict, base_cfg: RunConfig) -> dict[str, pd.DataFrame]:
    if not base_cfg.outputs.parameter_sensitivities:
        return {}

    grids = base_cfg.execution.sensitivity_grids
    if grids is None or len(grids) == 0:
        return {}

    tracker = ProgressTracker(enabled=base_cfg.outputs.progress)
    contract_names = base_cfg.execution.compare_contracts
    results_by_param: dict[str, list[dict]] = {}

    for param_name, values in grids.items():
        tracker.stage(f"Sensitivity analysis: {param_name}")
        param_records: list[dict] = []

        for val in tracker.iterator(values, desc=f"Sensitivity {param_name}", total=len(values)):
            cfg_dict = copy.deepcopy(user_run_config)

            cfg_dict["outputs"].update({
                "inventory_charts": False,
                "delta_charts": False,
                "histograms": False,
                "value_comparison": False,
                "crosscheck_tables": False,
                "spot_path_charts": False,
                "parameter_sensitivities": False,
                "show_charts": False,
                "save_charts": False,
                "fifo_valuation_charts": False,
                "cumulative_cashflow_charts": False,
            })

            if param_name not in cfg_dict["market"]:
                raise ValueError(f"Sensitivity parameter '{param_name}' not found in market config")

            cfg_dict["market"][param_name] = float(val)

            sens_cfg = normalize_run_config(cfg_dict)
            sens_market = build_market_scenarios_from_config(sens_cfg, progress=ProgressTracker(False))
            sens_grids = build_contract_grids_from_config(sens_cfg, progress=ProgressTracker(False))
            sens_results = value_contracts_across_scenarios(
                cfg=sens_cfg,
                contract_grids=sens_grids,
                market_scenarios=sens_market,
                basis_order=3,
                progress=ProgressTracker(False),
            )

            for contract in contract_names:
                for scenario, r in sens_results[contract].items():
                    param_records.append({
                        "parameter": param_name,
                        "parameter_value": float(val),
                        "contract": contract,
                        "scenario": scenario,
                        "value": float(r.value),
                    })

        results_by_param[param_name] = param_records

    return {k: pd.DataFrame(v) for k, v in results_by_param.items()}

def print_parameter_sensitivities(sensitivity_results: dict[str, pd.DataFrame]) -> None:
    for param_name, df in sensitivity_results.items():
        print()
        print(f"Sensitivity results: {param_name}")
        out = df.copy()
        out["value"] = out["value"].round(4)
        print(out.to_string(index=False))

def plot_parameter_sensitivities(cfg: RunConfig, sensitivity_results: dict[str, pd.DataFrame]) -> None:
    if not cfg.outputs.parameter_sensitivities:
        return

    if not sensitivity_results:
        print("No sensitivity results found.")
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    params = list(sensitivity_results.keys())
    all_vals = np.concatenate([df["value"].to_numpy(dtype=float) for df in sensitivity_results.values()])
    scale, scale_label = choose_display_scale(all_vals)

    fig, axes = plt.subplots(len(params), 1, figsize=(11, 4 * len(params)))
    if len(params) == 1:
        axes = [axes]

    for ax, param_name in zip(axes, params):
        df = sensitivity_results[param_name].copy()
        df["value_scaled"] = df["value"] / scale

        for (contract, scenario), sub in df.groupby(["contract", "scenario"]):
            sub = sub.sort_values("parameter_value")
            ax.plot(
                sub["parameter_value"],
                sub["value_scaled"],
                marker="o",
                linewidth=2,
                label=f"{contract} / {scenario}",
            )

        ax.set_title(f"Sensitivity: {param_name}")
        ax.set_xlabel(param_name)
        ax.set_ylabel(f"Gross value [{scale_label}]")
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / "parameter_sensitivities.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def run_asset_study(user_run_config: dict) -> dict[str, object]:
    t0 = time.time()

    cfg = normalize_run_config(user_run_config)
    tracker = ProgressTracker(enabled=cfg.outputs.progress)

    tracker.stage("[1/8] Building market scenarios")
    market_scenarios = build_market_scenarios_from_config(cfg, progress=tracker)

    tracker.stage("[2/8] Building contract grids")
    contract_grids = build_contract_grids_from_config(cfg, progress=tracker)

    tracker.stage("[3/8] Valuing contracts")
    results = value_contracts_across_scenarios(
        cfg=cfg,
        contract_grids=contract_grids,
        market_scenarios=market_scenarios,
        basis_order=3,
        progress=tracker,
    )

    tracker.stage("[4/8] Producing diagnostics and tables")
    print_crosscheck_tables(cfg, contract_grids, results)
    summarize_valuation_results(results)

    tracker.stage("[5/8] Producing static charts")
    plot_market_scenarios(cfg, market_scenarios)
    plot_value_comparison(cfg, results)
    plot_inventory_comparison(cfg, contract_grids, results)
    plot_delta_comparison(cfg, contract_grids, results)
    plot_histograms(cfg, contract_grids, market_scenarios, results)

    tracker.stage("[6/8] Running accounting suite")
    accounting = run_accounting_suite(cfg, contract_grids, market_scenarios, results)

    tracker.stage("[7/8] Running rolling valuation extension")
    rolling_results = run_rolling_extension(
        cfg=cfg,
        contract_grids=contract_grids,
        market_scenarios=market_scenarios,
        results=results,
    )
    plot_all_rolling_results(cfg, rolling_results)

    tracker.stage("[8/8] Parameter sensitivities")
    sensitivity_results = build_parameter_sensitivities(user_run_config, cfg)
    print_parameter_sensitivities(sensitivity_results)
    plot_parameter_sensitivities(cfg, sensitivity_results)

    elapsed = time.time() - t0
    tracker.stage(f"Finished in {elapsed:.2f} seconds")

    return {
        "config": cfg,
        "market_scenarios": market_scenarios,
        "contract_grids": contract_grids,
        "results": results,
        "accounting": accounting,
        "rolling_results": rolling_results,
        "sensitivity_results": sensitivity_results,
        "elapsed_seconds": elapsed,
    }

import matplotlib.dates as mdates

def average_inventory_path_for_result(result: StorageValuationResult) -> Array:
    arr = np.asarray(result.inventory_paths, dtype=float)
    if arr.ndim == 1:
        return arr
    return np.mean(arr, axis=0)

def average_exercise_path_for_result(result: StorageValuationResult) -> Array:
    arr = np.asarray(result.exercise_paths, dtype=float)
    if arr.ndim == 1:
        return arr
    return np.mean(arr, axis=0)

def average_spot_path_for_scenario(scenario: MarketScenario) -> Array:
    arr = np.asarray(scenario.eval_spot_paths, dtype=float)
    if arr.ndim == 1:
        return arr
    return np.mean(arr, axis=0)

def interval_delta_profile_from_inventory_path(inventory_path: Array) -> dict[str, Array]:
    inv = np.asarray(inventory_path, dtype=float).reshape(-1)
    changes = np.diff(inv)

    injection = np.where(changes > 0.0, changes, 0.0)
    withdrawal = np.where(changes < 0.0, changes, 0.0)
    net = changes.copy()

    return {
        "injection": injection,
        "withdrawal": withdrawal,
        "net": net,
    }

def _time_axis_style(grid: ContractGrid) -> str:
    dates = pd.to_datetime(grid.active_step_datetimes())
    if len(dates) < 2:
        return "datetime"

    step = dates[1] - dates[0]
    horizon = dates[-1] - dates[0]

    if step <= pd.Timedelta(hours=1):
        return "datetime"
    if step <= pd.Timedelta(days=1):
        if horizon <= pd.Timedelta(days=45):
            return "date"
        return "month"
    return "month"

def _apply_time_axis_format(ax, datetimes: Array | pd.DatetimeIndex | list[pd.Timestamp], style: str) -> None:
    x = pd.DatetimeIndex(pd.to_datetime(datetimes))

    if style == "datetime":
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=12))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d %H:%M"))
        ax.tick_params(axis="x", rotation=45)
        return

    if style == "date":
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=12))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        ax.tick_params(axis="x", rotation=45)
        return

    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(axis="x", rotation=45)

def _bess_step_tick_positions_and_labels(grid: ContractGrid, max_labels: int = 16) -> tuple[Array, list[str]]:
    dt = pd.to_datetime(grid.active_step_datetimes())
    labels = [ts.strftime("%Y-%m-%d %H:%M") for ts in dt]
    step = max(1, len(labels) // max_labels)
    idx = np.arange(0, len(labels), step)
    return idx, [labels[i] for i in idx]

def _contract_month_index_for_grid(grid: ContractGrid) -> Array:
    dates = pd.to_datetime(grid.active_step_datetimes())
    shifted = dates - pd.to_timedelta(grid.timeline.day_start_hour, unit="h")

    month_map: dict[tuple[int, int], int] = {}
    idx = np.empty(len(shifted), dtype=int)
    counter = 0

    for i, ts in enumerate(shifted):
        key = (ts.year, ts.month)
        if key not in month_map:
            month_map[key] = counter
            counter += 1
        idx[i] = month_map[key]

    return idx

def _contract_month_labels_for_grid(grid: ContractGrid) -> list[str]:
    dates = pd.to_datetime(grid.active_step_datetimes())
    shifted = dates - pd.to_timedelta(grid.timeline.day_start_hour, unit="h")

    labels: list[str] = []
    seen: set[tuple[int, int]] = set()

    for ts in shifted:
        key = (ts.year, ts.month)
        if key not in seen:
            seen.add(key)
            labels.append(ts.strftime("%b %Y"))

    return labels

def bucketed_delta_profile_from_inventory_path(inventory_path: Array, grid: ContractGrid) -> dict[str, Array]:
    if grid.contract.asset_type == "bess":
        return interval_delta_profile_from_inventory_path(inventory_path)

    inv = np.asarray(inventory_path, dtype=float).reshape(-1)
    if inv.shape[0] != grid.n_steps + 1:
        raise ValueError("inventory_path length mismatch")

    changes = np.diff(inv)
    month_idx = _contract_month_index_for_grid(grid)
    n_months = int(month_idx.max()) + 1

    injection = np.zeros(n_months, dtype=float)
    withdrawal = np.zeros(n_months, dtype=float)
    net = np.zeros(n_months, dtype=float)

    for m in range(n_months):
        sel = month_idx == m
        month_changes = changes[sel]
        injection[m] = float(np.sum(month_changes[month_changes > 0.0]))
        withdrawal[m] = float(np.sum(month_changes[month_changes < 0.0]))
        net[m] = float(np.sum(month_changes))

    return {
        "injection": injection,
        "withdrawal": withdrawal,
        "net": net,
    }

def build_delta_crosscheck_table(name: str, result: StorageValuationResult, grid: ContractGrid) -> pd.DataFrame:
    avg_inv = average_inventory_path_for_result(result)
    prof = bucketed_delta_profile_from_inventory_path(avg_inv, grid)

    if grid.contract.asset_type == "bess":
        dt = pd.to_datetime(grid.active_step_datetimes())
        return pd.DataFrame({
            "scenario": name,
            "time": [ts.strftime("%Y-%m-%d %H:%M") for ts in dt],
            "gross_injection": prof["injection"],
            "gross_withdrawal": prof["withdrawal"],
            "net_delta": prof["net"],
        })

    labels = _contract_month_labels_for_grid(grid)
    month_idx = _contract_month_index_for_grid(grid)
    n_months = len(labels)

    periods_per_month = np.zeros(n_months, dtype=int)
    max_inj = np.zeros(n_months, dtype=float)
    max_wd = np.zeros(n_months, dtype=float)

    avg_inv_arr = np.asarray(avg_inv, dtype=float)
    opening = np.zeros(n_months, dtype=float)
    closing = np.zeros(n_months, dtype=float)

    for m in range(n_months):
        sel = month_idx == m
        step_ids = grid.active_step_indices[sel]
        periods_per_month[m] = int(np.sum(sel))
        max_inj[m] = float(np.sum(grid.step_injection_caps[step_ids]))
        max_wd[m] = -float(np.sum(grid.step_withdrawal_caps[step_ids]))

        day_idx = np.where(sel)[0]
        start_i = int(day_idx[0])
        end_i = int(day_idx[-1] + 1)
        opening[m] = avg_inv_arr[start_i]
        closing[m] = avg_inv_arr[end_i]

    return pd.DataFrame({
        "scenario": name,
        "month": labels,
        "periods": periods_per_month,
        "opening_inventory": opening,
        "closing_inventory": closing,
        "gross_injection": prof["injection"],
        "gross_withdrawal": prof["withdrawal"],
        "net_delta": prof["net"],
        "closing_minus_opening": closing - opening,
        "reconciliation_error": prof["net"] - (closing - opening),
        "max_possible_injection": max_inj,
        "max_possible_withdrawal": max_wd,
    })

def print_crosscheck_tables(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    results: dict[str, dict[str, StorageValuationResult]],
) -> None:
    if not cfg.outputs.crosscheck_tables:
        return

    for contract_name, block in results.items():
        grid = contract_grids[contract_name]
        for scenario_name, res in block.items():
            df = build_delta_crosscheck_table(
                name=f"{contract_name}/{scenario_name}",
                result=res,
                grid=grid,
            )
            print()
            print(f"{contract_name}/{scenario_name}")
            print(df.round(4).to_string(index=False))

def plot_market_scenarios(cfg: RunConfig, market_scenarios: dict[str, MarketScenario]) -> None:
    if not cfg.outputs.spot_path_charts:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    for scenario_name, scenario in market_scenarios.items():
        x = pd.DatetimeIndex(pd.to_datetime(scenario.timeline.inventory_datetimes))
        fwd = scenario.forward_curve
        spot = scenario.eval_spot_paths
        avg_spot = average_spot_path_for_scenario(scenario)

        scale, scale_label = choose_display_scale(np.concatenate([fwd, avg_spot]))

        fig, ax = plt.subplots(figsize=(12, 5))
        n_show = min(20, spot.shape[0])

        for i in range(n_show):
            ax.plot(x, spot[i] / scale, linewidth=0.8, alpha=0.20)

        ax.plot(x, avg_spot / scale, linewidth=2.0, label="Average simulated spot")
        ax.plot(x, fwd / scale, linestyle="--", linewidth=2.0, label="Forward curve")

        style = "datetime"
        if len(x) >= 2:
            step = x[1] - x[0]
            horizon = x[-1] - x[0]
            if step > pd.Timedelta(hours=1):
                style = "date" if horizon <= pd.Timedelta(days=45) else "month"

        _apply_time_axis_format(ax, x, style)

        ax.set_title(f"Simulated spot paths vs forward curve ({scenario_name})")
        ax.set_xlabel("Time")
        ax.set_ylabel(f"Price [{scale_label}]")
        ax.legend()

        fig.tight_layout()
        if cfg.outputs.save_charts:
            fig.savefig(outdir / f"market_scenario_{scenario_name}.png", bbox_inches="tight")
        if cfg.outputs.show_charts:
            plt.show()
        plt.close(fig)

def plot_value_comparison(cfg: RunConfig, results: dict[str, dict[str, StorageValuationResult]]) -> None:
    if not cfg.outputs.value_comparison:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    contract_names = list(results.keys())
    scenario_names = list(next(iter(results.values())).keys())

    raw_vals = []
    for contract_name in contract_names:
        for sc in scenario_names:
            raw_vals.append(results[contract_name][sc].value)

    scale, scale_label = choose_display_scale(np.array(raw_vals, dtype=float))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(scenario_names), dtype=float)
    width = 0.8 / max(1, len(contract_names))

    for j, contract_name in enumerate(contract_names):
        vals = np.array([results[contract_name][sc].value for sc in scenario_names], dtype=float) / scale
        xpos = x - 0.4 + width / 2 + j * width
        ax.bar(xpos, vals, width=width, label=contract_name)

    ax.set_xticks(x)
    ax.set_xticklabels(scenario_names)
    ax.set_ylabel(f"Value [{scale_label}]")
    ax.set_title("Gross contract value comparison")
    ax.legend()

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / "value_comparison.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_inventory_comparison(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    results: dict[str, dict[str, StorageValuationResult]],
) -> None:
    if not cfg.outputs.inventory_charts:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)
    scenario_keys = list(next(iter(results.values())).keys())

    for scenario_key in scenario_keys:
        fig, axes = plt.subplots(len(results), 1, figsize=(13, 4.5 * len(results)), sharex=False)
        if len(results) == 1:
            axes = [axes]

        for ax, (contract_name, block) in zip(axes, results.items()):
            grid = contract_grids[contract_name]
            xdt = pd.DatetimeIndex(pd.to_datetime(grid.active_inventory_datetimes()))
            env = envelope_components(grid)
            avg_inv = average_inventory_path_for_result(block[scenario_key])

            scale, scale_label = choose_display_scale(np.concatenate([env["lower"], env["upper"], avg_inv]))

            ax.fill_between(
                xdt,
                env["lower"] / scale,
                env["upper"] / scale,
                alpha=0.20,
                label="Feasible envelope",
            )
            ax.plot(xdt, env["lower"] / scale, linewidth=1.4, linestyle="--", label="Lower envelope")
            ax.plot(xdt, env["upper"] / scale, linewidth=1.4, linestyle="-", label="Upper envelope")
            ax.plot(xdt, avg_inv / scale, linewidth=2.0, label=contract_name)

            _apply_time_axis_format(ax, xdt, _time_axis_style(grid))

            ax.set_title(f"Inventory profile: {contract_name} / {scenario_key}")
            ax.set_ylabel(f"Inventory [{scale_label}]")
            ax.legend()
            ax.grid(True, axis="both", alpha=0.3)

        axes[-1].set_xlabel("Time")

        fig.tight_layout()
        if cfg.outputs.save_charts:
            fig.savefig(outdir / f"inventory_comparison_{scenario_key}.png", bbox_inches="tight")
        if cfg.outputs.show_charts:
            plt.show()
        plt.close(fig)

def _plot_net_segments(ax, xpos: Array, net: Array, seg_width: float, color: str = "black", lw: float = 2.0) -> None:
    for x0, y0 in zip(xpos, net):
        ax.hlines(y0, x0 - seg_width / 2, x0 + seg_width / 2, colors=color, linewidth=lw)

def plot_delta_comparison(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    results: dict[str, dict[str, StorageValuationResult]],
) -> None:
    if not cfg.outputs.delta_charts:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)
    contract_names = list(results.keys())
    scenario_keys = list(next(iter(results.values())).keys())

    for scenario_key in scenario_keys:
        fig, axes = plt.subplots(len(contract_names), 1, figsize=(14, 4.6 * len(contract_names)), sharex=False)
        if len(contract_names) == 1:
            axes = [axes]

        for ax, contract_name in zip(axes, contract_names):
            grid = contract_grids[contract_name]
            avg_inv = average_inventory_path_for_result(results[contract_name][scenario_key])
            prof = bucketed_delta_profile_from_inventory_path(avg_inv, grid)

            all_vals = [prof["injection"], prof["withdrawal"], prof["net"]]
            scale, scale_label = choose_display_scale(np.concatenate(all_vals))
            ymin, ymax = global_min_max([a / scale for a in all_vals])
            pad = 0.10 * max(1.0, ymax - ymin)

            if grid.contract.asset_type == "bess":
                x = np.arange(grid.n_steps, dtype=float)

                ax.bar(x, prof["injection"] / scale, width=0.55, label="Injection")
                ax.bar(x, prof["withdrawal"] / scale, width=0.55, label="Withdrawal")
                _plot_net_segments(ax, x, prof["net"] / scale, seg_width=0.36)

                tick_idx, tick_labels = _bess_step_tick_positions_and_labels(grid, max_labels=16)
                ax.set_xticks(tick_idx)
                ax.set_xticklabels(tick_labels, rotation=45, ha="right")
                ax.set_xlabel("Time")
            else:
                x = np.arange(len(_contract_month_labels_for_grid(grid)), dtype=float)
                labels = _contract_month_labels_for_grid(grid)

                ax.bar(x, prof["injection"] / scale, width=0.55, label="Injection")
                ax.bar(x, prof["withdrawal"] / scale, width=0.55, label="Withdrawal")
                _plot_net_segments(ax, x, prof["net"] / scale, seg_width=0.36)

                ax.set_xticks(x)
                ax.set_xticklabels(labels, rotation=45, ha="right")
                ax.set_xlabel("Month")

            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.set_ylim(ymin - pad, ymax + pad)
            ax.set_ylabel(f"Delta [{scale_label}]")
            ax.set_title(f"Deltas from inventory path: {contract_name} / {scenario_key}")
            ax.legend()
            ax.grid(True, axis="both", alpha=0.3)

        fig.tight_layout()
        if cfg.outputs.save_charts:
            fig.savefig(outdir / f"delta_comparison_{scenario_key}.png", bbox_inches="tight")
        if cfg.outputs.show_charts:
            plt.show()
        plt.close(fig)

def _energy_added_to_inventory(grid: ContractGrid, dv: float) -> float:
    return max(0.0, grid.contract.charge_efficiency * dv)

def _energy_removed_from_inventory(grid: ContractGrid, dv: float) -> float:
    if dv >= 0.0:
        return 0.0
    return -float(dv) / grid.contract.discharge_efficiency

def _cashflow_components(grid: ContractGrid, t_local: int, price: float, inventory: float, dv: float) -> dict[str, float]:
    trade_cf = float(contract_trade_cashflow(grid.contract, price, dv))
    deg = degradation_breakdown(grid, t_local, inventory, dv)
    total_deg = deg.total

    inj_cf = trade_cf if dv > 0.0 else 0.0
    wd_cf = trade_cf if dv < 0.0 else 0.0

    return {
        "trade_cashflow": trade_cf,
        "injection_cashflow": inj_cf,
        "withdrawal_cashflow": wd_cf,
        "degradation_cost": total_deg,
        "deg_throughput": deg.throughput,
        "deg_power_stress": deg.power_stress,
        "deg_soc_stress": deg.soc_stress,
        "deg_calendar_high_soc": deg.calendar_high_soc,
    }

def _tolling_fee_for_step(grid: ContractGrid, t_local: int) -> float:
    c = grid.contract
    if not c.tolling_fee_enabled or c.tolling_fee_value == 0.0:
        return 0.0

    dt_years = float(grid.timeline.dt[int(grid.active_step_indices[t_local])])
    dt_days = dt_years * 365.0

    if c.tolling_fee_mode == "fixed_daily":
        return c.tolling_fee_value * dt_days
    if c.tolling_fee_mode == "fixed_monthly":
        return c.tolling_fee_value * 12.0 * dt_years
    if c.tolling_fee_mode == "fixed_annual":
        return c.tolling_fee_value * dt_years

    raise ValueError(f"Unsupported tolling_fee_mode: {c.tolling_fee_mode}")

def _gas_financing_cost_for_step(grid: ContractGrid, t_local: int, balance_before_financing: float) -> float:
    c = grid.contract
    if c.asset_type != "gas_storage":
        return 0.0
    if not c.gas_financing_enabled or c.gas_financing_rate == 0.0:
        return 0.0

    dt_years = float(grid.timeline.dt[int(grid.active_step_indices[t_local])])
    funded_amount = max(-balance_before_financing, 0.0)
    return funded_amount * c.gas_financing_rate * dt_years

@dataclass
class AccountingState:
    fifo_layers: list[list[float]]
    outstanding_cash_balance: float

    cum_inj_cf: float
    cum_wd_cf: float
    cum_trade_cf: float
    cum_net_cf: float
    cum_realized_fifo_pnl: float
    cum_net_realized_pnl: float
    cum_deg: float
    cum_tolling: float
    cum_financing: float
    cum_charge: float
    cum_discharge: float
    cum_throughput: float

def _empty_accounting_state() -> AccountingState:
    return AccountingState(
        fifo_layers=[],
        outstanding_cash_balance=0.0,
        cum_inj_cf=0.0,
        cum_wd_cf=0.0,
        cum_trade_cf=0.0,
        cum_net_cf=0.0,
        cum_realized_fifo_pnl=0.0,
        cum_net_realized_pnl=0.0,
        cum_deg=0.0,
        cum_tolling=0.0,
        cum_financing=0.0,
        cum_charge=0.0,
        cum_discharge=0.0,
        cum_throughput=0.0,
    )

def build_accounting_state_from_df(accounting_df: pd.DataFrame) -> AccountingState:
    if accounting_df.empty:
        return _empty_accounting_state()

    last = accounting_df.iloc[-1]

    fifo_qty = float(last["fifo_inventory_qty"])
    fifo_unit_cost = float(last["fifo_inventory_unit_cost"])
    fifo_layers: list[list[float]] = []
    if fifo_qty > 1e-12:
        fifo_layers.append([fifo_qty, fifo_unit_cost])

    return AccountingState(
        fifo_layers=fifo_layers,
        outstanding_cash_balance=float(last["outstanding_cash_balance_after_all_costs"]),
        cum_inj_cf=float(last["cumulative_injection_cashflow"]),
        cum_wd_cf=float(last["cumulative_withdrawal_cashflow"]),
        cum_trade_cf=float(last["cumulative_trade_cashflow"]),
        cum_net_cf=float(last["cumulative_net_cashflow"]),
        cum_realized_fifo_pnl=float(last["cumulative_realized_fifo_pnl"]),
        cum_net_realized_pnl=float(last["cumulative_net_realized_pnl"]),
        cum_deg=float(last["cumulative_degradation_cost"]),
        cum_tolling=float(last["cumulative_tolling_fee_cost"]),
        cum_financing=float(last["cumulative_financing_cost"]),
        cum_charge=float(last["cumulative_charge_throughput"]),
        cum_discharge=float(last["cumulative_discharge_throughput"]),
        cum_throughput=float(last["cumulative_total_throughput"]),
    )

def build_path_accounting_diagnostics(
    cfg: RunConfig,
    grid: ContractGrid,
    prices: Array,
    inventory_path: Array,
    exercise_path: Array,
    opening_state: AccountingState | None = None,
) -> pd.DataFrame:
    if not cfg.outputs.accounting_enabled:
        return pd.DataFrame()

    px = np.asarray(prices, dtype=float).reshape(-1)
    inv = np.asarray(inventory_path, dtype=float).reshape(-1)
    ex = np.asarray(exercise_path, dtype=float).reshape(-1)

    if len(px) != grid.n_steps + 1:
        raise ValueError("prices length mismatch")
    if len(inv) != grid.n_steps + 1:
        raise ValueError("inventory_path length mismatch")
    if len(ex) != grid.n_steps:
        raise ValueError("exercise_path length mismatch")

    state = _empty_accounting_state() if opening_state is None else AccountingState(
        fifo_layers=[[float(q), float(u)] for q, u in opening_state.fifo_layers],
        outstanding_cash_balance=float(opening_state.outstanding_cash_balance),
        cum_inj_cf=float(opening_state.cum_inj_cf),
        cum_wd_cf=float(opening_state.cum_wd_cf),
        cum_trade_cf=float(opening_state.cum_trade_cf),
        cum_net_cf=float(opening_state.cum_net_cf),
        cum_realized_fifo_pnl=float(opening_state.cum_realized_fifo_pnl),
        cum_net_realized_pnl=float(opening_state.cum_net_realized_pnl),
        cum_deg=float(opening_state.cum_deg),
        cum_tolling=float(opening_state.cum_tolling),
        cum_financing=float(opening_state.cum_financing),
        cum_charge=float(opening_state.cum_charge),
        cum_discharge=float(opening_state.cum_discharge),
        cum_throughput=float(opening_state.cum_throughput),
    )

    rows: list[dict[str, float | str]] = []
    step_datetimes = pd.to_datetime(grid.active_step_datetimes())
    hours_per_step = np.array([step_duration_hours(grid, t) for t in range(grid.n_steps)], dtype=float)

    for t_local in range(grid.n_steps):
        dt = step_datetimes[t_local]
        p = float(px[t_local])
        v_open = float(inv[t_local])
        dv = float(ex[t_local])

        flow = _cashflow_components(grid, t_local, p, v_open, dv)
        trade_cf = float(flow["trade_cashflow"])
        deg_total = float(flow["degradation_cost"])
        tolling_cost = _tolling_fee_for_step(grid, t_local)

        state.cum_deg += deg_total
        state.cum_tolling += tolling_cost
        state.cum_throughput += abs(dv)
        state.cum_charge += max(dv, 0.0)
        state.cum_discharge += max(-dv, 0.0)

        inj_energy = _energy_added_to_inventory(grid, dv)
        wd_energy = _energy_removed_from_inventory(grid, dv)

        realized_fifo_cost = 0.0
        realized_fifo_pnl = 0.0

        if inj_energy > 1e-12:
            cash_paid = -float(flow["injection_cashflow"])
            if cfg.outputs.include_degradation_in_fifo_cost:
                cash_paid += deg_total
            unit_cost = cash_paid / max(inj_energy, 1e-12)
            state.fifo_layers.append([inj_energy, unit_cost])

        if wd_energy > 1e-12:
            remaining = wd_energy
            while remaining > 1e-12 and state.fifo_layers:
                qty0, unit0 = state.fifo_layers[0]
                take = min(qty0, remaining)
                realized_fifo_cost += take * unit0
                qty0 -= take
                remaining -= take
                if qty0 <= 1e-12:
                    state.fifo_layers.pop(0)
                else:
                    state.fifo_layers[0][0] = qty0

            proceeds = float(flow["withdrawal_cashflow"])
            realized_fifo_pnl = proceeds - realized_fifo_cost
            state.cum_realized_fifo_pnl += realized_fifo_pnl

        fifo_qty = float(sum(q for q, _ in state.fifo_layers))
        fifo_value = float(sum(q * u for q, u in state.fifo_layers))
        fifo_unit_cost = fifo_value / fifo_qty if fifo_qty > 1e-12 else 0.0
        mtm_value = fifo_qty * p

        outstanding_before_step = state.outstanding_cash_balance
        outstanding_after_trade = outstanding_before_step + trade_cf
        balance_before_financing = outstanding_after_trade - tolling_cost - deg_total
        financing_cost = _gas_financing_cost_for_step(grid, t_local, balance_before_financing)
        outstanding_after_all_costs = balance_before_financing - financing_cost
        state.outstanding_cash_balance = outstanding_after_all_costs

        state.cum_financing += financing_cost
        state.cum_inj_cf += float(flow["injection_cashflow"])
        state.cum_wd_cf += float(flow["withdrawal_cashflow"])
        state.cum_trade_cf += trade_cf

        net_after_all_costs = trade_cf - deg_total - tolling_cost - financing_cost
        state.cum_net_cf += net_after_all_costs

        state.cum_net_realized_pnl = (
            state.cum_realized_fifo_pnl
            - state.cum_financing
            - state.cum_tolling
            - state.cum_deg
        )

        efc = state.cum_throughput / max(2.0 * grid.contract.max_inventory, 1e-12)

        rows.append({
            "time": dt.strftime("%Y-%m-%d %H:%M"),
            "price": p,
            "inventory_open": v_open,
            "action": dv,
            "inventory_close": float(inv[t_local + 1]),
            "charge_energy": inj_energy,
            "discharge_energy": wd_energy,
            "trade_cashflow": trade_cf,
            "injection_cashflow": float(flow["injection_cashflow"]),
            "withdrawal_cashflow": float(flow["withdrawal_cashflow"]),
            "degradation_cost": deg_total,
            "tolling_fee_cost": tolling_cost,
            "financing_cost": financing_cost,
            "net_cashflow_after_all_costs": net_after_all_costs,
            "cumulative_injection_cashflow": state.cum_inj_cf,
            "cumulative_withdrawal_cashflow": state.cum_wd_cf,
            "cumulative_trade_cashflow": state.cum_trade_cf,
            "cumulative_net_cashflow": state.cum_net_cf,
            "cumulative_degradation_cost": state.cum_deg,
            "cumulative_tolling_fee_cost": state.cum_tolling,
            "cumulative_financing_cost": state.cum_financing,
            "cumulative_degradation_cashflow": -state.cum_deg,
            "cumulative_tolling_cashflow": -state.cum_tolling,
            "cumulative_financing_cashflow": -state.cum_financing,
            "outstanding_cash_balance_before_step": outstanding_before_step,
            "outstanding_cash_balance_after_trade": outstanding_after_trade,
            "balance_before_financing": balance_before_financing,
            "outstanding_cash_balance_after_all_costs": outstanding_after_all_costs,
            "fifo_inventory_qty": fifo_qty,
            "fifo_inventory_value": fifo_value,
            "fifo_inventory_unit_cost": fifo_unit_cost,
            "mtm_inventory_value": mtm_value,
            "realized_fifo_cost": realized_fifo_cost,
            "realized_fifo_pnl": realized_fifo_pnl,
            "cumulative_realized_fifo_pnl": state.cum_realized_fifo_pnl,
            "cumulative_net_realized_pnl": state.cum_net_realized_pnl,
            "cumulative_charge_throughput": state.cum_charge,
            "cumulative_discharge_throughput": state.cum_discharge,
            "cumulative_total_throughput": state.cum_throughput,
            "equivalent_full_cycles": efc,
            "deg_throughput": float(flow["deg_throughput"]),
            "deg_power_stress": float(flow["deg_power_stress"]),
            "deg_soc_stress": float(flow["deg_soc_stress"]),
            "deg_calendar_high_soc": float(flow["deg_calendar_high_soc"]),
            "hours_in_step": hours_per_step[t_local],
        })

    return pd.DataFrame(rows)

def build_intrinsic_accounting(
    cfg: RunConfig,
    grid: ContractGrid,
    result: StorageValuationResult,
    forward_curve: Array,
) -> pd.DataFrame:
    if not cfg.outputs.accounting_enabled:
        return pd.DataFrame()

    inv = result.intrinsic_inventory
    ex = result.intrinsic_exercise
    if inv is None or ex is None:
        return pd.DataFrame()

    fwd = np.asarray(forward_curve, dtype=float).reshape(-1)
    active_fwd = fwd[grid.active_inventory_indices]

    return build_path_accounting_diagnostics(
        cfg=cfg,
        grid=grid,
        prices=active_fwd,
        inventory_path=inv,
        exercise_path=ex,
    )

def _average_numeric_dataframes(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    if len(dfs) == 0:
        return pd.DataFrame()

    base = dfs[0].copy()
    numeric_cols = base.select_dtypes(include=[np.number]).columns.tolist()
    non_numeric_cols = [c for c in base.columns if c not in numeric_cols]

    out = pd.DataFrame(index=base.index)

    for col in non_numeric_cols:
        out[col] = base[col]

    for col in numeric_cols:
        stacked = np.vstack([df[col].to_numpy(dtype=float) for df in dfs])
        out[col] = np.mean(stacked, axis=0)

    return out

def build_mc_pathwise_accounting_for_result(
    cfg: RunConfig,
    grid: ContractGrid,
    result: StorageValuationResult,
    market_scenario: MarketScenario,
    opening_state: AccountingState | None = None,
) -> pd.DataFrame:
    if not cfg.outputs.accounting_enabled:
        return pd.DataFrame()

    inv_paths = np.asarray(result.inventory_paths, dtype=float)
    ex_paths = np.asarray(result.exercise_paths, dtype=float)
    spot_paths_full = np.asarray(market_scenario.eval_spot_paths, dtype=float)

    if inv_paths.ndim != 2 or ex_paths.ndim != 2 or spot_paths_full.ndim != 2:
        raise ValueError("Expected 2D arrays for MC pathwise accounting")

    n_paths = inv_paths.shape[0]
    if ex_paths.shape[0] != n_paths or spot_paths_full.shape[0] != n_paths:
        raise ValueError("Path count mismatch in MC accounting")

    spot_paths_active = spot_paths_full[:, grid.active_inventory_indices]

    dfs: list[pd.DataFrame] = []
    for m in range(n_paths):
        df_m = build_path_accounting_diagnostics(
            cfg=cfg,
            grid=grid,
            prices=spot_paths_active[m],
            inventory_path=inv_paths[m],
            exercise_path=ex_paths[m],
            opening_state=opening_state,
        )
        dfs.append(df_m)

    return _average_numeric_dataframes(dfs)

def build_mc_pathwise_final_net_cashflows(
    cfg: RunConfig,
    grid: ContractGrid,
    result: StorageValuationResult,
    market_scenario: MarketScenario,
) -> Array:
    if not cfg.outputs.accounting_enabled:
        return np.array([], dtype=float)

    inv_paths = np.asarray(result.inventory_paths, dtype=float)
    ex_paths = np.asarray(result.exercise_paths, dtype=float)
    spot_paths_full = np.asarray(market_scenario.eval_spot_paths, dtype=float)

    if inv_paths.ndim != 2 or ex_paths.ndim != 2 or spot_paths_full.ndim != 2:
        raise ValueError("Expected 2D arrays for MC pathwise net cashflows")

    n_paths = inv_paths.shape[0]
    if ex_paths.shape[0] != n_paths or spot_paths_full.shape[0] != n_paths:
        raise ValueError("Path count mismatch in MC net cashflow calculation")

    spot_paths_active = spot_paths_full[:, grid.active_inventory_indices]
    finals = np.empty(n_paths, dtype=float)

    for m in range(n_paths):
        df_m = build_path_accounting_diagnostics(
            cfg=cfg,
            grid=grid,
            prices=spot_paths_active[m],
            inventory_path=inv_paths[m],
            exercise_path=ex_paths[m],
        )
        finals[m] = float(df_m["cumulative_net_cashflow"].iloc[-1])

    return finals

def plot_fifo_valuation_chart(
    cfg: RunConfig,
    title: str,
    accounting_df: pd.DataFrame,
    outname: Path,
    grid: ContractGrid,
) -> None:
    if not cfg.outputs.accounting_enabled or not cfg.outputs.fifo_valuation_charts or accounting_df.empty:
        return

    set_report_plot_style()
    x = pd.DatetimeIndex(pd.to_datetime(accounting_df["time"]))

    raw_vals = np.concatenate([
        accounting_df["fifo_inventory_value"].to_numpy(dtype=float),
        accounting_df["mtm_inventory_value"].to_numpy(dtype=float),
        accounting_df["fifo_inventory_qty"].to_numpy(dtype=float),
    ])
    val_scale, val_label = choose_display_scale(raw_vals)
    qty_scale, qty_label = choose_display_scale(accounting_df["fifo_inventory_qty"].to_numpy(dtype=float))

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

    axes[0].plot(x, accounting_df["fifo_inventory_qty"] / qty_scale, linewidth=2, label="FIFO inventory quantity")
    axes[0].set_ylabel(f"Quantity [{qty_label}]")
    axes[0].set_title(title)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x, accounting_df["fifo_inventory_value"] / val_scale, linewidth=2, label="FIFO book value")
    axes[1].plot(x, accounting_df["mtm_inventory_value"] / val_scale, linewidth=2, linestyle="--", label="MTM value")
    axes[1].set_ylabel(f"Value [{val_label}]")
    axes[1].set_xlabel("Time")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    _apply_time_axis_format(axes[1], x, _time_axis_style(grid))

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outname, bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_cumulative_cashflow_chart(
    cfg: RunConfig,
    title: str,
    accounting_df: pd.DataFrame,
    outname: Path,
    grid: ContractGrid,
) -> None:
    if not cfg.outputs.accounting_enabled or not cfg.outputs.cumulative_cashflow_charts or accounting_df.empty:
        return

    set_report_plot_style()
    x = pd.DatetimeIndex(pd.to_datetime(accounting_df["time"]))

    raw_vals = np.concatenate([
        accounting_df["cumulative_trade_cashflow"].to_numpy(dtype=float),
        accounting_df["cumulative_net_cashflow"].to_numpy(dtype=float),
        accounting_df["cumulative_realized_fifo_pnl"].to_numpy(dtype=float),
        accounting_df["cumulative_net_realized_pnl"].to_numpy(dtype=float),
        accounting_df["cumulative_degradation_cashflow"].to_numpy(dtype=float),
        accounting_df["cumulative_tolling_cashflow"].to_numpy(dtype=float),
        accounting_df["cumulative_financing_cashflow"].to_numpy(dtype=float),
    ])
    scale, scale_label = choose_display_scale(raw_vals)

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(x, accounting_df["cumulative_injection_cashflow"] / scale, linewidth=2, label="Cumulative injection cashflow")
    ax.plot(x, accounting_df["cumulative_withdrawal_cashflow"] / scale, linewidth=2, label="Cumulative withdrawal cashflow")
    ax.plot(x, accounting_df["cumulative_trade_cashflow"] / scale, linewidth=2, label="Cumulative trade cashflow")
    ax.plot(x, accounting_df["cumulative_realized_fifo_pnl"] / scale, linewidth=2, linestyle="--", label="Cumulative gross realized PnL")
    ax.plot(x, accounting_df["cumulative_financing_cashflow"] / scale, linewidth=2, linestyle=":", label="Cumulative financing cashflow")
    ax.plot(x, accounting_df["cumulative_tolling_cashflow"] / scale, linewidth=2, linestyle="-.", label="Cumulative tolling cashflow")
    ax.plot(x, accounting_df["cumulative_degradation_cashflow"] / scale, linewidth=2, linestyle=(0, (3, 2, 1, 2)), label="Cumulative degradation cashflow")
    ax.plot(x, accounting_df["cumulative_net_realized_pnl"] / scale, linewidth=2.2, linestyle=(0, (6, 2)), label="Cumulative net realized PnL")
    ax.plot(x, accounting_df["cumulative_net_cashflow"] / scale, linewidth=2.6, label="Cumulative net cashflow")

    _apply_time_axis_format(ax, x, _time_axis_style(grid))

    ax.set_title(title)
    ax.set_ylabel(f"Cashflow / PnL [{scale_label}]")
    ax.set_xlabel("Time")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outname, bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_histograms(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    market_scenarios: dict[str, MarketScenario],
    results: dict[str, dict[str, StorageValuationResult]],
) -> None:
    if not cfg.outputs.histograms:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    panels: list[tuple[str, str, Array, Array, float, float]] = []
    all_vals_raw: list[Array] = []

    for contract_name, block in results.items():
        grid = contract_grids[contract_name]

        intrinsic_gross = float(block["intrinsic"].value)

        if cfg.outputs.accounting_enabled:
            first_scenario = next(iter(market_scenarios.values()))
            intrinsic_df = build_intrinsic_accounting(
                cfg=cfg,
                grid=grid,
                result=block["intrinsic"],
                forward_curve=first_scenario.forward_curve,
            )
            intrinsic_net = float(intrinsic_df["cumulative_net_cashflow"].iloc[-1]) if not intrinsic_df.empty else intrinsic_gross
        else:
            intrinsic_net = intrinsic_gross

        for scenario_name, res in block.items():
            if scenario_name == "intrinsic":
                continue

            gross_vals = np.asarray(res.cashflows, dtype=float)

            if cfg.outputs.accounting_enabled:
                net_vals = build_mc_pathwise_final_net_cashflows(
                    cfg=cfg,
                    grid=grid,
                    result=res,
                    market_scenario=market_scenarios[scenario_name],
                )
            else:
                net_vals = gross_vals.copy()

            panels.append((
                contract_name,
                scenario_name,
                gross_vals,
                net_vals,
                intrinsic_gross,
                intrinsic_net,
            ))

            all_vals_raw.append(gross_vals)
            all_vals_raw.append(net_vals)
            all_vals_raw.append(np.array([intrinsic_gross], dtype=float))
            all_vals_raw.append(np.array([intrinsic_net], dtype=float))

    if not panels:
        return

    all_concat_raw = np.concatenate(all_vals_raw)
    scale, scale_label = choose_display_scale(all_concat_raw)
    all_concat = all_concat_raw / scale
    bins = np.linspace(float(np.min(all_concat)), float(np.max(all_concat)), 25)

    nrows = len(panels)
    fig, axes = plt.subplots(nrows, 2, figsize=(14, 4.0 * nrows), sharex=True, sharey=True)
    if nrows == 1:
        axes = np.array([axes])

    all_counts = []
    for _, _, gross_vals, net_vals, _, _ in panels:
        cg, _ = np.histogram(gross_vals / scale, bins=bins)
        cn, _ = np.histogram(net_vals / scale, bins=bins)
        all_counts.extend([cg, cn])

    y_max = max(float(np.max(c)) for c in all_counts) if all_counts else 1.0

    for row_ax, (contract_name, scenario_name, gross_vals, net_vals, intrinsic_gross, intrinsic_net) in zip(axes, panels):
        ax_gross, ax_net = row_ax

        ax_gross.hist(gross_vals / scale, bins=bins)
        ax_gross.axvline(intrinsic_gross / scale, linestyle="--", linewidth=2, label="Intrinsic gross")
        ax_gross.axvline(float(np.mean(gross_vals)) / scale, linewidth=2, label="Mean gross")
        ax_gross.set_ylim(0.0, y_max * 1.05)
        ax_gross.set_title(f"Gross distribution: {contract_name} / {scenario_name}")
        ax_gross.set_ylabel("Count")
        ax_gross.legend()
        ax_gross.grid(True, axis="both", alpha=0.3)

        ax_net.hist(net_vals / scale, bins=bins)
        ax_net.axvline(intrinsic_net / scale, linestyle="--", linewidth=2, label="Intrinsic net")
        ax_net.axvline(float(np.mean(net_vals)) / scale, linewidth=2, label="Mean net")
        ax_net.set_ylim(0.0, y_max * 1.05)
        ax_net.set_title(f"Net distribution: {contract_name} / {scenario_name}")
        ax_net.legend()
        ax_net.grid(True, axis="both", alpha=0.3)

    axes[-1, 0].set_xlabel(f"Gross value [{scale_label}]")
    axes[-1, 1].set_xlabel(f"Net value [{scale_label}]")

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / "value_histograms_gross_vs_net.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def summarize_accounting_results(accounting: dict[str, dict[str, pd.DataFrame]]) -> None:
    if not accounting:
        return

    print()
    print("Net accounting summary:")
    for contract_name, block in accounting.items():
        print(f"Contract: {contract_name}")
        for scenario_name, df in block.items():
            if df.empty:
                continue
            final_row = df.iloc[-1]
            print(
                f"  {scenario_name}: "
                f"net_cf={final_row['cumulative_net_cashflow']:,.2f}, "
                f"net_pnl={final_row['cumulative_net_realized_pnl']:,.2f}, "
                f"trade={final_row['cumulative_trade_cashflow']:,.2f}, "
                f"gross_pnl={final_row['cumulative_realized_fifo_pnl']:,.2f}, "
                f"financing={final_row['cumulative_financing_cost']:,.2f}, "
                f"tolling={final_row['cumulative_tolling_fee_cost']:,.2f}, "
                f"degradation={final_row['cumulative_degradation_cost']:,.2f}"
            )

def run_accounting_suite(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    market_scenarios: dict[str, MarketScenario],
    results: dict[str, dict[str, StorageValuationResult]],
) -> dict[str, dict[str, pd.DataFrame]]:
    outdir = _ensure_output_dir(cfg)
    accounting: dict[str, dict[str, pd.DataFrame]] = {}

    if not cfg.outputs.accounting_enabled:
        return accounting

    first_scenario = next(iter(market_scenarios.values()))

    for contract_name, block in results.items():
        accounting[contract_name] = {}
        grid = contract_grids[contract_name]

        intrinsic_df = build_intrinsic_accounting(
            cfg=cfg,
            grid=grid,
            result=block["intrinsic"],
            forward_curve=first_scenario.forward_curve,
        )
        accounting[contract_name]["intrinsic"] = intrinsic_df

        plot_fifo_valuation_chart(
            cfg,
            title=f"FIFO inventory valuation: {contract_name} / intrinsic",
            accounting_df=intrinsic_df,
            outname=outdir / f"fifo_valuation_{contract_name}_intrinsic.png",
            grid=grid,
        )
        plot_cumulative_cashflow_chart(
            cfg,
            title=f"Cumulative cashflow: {contract_name} / intrinsic",
            accounting_df=intrinsic_df,
            outname=outdir / f"cumulative_cashflow_{contract_name}_intrinsic.png",
            grid=grid,
        )

        for scenario_name, res in block.items():
            if scenario_name == "intrinsic":
                continue

            market_scenario = market_scenarios[scenario_name]

            df = build_mc_pathwise_accounting_for_result(
                cfg=cfg,
                grid=grid,
                result=res,
                market_scenario=market_scenario,
            )
            accounting[contract_name][scenario_name] = df

            plot_fifo_valuation_chart(
                cfg,
                title=f"FIFO inventory valuation: {contract_name} / {scenario_name}",
                accounting_df=df,
                outname=outdir / f"fifo_valuation_{contract_name}_{scenario_name}.png",
                grid=grid,
            )
            plot_cumulative_cashflow_chart(
                cfg,
                title=f"Cumulative cashflow: {contract_name} / {scenario_name}",
                accounting_df=df,
                outname=outdir / f"cumulative_cashflow_{contract_name}_{scenario_name}.png",
                grid=grid,
            )

    summarize_accounting_results(accounting)
    return accounting

def build_rolling_valuation_state(
    cfg: RunConfig,
    contract_name: str,
    scenario_name: str,
    realized_path_index: int,
    results: dict[str, dict[str, StorageValuationResult]],
    market_scenarios: dict[str, MarketScenario],
) -> RollingValuationState:
    rolling = cfg.rolling_valuation
    if rolling is None:
        raise ValueError("rolling valuation config missing")

    valuation_idx = find_valuation_index(cfg.timeline, rolling.valuation_date)

    res = results[contract_name][scenario_name]
    scenario = market_scenarios[scenario_name]

    spot_full = np.asarray(scenario.eval_spot_paths[realized_path_index], dtype=float)
    inv_full = np.asarray(res.inventory_paths[realized_path_index], dtype=float)
    ex_full = np.asarray(res.exercise_paths[realized_path_index], dtype=float)

    realized_spot_to_date = spot_full[:valuation_idx + 1]
    realized_inventory_to_date = inv_full[:valuation_idx + 1]
    realized_exercise_to_date = ex_full[:valuation_idx]

    realized_accounting_df = pd.DataFrame()

    if cfg.outputs.accounting_enabled and valuation_idx > 0:
        original_contract = cfg.contracts[contract_name]

        realized_schedule = {
            ts: v
            for ts, v in original_contract.min_fill_schedule.items()
            if ts <= rolling.valuation_date
        }

        realized_contract = ContractConfig(
            name=original_contract.name,
            asset_type=original_contract.asset_type,
            start=original_contract.start,
            end=rolling.valuation_date,
            start_inventory=original_contract.start_inventory,
            end_inventory=float(realized_inventory_to_date[-1]),
            min_inventory=original_contract.min_inventory,
            max_inventory=original_contract.max_inventory,
            inventory_grid_step=original_contract.inventory_grid_step,
            max_injection_rate=original_contract.max_injection_rate,
            max_withdrawal_rate=original_contract.max_withdrawal_rate,
            rate_unit=original_contract.rate_unit,
            inj_cost_pct=original_contract.inj_cost_pct,
            wd_cost_pct=original_contract.wd_cost_pct,
            inj_cost_fixed=original_contract.inj_cost_fixed,
            wd_cost_fixed=original_contract.wd_cost_fixed,
            interest_rate=original_contract.interest_rate,
            terminal_penalty_per_unit=0.0,
            min_fill_schedule=realized_schedule,
            charge_efficiency=original_contract.charge_efficiency,
            discharge_efficiency=original_contract.discharge_efficiency,
            degradation_model=original_contract.degradation_model,
            throughput_cost_per_mwh=original_contract.throughput_cost_per_mwh,
            power_stress_cost_per_mwh=original_contract.power_stress_cost_per_mwh,
            power_stress_exponent=original_contract.power_stress_exponent,
            soc_stress_cost_per_mwh=original_contract.soc_stress_cost_per_mwh,
            soc_stress_exponent=original_contract.soc_stress_exponent,
            calendar_high_soc_cost_per_mwh_per_hour=original_contract.calendar_high_soc_cost_per_mwh_per_hour,
            high_soc_threshold=original_contract.high_soc_threshold,
            gas_financing_enabled=original_contract.gas_financing_enabled,
            gas_financing_rate=original_contract.gas_financing_rate,
            tolling_fee_enabled=original_contract.tolling_fee_enabled,
            tolling_fee_mode=original_contract.tolling_fee_mode,
            tolling_fee_value=original_contract.tolling_fee_value,
        )

        realized_grid = build_contract_grid(contract_name, realized_contract, cfg.timeline)

        realized_accounting_df = build_path_accounting_diagnostics(
            cfg=cfg,
            grid=realized_grid,
            prices=realized_spot_to_date,
            inventory_path=realized_inventory_to_date,
            exercise_path=realized_exercise_to_date,
        )

    return RollingValuationState(
        valuation_date=rolling.valuation_date,
        valuation_index_full=valuation_idx,
        contract_name=contract_name,
        scenario_name=scenario_name,
        realized_path_index=realized_path_index,
        realized_spot_full=spot_full,
        realized_inventory_full=inv_full,
        realized_exercise_full=ex_full,
        realized_spot_to_date=realized_spot_to_date,
        realized_inventory_to_date=realized_inventory_to_date,
        realized_exercise_to_date=realized_exercise_to_date,
        current_spot=float(spot_full[valuation_idx]),
        current_inventory=float(inv_full[valuation_idx]),
        realized_accounting_df=realized_accounting_df,
    )

def build_residual_valuation_setup(
    cfg: RunConfig,
    state: RollingValuationState,
) -> ResidualValuationSetup:
    rolling = cfg.rolling_valuation
    if rolling is None:
        raise ValueError("rolling valuation config missing")

    residual_timeline = build_residual_timeline(cfg.timeline, state.valuation_date)

    residual_contract = build_residual_contract_config(
        contract=cfg.contracts[state.contract_name],
        valuation_date=state.valuation_date,
        current_inventory=state.current_inventory,
    )
    residual_grid = build_contract_grid(state.contract_name, residual_contract, residual_timeline)

    base_mean_curve_full = build_forward_curve(cfg.timeline, cfg.market)
    cond_curve = conditional_forward_curve_from_realized_spot(
        full_timeline=cfg.timeline,
        market_cfg=cfg.market,
        base_mean_curve=base_mean_curve_full,
        valuation_idx=state.valuation_index_full,
        current_spot=state.current_spot,
    )

    residual_mc = MonteCarloConfig(
        n_train_paths=rolling.future_n_train_paths,
        n_eval_paths=rolling.future_n_eval_paths,
        rng=cfg.monte_carlo.rng,
        antithetic=cfg.monte_carlo.antithetic,
        seed_train=cfg.monte_carlo.seed_train,
        seed_eval=cfg.monte_carlo.seed_eval,
    )

    return ResidualValuationSetup(
        residual_timeline=residual_timeline,
        residual_market=cfg.market,
        residual_mc=residual_mc,
        residual_contract=residual_contract,
        residual_contract_grid=residual_grid,
        conditional_forward_curve=np.asarray(cond_curve, dtype=float),
    )

def build_residual_market_scenario(
    name: str,
    setup: ResidualValuationSetup,
) -> MarketScenario:
    train_paths = simulate_spot_paths(
        forward_curve=setup.conditional_forward_curve,
        timeline=setup.residual_timeline,
        market_cfg=setup.residual_market,
        n_paths=setup.residual_mc.n_train_paths,
        rng_name=setup.residual_mc.rng,
        seed=setup.residual_mc.seed_train,
        antithetic=setup.residual_mc.antithetic,
    )

    eval_paths = simulate_spot_paths(
        forward_curve=setup.conditional_forward_curve,
        timeline=setup.residual_timeline,
        market_cfg=setup.residual_market,
        n_paths=setup.residual_mc.n_eval_paths,
        rng_name=setup.residual_mc.rng,
        seed=setup.residual_mc.seed_eval,
        antithetic=setup.residual_mc.antithetic,
    )

    return MarketScenario(
        name=name,
        timeline=setup.residual_timeline,
        market_config=setup.residual_market,
        monte_carlo_config=setup.residual_mc,
        forward_curve=setup.conditional_forward_curve,
        train_spot_paths=train_paths,
        eval_spot_paths=eval_paths,
    )

def _stitch_full_length_series(full_length: int, start_idx: int, values: Array) -> Array:
    out = np.full(full_length, np.nan, dtype=float)
    values_arr = np.asarray(values, dtype=float)
    out[start_idx:start_idx + len(values_arr)] = values_arr
    return out

def _stitch_sample_paths(full_length: int, start_idx: int, sample_paths: Array) -> Array:
    arr = np.asarray(sample_paths, dtype=float)
    out = np.full((arr.shape[0], full_length), np.nan, dtype=float)
    out[:, start_idx:start_idx + arr.shape[1]] = arr
    return out

def stitch_price_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_market_scenario: MarketScenario,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes)
    val_idx = state.valuation_index_full

    base_mean_full = build_forward_curve(cfg.timeline, cfg.market)
    future_avg = np.mean(residual_market_scenario.eval_spot_paths, axis=0)

    return pd.DataFrame({
        "time": full_dates,
        "realized_spot": _stitch_full_length_series(len(full_dates), 0, state.realized_spot_to_date),
        "conditional_forward": _stitch_full_length_series(len(full_dates), val_idx, setup.conditional_forward_curve),
        "future_avg_spot": _stitch_full_length_series(len(full_dates), val_idx, future_avg),
        "long_term_mean": base_mean_full,
    })

def stitch_price_sample_paths(
    cfg: RunConfig,
    state: RollingValuationState,
    residual_market_scenario: MarketScenario,
) -> Array:
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.show_future_sample_paths:
        return np.empty((0, len(cfg.timeline.inventory_datetimes)), dtype=float)

    n = min(rolling.future_sample_count, residual_market_scenario.eval_spot_paths.shape[0])
    future_samples = residual_market_scenario.eval_spot_paths[:n]
    return _stitch_sample_paths(
        full_length=len(cfg.timeline.inventory_datetimes),
        start_idx=state.valuation_index_full,
        sample_paths=future_samples,
    )

def stitch_inventory_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_extrinsic: StorageValuationResult,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes)
    val_idx = state.valuation_index_full

    full_contract = cfg.contracts[state.contract_name]
    full_grid = build_contract_grid(state.contract_name, full_contract, cfg.timeline)
    full_env = envelope_components(full_grid)

    future_env = envelope_components(setup.residual_contract_grid)
    proj_inv = average_inventory_path_for_result(residual_extrinsic)

    return pd.DataFrame({
        "time": full_dates,
        "realized_inventory": _stitch_full_length_series(len(full_dates), 0, state.realized_inventory_to_date),
        "projected_inventory": _stitch_full_length_series(len(full_dates), val_idx, proj_inv),
        "full_lower": full_env["lower"],
        "full_upper": full_env["upper"],
        "future_lower_from_start": _stitch_full_length_series(len(full_dates), val_idx, future_env["lower_from_start"]),
        "future_lower": _stitch_full_length_series(len(full_dates), val_idx, future_env["lower"]),
        "future_upper": _stitch_full_length_series(len(full_dates), val_idx, future_env["upper"]),
    })

def stitch_delta_series(
    cfg: RunConfig,
    state: RollingValuationState,
    residual_extrinsic: StorageValuationResult,
    setup: ResidualValuationSetup,
) -> pd.DataFrame:
    full_step_dates = pd.to_datetime(cfg.timeline.inventory_datetimes[:-1])
    val_idx = state.valuation_index_full

    realized = np.full(len(full_step_dates), np.nan, dtype=float)
    projected = np.full(len(full_step_dates), np.nan, dtype=float)

    if val_idx > 0:
        realized[:val_idx] = state.realized_exercise_to_date

    proj = average_exercise_path_for_result(residual_extrinsic)
    projected[val_idx:val_idx + len(proj)] = proj

    return pd.DataFrame({
        "time": full_step_dates,
        "realized_delta": realized,
        "projected_delta": projected,
    })

def stitch_cashflow_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_extrinsic: StorageValuationResult,
    residual_market_scenario: MarketScenario,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes[:-1])
    val_idx = state.valuation_index_full
    n_full = len(full_dates)

    cols = [
        "cumulative_injection_cashflow",
        "cumulative_withdrawal_cashflow",
        "cumulative_trade_cashflow",
        "cumulative_realized_fifo_pnl",
        "cumulative_financing_cashflow",
        "cumulative_tolling_cashflow",
        "cumulative_degradation_cashflow",
        "cumulative_net_realized_pnl",
        "cumulative_net_cashflow",
    ]

    data: dict[str, Any] = {"time": full_dates}

    for col in cols:
        data[f"realized_{col}"] = np.full(n_full, np.nan, dtype=float)
        data[f"projected_{col}"] = np.full(n_full, np.nan, dtype=float)

    if cfg.outputs.accounting_enabled and not state.realized_accounting_df.empty:
        realized_len = len(state.realized_accounting_df)
        for col in cols:
            data[f"realized_{col}"][:realized_len] = state.realized_accounting_df[col].to_numpy(dtype=float)

    if cfg.outputs.accounting_enabled:
        opening_state = build_accounting_state_from_df(state.realized_accounting_df)
        residual_df = build_mc_pathwise_accounting_for_result(
            cfg=cfg,
            grid=setup.residual_contract_grid,
            result=residual_extrinsic,
            market_scenario=residual_market_scenario,
            opening_state=opening_state,
        )

        if not residual_df.empty:
            for col in cols:
                fut = residual_df[col].to_numpy(dtype=float)
                data[f"projected_{col}"][val_idx:val_idx + len(fut)] = fut

    return pd.DataFrame(data)

def stitch_fifo_valuation_series(
    cfg: RunConfig,
    state: RollingValuationState,
    setup: ResidualValuationSetup,
    residual_extrinsic: StorageValuationResult,
    residual_market_scenario: MarketScenario,
) -> pd.DataFrame:
    full_dates = pd.to_datetime(cfg.timeline.inventory_datetimes[:-1])
    val_idx = state.valuation_index_full
    n_full = len(full_dates)

    cols = [
        "fifo_inventory_qty",
        "fifo_inventory_value",
        "mtm_inventory_value",
    ]

    data: dict[str, Any] = {"time": full_dates}

    for col in cols:
        data[f"realized_{col}"] = np.full(n_full, np.nan, dtype=float)
        data[f"projected_{col}"] = np.full(n_full, np.nan, dtype=float)

    if cfg.outputs.accounting_enabled and not state.realized_accounting_df.empty:
        realized_len = len(state.realized_accounting_df)
        for col in cols:
            data[f"realized_{col}"][:realized_len] = state.realized_accounting_df[col].to_numpy(dtype=float)

    if cfg.outputs.accounting_enabled:
        opening_state = build_accounting_state_from_df(state.realized_accounting_df)
        residual_df = build_mc_pathwise_accounting_for_result(
            cfg=cfg,
            grid=setup.residual_contract_grid,
            result=residual_extrinsic,
            market_scenario=residual_market_scenario,
            opening_state=opening_state,
        )

        if not residual_df.empty:
            for col in cols:
                fut = residual_df[col].to_numpy(dtype=float)
                data[f"projected_{col}"][val_idx:val_idx + len(fut)] = fut

    return pd.DataFrame(data)

def run_single_date_rolling_valuation(
    cfg: RunConfig,
    contract_name: str,
    results: dict[str, dict[str, StorageValuationResult]],
    market_scenarios: dict[str, MarketScenario],
) -> RollingValuationResult:
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.enabled:
        raise ValueError("rolling valuation not enabled")

    state = build_rolling_valuation_state(
        cfg=cfg,
        contract_name=contract_name,
        scenario_name=rolling.scenario_name,
        realized_path_index=rolling.realized_path_index,
        results=results,
        market_scenarios=market_scenarios,
    )

    setup = build_residual_valuation_setup(cfg, state)
    residual_market_scenario = build_residual_market_scenario(
        name=f"{contract_name}/rolling_future",
        setup=setup,
    )

    engine = StorageValuationEngine(setup.residual_contract_grid, basis_fn=power_basis(3))
    residual_intrinsic = engine.intrinsic_value(
        setup.conditional_forward_curve,
        progress=ProgressTracker(False),
    )
    residual_extrinsic = engine.extrinsic_value(
        residual_market_scenario,
        progress=ProgressTracker(False),
    )

    stitched_price_df = stitch_price_series(cfg, state, setup, residual_market_scenario)
    stitched_inventory_df = stitch_inventory_series(cfg, state, setup, residual_extrinsic)
    stitched_delta_df = stitch_delta_series(cfg, state, residual_extrinsic, setup)
    stitched_cashflow_df = stitch_cashflow_series(
        cfg,
        state,
        setup,
        residual_extrinsic,
        residual_market_scenario,
    )

    fifo_valuation_df = stitch_fifo_valuation_series(
        cfg,
        state,
        setup,
        residual_extrinsic,
        residual_market_scenario,
    )

    return RollingValuationResult(
        state=state,
        setup=setup,
        residual_intrinsic=residual_intrinsic,
        residual_extrinsic=residual_extrinsic,
        residual_market_scenario=residual_market_scenario,
        stitched_price_df=stitched_price_df,
        stitched_inventory_df=stitched_inventory_df,
        stitched_delta_df=stitched_delta_df,
        stitched_cashflow_df=stitched_cashflow_df,
        fifo_valuation_df=fifo_valuation_df,
    )

def run_rolling_extension(
    cfg: RunConfig,
    contract_grids: dict[str, ContractGrid],
    market_scenarios: dict[str, MarketScenario],
    results: dict[str, dict[str, StorageValuationResult]],
) -> dict[str, RollingValuationResult]:
    rolling = cfg.rolling_valuation
    if rolling is None or not rolling.enabled:
        return {}

    out: dict[str, RollingValuationResult] = {}
    for contract_name in cfg.execution.compare_contracts:
        out[contract_name] = run_single_date_rolling_valuation(
            cfg=cfg,
            contract_name=contract_name,
            results=results,
            market_scenarios=market_scenarios,
        )
    return out

def _monthly_bucket_from_step_series_split(
    step_times: pd.DatetimeIndex,
    values: Array,
    day_start_hour: int,
) -> tuple[list[str], Array, Array, Array]:
    vals = np.asarray(values, dtype=float)
    shifted = step_times - pd.to_timedelta(day_start_hour, unit="h")

    month_map: dict[tuple[int, int], int] = {}
    labels: list[str] = []
    inj: list[float] = []
    wd: list[float] = []
    net: list[float] = []

    for ts, v in zip(shifted, vals):
        if not np.isfinite(v):
            continue
        key = (ts.year, ts.month)
        if key not in month_map:
            month_map[key] = len(labels)
            labels.append(ts.strftime("%b %Y"))
            inj.append(0.0)
            wd.append(0.0)
            net.append(0.0)

        j = month_map[key]
        vv = float(v)
        if vv > 0.0:
            inj[j] += vv
        elif vv < 0.0:
            wd[j] += vv
        net[j] += vv

    return labels, np.asarray(inj, dtype=float), np.asarray(wd, dtype=float), np.asarray(net, dtype=float)

def plot_rolling_price_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.stitched_price_df
    x = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    samples = stitch_price_sample_paths(cfg, rolling_result.state, rolling_result.residual_market_scenario)

    vals = []
    for c in ["realized_spot", "conditional_forward", "future_avg_spot", "long_term_mean"]:
        arr = df[c].to_numpy(dtype=float)
        vals.append(arr[np.isfinite(arr)])
    if samples.size > 0:
        vals.append(samples[np.isfinite(samples)])
    scale, scale_label = choose_display_scale(np.concatenate(vals))

    scenario_name = rolling_result.state.scenario_name

    fig, ax = plt.subplots(figsize=(13, 5))

    if samples.size > 0:
        for i in range(samples.shape[0]):
            ax.plot(x, samples[i] / scale, linewidth=0.8, alpha=0.18)

    ax.plot(x, df["long_term_mean"].to_numpy(dtype=float) / scale, linewidth=1.8, linestyle=":", label="Long-term mean")
    ax.plot(x, df["realized_spot"].to_numpy(dtype=float) / scale, linewidth=2.2, linestyle="-", label="Realized spot")
    ax.plot(x, df["future_avg_spot"].to_numpy(dtype=float) / scale, linewidth=2.0, linestyle="--", label="Future average spot")
    ax.plot(x, df["conditional_forward"].to_numpy(dtype=float) / scale, linewidth=2.0, linestyle="--", label="Conditional forward")

    if cfg.rolling_valuation is not None:
        ax.axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", label="Valuation date")

    style = "datetime"
    if len(x) >= 2:
        step = x[1] - x[0]
        horizon = x[-1] - x[0]
        if step > pd.Timedelta(hours=1):
            style = "date" if horizon <= pd.Timedelta(days=45) else "month"
    _apply_time_axis_format(ax, x, style)

    ax.set_title(f"Rolling price view: {rolling_result.state.contract_name} / {scenario_name}")
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Price [{scale_label}]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_price_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_rolling_inventory_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.stitched_inventory_df
    x = pd.DatetimeIndex(pd.to_datetime(df["time"]))

    vals = []
    for c in [
        "realized_inventory",
        "projected_inventory",
        "full_lower",
        "full_upper",
        "future_lower",
        "future_upper",
    ]:
        arr = df[c].to_numpy(dtype=float)
        vals.append(arr[np.isfinite(arr)])
    scale, scale_label = choose_display_scale(np.concatenate(vals))

    scenario_name = rolling_result.state.scenario_name

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.fill_between(
        x,
        df["full_lower"].to_numpy(dtype=float) / scale,
        df["full_upper"].to_numpy(dtype=float) / scale,
        color="lightgrey",
        alpha=0.25,
        label="Original full envelope",
    )

    ax.fill_between(
        x,
        df["future_lower"].to_numpy(dtype=float) / scale,
        df["future_upper"].to_numpy(dtype=float) / scale,
        alpha=0.20,
        label="Future feasible envelope",
    )

    ax.plot(
        x,
        df["future_lower_from_start"].to_numpy(dtype=float) / scale,
        linewidth=1.4,
        linestyle="--",
        color="tab:blue",
        label="Future lower from start",
    )
    ax.plot(
        x,
        df["future_lower"].to_numpy(dtype=float) / scale,
        linewidth=1.4,
        linestyle="--",
        color="tab:blue",
        label="Future lower envelope",
    )
    ax.plot(
        x,
        df["future_upper"].to_numpy(dtype=float) / scale,
        linewidth=1.4,
        linestyle="--",
        color="tab:orange",
        label="Future upper envelope",
    )

    ax.plot(
        x,
        df["realized_inventory"].to_numpy(dtype=float) / scale,
        linewidth=2.0,
        linestyle="-",
        color="tab:green",
        label="Realized inventory",
    )
    ax.plot(
        x,
        df["projected_inventory"].to_numpy(dtype=float) / scale,
        linewidth=2.0,
        linestyle="--",
        color="tab:green",
        label="Projected inventory",
    )

    if cfg.rolling_valuation is not None:
        ax.axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", label="Valuation date")

    _apply_time_axis_format(ax, x, _time_axis_style(rolling_result.setup.residual_contract_grid))

    ax.set_title(f"Inventory profile: {rolling_result.state.contract_name} / {scenario_name}")
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Inventory [{scale_label}]")
    ax.legend(ncol=2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_inventory_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_rolling_delta_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.stitched_delta_df
    contract = cfg.contracts[rolling_result.state.contract_name]
    scenario_name = rolling_result.state.scenario_name

    if contract.asset_type == "bess":
        x = pd.DatetimeIndex(pd.to_datetime(df["time"]))
        realized = df["realized_delta"].to_numpy(dtype=float)
        projected = df["projected_delta"].to_numpy(dtype=float)

        realized_inj = np.where(realized > 0.0, realized, 0.0)
        realized_wd = np.where(realized < 0.0, realized, 0.0)
        realized_net = realized.copy()

        projected_inj = np.where(projected > 0.0, projected, 0.0)
        projected_wd = np.where(projected < 0.0, projected, 0.0)
        projected_net = projected.copy()

        vals = []
        for arr in [realized_inj, realized_wd, realized_net, projected_inj, projected_wd, projected_net]:
            vals.append(arr[np.isfinite(arr)])
        scale, scale_label = choose_display_scale(np.concatenate(vals))

        fig, ax = plt.subplots(figsize=(13, 5))

        ax.bar(x, realized_inj / scale, width=0.55, label="Realized injection")
        ax.bar(x, realized_wd / scale, width=0.55, label="Realized withdrawal")
        ax.plot(x, realized_net / scale, linewidth=2.0, linestyle="-", color="black", label="Realized net")

        ax.bar(x, projected_inj / scale, width=0.55, hatch="//", fill=False, edgecolor="tab:blue", label="Projected injection")
        ax.bar(x, projected_wd / scale, width=0.55, hatch="//", fill=False, edgecolor="tab:orange", label="Projected withdrawal")
        ax.plot(x, projected_net / scale, linewidth=2.0, linestyle="--", color="black", label="Projected net")

        if cfg.rolling_valuation is not None:
            ax.axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", label="Valuation date")

        _apply_time_axis_format(ax, x, "datetime")
        ax.set_title(f"Deltas from inventory path: {rolling_result.state.contract_name} / {scenario_name}")
        ax.set_xlabel("Time")
        ax.set_ylabel(f"Delta [{scale_label}]")
        ax.legend(ncol=2)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        if cfg.outputs.save_charts:
            fig.savefig(outdir / f"rolling_delta_{rolling_result.state.contract_name}.png", bbox_inches="tight")
        if cfg.outputs.show_charts:
            plt.show()
        plt.close(fig)
        return

    step_times = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    realized = df["realized_delta"].to_numpy(dtype=float)
    projected = df["projected_delta"].to_numpy(dtype=float)

    labels_r, r_inj, r_wd, r_net = _monthly_bucket_from_step_series_split(
        step_times, realized, cfg.timeline.day_start_hour
    )
    labels_p, p_inj, p_wd, p_net = _monthly_bucket_from_step_series_split(
        step_times, projected, cfg.timeline.day_start_hour
    )

    all_labels = []
    seen = set()
    for lab in labels_r + labels_p:
        if lab not in seen:
            seen.add(lab)
            all_labels.append(lab)

    def _map_series(labels_src: list[str], vals_src: Array) -> Array:
        mp = {lab: 0.0 for lab in all_labels}
        for lab, val in zip(labels_src, vals_src):
            mp[lab] = float(val)
        return np.array([mp[lab] for lab in all_labels], dtype=float)

    r_inj_f = _map_series(labels_r, r_inj)
    r_wd_f = _map_series(labels_r, r_wd)
    r_net_f = _map_series(labels_r, r_net)

    p_inj_f = _map_series(labels_p, p_inj)
    p_wd_f = _map_series(labels_p, p_wd)
    p_net_f = _map_series(labels_p, p_net)

    scale, scale_label = choose_display_scale(
        np.concatenate([r_inj_f, r_wd_f, r_net_f, p_inj_f, p_wd_f, p_net_f])
    )

    x = np.arange(len(all_labels), dtype=float)
    width = 0.55

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.bar(x, r_inj_f / scale, width=width, color="tab:blue", label="Realized injection")
    ax.bar(x, r_wd_f / scale, width=width, color="tab:orange", label="Realized withdrawal")
    _plot_net_segments(ax, x, r_net_f / scale, seg_width=width * 0.55, color="black", lw=2.6)

    ax.bar(
        x,
        p_inj_f / scale,
        width=width * 0.75,
        hatch="//",
        fill=False,
        edgecolor="tab:blue",
        linewidth=1.8,
        label="Projected injection",
    )
    ax.bar(
        x,
        p_wd_f / scale,
        width=width * 0.75,
        hatch="//",
        fill=False,
        edgecolor="tab:orange",
        linewidth=1.8,
        label="Projected withdrawal",
    )
    for x0, y0 in zip(x, p_net_f / scale):
        ax.hlines(
            y0,
            x0 - width * 0.28,
            x0 + width * 0.28,
            linewidth=2.6,
            linestyles="--",
            colors="black",
        )

    ax.axhline(0.0, color="black", linewidth=0.8)

    if cfg.rolling_valuation is not None:
        val_month_label = (cfg.rolling_valuation.valuation_date - pd.to_timedelta(cfg.timeline.day_start_hour, unit="h")).strftime("%b %Y")
        if val_month_label in all_labels:
            idx = all_labels.index(val_month_label)
            ax.axvline(idx, linewidth=1.2, linestyle="-", color="tab:blue", label="Valuation date")

    ax.set_xticks(x)
    ax.set_xticklabels(all_labels, rotation=45, ha="right")
    ax.set_title(f"Deltas from inventory path: {rolling_result.state.contract_name} / {scenario_name}")
    ax.set_xlabel("Month")
    ax.set_ylabel(f"Delta [{scale_label}]")
    ax.legend(ncol=2)
    ax.grid(True, axis="both", alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_delta_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_rolling_fifo_valuation_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    if not cfg.outputs.accounting_enabled or not cfg.outputs.fifo_valuation_charts:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.fifo_valuation_df
    if df.empty:
        return

    x = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    scenario_name = rolling_result.state.scenario_name

    qty_vals = np.concatenate([
        df["realized_fifo_inventory_qty"].to_numpy(dtype=float)[np.isfinite(df["realized_fifo_inventory_qty"].to_numpy(dtype=float))],
        df["projected_fifo_inventory_qty"].to_numpy(dtype=float)[np.isfinite(df["projected_fifo_inventory_qty"].to_numpy(dtype=float))],
    ])
    qty_scale, qty_label = choose_display_scale(qty_vals if len(qty_vals) > 0 else np.array([0.0]))

    val_vals = np.concatenate([
        df["realized_fifo_inventory_value"].to_numpy(dtype=float)[np.isfinite(df["realized_fifo_inventory_value"].to_numpy(dtype=float))],
        df["projected_fifo_inventory_value"].to_numpy(dtype=float)[np.isfinite(df["projected_fifo_inventory_value"].to_numpy(dtype=float))],
        df["realized_mtm_inventory_value"].to_numpy(dtype=float)[np.isfinite(df["realized_mtm_inventory_value"].to_numpy(dtype=float))],
        df["projected_mtm_inventory_value"].to_numpy(dtype=float)[np.isfinite(df["projected_mtm_inventory_value"].to_numpy(dtype=float))],
    ])
    val_scale, val_label = choose_display_scale(val_vals if len(val_vals) > 0 else np.array([0.0]))

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

    axes[0].plot(
        x,
        df["realized_fifo_inventory_qty"].to_numpy(dtype=float) / qty_scale,
        linewidth=2.0,
        linestyle="-",
        color="tab:blue",
        label="Realized FIFO inventory quantity",
    )
    axes[0].plot(
        x,
        df["projected_fifo_inventory_qty"].to_numpy(dtype=float) / qty_scale,
        linewidth=2.0,
        linestyle="--",
        color="tab:blue",
        label="Projected FIFO inventory quantity",
    )
    if cfg.rolling_valuation is not None:
        axes[0].axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", color="tab:blue", label="Valuation date")
    axes[0].set_ylabel(f"Quantity [{qty_label}]")
    axes[0].set_title(f"FIFO inventory valuation: {rolling_result.state.contract_name} / {scenario_name}")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        x,
        df["realized_fifo_inventory_value"].to_numpy(dtype=float) / val_scale,
        linewidth=2.0,
        linestyle="-",
        color="tab:blue",
        label="Realized FIFO book value",
    )
    axes[1].plot(
        x,
        df["projected_fifo_inventory_value"].to_numpy(dtype=float) / val_scale,
        linewidth=2.0,
        linestyle="--",
        color="tab:blue",
        label="Projected FIFO book value",
    )
    axes[1].plot(
        x,
        df["realized_mtm_inventory_value"].to_numpy(dtype=float) / val_scale,
        linewidth=2.0,
        linestyle="-",
        color="tab:orange",
        label="Realized MTM value",
    )
    axes[1].plot(
        x,
        df["projected_mtm_inventory_value"].to_numpy(dtype=float) / val_scale,
        linewidth=2.0,
        linestyle="--",
        color="tab:orange",
        label="Projected MTM value",
    )
    if cfg.rolling_valuation is not None:
        axes[1].axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", color="tab:blue", label="Valuation date")
    axes[1].set_ylabel(f"Value [{val_label}]")
    axes[1].set_xlabel("Time")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    _apply_time_axis_format(axes[1], x, _time_axis_style(rolling_result.setup.residual_contract_grid))

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_fifo_valuation_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_rolling_cashflow_chart(cfg: RunConfig, rolling_result: RollingValuationResult) -> None:
    if not cfg.outputs.accounting_enabled:
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    df = rolling_result.stitched_cashflow_df
    x = pd.DatetimeIndex(pd.to_datetime(df["time"]))
    scenario_name = rolling_result.state.scenario_name

    metric_specs = [
        ("injection cashflow", "cumulative_injection_cashflow"),
        ("withdrawal cashflow", "cumulative_withdrawal_cashflow"),
        ("trade cashflow", "cumulative_trade_cashflow"),
        ("gross realized PnL", "cumulative_realized_fifo_pnl"),
        ("financing cashflow", "cumulative_financing_cashflow"),
        ("tolling cashflow", "cumulative_tolling_cashflow"),
        ("degradation cashflow", "cumulative_degradation_cashflow"),
        ("net realized PnL", "cumulative_net_realized_pnl"),
        ("net cashflow", "cumulative_net_cashflow"),
    ]

    vals = []
    for _, col in metric_specs:
        for prefix in ["realized", "projected"]:
            arr = df[f"{prefix}_{col}"].to_numpy(dtype=float)
            vals.append(arr[np.isfinite(arr)])
    non_empty = [v for v in vals if len(v) > 0]
    if len(non_empty) == 0:
        return

    scale, scale_label = choose_display_scale(np.concatenate(non_empty))

    fig, ax = plt.subplots(figsize=(13, 5))

    for label, col in metric_specs:
        realized_arr = df[f"realized_{col}"].to_numpy(dtype=float) / scale
        projected_arr = df[f"projected_{col}"].to_numpy(dtype=float) / scale

        line_realized, = ax.plot(
            x,
            realized_arr,
            linewidth=2.2 if "net" in label else 2.0,
            linestyle="-",
            label=f"Realized cumulative {label}",
        )
        ax.plot(
            x,
            projected_arr,
            linewidth=2.2 if "net" in label else 2.0,
            linestyle="--",
            color=line_realized.get_color(),
            label=f"Projected cumulative {label}",
        )

    if cfg.rolling_valuation is not None:
        ax.axvline(cfg.rolling_valuation.valuation_date, linewidth=1.2, linestyle="-", label="Valuation date")

    _apply_time_axis_format(ax, x, _time_axis_style(rolling_result.setup.residual_contract_grid))

    ax.set_title(f"Rolling cashflow view: {rolling_result.state.contract_name} / {scenario_name}")
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Cashflow / PnL [{scale_label}]")
    ax.legend(ncol=2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / f"rolling_cashflow_{rolling_result.state.contract_name}.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def plot_all_rolling_results(cfg: RunConfig, rolling_results: dict[str, RollingValuationResult]) -> None:
    if not rolling_results:
        return

    for _, rr in rolling_results.items():
        plot_rolling_price_chart(cfg, rr)
        plot_rolling_inventory_chart(cfg, rr)
        plot_rolling_delta_chart(cfg, rr)
        plot_rolling_fifo_valuation_chart(cfg, rr)
        plot_rolling_cashflow_chart(cfg, rr)

def build_parameter_sensitivities(user_run_config: dict, base_cfg: RunConfig) -> dict[str, pd.DataFrame]:
    if not base_cfg.outputs.parameter_sensitivities:
        return {}

    grids = base_cfg.execution.sensitivity_grids
    if grids is None or len(grids) == 0:
        return {}

    tracker = ProgressTracker(enabled=base_cfg.outputs.progress)
    contract_names = base_cfg.execution.compare_contracts
    results_by_param: dict[str, list[dict]] = {}

    for param_name, values in grids.items():
        tracker.stage(f"Sensitivity analysis: {param_name}")
        param_records: list[dict] = []

        for val in tracker.iterator(values, desc=f"Sensitivity {param_name}", total=len(values)):
            cfg_dict = copy.deepcopy(user_run_config)

            cfg_dict["outputs"].update({
                "inventory_charts": False,
                "delta_charts": False,
                "histograms": False,
                "value_comparison": False,
                "crosscheck_tables": False,
                "spot_path_charts": False,
                "parameter_sensitivities": False,
                "show_charts": False,
                "save_charts": False,
                "fifo_valuation_charts": False,
                "cumulative_cashflow_charts": False,
            })

            if param_name not in cfg_dict["market"]:
                raise ValueError(f"Sensitivity parameter '{param_name}' not found in market config")

            cfg_dict["market"][param_name] = float(val)

            sens_cfg = normalize_run_config(cfg_dict)
            sens_market = build_market_scenarios_from_config(sens_cfg, progress=ProgressTracker(False))
            sens_grids = build_contract_grids_from_config(sens_cfg, progress=ProgressTracker(False))
            sens_results = value_contracts_across_scenarios(
                cfg=sens_cfg,
                contract_grids=sens_grids,
                market_scenarios=sens_market,
                basis_order=3,
                progress=ProgressTracker(False),
            )

            for contract in contract_names:
                for scenario, r in sens_results[contract].items():
                    param_records.append({
                        "parameter": param_name,
                        "parameter_value": float(val),
                        "contract": contract,
                        "scenario": scenario,
                        "value": float(r.value),
                    })

        results_by_param[param_name] = param_records

    return {k: pd.DataFrame(v) for k, v in results_by_param.items()}

def print_parameter_sensitivities(sensitivity_results: dict[str, pd.DataFrame]) -> None:
    for param_name, df in sensitivity_results.items():
        print()
        print(f"Sensitivity results: {param_name}")
        out = df.copy()
        out["value"] = out["value"].round(4)
        print(out.to_string(index=False))

def plot_parameter_sensitivities(cfg: RunConfig, sensitivity_results: dict[str, pd.DataFrame]) -> None:
    if not cfg.outputs.parameter_sensitivities:
        return

    if not sensitivity_results:
        print("No sensitivity results found.")
        return

    set_report_plot_style()
    outdir = _ensure_output_dir(cfg)

    params = list(sensitivity_results.keys())
    all_vals = np.concatenate([df["value"].to_numpy(dtype=float) for df in sensitivity_results.values()])
    scale, scale_label = choose_display_scale(all_vals)

    fig, axes = plt.subplots(len(params), 1, figsize=(11, 4 * len(params)))
    if len(params) == 1:
        axes = [axes]

    for ax, param_name in zip(axes, params):
        df = sensitivity_results[param_name].copy()
        df["value_scaled"] = df["value"] / scale

        for (contract, scenario), sub in df.groupby(["contract", "scenario"]):
            sub = sub.sort_values("parameter_value")
            ax.plot(
                sub["parameter_value"],
                sub["value_scaled"],
                marker="o",
                linewidth=2,
                label=f"{contract} / {scenario}",
            )

        ax.set_title(f"Sensitivity: {param_name}")
        ax.set_xlabel(param_name)
        ax.set_ylabel(f"Gross value [{scale_label}]")
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2)

    fig.tight_layout()
    if cfg.outputs.save_charts:
        fig.savefig(outdir / "parameter_sensitivities.png", bbox_inches="tight")
    if cfg.outputs.show_charts:
        plt.show()
    plt.close(fig)

def run_asset_study(user_run_config: dict) -> dict[str, object]:
    t0 = time.time()

    cfg = normalize_run_config(user_run_config)
    tracker = ProgressTracker(enabled=cfg.outputs.progress)

    tracker.stage("[1/8] Building market scenarios")
    market_scenarios = build_market_scenarios_from_config(cfg, progress=tracker)

    tracker.stage("[2/8] Building contract grids")
    contract_grids = build_contract_grids_from_config(cfg, progress=tracker)

    tracker.stage("[3/8] Valuing contracts")
    results = value_contracts_across_scenarios(
        cfg=cfg,
        contract_grids=contract_grids,
        market_scenarios=market_scenarios,
        basis_order=3,
        progress=tracker,
    )

    tracker.stage("[4/8] Producing diagnostics and tables")
    print_crosscheck_tables(cfg, contract_grids, results)
    summarize_valuation_results(results)

    tracker.stage("[5/8] Producing static charts")
    plot_market_scenarios(cfg, market_scenarios)
    plot_value_comparison(cfg, results)
    plot_inventory_comparison(cfg, contract_grids, results)
    plot_delta_comparison(cfg, contract_grids, results)
    plot_histograms(cfg, contract_grids, market_scenarios, results)

    tracker.stage("[6/8] Running accounting suite")
    accounting = run_accounting_suite(cfg, contract_grids, market_scenarios, results)

    tracker.stage("[7/8] Running rolling valuation extension")
    rolling_results = run_rolling_extension(
        cfg=cfg,
        contract_grids=contract_grids,
        market_scenarios=market_scenarios,
        results=results,
    )
    plot_all_rolling_results(cfg, rolling_results)

    tracker.stage("[8/8] Parameter sensitivities")
    sensitivity_results = build_parameter_sensitivities(user_run_config, cfg)
    print_parameter_sensitivities(sensitivity_results)
    plot_parameter_sensitivities(cfg, sensitivity_results)

    elapsed = time.time() - t0
    tracker.stage(f"Finished in {elapsed:.2f} seconds")

    return {
        "config": cfg,
        "market_scenarios": market_scenarios,
        "contract_grids": contract_grids,
        "results": results,
        "accounting": accounting,
        "rolling_results": rolling_results,
        "sensitivity_results": sensitivity_results,
        "elapsed_seconds": elapsed,
    }

from dataclasses import dataclass
from typing import Any, Iterable

from pathlib import Path

from typing import Any, Callable

import numpy as np

import pandas as pd

@dataclass
class ProgressTracker:
    enabled: bool = True

    def stage(self, text: str) -> None:
        if self.enabled:
            print(text)

    def iterator(self, iterable: Iterable[Any], desc: str | None = None, total: int | None = None):
        if self.enabled and desc:
            print(desc)
        return iterable
    enabled: bool = True

    def stage(self, text: str) -> None:
        if self.enabled:
            print(text)

    def iterator(self, iterable, desc: str | None = None, total: int | None = None):
        if self.enabled and desc is not None:
            print(desc)
        return iterable
