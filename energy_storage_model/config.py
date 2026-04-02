class StorageConfig:
    def __init__(self, power_mw: float, energy_mwh: float, round_trip_efficiency: float, max_cycles_per_day: float, initial_soc_mwh: float) -> None:
        self.power_mw = power_mw
        self.energy_mwh = energy_mwh
        self.round_trip_efficiency = round_trip_efficiency
        self.max_cycles_per_day = max_cycles_per_day
        self.initial_soc_mwh = initial_soc_mwh

    def __repr__(self) -> str:
        return (f"StorageConfig(power_mw={self.power_mw}, energy_mwh={self.energy_mwh}, "
                f"round_trip_efficiency={self.round_trip_efficiency}, max_cycles_per_day={self.max_cycles_per_day}, "
                f"initial_soc_mwh={self.initial_soc_mwh})")