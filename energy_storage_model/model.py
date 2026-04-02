def run_storage_dispatch(prices, config):
    import pandas as pd

    # Initialize variables
    time_steps = len(prices)
    soc = config.initial_soc_mwh  # State of Charge in MWh
    cashflow = []

    for hour in range(time_steps):
        price = prices[hour]
        if soc < config.energy_mwh:  # Can charge
            charge_amount = min(config.power_mw, config.energy_mwh - soc)
            soc += charge_amount
            cashflow.append(-charge_amount * price)  # Cost of charging
        elif soc > 0:  # Can discharge
            discharge_amount = min(config.power_mw, soc)
            soc -= discharge_amount
            cashflow.append(discharge_amount * price)  # Revenue from discharging
        else:
            cashflow.append(0)  # No action

    # Create a DataFrame to hold results
    results = pd.DataFrame({
        'hour': range(time_steps),
        'price_eur': prices,
        'state_of_charge_mwh': [config.initial_soc_mwh + (sum(cashflow[:i]) / price if price > 0 else 0) for i, price in enumerate(prices)],
        'cashflow_eur': cashflow
    })

    return results