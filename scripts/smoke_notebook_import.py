from energy_storage_model import notebook_imports as nb

print("Imported notebook_imports successfully.")
print("Has run_asset_study:", hasattr(nb, "run_asset_study"))
print("Has normalize_run_config:", hasattr(nb, "normalize_run_config"))
print("Has build_market_scenarios_from_config:", hasattr(nb, "build_market_scenarios_from_config"))