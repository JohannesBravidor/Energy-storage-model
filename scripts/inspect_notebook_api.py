import inspect
from energy_storage_model import notebook_imports as nb

targets = [
    "normalize_run_config",
    "build_market_scenarios_from_config",
    "run_asset_study",
]

for name in targets:
    fn = getattr(nb, name, None)
    print(f"\n{name}:")
    if fn is None:
        print("  NOT FOUND")
        continue
    print("  signature:", inspect.signature(fn))
    doc = inspect.getdoc(fn)
    print("  doc:", doc.splitlines()[0] if doc else "None")