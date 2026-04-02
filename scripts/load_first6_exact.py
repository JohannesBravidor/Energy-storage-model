from __future__ import annotations

import json
from pathlib import Path
from IPython.core.interactiveshell import InteractiveShell


NOTEBOOK = Path("results/LSMC_storage_dynamic_20260402_JBR.ipynb")
REQUIRED = {"timeline", "market", "monte_carlo", "contracts", "outputs", "execution"}


def _is_full_run_config(obj: object) -> bool:
    return isinstance(obj, dict) and REQUIRED.issubset(set(obj.keys()))


def load_first6_exact_config() -> dict:
    if not NOTEBOOK.exists():
        raise FileNotFoundError(f"Notebook not found: {NOTEBOOK}")

    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])[:6]

    shell = InteractiveShell.instance()
    ns: dict = {}
    shell.user_ns = ns

    for i, cell in enumerate(cells, start=1):
        if cell.get("cell_type") != "code":
            continue
        code = "".join(cell.get("source", []))
        result = shell.run_cell(code, store_history=False)
        if result.error_in_exec:
            raise RuntimeError(f"Cell {i} failed: {result.error_in_exec}")

    # 1) Preferred names
    for name in ("user_run_config", "run_config", "cfg", "config"):
        if name in ns and _is_full_run_config(ns[name]):
            print(f"Using notebook variable: {name}")
            return ns[name]

    # 2) Any full dict in namespace
    for name, value in ns.items():
        if _is_full_run_config(value):
            print(f"Using notebook dict candidate: {name}")
            return value

    # 3) Assemble from component dicts (no defaults added)
    components: dict[str, dict] = {}
    for key in REQUIRED:
        if key in ns and isinstance(ns[key], dict):
            components[key] = ns[key]

    if REQUIRED.issubset(components.keys()):
        print("Using assembled config from component dicts in first 6 cells.")
        return {k: components[k] for k in ["timeline", "market", "monte_carlo", "contracts", "outputs", "execution"]}

    dict_names = [k for k, v in ns.items() if isinstance(v, dict)]
    raise RuntimeError(
        "No run config found in first 6 cells. "
        f"Dict variables found: {dict_names}. "
        "Define `user_run_config` or define all component dicts: "
        "timeline, market, monte_carlo, contracts, outputs, execution."
    )


if __name__ == "__main__":
    cfg = load_first6_exact_config()
    print("Loaded config keys:", list(cfg.keys()))