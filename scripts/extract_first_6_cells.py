import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CANDIDATES = [
    PROJECT_ROOT / "notebooks/LSMC_storage_dynamic_20260402_JBR.ipynb",
    PROJECT_ROOT / "results/LSMC_storage_dynamic_20260402_JBR.ipynb",
]

OUT_PATH = PROJECT_ROOT / "results/first_6_cells_dump.txt"


def _find_notebook() -> Path:
    for p in CANDIDATES:
        if p.exists():
            return p

    # fallback: find first matching ipynb anywhere under project
    matches = list(Path(".").rglob("LSMC_storage_dynamic_20260402_JBR.ipynb"))
    if matches:
        return matches[0]

    raise FileNotFoundError(
        "Notebook not found. Checked: "
        + ", ".join(str(p) for p in CANDIDATES)
    )


def main() -> None:
    nb_path = _find_notebook()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])[:6]

    lines: list[str] = [f"Source notebook: {nb_path}\n\n"]
    for i, cell in enumerate(cells, start=1):
        cell_type = cell.get("cell_type", "unknown")
        source = "".join(cell.get("source", []))
        lines.append(f"{'='*80}\nCELL {i} ({cell_type})\n{'='*80}\n")
        lines.append(source if source.endswith("\n") else source + "\n")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote: {OUT_PATH}")


if __name__ == "__main__":
    main()