import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = PROJECT_ROOT / "results/LSMC_storage_dynamic_20260402_JBR.ipynb"
OUT_PATH = PROJECT_ROOT / "energy_storage_model/notebook_first6.py"


def main() -> None:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])[:6]

    out: list[str] = [
        f"# Verbatim extraction of first 6 cells from: {NB_PATH.name}\n\n"
    ]

    for i, cell in enumerate(cells, start=1):
        out.append(f"# ===== CELL {i} ({cell.get('cell_type')}) =====\n")
        if cell.get("cell_type") == "code":
            src = "".join(cell.get("source", []))
            out.append(src if src.endswith("\n") else src + "\n")
        else:
            # keep markdown as comments
            md = "".join(cell.get("source", []))
            for line in md.splitlines():
                out.append(f"# {line}\n")
            out.append("\n")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("".join(out), encoding="utf-8")
    print(f"Wrote: {OUT_PATH}")


if __name__ == "__main__":
    main()