"""Comprueba la entrega sellada en un directorio temporal."""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from publicacion import load_package, materialize, preflight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    records = load_package(args.archive.resolve())
    with tempfile.TemporaryDirectory(prefix="botrytis-verificacion-") as d:
        temp = Path(d)
        code = temp / "proyecto"
        materialize(records, code)
        preflight(records, code, temp)
    print(f"Entrega verificada: {len(records)} archivos.")


if __name__ == "__main__":
    main()
