"""Cuantificacion de area de fluorescencia UV en imagenes de ala (equivalente a countcolors).

Replica en Python el metodo del paquete de R `countcolors` (Hooper et al. 2020,
J Wildlife Diseases, DOI 10.7589/2019-09-231): sobre una foto del ala transiluminada
con UV de onda larga (366-385 nm), las erosiones en copa con *Pseudogymnoascus
destructans* emiten una fluorescencia naranja-amarilla. Se cuenta la fraccion de
pixeles del ala cuyo color cae en un rango RGB dado, excluyendo el fondo.

Esta fraccion (porcentaje de area con fluorescencia) se usa como **biomarcador
adicional** de la rama clinica (ver docs/estado_del_arte.md, seccion 3.2).

Uso CLI:
    # una imagen
    python -m src.uv_quant --image data/images/2/foto.png
    # un directorio -> escribe un CSV con la fraccion por imagen
    python -m src.uv_quant --dir data/images --out data/uv_area.csv

Rango RGB por defecto tomado del vignette oficial de countcolors (valores 0-1):
    lower = (0.223, 0.222, 0.210)   upper = (0.411, 0.486, 0.501)
    fondo (blanco) excluido:        bg_lower = (0.8, 0.8, 0.8)  bg_upper = (1,1,1)
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# Rango de fluorescencia naranja-amarilla (RGB normalizado 0-1), del vignette countcolors.
DEFAULT_LOWER = (0.223, 0.222, 0.210)
DEFAULT_UPPER = (0.411, 0.486, 0.501)
# Fondo a excluir (blanco uniforme tras enmascarar el ala en GIMP/Photoshop).
DEFAULT_BG_LOWER = (0.8, 0.8, 0.8)
DEFAULT_BG_UPPER = (1.0, 1.0, 1.0)


@dataclass
class UVResult:
    fluorescence_fraction: float   # pixeles fluorescentes / pixeles del ala (0..1)
    wing_pixels: int               # pixeles del ala (no fondo)
    fluorescent_pixels: int        # pixeles dentro del rango de fluorescencia

    @property
    def percent(self) -> float:
        return self.fluorescence_fraction * 100.0


def _in_box(rgb: np.ndarray, lower, upper) -> np.ndarray:
    """Mascara booleana: pixeles dentro del cubo RGB [lower, upper]."""
    lo = np.asarray(lower, dtype=np.float32)
    hi = np.asarray(upper, dtype=np.float32)
    return np.all((rgb >= lo) & (rgb <= hi), axis=-1)


def quantify_uv_area(
    image_path: str | Path,
    lower=DEFAULT_LOWER,
    upper=DEFAULT_UPPER,
    bg_lower=DEFAULT_BG_LOWER,
    bg_upper=DEFAULT_BG_UPPER,
) -> UVResult:
    """Calcula la fraccion del ala con fluorescencia UV (equivalente a countColors).

    El fondo (rango bg) se excluye del denominador; solo cuentan los pixeles del ala.
    """
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0   # HxWx3 en [0,1]
    flat = arr.reshape(-1, 3)

    background = _in_box(flat, bg_lower, bg_upper)
    wing = ~background
    wing_count = int(wing.sum())
    if wing_count == 0:
        return UVResult(0.0, 0, 0)

    fluorescent = _in_box(flat, lower, upper) & wing
    fl_count = int(fluorescent.sum())
    return UVResult(fl_count / wing_count, wing_count, fl_count)


def quantify_directory(
    images_dir: str | Path,
    out_csv: str | Path | None = None,
    **kwargs,
) -> list[dict]:
    """Recorre data/images/<stage>/*.png y cuantifica la fraccion UV de cada imagen.

    Devuelve una lista de dicts y, si out_csv, escribe un CSV con columnas:
    path, stage, uv_fraction, uv_percent, wing_pixels, fluorescent_pixels.
    """
    images_dir = Path(images_dir)
    rows: list[dict] = []
    exts = {".png", ".jpg", ".jpeg"}
    for stage_dir in sorted(p for p in images_dir.iterdir() if p.is_dir()):
        stage = stage_dir.name
        for img_path in sorted(stage_dir.iterdir()):
            if img_path.suffix.lower() not in exts:
                continue
            res = quantify_uv_area(img_path, **kwargs)
            rows.append({
                "path": str(img_path),
                "stage": stage,
                "uv_fraction": round(res.fluorescence_fraction, 6),
                "uv_percent": round(res.percent, 4),
                "wing_pixels": res.wing_pixels,
                "fluorescent_pixels": res.fluorescent_pixels,
            })

    if out_csv and rows:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def enrich_clinical_csv(
    clinical_csv: str | Path,
    images_dir: str | Path,
    out_csv: str | Path,
    **kwargs,
) -> None:
    """Reemplaza la columna 'uv_area' de un CSV clinico por la medicion REAL de las
    imagenes (cuando existan), promediando por estadio.

    Flujo recomendado cuando ya tengas imagenes UV reales:
        1. python -m src.clinical_data --out data/clinical_dataset.csv
        2. python -m src.uv_quant --dir data/images --out data/uv_area.csv
        3. enrich_clinical_csv(...)  -> sustituye uv_area sintetico por el medido.
    """
    import pandas as pd

    df = pd.read_csv(clinical_csv)
    measured = quantify_directory(images_dir, **kwargs)
    if not measured:
        print("No se encontraron imagenes; se deja uv_area sin cambios.")
        df.to_csv(out_csv, index=False)
        return

    mdf = pd.DataFrame(measured)
    mdf["stage"] = mdf["stage"].astype(int)
    per_stage = mdf.groupby("stage")["uv_percent"].mean().to_dict()
    df["uv_area"] = df["stage"].map(per_stage).fillna(df.get("uv_area"))
    df.to_csv(out_csv, index=False)
    print(f"uv_area actualizado con mediciones reales por estadio: {per_stage}")
    print(f"Escrito {out_csv}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Cuantifica el area de fluorescencia UV (equivalente a countcolors)."
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", type=Path, help="Una sola imagen a cuantificar.")
    g.add_argument("--dir", type=Path, help="Directorio data/images/<stage>/.")
    p.add_argument("--out", type=Path, default=None, help="CSV de salida (modo --dir).")
    p.add_argument("--lower", type=float, nargs=3, default=list(DEFAULT_LOWER))
    p.add_argument("--upper", type=float, nargs=3, default=list(DEFAULT_UPPER))
    args = p.parse_args()

    if args.image:
        res = quantify_uv_area(args.image, lower=tuple(args.lower), upper=tuple(args.upper))
        print(f"{args.image}")
        print(f"  area con fluorescencia UV: {res.percent:.3f}%  "
              f"({res.fluorescent_pixels}/{res.wing_pixels} px del ala)")
    else:
        rows = quantify_directory(
            args.dir, args.out, lower=tuple(args.lower), upper=tuple(args.upper)
        )
        print(f"Procesadas {len(rows)} imagenes.")
        if args.out:
            print(f"CSV escrito en {args.out}")
        for r in rows[:10]:
            print(f"  [{r['stage']}] {Path(r['path']).name}: {r['uv_percent']}%")


if __name__ == "__main__":
    main()
