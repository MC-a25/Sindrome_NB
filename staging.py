"""Mapeo de la escala de Pikula et al. (2017) a las clases/estadios del modelo.

histoSum = suma ponderada de los 11 grados binarios. Rango teorico: -20 a 130.
Agrupamos el continuo en 4 estadios ordinales (ver docs/revision_literatura.md).
"""
from __future__ import annotations

import csv
from pathlib import Path

from . import config

# Pesos oficiales de Pikula et al. (2017), Tabla 1.
PIKULA_WEIGHTS: dict[str, int] = {
    "g1": 1,    # colonizacion superficial
    "g2": 2,    # foliculo piloso
    "g3": 2,    # glandula sebacea
    "g4": 6,    # erosion en copa unica
    "g5": 12,   # erosiones multiples/confluentes
    "g6": 13,   # ruptura membrana basal
    "g7": 19,   # invasion espesor completo
    "g8": 20,   # inflamacion
    "g9": 25,   # necrosis
    "g10": 30,  # infarto
    "g11": -20, # secuestro fungico (curacion)
}

# Cortes de histoSum -> estadio. [limite_superior_inclusivo).
STAGE_CUTS = [
    (1, 0),    # histoSum <= 1  -> estadio 0
    (18, 1),   # 2..18          -> estadio 1
    (44, 2),   # 19..44         -> estadio 2
    (float("inf"), 3),  # >=45  -> estadio 3
]


def histosum_from_grades(grades: dict[str, int]) -> int:
    """Calcula histoSum a partir de un dict {grade: 0|1}.

    Regla de Pikula: una erosion unica (g4,+6) se cuenta automaticamente cuando
    hay erosiones multiples/confluentes (g5).
    """
    g = dict(grades)
    if g.get("g5", 0) == 1:
        g["g4"] = 1
    return sum(PIKULA_WEIGHTS[k] * int(v) for k, v in g.items() if k in PIKULA_WEIGHTS)


def stage_from_histosum(histosum: float) -> int:
    """Convierte un histoSum continuo en una clase ordinal 0..3."""
    for upper, stage in STAGE_CUTS:
        if histosum <= upper:
            return stage
    return config.NUM_CLASSES - 1


def load_pikula_grades(path: Path | None = None) -> list[dict[str, str]]:
    """Carga la tabla de grados de Pikula desde el CSV."""
    path = path or config.PIKULA_GRADES
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


if __name__ == "__main__":
    # Verificacion rapida con los ejemplos del paper.
    ejemplo = {"g1": 1, "g5": 1, "g6": 1}  # paper: 1 + (6 auto) + 12 + 13 = 32
    hs = histosum_from_grades(ejemplo)
    print(f"Ejemplo paper -> histoSum={hs} (esperado 32), estadio={stage_from_histosum(hs)}")
    assert hs == 32, hs
    print("stage_from_histosum(1) =", stage_from_histosum(1))    # 0
    print("stage_from_histosum(31) =", stage_from_histosum(31))  # 2
    print("stage_from_histosum(70) =", stage_from_histosum(70))  # 3
    print("OK")
