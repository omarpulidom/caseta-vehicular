"""Datos de inspección del preprocesamiento y la segmentación."""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PasoOCR:
    titulo: str
    imagen: np.ndarray
    detalle: str = ""
    segmentacion: np.ndarray | None = None
    glifos: np.ndarray | None = None
    lecturas: list[str] = field(default_factory=list)
    evaluada: bool = False
