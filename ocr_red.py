"""Clasificador neuronal de caracteres de matrícula."""
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
import numpy as np

from placas import ALFABETO, descriptor

PESOS = Path(__file__).resolve().with_name("ocr_caracteres.pt")
PESOS_AJUSTADOS = PESOS.with_name("ocr_ajustado.pt")


def modelo_caracteres():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 4 * 3, 96), nn.ReLU(), nn.Linear(96, len(ALFABETO)),
    )


@lru_cache(maxsize=2)
def cargar_red(pesos=PESOS):
    red = modelo_caracteres()
    red.load_state_dict(torch.load(pesos, map_location="cpu", weights_only=True))
    return red.eval()


def reconocer_glifos(glifos, pesos=PESOS):
    datos = np.stack([descriptor(glifo) for glifo in glifos]).reshape(-1, 1, 34, 24)
    with torch.inference_mode():
        logitos = cargar_red(pesos)(torch.from_numpy(datos))
        return torch.softmax(logitos / 1.45, dim=1).numpy()
