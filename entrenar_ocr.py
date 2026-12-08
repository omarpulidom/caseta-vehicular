"""Entrena el clasificador de caracteres sobre glifos sintéticos aumentado con ruido."""
import cv2 as cv
import numpy as np
import torch
from torch import nn

from ocr_red import PESOS, modelo_caracteres
from placas import ALFABETO, descriptor, imagenes_plantilla


def aumentar(glifo, rng):
    x, y, w, h = cv.boundingRect(glifo)
    glifo = glifo[y:y+h, x:x+w]
    alto = rng.integers(23, 65)
    ancho = max(4, round(w * alto / h * rng.uniform(0.70, 1.32)))
    glifo = cv.resize(glifo, (ancho, alto), interpolation=cv.INTER_AREA)
    glifo = cv.copyMakeBorder(glifo, 12, 12, 12, 12, cv.BORDER_CONSTANT)
    if rng.random() < .40:
        operacion = cv.MORPH_DILATE if rng.random() < .58 else cv.MORPH_ERODE
        glifo = cv.morphologyEx(glifo, operacion, np.ones((2, 2), np.uint8))
    matriz = cv.getRotationMatrix2D((glifo.shape[1] / 2, glifo.shape[0] / 2),
                                   rng.uniform(-10, 10), 1.0)
    matriz[0, 1] += rng.uniform(-.11, .11)
    glifo = cv.warpAffine(glifo, matriz, (glifo.shape[1], glifo.shape[0]))
    if rng.random() < .43:
        glifo = cv.GaussianBlur(glifo, (3, 3), rng.uniform(.7, 1.5))
    _, glifo = cv.threshold(glifo, rng.integers(70, 170), 255, cv.THRESH_BINARY)
    if rng.random() < .22:
        cx, cy = rng.integers(10, ancho + 10), rng.integers(10, alto + 10)
        cv.circle(glifo, (int(cx), int(cy)), int(rng.integers(1, 4)), 0, -1)
    x, y, w, h = cv.boundingRect(glifo)
    return descriptor(glifo[y:y+h, x:x+w]) if w and h else None


def main():
    rng = np.random.default_rng(2026)
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    datos, clases = [], []
    por_letra = dict(imagenes_plantilla())
    for clase, letra in enumerate(ALFABETO):
        bases = por_letra[letra]
        for _ in range(360):
            glifo = aumentar(bases[rng.integers(len(bases))], rng)
            if glifo is not None:
                datos.append(glifo)
                clases.append(clase)
    x = torch.from_numpy(np.stack(datos)).reshape(-1, 1, 34, 24)
    y = torch.tensor(clases)
    indices = torch.randperm(len(y))
    prueba, train = indices[:1000], indices[1000:]
    red = modelo_caracteres()
    optim = torch.optim.AdamW(red.parameters(), lr=0.002)
    perdida = nn.CrossEntropyLoss()
    mejor = -1.0
    for epoca in range(13):
        red.train()
        for lote in train[torch.randperm(len(train))].split(128):
            optim.zero_grad()
            costo = perdida(red(x[lote]), y[lote])
            costo.backward()
            optim.step()
        red.eval()
        with torch.inference_mode():
            exactitud = (red(x[prueba]).argmax(1) == y[prueba]).float().mean().item()
        if exactitud > mejor:
            mejor = exactitud
            torch.save(red.state_dict(), PESOS)
        print(f"Época {epoca + 1}: {exactitud:.1%} de aciertos en glifos sintéticos", flush=True)


if __name__ == "__main__":
    main()
