"""Ajusta el OCR con fotos nombradas por su matrícula y valida por placa excluida."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from entrenar_ocr import aumentar
from ocr_placa import filas, variantes
from ocr_red import PESOS, PESOS_AJUSTADOS, cargar_red, reconocer_glifos
from placas import ALFABETO, RAIZ, Lector, descriptor, es_matricula, imagenes_plantilla, normalizar

EXTENSIONES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def extraer(lector, ruta, placa):
    buffer = np.fromfile(ruta, np.uint8)
    imagen = cv.imdecode(buffer, cv.IMREAD_COLOR) if buffer.size else None
    if imagen is None:
        raise ValueError("No se pudo abrir la foto.")
    imagen, cajas = lector.detectar(imagen)
    if len(cajas) != 1:
        raise ValueError(f"Se necesita una sola placa visible; YOLO detectó {len(cajas)}.")
    x1, y1, x2, y2 = cajas[0]
    glifos_placa = []
    objetivo = [ALFABETO.index(letra) for letra in placa]
    for _, mascara in variantes(imagen[y1:y2, x1:x2]):
        opciones = [(glifos, geometria) for glifos, geometria, _ in filas(mascara)
                    if len(glifos) == len(placa)]
        mejor = None
        for glifos, geometria in opciones:
            probs = reconocer_glifos(glifos)
            prediccion = "".join(ALFABETO[i] for i in probs.argmax(axis=1))
            coincidencias = sum(a == b for a, b in zip(prediccion, placa))
            if coincidencias * 2 < len(placa):
                continue
            puntuacion = (coincidencias, np.mean(probs[np.arange(len(placa)), objetivo]), geometria)
            if mejor is None or puntuacion > mejor[0]:
                mejor = puntuacion, glifos
        if mejor:
            glifos_placa.append(mejor[1])
    if not glifos_placa:
        raise ValueError("No encontré una fila completa alineada con la matrícula del nombre.")
    return [(letra, glifo) for fila in glifos_placa for letra, glifo in zip(placa, fila)]


def caracteristicas(red, datos):
    entrada = torch.from_numpy(np.stack(datos)).reshape(-1, 1, 34, 24)
    with torch.no_grad():
        return torch.cat([red[:-1](lote) for lote in entrada.split(128)])


def muestras_reales(red, glifos, rng):
    originales, aumentadas, clases, clases_aumentadas = [], [], [], []
    for letra, glifo in glifos:
        clase = ALFABETO.index(letra)
        original = descriptor(glifo)
        originales.append(original)
        clases.append(clase)
        aumentadas.append(original)
        clases_aumentadas.append(clase)
        for _ in range(8):
            imagen = aumentar(glifo, rng)
            if imagen is not None:
                aumentadas.append(imagen)
                clases_aumentadas.append(clase)
    return (caracteristicas(red, originales), torch.tensor(clases),
            caracteristicas(red, aumentadas), torch.tensor(clases_aumentadas))


def referencias_sinteticas(red, rng):
    datos = []
    for _, bases in imagenes_plantilla():
        for _ in range(25):
            muestra = aumentar(bases[rng.integers(len(bases))], rng)
            if muestra is not None:
                datos.append(muestra)
    x = caracteristicas(red, datos)
    with torch.no_grad():
        return x, red[-1](x)


def ajustar(capa_original, grupos, sintesis, semilla=42):
    capa = deepcopy(capa_original)
    optimizador = torch.optim.AdamW(capa.parameters(), lr=0.0008)
    x = torch.cat([grupo[2] for grupo in grupos])
    y = torch.cat([grupo[3] for grupo in grupos])
    sinteticas, referencia = sintesis
    frecuencias = torch.bincount(y, minlength=len(ALFABETO)).clamp_min(1)
    pesos = frecuencias.float().rsqrt()
    rng = torch.Generator().manual_seed(semilla)
    for _ in range(45):
        lote = torch.randint(len(x), (min(96, len(x)),), generator=rng)
        control = torch.randint(len(sinteticas), (96,), generator=rng)
        real = F.cross_entropy(capa(x[lote]), y[lote], weight=pesos)
        ancla = F.mse_loss(capa(sinteticas[control]), referencia[control])
        optimizador.zero_grad()
        (real + .75 * ancla).backward()
        optimizador.step()
    return capa


def aciertos(capa, grupo):
    x, y, _, _ = grupo
    with torch.no_grad():
        prediccion = capa(x).argmax(dim=1)
    return int((prediccion == y).sum())


def guardar(red, capa, destino):
    ajustada = deepcopy(red)
    ajustada[-1].load_state_dict(capa.state_dict())
    with NamedTemporaryFile(dir=destino.parent, suffix=".pt", delete=False) as archivo:
        temporal = Path(archivo.name)
    try:
        torch.save(ajustada.state_dict(), temporal)
        temporal.replace(destino)
    finally:
        temporal.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("carpeta", type=Path, help="Fotos nombradas como PYC5877.jpg o PYC5877__2.jpg")
    parser.add_argument("--modelo", type=Path, default=RAIZ / "runs/placas/weights/best.pt")
    parser.add_argument("--salida", type=Path, default=PESOS_AJUSTADOS)
    args = parser.parse_args()
    if not args.carpeta.is_dir():
        parser.error(f"No existe la carpeta {args.carpeta}.")
    if args.salida.resolve() == PESOS:
        parser.error("Guarda el ajuste en un archivo distinto de los pesos originales.")
    torch.set_num_threads(3)
    rng = np.random.default_rng(2026)
    red = cargar_red()
    lector = Lector(args.modelo)
    glifos_por_placa = defaultdict(list)
    for ruta in sorted(args.carpeta.iterdir()):
        if ruta.suffix.lower() not in EXTENSIONES or not ruta.is_file():
            continue
        placa = normalizar(ruta.stem.split("__", 1)[0])
        if not es_matricula(placa):
            print(f"Omitida {ruta.name}: el nombre debe contener la matrícula.")
            continue
        try:
            glifos = extraer(lector, ruta, placa)
        except ValueError as error:
            print(f"Omitida {ruta.name}: {error}")
            continue
        glifos_por_placa[placa].extend(glifos)
        print(f"{ruta.name}: {len(glifos)} caracteres segmentados", flush=True)
    if len(glifos_por_placa) < 2:
        parser.error("Se necesitan al menos dos matrículas distintas con filas completas.")
    grupos = {placa: muestras_reales(red, glifos, rng) for placa, glifos in glifos_por_placa.items()}
    sintesis = referencias_sinteticas(red, rng)
    validacion = Counter()
    for placa, prueba in grupos.items():
        capa = ajustar(red[-1], [g for nombre, g in grupos.items() if nombre != placa], sintesis)
        antes, despues, total = aciertos(red[-1], prueba), aciertos(capa, prueba), len(prueba[1])
        validacion.update(antes=antes, despues=despues, total=total)
        print(f"Placa reservada {placa}: {antes}/{total} → {despues}/{total}", flush=True)
    print(f"Validación por matrícula: {validacion['antes']}/{validacion['total']} → "
          f"{validacion['despues']}/{validacion['total']} caracteres correctos.")
    capa = ajustar(red[-1], list(grupos.values()), sintesis)
    guardar(red, capa, args.salida)
    print(f"Modelo ajustado: {args.salida}")


if __name__ == "__main__":
    main()
