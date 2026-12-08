"""Preprocesamiento y reconocimiento de la línea principal en el recorte de YOLO."""
import re
from collections import defaultdict

import cv2 as cv
import numpy as np

from diagnostico_ocr import PasoOCR
from placas import ALFABETO, CONFIANZA_MINIMA, es_matricula, mostrar_segmentacion

FORMATOS_FRECUENTES = re.compile(
    r"(?:[A-Z]{3}\d{4}|[A-Z]{3}\d{3}[A-Z]|[A-Z]{2}\d{3}[A-Z]\d|"
    r"\d{4}[A-Z]{3}|\d{2}[A-Z]{3}|\d[A-Z]{2}\d{2}|[A-Z]{2}\d{3})"
)


def enderezar(gris, pasos=None):
    alto, ancho = gris.shape
    suavizada = cv.GaussianBlur(gris, (3, 3), 0)
    bordes = cv.Canny(suavizada, 40, 125)
    unidos = cv.morphologyEx(bordes, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if pasos is not None:
        pasos.extend([
            PasoOCR("Suavizado para perspectiva", suavizada, "Difuminado gaussiano 3 × 3."),
            PasoOCR("Bordes de la placa", bordes, "Canny con umbrales 40 y 125."),
            PasoOCR("Cierre de bordes", unidos, "Cierre morfológico 3 × 3 para unir bordes."),
        ])
    contornos, _ = cv.findContours(unidos, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    for contorno in sorted(contornos, key=cv.contourArea, reverse=True):
        if cv.contourArea(contorno) < alto * ancho * .40:
            break
        puntos = cv.approxPolyDP(contorno, .025 * cv.arcLength(contorno, True), True)
        if len(puntos) != 4 or not cv.isContourConvex(puntos):
            continue
        puntos = sorted(puntos.reshape(4, 2), key=lambda p: p[1])
        si, sd = sorted(puntos[:2], key=lambda p: p[0])
        ii, id_ = sorted(puntos[2:], key=lambda p: p[0])
        w = int(max(np.linalg.norm(sd-si), np.linalg.norm(id_-ii)))
        h = int(max(np.linalg.norm(ii-si), np.linalg.norm(id_-sd)))
        if h < 20 or not 1.35 <= w/h <= 6.5:
            continue
        destino = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
        esquinas = np.array([si, sd, id_, ii])
        matriz = cv.getPerspectiveTransform(esquinas.astype(np.float32), destino)
        rectificada = cv.warpPerspective(gris, matriz, (w, h))
        if pasos is not None:
            contorno = cv.cvtColor(gris, cv.COLOR_GRAY2BGR)
            cv.polylines(contorno, [esquinas], True, (185, 225, 126), 2)
            pasos.append(PasoOCR("Contorno elegido", contorno, "Cuatro esquinas usadas para enderezar."))
            pasos.append(PasoOCR("Perspectiva corregida", rectificada,
                                 "Corrección de perspectiva antes de suavizar y binarizar."))
        return rectificada
    if pasos is not None:
        pasos.append(PasoOCR("Perspectiva omitida", gris,
                             "No se encontró un cuadrilátero con tamaño y forma válidos."))
    return None


def variantes(recorte, pasos=None):
    h, w = recorte.shape[:2]
    altura = min(144, max(96, round(h * 1.3)))
    color = cv.resize(recorte, (max(1, round(w*altura/h)), altura), interpolation=cv.INTER_CUBIC)
    original = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
    if pasos is not None:
        pasos.extend([
            PasoOCR("Reescalado", color, "Interpolación bicúbica."),
            PasoOCR("Escala de grises", original, "Luminancia del recorte reescalado."),
        ])
    rectificada = enderezar(original, pasos)
    nombre, gris = ("Original", original) if rectificada is None else ("Enderezada", rectificada)
    gris = cv.GaussianBlur(gris, (3, 3), 0)
    if pasos is not None:
        pasos.append(PasoOCR(f"{nombre} · Suavizado", gris, "Difuminado gaussiano 3 × 3."))
    yield f"{nombre} · Adaptativo", umbral_adaptativo(gris)

    minimo = np.min(color, axis=2)
    if pasos is not None:
        pasos.append(PasoOCR("Canal mínimo", minimo, "Mínimo de los canales BGR para resaltar tinta de color."))
    yield "Canal mínimo · Adaptativo", umbral_adaptativo(minimo)


def umbral_adaptativo(gris):
    ventana = max(15, int(gris.shape[0] * .39) | 1)
    return cv.adaptiveThreshold(gris, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv.THRESH_BINARY_INV, ventana, 8)


def filas(mascara):
    h, w = mascara.shape
    _, mapa, stats, _ = cv.connectedComponentsWithStats(mascara)
    candidatos = [
        (i, x, y, a, b)
        for i, (x, y, a, b, area) in enumerate(stats[1:], 1)
        if h*.19 <= b <= h*.81 and .075 <= a/b <= .99 and area >= a*b*.14
        and x > 0 and y > 0 and x+a < w and y+b < h
    ]
    grupos = set()
    for i, (_, x, y, a, b) in enumerate(candidatos):
        for _, u, v, c, d in candidatos[i+1:]:
            dx = u + c/2 - x - a/2
            if abs(dx) < w*.28 or not .62 <= d/b <= 1.60:
                continue
            pendiente = (v+d-y-b)/dx
            if abs(pendiente) > .40:
                continue
            base = y + b - pendiente*(x+a/2)
            grupo = tuple(sorted((g for g in candidatos
                if .62 <= g[4]/b <= 1.52 and
                abs(g[2]+g[4]-pendiente*(g[1]+g[3]/2)-base) <= .20*b), key=lambda g:g[1]))
            if 5 <= len(grupo) <= 9:
                grupos.add(grupo)
    for grupo in sorted(grupos):
        alturas = [g[4] for g in grupo]
        altura = float(np.median(alturas))
        gaps = [b[1] - a[1] - a[3] for a,b in zip(grupo, grupo[1:])]
        if min(gaps) < -.18*altura or max(gaps) > .90*altura:
            continue
        ocupacion = (grupo[-1][1]+grupo[-1][3]-grupo[0][1])/w
        centro = float(np.mean([g[2]+g[4]/2 for g in grupo]))/h
        if ocupacion < .40 or not .26 <= centro <= .76:
            continue
        glifos = [np.uint8(mapa[y:y+b, x:x+a] == i)*255 for i,x,y,a,b in grupo]
        geometria = (.50 + .24*min(1, altura/h/.46) + .20*min(1, ocupacion/.73)
                     - .30*abs(centro-.52) - .25*np.std(alturas)/altura)
        yield glifos, float(geometria), grupo


def reconocer(recorte, pasos=None, pesos=None):
    from ocr_red import PESOS, reconocer_glifos

    if min(recorte.shape[:2]) < 9 or recorte.shape[1] / recorte.shape[0] > 9:
        return None
    filas_validas, glifos_validos = [], []
    for nombre, mascara in variantes(recorte, pasos):
        paso = None
        if pasos is not None:
            paso = PasoOCR(nombre, mascara, evaluada=True)
            pasos.append(paso)
        for glifos, geometria, grupo in filas(mascara):
            filas_validas.append((len(glifos), geometria, nombre, paso, grupo))
            glifos_validos.extend(glifos)
    if not glifos_validos:
        return None
    probabilidades = reconocer_glifos(glifos_validos, pesos or PESOS)
    lecturas = defaultdict(dict)
    inicio = 0
    mejores = {}
    for longitud, geometria, nombre, paso, grupo in filas_validas:
        fin = inicio + longitud
        probs = probabilidades[inicio:fin]
        indices = probs.argmax(axis=1)
        texto = "".join(ALFABETO[i] for i in indices)
        calidad = probs.max(axis=1)
        score = .53*float(calidad.mean()) + .15*float(calidad.min()) + .32*geometria
        if FORMATOS_FRECUENTES.fullmatch(texto):
            score += .065
        valido = es_matricula(texto)
        if paso is not None:
            paso.lecturas.append(f"{texto} ({score:.2f})" if valido else f"{texto} (formato descartado)")
            orden = (valido, score)
            if orden > mejores.get(paso.titulo, (False, -1)):
                mejores[paso.titulo] = orden
                mostrar_segmentacion(paso, grupo, glifos_validos[inicio:fin], texto, calidad)
        inicio = fin
        if valido:
            scores = lecturas[texto]
            scores[nombre] = max(score, scores.get(nombre, float("-inf")))
    if not lecturas:
        return None
    candidatos = sorted(
        ((max(scores.values()) + .013*(len(scores)-1), texto)
         for texto, scores in lecturas.items()), reverse=True,
    )
    confianza, texto = candidatos[0]
    cotejo_cercano = len(candidatos) > 1 and confianza - candidatos[1][0] < .045
    posible_recorte = any(
        len(alternativa) > len(texto) and texto in alternativa
        for _, alternativa in candidatos[1:]
    )
    if len(lecturas[texto]) < 2 or cotejo_cercano or posible_recorte:
        confianza = min(confianza, CONFIANZA_MINIMA - .01)
    return texto, min(.99, confianza)

