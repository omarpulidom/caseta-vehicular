"""Genera una copia de video con los recuadros detectados durante el movimiento."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2 as cv

FPS_SALIDA = 24
DETECCIONES_POR_SEGUNDO = 10


def generar_video_marcado(lector, origen, destino, origen_por_fotograma=None, fotogramas_ocr=()):
    origen, destino = Path(origen), Path(destino)
    if origen.resolve() == destino.resolve():
        raise ValueError("Elige otro nombre para el video marcado.")
    if destino.suffix.lower() != ".mp4":
        raise ValueError("El archivo de video marcado debe terminar en .mp4.")
    video = cv.VideoCapture(str(origen))
    escritor = None
    temporal = None
    try:
        fps = video.get(cv.CAP_PROP_FPS)
        fps = fps if 0 < fps <= 240 else FPS_SALIDA
        ok, fotograma = video.read()
        if not ok:
            raise ValueError("No se pudo leer el video para la reproducción.")
        alto, ancho = fotograma.shape[:2]
        # MPEG-4 requiere dimensiones pares. Se conserva la imagen completa.
        ancho_salida, alto_salida = ancho + ancho % 2, alto + alto % 2
        with NamedTemporaryFile(dir=destino.parent, suffix=".mp4", delete=False) as archivo:
            temporal = Path(archivo.name)
        escritor = cv.VideoWriter(str(temporal), cv.VideoWriter_fourcc(*"mp4v"),
                                  FPS_SALIDA, (ancho_salida, alto_salida))
        if not escritor.isOpened():
            raise ValueError("OpenCV no pudo crear el MP4 marcado.")

        tiempo = max(0.0, video.get(cv.CAP_PROP_POS_MSEC) / 1000)
        origen_tiempo = tiempo
        tiempo_anterior = 0.0
        ultima_deteccion = float("-inf")
        indice = 0
        escritos = 0
        anterior = None
        cajas = []
        while ok:
            marca = video.get(cv.CAP_PROP_POS_MSEC) / 1000 - origen_tiempo
            # Algunos contenedores no exponen timestamps por fotograma.
            tiempo = max(0.0, marca) if indice == 0 or marca > tiempo_anterior else tiempo_anterior + 1 / fps
            while anterior is not None and escritos / FPS_SALIDA < tiempo:
                escritor.write(anterior)
                if origen_por_fotograma is not None:
                    origen_por_fotograma.append(indice - 1)
                escritos += 1

            if indice in fotogramas_ocr or tiempo - ultima_deteccion >= 1 / DETECCIONES_POR_SEGUNDO:
                imagen, detecciones = lector.detectar(fotograma)
                escala_x, escala_y = ancho / imagen.shape[1], alto / imagen.shape[0]
                cajas = [(round(x1 * escala_x), round(y1 * escala_y),
                          round(x2 * escala_x), round(y2 * escala_y))
                         for x1, y1, x2, y2 in detecciones[:8 if lector.modelo else 1]]
                ultima_deteccion = tiempo
            for x1, y1, x2, y2 in cajas:
                cv.rectangle(fotograma, (x1, y1), (min(x2, ancho - 1), min(y2, alto - 1)),
                             (60, 204, 250), max(2, round(ancho / 300)))
            anterior = cv.copyMakeBorder(fotograma, 0, alto_salida - alto, 0, ancho_salida - ancho,
                                         cv.BORDER_REPLICATE)
            tiempo_anterior = tiempo
            indice += 1
            ok, fotograma = video.read()
        if anterior is not None:
            escritor.write(anterior)
            if origen_por_fotograma is not None:
                origen_por_fotograma.append(indice - 1)
        escritor.release()
        temporal.replace(destino)
    finally:
        video.release()
        if escritor is not None:
            escritor.release()
        if temporal is not None:
            temporal.unlink(missing_ok=True)
