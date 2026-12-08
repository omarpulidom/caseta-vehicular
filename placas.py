"""Detección, lectura y decisión de acceso para una caseta simulada."""
import json
import re
import string
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from diagnostico_ocr import PasoOCR

RAIZ = Path(__file__).resolve().parent
LISTA = RAIZ / "placas_autorizadas.json"
CONFIANZA_MINIMA = 0.80
ALFABETO = string.digits + string.ascii_uppercase


def normalizar(texto):
    return re.sub(r"[\s.-]+", "", texto.upper())


def es_matricula(texto):
    return re.fullmatch(r"[A-Z0-9]{5,9}", texto) is not None and sum(c.isdigit() for c in texto) >= 2


def cargar_lista():
    if not LISTA.exists():
        return set()
    contenido = json.loads(LISTA.read_text(encoding="utf-8"))
    if not isinstance(contenido, list) or not all(
        isinstance(placa, str) and es_matricula(placa) for placa in contenido
    ):
        raise ValueError("La lista guardada debe contener matrículas normalizadas.")
    return set(contenido)


def guardar_lista(texto):
    placas = {normalizar(linea) for linea in re.split(r"[,;\n]", texto) if linea.strip()}
    invalidas = sorted(placa for placa in placas if not es_matricula(placa))
    if invalidas:
        raise ValueError("Cada placa debe tener de 5 a 9 caracteres alfanuméricos y al menos 2 dígitos.")
    with NamedTemporaryFile(mode="w", dir=LISTA.parent, encoding="utf-8", delete=False) as archivo:
        temporal = Path(archivo.name)
        try:
            json.dump(sorted(placas), archivo, indent=2)
            archivo.write("\n")
        except Exception:
            temporal.unlink(missing_ok=True)
            raise
    try:
        temporal.replace(LISTA)
    finally:
        temporal.unlink(missing_ok=True)
    return placas


@dataclass(frozen=True)
class Lectura:
    texto: str
    confianza: float
    caja: tuple[int, int, int, int]


@dataclass
class Resultado:
    estado: str
    mensaje: str
    imagen: np.ndarray
    lectura: Lectura | None = None
    fotogramas: int = 1
    caja_detectada: tuple[int, int, int, int] | None = None
    indice_video: int | None = None
    confirmacion_video: int | None = None

    @property
    def caja(self):
        return self.lectura.caja if self.lectura else self.caja_detectada


def decidir(imagen, lecturas, autorizadas):
    if not lecturas:
        return Resultado("SIN_LECTURA", "No se pudo leer una placa", imagen)
    orden = sorted(lecturas, key=lambda lectura: lectura.confianza, reverse=True)
    lectura = orden[0]
    if lectura.confianza < CONFIANZA_MINIMA:
        return Resultado("REVISAR", "Lectura de baja confianza", imagen, lectura)
    if len(orden) > 1 and orden[1].confianza >= max(CONFIANZA_MINIMA, lectura.confianza - 0.08):
        return Resultado("REVISAR", "Se encontraron lecturas distintas", imagen, lectura)
    if lectura.texto in autorizadas:
        return Resultado("AUTORIZADO", "Barrera abierta", imagen, lectura)
    return Resultado("DENEGADO", "Placa fuera de la lista autorizada", imagen, lectura)


def descriptor(glifo):
    h, w = glifo.shape
    escala = min(20 / w, 30 / h)
    glifo = cv.resize(glifo, (max(1, round(w * escala)), max(1, round(h * escala))),
                      interpolation=cv.INTER_AREA)
    alto, ancho = glifo.shape
    lienzo = np.zeros((34, 24), np.float32)
    x, y = (24 - ancho) // 2, (34 - alto) // 2
    lienzo[y:y + alto, x:x + ancho] = glifo / 255
    return lienzo.ravel()


def mostrar_segmentacion(paso, grupo, glifos, texto, calidad):
    imagen = cv.cvtColor(paso.imagen, cv.COLOR_GRAY2BGR)
    for _, x, y, w, h in grupo:
        cv.rectangle(imagen, (x, y), (x+w-1, y+h-1), (185, 225, 126), 1)
    paso.segmentacion = imagen
    separador = np.zeros((34, 4), np.uint8)
    normalizados = [np.uint8(descriptor(glifo).reshape(34, 24) * 255) for glifo in glifos]
    paso.glifos = np.hstack([pieza for glifo in normalizados for pieza in (glifo, separador)])
    paso.detalle = "Caracteres de la fila destacada · " + "  ".join(
        f"{letra} {p:.0%}" for letra, p in zip(texto, calidad)
    )


def imagenes_plantilla():
    carpeta = Path("/System/Library/Fonts/Supplemental")
    fuentes = [
        carpeta / nombre for nombre in (
            "DIN Condensed Bold.ttf", "DIN Alternate Bold.ttf", "Arial Narrow Bold.ttf",
            "Arial Bold.ttf", "Arial.ttf", "Impact.ttf", "Courier New Bold.ttf",
        )
    ]
    fuentes.extend([
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    ])
    fuentes = [ImageFont.truetype(str(ruta), 64) for ruta in fuentes if ruta.is_file()]
    for letra in ALFABETO:
        glifos = []
        for fuente in fuentes:
            lienzo = Image.new("L", (100, 100))
            ImageDraw.Draw(lienzo).text((10, 0), letra, fill=255, font=fuente)
            glifos.append(np.array(lienzo))
        for fuente in (cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_DUPLEX, cv.FONT_HERSHEY_TRIPLEX):
            for grosor in (2, 3, 5):
                lienzo = np.zeros((100, 100), np.uint8)
                cv.putText(lienzo, letra, (10, 75), fuente, 2.4, 255, grosor, cv.LINE_AA)
                glifos.append(lienzo)
        yield letra, glifos


@lru_cache(maxsize=1)
def plantillas():
    descriptores, etiquetas = [], []
    for letra, glifos in imagenes_plantilla():
        for glifo in glifos:
            x, y, w, h = cv.boundingRect(glifo)
            descriptores.append(descriptor(glifo[y:y+h, x:x+w]))
            etiquetas.append(letra)
    return np.array(descriptores), np.array(etiquetas)


def localizar(imagen):
    alto, ancho = imagen.shape[:2]
    escala = min(1.0, 900 / ancho)
    gris = cv.cvtColor(imagen, cv.COLOR_BGR2GRAY)
    gris = cv.resize(gris, None, fx=escala, fy=escala)
    candidatos = []

    archivo = cv.data.haarcascades + "haarcascade_russian_plate_number.xml"
    cascada = cascada_placas(archivo)
    if not cascada.empty():
        for x, y, w, h in cascada.detectMultiScale(gris, scaleFactor=1.08, minNeighbors=3):
            candidatos.append((3.0, (x, y, w, h)))

    suavizada = cv.bilateralFilter(gris, 5, 35, 35)
    bordes = cv.Canny(suavizada, 55, 150)
    bordes = cv.morphologyEx(bordes, cv.MORPH_CLOSE, np.ones((3, 5), np.uint8))
    for fuente in (bordes, mascara_texto(gris, cv.MORPH_BLACKHAT),
                   mascara_texto(gris, cv.MORPH_TOPHAT)):
        contornos, _ = cv.findContours(fuente, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
        for contorno in contornos:
            x, y, w, h = cv.boundingRect(contorno)
            if w < 28 or h < 9 or not 1.8 <= w / h <= 6.7 or w > gris.shape[1] * 0.98:
                continue
            ocupacion = cv.contourArea(contorno) / (w * h)
            if ocupacion < 0.35:
                continue
            puntuacion = ocupacion + min(w / 110, 1) - abs(w / h - 3.8) * 0.10
            candidatos.append((puntuacion, (x, y, w, h)))

    cajas = []
    for _, (x, y, w, h) in sorted(candidatos, reverse=True):
        margen_x, margen_y = 0.09 * w, 0.23 * h
        caja = (
            max(0, round((x - margen_x) / escala)), max(0, round((y - margen_y) / escala)),
            min(ancho, round((x + w + margen_x) / escala)),
            min(alto, round((y + h + margen_y) / escala)),
        )
        if all(iou(caja, anterior) < 0.65 for anterior in cajas):
            cajas.append(caja)
        if len(cajas) == 26:
            break
    # El archivo también puede ser una foto tomada de cerca o un recorte de placa.
    if 1.6 <= ancho / alto <= 5.5:
        cajas.append((0, 0, ancho, alto))
    return cajas


@lru_cache(maxsize=1)
def cascada_placas(archivo):
    return cv.CascadeClassifier(archivo)


def mascara_texto(gris, operacion):
    contraste = cv.morphologyEx(gris, operacion, np.ones((5, 15), np.uint8))
    gradiente = np.abs(cv.Sobel(contraste, cv.CV_32F, 1, 0, ksize=3))
    gradiente = cv.normalize(gradiente, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
    unido = cv.morphologyEx(gradiente, cv.MORPH_CLOSE, np.ones((3, 19), np.uint8))
    _, mascara = cv.threshold(unido, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    return cv.morphologyEx(mascara, cv.MORPH_CLOSE, np.ones((5, 9), np.uint8))


def iou(a, b):
    ancho = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    alto = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ancho * alto
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def filas_de_glifos(binaria):
    alto, ancho = binaria.shape
    _, labels, stats, _ = cv.connectedComponentsWithStats(binaria)
    componentes = [
        (i, x, y, w, h) for i, (x, y, w, h, area) in enumerate(stats[1:], 1)
        if 0.23 * alto <= h <= 0.91 * alto and 0.10 <= w / h <= 1.05
        and x > 0 and y > 0 and x + w < ancho and y + h < alto and area >= w * h * 0.14
    ]
    filas = set()
    for _, _, y, _, h in componentes:
        fila = tuple(sorted(
            (c for c in componentes if abs((c[2] + c[4]) - (y + h)) < h * 0.25
             and 0.70 <= c[4] / h <= 1.37), key=lambda c: c[1],
        ))
        if 5 <= len(fila) <= 9:
            filas.add(fila)
    for fila in sorted(filas):
        gaps = [b[1] - (a[1] + a[3]) for a, b in zip(fila, fila[1:])]
        altura = float(np.median([c[4] for c in fila]))
        if min(gaps) < -altura * 0.14 or max(gaps) > altura * 0.85:
            continue
        glifos = [np.uint8(labels[y:y+h, x:x+w] == i) * 255 for i, x, y, w, h in fila]
        yield glifos, altura / alto, (fila[-1][1] + fila[-1][3] - fila[0][1]) / ancho, fila


def leer_recorte(recorte, pasos=None):
    alto, ancho = recorte.shape[:2]
    if alto < 9 or ancho < 25:
        return None
    gris = cv.cvtColor(recorte, cv.COLOR_BGR2GRAY)
    nueva_altura = min(160, max(55, alto))
    gris = cv.resize(gris, (round(ancho * nueva_altura / alto), nueva_altura),
                     interpolation=cv.INTER_CUBIC)
    if pasos is not None:
        pasos.append(PasoOCR("Escala de grises reescalada", gris, "Interpolación bicúbica."))
    _, otsu = cv.threshold(gris, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    adaptativa = cv.adaptiveThreshold(gris, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv.THRESH_BINARY, 31, 9)
    modelos, etiquetas = plantillas()
    mejor = ("", 0.0)
    mascaras = [("Otsu directo", otsu), ("Otsu invertido", 255 - otsu),
                ("Adaptativo directo", adaptativa), ("Adaptativo invertido", 255 - adaptativa)]
    for nombre, binaria in mascaras:
        paso = PasoOCR(nombre, binaria, evaluada=True) if pasos is not None else None
        if paso is not None:
            pasos.append(paso)
        mejor_fila = (False, float("-inf"))
        for glifos, altura, ocupacion, grupo in filas_de_glifos(binaria):
            texto, calidades = [], []
            for glifo in glifos:
                vector = descriptor(glifo)
                distancias = np.mean((modelos - vector) ** 2, axis=1)
                indice = int(distancias.argmin())
                letra = etiquetas[indice]
                margen = float(distancias[etiquetas != letra].min() - distancias[indice])
                calidad = 1 - 2.8 * float(distancias[indice]) + min(0.08, 2 * margen)
                texto.append(letra)
                calidades.append(min(1.0, max(0.0, calidad)))
            texto = "".join(texto)
            valido = es_matricula(texto)
            confianza = 0.55 * float(np.mean(calidades)) + 0.45 * min(calidades)
            confianza -= 0.18 * max(0, 0.67 - ocupacion) + 0.28 * max(0, 0.52 - altura)
            if paso is not None:
                paso.lecturas.append(f"{texto} ({confianza:.2f})" if valido else f"{texto} (formato descartado)")
                if (valido, confianza) > mejor_fila:
                    mejor_fila = (valido, confianza)
                    mostrar_segmentacion(paso, grupo, glifos, texto, calidades)
            if valido and confianza > mejor[1]:
                mejor = (texto, confianza)
    return mejor if mejor[0] else None


class Lector:
    def __init__(self, modelo=None, ocr="local", pesos_ocr=None):
        self.motor_ocr = ocr
        self.ocr = None
        if ocr == "red":
            try:
                from ocr_red import PESOS, cargar_red
            except ImportError as error:
                raise ValueError("Instala PyTorch para usar el OCR neuronal.") from error
            self.pesos_ocr = Path(pesos_ocr).resolve() if pesos_ocr else PESOS
            if not self.pesos_ocr.is_file():
                raise ValueError(f"No existe el archivo de pesos OCR {self.pesos_ocr}.")
            cargar_red(self.pesos_ocr)
        if ocr == "rapid":
            try:
                from rapidocr import RapidOCR
            except ImportError as error:
                raise ValueError("Instala rapidocr y onnxruntime para usar ese OCR.") from error
            self.ocr = RapidOCR()
        self.modelo = None
        if modelo is not None:
            if not Path(modelo).is_file():
                raise ValueError(f"No existe el modelo {modelo}")
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise ValueError("Instala ultralytics para usar un modelo YOLO.") from error
            self.modelo = YOLO(str(modelo))

    def detectar(self, imagen):
        alto, ancho = imagen.shape[:2]
        if max(alto, ancho) > 1600:
            escala = 1600 / max(alto, ancho)
            imagen = cv.resize(imagen, None, fx=escala, fy=escala, interpolation=cv.INTER_AREA)
            alto, ancho = imagen.shape[:2]
        if self.modelo is None:
            cajas = localizar(imagen)
        else:
            detecciones = self.modelo.predict(imagen, conf=0.35, verbose=False, max_det=8)[0]
            cajas = []
            for x1, y1, x2, y2 in detecciones.boxes.xyxy.cpu().numpy():
                mx, my = (x2 - x1) * 0.06, (y2 - y1) * 0.09
                cajas.append((max(0, int(x1 - mx)), max(0, int(y1 - my)),
                              min(ancho, int(x2 + mx)), min(alto, int(y2 + my))))
        return imagen, cajas

    def leer(self, imagen):
        imagen, cajas = self.detectar(imagen)
        lecturas = {}
        for x1, y1, x2, y2 in cajas:
            resultado = self.leer_caja(imagen[y1:y2, x1:x2])
            if resultado:
                texto, confianza = resultado
                anterior = lecturas.get(texto)
                if anterior is None or confianza > anterior.confianza:
                    lecturas[texto] = Lectura(texto, confianza, (x1, y1, x2, y2))
        return imagen, list(lecturas.values()), cajas

    def leer_caja(self, recorte, pasos=None):
        if self.motor_ocr == "red":
            from ocr_placa import reconocer
            return reconocer(recorte, pasos, self.pesos_ocr)
        if self.ocr is None:
            return leer_recorte(recorte, pasos)
        if min(recorte.shape[:2]) < 9:
            return None
        alto, ancho = recorte.shape[:2]
        if alto < 72:
            recorte = cv.resize(recorte, (round(ancho * 72 / alto), 72), interpolation=cv.INTER_CUBIC)
        paso = PasoOCR("Entrada de RapidOCR", recorte, evaluada=True) if pasos is not None else None
        if paso is not None:
            pasos.append(paso)
        salida = self.ocr(recorte)
        opciones = []
        for texto, confianza in zip(salida.txts or (), salida.scores or ()):
            texto = normalizar(texto)
            valido = es_matricula(texto)
            if paso is not None:
                paso.lecturas.append(f"{texto} ({confianza:.2f})" if valido else f"{texto} (formato descartado)")
            if valido:
                opciones.append((texto, float(confianza)))
        return max(opciones, key=lambda lectura: lectura[1], default=None)

    def diagnosticar(self, resultado):
        if not resultado.caja:
            return []
        x1, y1, x2, y2 = resultado.caja
        recorte = resultado.imagen[y1:y2, x1:x2]
        pasos = [PasoOCR("Recorte original", recorte,
                         "Área del fotograma que recibe el OCR.")]
        self.leer_caja(recorte, pasos)
        return pasos

    def analizar_fotograma(self, imagen, autorizadas):
        imagen, lecturas, cajas = self.leer(imagen)
        resultado = decidir(imagen, lecturas, autorizadas)
        if not lecturas and cajas:
            resultado.caja_detectada = cajas[0]
            resultado.mensaje = ("Placa detectada sin texto legible" if self.modelo is not None
                                 else "Región candidata sin texto legible")
        return resultado

    def imagen(self, ruta, autorizadas):
        buffer = np.fromfile(ruta, np.uint8)
        imagen = cv.imdecode(buffer, cv.IMREAD_COLOR) if buffer.size else None
        if imagen is None:
            raise ValueError("No se pudo abrir la imagen.")
        return self.analizar_fotograma(imagen, autorizadas)

    def video(self, ruta, autorizadas, lecturas_video=None):
        video = cv.VideoCapture(str(ruta))
        try:
            fps = video.get(cv.CAP_PROP_FPS)
            salto = max(1, round(fps / 2)) if 0 < fps <= 240 else 1
            consecutivas = 0
            confirmadas = {}
            anterior = ""
            primer_resultado = None
            muestras = 0
            indice = 0
            while muestras < 24:
                ok, fotograma = video.read()
                if not ok:
                    break
                muestras += 1
                resultado = self.analizar_fotograma(fotograma, autorizadas)
                resultado.indice_video = indice
                if (primer_resultado is None
                        or (resultado.caja and not primer_resultado.caja)
                        or (resultado.lectura and (not primer_resultado.lectura or
                            resultado.lectura.confianza > primer_resultado.lectura.confianza))):
                    primer_resultado = resultado
                texto = resultado.lectura.texto if resultado.estado in {"AUTORIZADO", "DENEGADO"} else ""
                if lecturas_video is not None and texto:
                    lecturas_video[indice] = resultado.lectura
                consecutivas = consecutivas + 1 if texto and texto == anterior else 1
                if texto and consecutivas >= 2:
                    primera_confirmacion = confirmadas[texto].confirmacion_video if texto in confirmadas else indice
                    confirmadas[texto] = replace(resultado, confirmacion_video=primera_confirmacion)
                anterior = texto
                indice += 1
                for _ in range(salto - 1):
                    if not video.grab():
                        break
                    indice += 1
            if primer_resultado is None:
                raise ValueError("No se pudo abrir el video.")
            if len(confirmadas) == 1:
                return replace(next(iter(confirmadas.values())), fotogramas=muestras)
            if primer_resultado.lectura:
                mensaje = ("El video contiene placas distintas" if confirmadas else
                           "La lectura requiere dos fotogramas consecutivos")
                return replace(primer_resultado, estado="REVISAR", mensaje=mensaje, fotogramas=muestras)
            return replace(primer_resultado, fotogramas=muestras)
        finally:
            video.release()


def marcar(resultado):
    imagen = resultado.imagen.copy()
    if resultado.caja:
        x1, y1, x2, y2 = resultado.caja
        color = (85, 212, 79) if resultado.estado == "AUTORIZADO" else (42, 186, 250)
        cv.rectangle(imagen, (x1, y1), (min(x2, imagen.shape[1]-1), min(y2, imagen.shape[0]-1)),
                     color, max(2, round(imagen.shape[1] / 350)))
    return imagen
