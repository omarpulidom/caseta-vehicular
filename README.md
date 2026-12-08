# Caseta vehicular

Prototipo en Python para reconocer matrículas y simular el acceso a un fraccionamiento. Detecta la placa en una foto o video grabado, lee los caracteres, consulta la lista autorizada y dibuja un recuadro sobre la detección. La lista se guarda localmente en `placas_autorizadas.json`.

Proyecto de **Visión Artificial**, Escuela Superior de Cómputo del Instituto Politécnico Nacional.

- **Integrantes** Omar Fernando Pulido Morales y Aranza Paulina Labra Garcia
- **Profesora** Sandra Luz Morales Guitron

## Ejecutar la demo

Desde esta carpeta, con Python 3.10 o posterior y Tkinter para la ventana:

```bash
python -m pip install -r requirements.txt
python app.py --modelo runs/placas/weights/best.pt
```

En la ventana, pulsa **Abrir foto o video** y elige un archivo de `pruebas/`. Para probar un acceso permitido con `pruebas/6.jpeg`, escribe `FCR4201` en la lista, pulsa **Guardar lista** y analiza la foto. Con `python app.py` puedes usar el modo de OpenCV y OCR por plantillas.

Si tienes la carpeta `archive/`, puedes probar la foto de ejemplo desde el botón **Probar foto de ejemplo** o con `--demo`. La opción `--autorizar` solo se aplica a esa ejecución.

```bash
python app.py --demo
python app.py --demo --autorizar 51F-065.32 --salida resultado.jpg
python app.py ruta/al/video.mp4 --autorizar 51F06532
```

La carpeta `pruebas/` contiene seis fotos y dos videos. Puedes abrirlos desde **Captura**. Para probar una de las fotos con el modelo entrenado y una autorización temporal:

```bash
python app.py pruebas/6.jpeg --modelo runs/placas/weights/best.pt --autorizar FCR4201
```

## Cómo decide el acceso

- **Autorizado** si la lectura supera el umbral y coincide exactamente con una entrada de la lista después de quitar espacios, guiones y puntos y convertir a mayúsculas.
- **Denegado** si la lectura supera el umbral y la matrícula queda fuera de la lista.
- **Revisar** si hay baja confianza, lecturas ambiguas o falta confirmación en video. Sin una lectura, la barrera también queda cerrada.

El video está pensado para un vehículo por clip. Se toman hasta 24 muestras, aproximadamente dos por segundo, y se exigen dos lecturas consecutivas iguales. Conviene recortar el clip alrededor del paso del vehículo. La barrera es un estado de la interfaz.

Al abrir un video en **Captura**, la aplicación primero lo analiza y luego reproduce una copia con recuadros actualizados durante el movimiento. La matrícula aparece al llegar al fotograma en el que el OCR obtuvo una lectura que supera el umbral. La barrera se abre al llegar al fotograma que confirma el acceso. Puedes pausar, volver a reproducir y usar la barra para ir a otro momento del clip. La reproducción de diagnóstico es silenciosa. Para exportarla desde la terminal:

```bash
python app.py "ruta/al/video.mov" --modelo runs/placas/weights/best.pt --pesos-ocr ocr_ajustado.pt --video-marcado detecciones.mp4
```


## YOLO con el dataset incluido

El modo sin YOLO usa OpenCV y OCR por plantillas. Para entrenar el detector con los CSV del dataset:

```bash
python entrenar.py
python entrenar.py --entrenar --epocas 30
python app.py --modelo runs/placas/weights/best.pt
```

El conversor genera `dataset_yolo/placas.yaml` y conserva las particiones de entrenamiento, validación y prueba. Omite 9 imágenes sin anotaciones. El entrenamiento parte de `yolo11n.pt` y requiere acceso a sus pesos preentrenados. La ruta de los pesos resultantes se imprime al terminar. Usa `--dispositivo mps` para probar la GPU de Apple Silicon o `--dispositivo cpu` para usar el procesador.

## OCR sobre el recorte de la placa

Al abrir la app con `--modelo`, se activa el OCR neuronal entrenado sobre caracteres sintéticos. Usa PyTorch y el archivo `ocr_caracteres.pt` incluido. YOLO entrega el recorte y el OCR evalúa dos máscaras: **Enderezada · Adaptativo** y **Canal mínimo · Adaptativo**. La primera pasa por escala de grises, búsqueda de bordes, corrección de perspectiva y suavizado. Si no aparece un contorno válido, se usa **Original · Adaptativo** como primera máscara. La segunda usa el mínimo de los canales de color antes de binarizar. El lector requiere que ambas máscaras respalden la misma placa para confirmar la lectura; si falta esa confirmación o hay ambigüedad, marca **Revisar**. La lista autorizada se consulta después de elegir la lectura.

```bash
python app.py --modelo runs/placas/weights/best.pt
python app.py --modelo runs/placas/weights/best.pt --demo --autorizar DV-098
python app.py --modelo runs/placas/weights/best.pt "ruta/a/foto.jpg" --recorte placa.jpg
```

Después de analizar un archivo en **Captura**, abre **Preprocesamiento**. La lista muestra el recorte original y las etapas que se ejecutan en él. Al seleccionar una máscara puedes comparar la binarización con la fila segmentada, los caracteres normalizados y las lecturas candidatas. En video se muestra el procesamiento del fotograma usado para decidir el acceso.

La demo neuronal usa la foto de una placa de CDMX con matrícula **DV-098**. `--recorte` guarda la región original elegida para inspección, incluso si el OCR no devuelve texto. Se admiten placas de una línea con 5 a 9 caracteres y al menos 2 dígitos. La confianza es una puntuación heurística. Para volver a las plantillas con el mismo YOLO, añade `--ocr local`. Para regenerar el clasificador, ejecuta `python entrenar_ocr.py`; el entrenamiento usa las fuentes disponibles en el equipo.

El motor adicional RapidOCR requiere sus dependencias y pesos.

```bash
python -m pip install rapidocr onnxruntime
python app.py --modelo runs/placas/weights/best.pt --ocr rapid
```

Para medir el sistema con placas mexicanas, usa fotos tomadas desde el ángulo de la caseta y transcribe la matrícula de cada foto. Mide por separado la detección, las lecturas completas y las aperturas incorrectas.

## Ajustar el OCR con fotos etiquetadas

Pon una placa por foto y usa su matrícula en el nombre del archivo, por ejemplo `PYC5877.jpeg`. Para varias fotos de la misma placa, usa nombres como `PYC5877__2.jpeg`. El script usa YOLO y las dos máscaras del OCR. Solo toma filas con todos los caracteres alineados con la etiqueta. La validación reserva una matrícula completa por turno; las fotos repetidas de esa matrícula quedan juntas.

```bash
python ajustar_ocr.py other
python app.py --modelo runs/placas/weights/best.pt --pesos-ocr ocr_ajustado.pt
```

El ajuste se guarda en `ocr_ajustado.pt` y se activa con `--pesos-ocr`. La app carga `ocr_caracteres.pt` por defecto cuando se ejecuta con YOLO.

## Informe del proyecto

### Técnicas de visión artificial

1. **Detección de placas.** Se entrenó YOLO11n para una sola clase a partir de pesos preentrenados. Las anotaciones CSV se convirtieron a recuadros normalizados. El entrenamiento duró 40 épocas y usó un tamaño de entrada de 640 píxeles y lotes de 16 imágenes. [Documentación de YOLO11](https://docs.ultralytics.com/models/yolo11)
2. **Corrección de perspectiva.** En el recorte de YOLO se usa escala de grises, suavizado gaussiano, bordes de Canny y cierre morfológico. Si se encuentra un cuadrilátero válido, se endereza la placa antes de binarizarla. [Canny en OpenCV](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html)
3. **Binarización adaptativa.** El OCR evalúa dos máscaras. Una se obtiene del recorte enderezado o, cuando falta un contorno válido, de la escala de grises original. La otra usa el mínimo de los canales de color por píxel. Las dos aplican un umbral gaussiano local invertido. [Umbral adaptativo en OpenCV](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html)
4. **Segmentación y OCR.** Los componentes conectados se agrupan por tamaño y alineación, se ordenan de izquierda a derecha y se normalizan a 24 × 34 píxeles. Una red convolucional en PyTorch clasifica cada letra o número. Se entrenó con glifos sintéticos y se ajustó con ejemplos de placas reales. El peso usado en estas pruebas incluye un ajuste de la letra `T`. [Ajuste fino en PyTorch](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)

### Dataset y validación de YOLO

| Partición | Imágenes disponibles | Imágenes anotadas | Recuadros |
|---|---:|---:|---:|
| Entrenamiento | 7 057 | 7 052 | 7 357 |
| Validación | 2 048 | 2 045 | 2 195 |
| Prueba | 1 020 | 1 019 | 1 085 |
| **Total** | **10 125** | **10 116** | **10 637** |

| Época | Precisión | Sensibilidad | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| 1 | 94,88 % | 85,31 % | 91,46 % | 58,45 % |
| **37** | **98,84 %** | **94,21 %** | **96,56 %** | **68,53 %** |
| 40 | 98,80 % | 94,12 % | 96,56 % | 68,49 % |

La época 37 obtuvo el mejor mAP50–95 en validación. Esta métrica mide la calidad de los recuadros de detección a varios niveles de solapamiento. [Métricas de detección de Ultralytics](https://docs.ultralytics.com/guides/yolo-performance-metrics)

![Evolución del mAP50 y mAP50–95 de YOLO durante las 40 épocas](reporte/figuras/validacion-yolo.png)

### Pruebas de acceso

Se probaron seis fotos y dos videos de `pruebas/`, numerados en orden aleatorio. Para esta evaluación se registró **Abierta** si la lectura seleccionada por el OCR coincidía exactamente con una entrada de la lista y **Cerrada** en caso contrario. La lista de la prueba fue `FCR4201`, `T3X201`, `UNE414F` y `XWA9294`.

| Archivo | Tipo | Lectura del OCR | Barrera |
|---|---|---|---|
| [1.png](pruebas/1.png) | Foto | `BCG432A` | Cerrada |
| [2.jpeg](pruebas/2.jpeg) | Foto | `TXX4055` | Cerrada |
| [3.jpeg](pruebas/3.jpeg) | Foto | `TYZ590B` | Cerrada |
| [4.mov](pruebas/4.mov) | Video | `T3X201` | Abierta |
| [5.jpg](pruebas/5.jpg) | Foto | `XNA9294` | Cerrada |
| [6.jpeg](pruebas/6.jpeg) | Foto | `FCR4201` | Abierta |
| [7.jpeg](pruebas/7.jpeg) | Foto | `PYC5877` | Cerrada |
| [8.mov](pruebas/8.mov) | Video | `UNE414F` | Abierta |

El resultado fue de **3 barreras abiertas y 5 cerradas**. En la prueba 5 las dos máscaras discreparon en el segundo carácter. El OCR eligió `XNA9294` y la barrera quedó cerrada. Las fotografías y algunos fotogramas de uno de los videos aportaron ejemplos al ajuste del OCR. Para medir el desempeño general se necesita una evaluación con vehículos y condiciones de captura aparte.

### Capturas de las ocho pruebas

Cada prueba muestra el recuadro de YOLO, las etapas de preprocesamiento y la segmentación de letras y números en ambas máscaras. En los videos se muestra el fotograma que seleccionó el analizador.

#### Prueba 1 · 1.png · BCG432A · Cerrada

![Prueba 1, detección y estado de la barrera](reporte/capturas/prueba-01.png)

![Prueba 1, etapas de preprocesamiento del recorte](reporte/capturas/proceso-01.png)

![Prueba 1, máscaras y segmentación de caracteres](reporte/capturas/segmentacion-01.png)

#### Prueba 2 · 2.jpeg · TXX4055 · Cerrada

![Prueba 2, detección y estado de la barrera](reporte/capturas/prueba-02.png)

![Prueba 2, etapas de preprocesamiento del recorte](reporte/capturas/proceso-02.png)

![Prueba 2, máscaras y segmentación de caracteres](reporte/capturas/segmentacion-02.png)

#### Prueba 3 · 3.jpeg · TYZ590B · Cerrada

![Prueba 3, detección y estado de la barrera](reporte/capturas/prueba-03.png)

![Prueba 3, etapas de preprocesamiento del recorte](reporte/capturas/proceso-03.png)

![Prueba 3, máscaras y segmentación de caracteres](reporte/capturas/segmentacion-03.png)

#### Prueba 4 · 4.mov · T3X201 · Abierta

![Prueba 4, detección y estado de la barrera](reporte/capturas/prueba-04.png)

![Prueba 4, etapas de preprocesamiento del recorte](reporte/capturas/proceso-04.png)

![Prueba 4, máscaras y segmentación de caracteres](reporte/capturas/segmentacion-04.png)

#### Prueba 5 · 5.jpg · XNA9294 · Cerrada

![Prueba 5, detección y estado de la barrera](reporte/capturas/prueba-05.png)

![Prueba 5, etapas de preprocesamiento del recorte](reporte/capturas/proceso-05.png)

![Prueba 5, máscaras y segmentación de caracteres](reporte/capturas/segmentacion-05.png)

#### Prueba 6 · 6.jpeg · FCR4201 · Abierta

![Prueba 6, detección y estado de la barrera](reporte/capturas/prueba-06.png)

![Prueba 6, etapas de preprocesamiento del recorte](reporte/capturas/proceso-06.png)

![Prueba 6, máscaras y segmentación de caracteres](reporte/capturas/segmentacion-06.png)

#### Prueba 7 · 7.jpeg · PYC5877 · Cerrada

![Prueba 7, detección y estado de la barrera](reporte/capturas/prueba-07.png)

![Prueba 7, etapas de preprocesamiento del recorte](reporte/capturas/proceso-07.png)

![Prueba 7, máscaras y segmentación de caracteres](reporte/capturas/segmentacion-07.png)

#### Prueba 8 · 8.mov · UNE414F · Abierta

![Prueba 8, detección y estado de la barrera](reporte/capturas/prueba-08.png)

![Prueba 8, etapas de preprocesamiento del recorte](reporte/capturas/proceso-08.png)

![Prueba 8, máscaras y segmentación de caracteres](reporte/capturas/segmentacion-08.png)
