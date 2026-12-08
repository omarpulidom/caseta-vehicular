"""Caseta de acceso simulada. Ejecuta sin argumentos para abrir la interfaz."""
import argparse
import json
from pathlib import Path

import cv2 as cv

from placas import RAIZ, Lector, cargar_lista, es_matricula, guardar_lista, marcar, normalizar

DEMO = (RAIZ / "archive" / "test" / "test"
        / "CarLongPlate122_jpg.rf.8c4ac59c09396f569a502b728997cec4.jpg")
DEMO_RED = (RAIZ / "archive" / "test" / "test"
            / "6-cdmx2018aa_jpg.rf.bc5139e1abf6719cde9dc7399d29d33e.jpg")
EXT_VIDEO = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def analizar(lector, ruta, autorizadas):
    if ruta.suffix.lower() in EXT_VIDEO:
        return lector.video(ruta, autorizadas)
    return lector.imagen(ruta, autorizadas)


def interfaz(lector, detector, motor_ocr, foto_demo):
    import tkinter as tk
    from concurrent.futures import ThreadPoolExecutor
    from tempfile import TemporaryDirectory
    from tkinter import filedialog, messagebox, ttk

    from PIL import Image, ImageTk

    from lectura_video import LecturasEnReproduccion
    from reproductor import Reproductor
    from video_marcado import generar_video_marcado
    from vista_ocr import VistaOCR

    fondo, panel, borde = "#101820", "#172430", "#2a3e4c"
    claro, secundario, verde = "#f2f7f7", "#a8bdc8", "#7ee1bd"

    ventana = tk.Tk()
    ventana.title("Caseta | Control de acceso")
    ventana.geometry("1060x650")
    ventana.minsize(850, 590)
    ventana.configure(bg=fondo)

    def etiqueta(padre, texto, tam, color=claro, negrita=False, bg=panel, **opciones):
        peso = "bold" if negrita else "normal"
        return tk.Label(padre, text=texto, font=("Helvetica", tam, peso), bg=bg,
                        fg=color, anchor="w", **opciones)

    def boton(padre, texto, accion, primario=False):
        bg, fg = (verde, "#10251e") if primario else (borde, claro)
        return tk.Button(padre, text=texto, command=accion, relief="flat",
                         bg=bg, fg=fg, activebackground="#b8ebd9", activeforeground="#10251e",
                         padx=13, pady=7, cursor="hand2", font=("Helvetica", 12, "bold"),
                         highlightbackground=padre["bg"])

    encabezado = tk.Frame(ventana, bg=fondo)
    encabezado.pack(fill="x", padx=28, pady=(23, 18))
    etiqueta(encabezado, "Caseta vehicular", 26, negrita=True, bg=fondo).pack(side="left")
    etiqueta(encabezado, f"{detector}  ·  {motor_ocr}", 12, secundario, bg=fondo).pack(side="right")
    estilo = ttk.Style(ventana)
    estilo.theme_use("clam")
    estilo.configure("Caseta.TNotebook", background=fondo, borderwidth=0)
    estilo.configure("Caseta.TNotebook.Tab", padding=(14, 6), background=borde, foreground=claro)
    estilo.map("Caseta.TNotebook.Tab", background=[("selected", panel)],
               foreground=[("selected", verde)])
    pestanas = ttk.Notebook(ventana, style="Caseta.TNotebook")
    pestanas.pack(fill="both", expand=True, padx=28, pady=(0, 26))
    contenido = tk.Frame(pestanas, bg=fondo)
    pestanas.add(contenido, text="Captura")
    vista_ocr = VistaOCR(pestanas)
    pestanas.add(vista_ocr, text="Preprocesamiento")
    vista_ocr.actualizar([], "Abre una foto o un video desde Captura.")
    contenido.columnconfigure(0, weight=1)
    contenido.columnconfigure(1, minsize=278)
    contenido.rowconfigure(0, weight=1)

    izquierda = tk.Frame(contenido, bg=panel, highlightthickness=1, highlightbackground=borde)
    izquierda.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
    derecha = tk.Frame(contenido, bg=panel, highlightthickness=1, highlightbackground=borde)
    derecha.grid(row=0, column=1, sticky="nsew")

    controles = tk.Frame(izquierda, bg=panel)
    controles.pack(fill="x", padx=16, pady=14)
    visor = tk.Canvas(izquierda, bg="#0c141b", highlightthickness=0)
    visor.pack(fill="both", expand=True, padx=16)
    archivo = etiqueta(izquierda, "Selecciona una foto o un video grabado.", 12, secundario)
    archivo.pack(fill="x", padx=16, pady=12)

    etiqueta(derecha, "Resultado de acceso", 16, negrita=True).pack(fill="x", padx=16, pady=(17, 8))
    estado = etiqueta(derecha, "Barrera cerrada", 17, negrita=True)
    estado.pack(fill="x", padx=16)
    placa = etiqueta(derecha, "Sin lectura", 19, secundario, negrita=True)
    placa.pack(fill="x", padx=16, pady=(7, 0))
    detalle = etiqueta(derecha, "Esperando un archivo", 12, secundario, wraplength=240, justify="left")
    detalle.pack(fill="x", padx=16, pady=(4, 16))
    tk.Frame(derecha, bg=borde, height=1).pack(fill="x", padx=16, pady=(0, 12))
    etiqueta(derecha, "Placas autorizadas", 15, negrita=True).pack(fill="x", padx=16)
    etiqueta(derecha, "Una placa por línea", 11, secundario).pack(fill="x", padx=16, pady=(3, 7))
    lista = tk.Text(derecha, width=24, height=6, bg=fondo, fg=claro,
                    insertbackground=claro, relief="flat", padx=8, pady=8, font=("Menlo", 13))
    lista.pack(fill="x", padx=16)
    try:
        lista.insert("1.0", "\n".join(sorted(cargar_lista())))
    except (OSError, ValueError) as error:
        messagebox.showerror("Lista autorizada", str(error), parent=ventana)
    guardado = etiqueta(derecha, "", 11, secundario)
    guardado.pack(side="bottom", fill="x", padx=16, pady=12)

    def guardar():
        try:
            placas = guardar_lista(lista.get("1.0", "end-1c"))
        except (OSError, ValueError) as error:
            messagebox.showerror("Lista autorizada", str(error), parent=ventana)
            return
        lista.delete("1.0", "end")
        lista.insert("1.0", "\n".join(sorted(placas)))
        guardado.configure(text=f"{len(placas)} placas guardadas")

    guardar_boton = boton(derecha, "Guardar lista", guardar)
    guardar_boton.pack(anchor="w", padx=16, pady=10)

    trabajador = ThreadPoolExecutor(max_workers=1)
    foto_original = None
    foto_tk = None
    lectura_reproduccion = None
    pasos_reproduccion = []
    estado_reproduccion = None

    def redibujar(_evento=None):
        nonlocal foto_tk
        ancho, alto = visor.winfo_width(), visor.winfo_height()
        visor.delete("all")
        if foto_original is None:
            visor.create_text(ancho // 2, alto // 2, text="Vista de la caseta", fill=secundario,
                              font=("Helvetica", 15))
            return
        miniatura = foto_original.copy()
        miniatura.thumbnail((max(1, ancho - 10), max(1, alto - 10)), Image.Resampling.LANCZOS)
        foto_tk = ImageTk.PhotoImage(miniatura)
        visor.create_image(ancho // 2, alto // 2, image=foto_tk)

    def mostrar_fotograma(fotograma):
        nonlocal foto_original
        foto_original = Image.fromarray(cv.cvtColor(fotograma, cv.COLOR_BGR2RGB))
        redibujar()

    def presentar_resultado(resultado, error_video=None):
        acceso = resultado.estado == "AUTORIZADO"
        estado.configure(text="Barrera abierta" if acceso else "Barrera cerrada",
                         fg=verde if acceso else "#ffd085")
        lectura = resultado.lectura
        placa.configure(text=lectura.texto if lectura else "Sin lectura")
        texto = "Placa autorizada" if acceso else resultado.mensaje
        if lectura:
            texto += f"\nConfianza estimada {lectura.confianza:.0%}"
        if resultado.fotogramas > 1:
            texto += f" · {resultado.fotogramas} muestras"
        if error_video:
            texto += f"\n{error_video}"
        detalle.configure(text=texto)

    def reproducir_fotograma(fotograma, posicion):
        nonlocal estado_reproduccion
        mostrar_fotograma(fotograma)
        if lectura_reproduccion is None:
            return
        lectura, estado_actual, diagnostico, ultimo = lectura_reproduccion.en(posicion)
        vista = lectura, estado_actual, diagnostico, ultimo
        if vista == estado_reproduccion:
            return
        if ultimo:
            presentar_resultado(lectura_reproduccion.resultado)
        else:
            acceso = estado_actual == "AUTORIZADO"
            estado.configure(text="Barrera abierta" if acceso else "Barrera cerrada",
                             fg=verde if acceso else claro)
            placa.configure(text=lectura.texto if lectura else "Sin lectura")
            if estado_actual == "ESPERANDO":
                texto = "Lectura pendiente de confirmar" if lectura else "Esperando que aparezca la placa"
            else:
                texto = "Placa autorizada" if acceso else lectura_reproduccion.resultado.mensaje
            detalle.configure(text=texto)
        if estado_reproduccion is None or diagnostico != estado_reproduccion[2]:
            if diagnostico:
                vista_ocr.actualizar(pasos_reproduccion, "Sin recorte para analizar.",
                                     "Fotograma usado para el resultado de acceso")
            else:
                vista_ocr.actualizar([], "Reproduce el video hasta el fotograma analizado.")
        estado_reproduccion = vista

    reproductor = Reproductor(izquierda, reproducir_fotograma)

    def analizar_con_pasos(ruta, autorizadas, es_video):
        if not es_video:
            resultado = lector.imagen(ruta, autorizadas)
            return resultado, lector.diagnosticar(resultado), None, None, None
        lecturas, origen = {}, []
        resultado = lector.video(ruta, autorizadas, lecturas)
        pasos = lector.diagnosticar(resultado)
        temporal = TemporaryDirectory(prefix="caseta-video-")
        try:
            generar_video_marcado(lector, ruta, Path(temporal.name) / "marcado.mp4",
                                  origen_por_fotograma=origen, fotogramas_ocr=lecturas)
        except (OSError, ValueError, cv.error) as error:
            temporal.cleanup()
            return resultado, pasos, None, str(error), None
        reproduccion = LecturasEnReproduccion(resultado, lecturas, origen)
        return resultado, pasos, temporal, None, reproduccion

    def mostrar(futuro, es_video):
        nonlocal lectura_reproduccion, pasos_reproduccion
        if not futuro.done():
            ventana.after(55, mostrar, futuro, es_video)
            return
        for widget in acciones:
            widget.configure(state="normal")
        try:
            resultado, pasos, temporal, error_video, reproduccion = futuro.result()
        except Exception as error:
            estado.configure(text="Barrera cerrada", fg="#ffd085")
            detalle.configure(text=str(error))
            vista_ocr.actualizar([], "No se pudo procesar el archivo.")
            return
        if temporal is not None:
            lectura_reproduccion, pasos_reproduccion = reproduccion, pasos
            try:
                reproductor.abrir(Path(temporal.name) / "marcado.mp4", temporal)
            except ValueError as error:
                error_video = str(error)
            else:
                reproductor.pack(fill="x", padx=16, pady=(8, 0), before=archivo)
                reproductor.alternar()
                return
        mostrar_fotograma(marcar(resultado))
        presentar_resultado(resultado, error_video)
        contexto = "Fotograma usado para el resultado de acceso" if es_video else "Foto analizada"
        vista_ocr.actualizar(pasos, "El detector no encontró un recorte para analizar.", contexto)

    def procesar(ruta):
        nonlocal foto_original, lectura_reproduccion, pasos_reproduccion, estado_reproduccion
        try:
            autorizadas = cargar_lista()
        except (OSError, ValueError) as error:
            messagebox.showerror("Lista autorizada", str(error), parent=ventana)
            return
        reproductor.cerrar()
        reproductor.pack_forget()
        lectura_reproduccion = estado_reproduccion = None
        pasos_reproduccion = []
        for widget in acciones:
            widget.configure(state="disabled")
        archivo.configure(text=ruta.name if len(ruta.name) <= 68 else ruta.name[:65] + "…")
        estado.configure(text="Barrera cerrada", fg=claro)
        placa.configure(text="Analizando…")
        detalle.configure(text="Procesando archivo")
        foto_original = None
        redibujar()
        vista_ocr.actualizar([], "Procesando archivo…")
        es_video = ruta.suffix.lower() in EXT_VIDEO
        mostrar(trabajador.submit(analizar_con_pasos, ruta, autorizadas, es_video), es_video)

    def elegir():
        nombre = filedialog.askopenfilename(
            title="Abrir foto o video",
            filetypes=[("Fotos y videos", "*.jpg *.jpeg *.png *.webp *.bmp *.mp4 *.mov *.avi *.mkv *.webm"),
                       ("Todos los archivos", "*")],
            parent=ventana,
        )
        if nombre:
            procesar(Path(nombre))

    abrir = boton(controles, "Abrir foto o video", elegir, primario=True)
    abrir.pack(side="left", padx=(0, 8))
    acciones = [abrir, guardar_boton]
    if foto_demo.is_file():
        demo = boton(controles, "Probar foto de ejemplo", lambda: procesar(foto_demo))
        demo.pack(side="left")
        acciones.append(demo)

    def cerrar():
        reproductor.cerrar()
        trabajador.shutdown(wait=False, cancel_futures=True)
        ventana.destroy()

    def pausar_al_inspeccionar(_evento):
        if pestanas.select() != str(contenido):
            reproductor.pausar()

    visor.bind("<Configure>", redibujar)
    pestanas.bind("<<NotebookTabChanged>>", pausar_al_inspeccionar)
    ventana.protocol("WM_DELETE_WINDOW", cerrar)
    ventana.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archivo", nargs="?", type=Path, help="Foto o video para procesar en terminal")
    parser.add_argument("--demo", action="store_true", help="Procesa una foto incluida en archive")
    parser.add_argument("--modelo", type=Path, help="Pesos YOLO de detección de placas")
    parser.add_argument("--ocr", choices=("red", "local", "rapid"),
                        help="OCR neuronal por defecto con YOLO, plantillas sin YOLO")
    parser.add_argument("--pesos-ocr", type=Path, help="Archivo .pt del OCR neuronal")
    parser.add_argument("--recorte", type=Path, help="Guarda el recorte detectado para inspección")
    parser.add_argument("--autorizar", action="append", default=[], metavar="PLACA",
                        help="Agrega una autorización solo durante esta ejecución en terminal")
    parser.add_argument("--video-marcado", type=Path, help="Guarda una copia MP4 con detecciones")
    parser.add_argument("--salida", type=Path, help="Guarda la imagen con el recuadro, por ejemplo resultado.jpg")
    args = parser.parse_args()
    if args.demo and args.archivo:
        parser.error("Usa un archivo o --demo.")
    try:
        motor = args.ocr or ("red" if args.modelo or args.pesos_ocr else "local")
        if args.pesos_ocr and motor != "red":
            parser.error("--pesos-ocr requiere el OCR neuronal.")
        lector = Lector(args.modelo, motor, args.pesos_ocr)
        foto_demo = DEMO_RED if motor == "red" else DEMO
        ruta = foto_demo if args.demo else args.archivo
        if ruta is None:
            if args.salida or args.recorte or args.autorizar or args.video_marcado:
                parser.error("Las opciones de salida y autorización requieren un archivo o --demo.")
            interfaz(lector, "YOLO" if args.modelo else "OpenCV",
                     {"rapid": "RapidOCR", "red": "OCR neuronal", "local": "OCR por plantillas"}[motor],
                     foto_demo)
            return
        if args.video_marcado and ruta.suffix.lower() not in EXT_VIDEO:
            parser.error("--video-marcado requiere un archivo de video.")
        extras = {normalizar(texto) for texto in args.autorizar}
        if not all(es_matricula(texto) for texto in extras):
            parser.error("--autorizar espera matrículas de 5 a 9 caracteres con al menos 2 dígitos.")
        resultado = analizar(lector, ruta, cargar_lista() | extras)
        lectura = resultado.lectura
        if args.video_marcado:
            from video_marcado import generar_video_marcado
            generar_video_marcado(lector, ruta, args.video_marcado)
        if args.salida and not cv.imwrite(str(args.salida), marcar(resultado)):
            raise ValueError("No se pudo escribir la imagen de salida.")
        if args.recorte and resultado.caja:
            x1, y1, x2, y2 = resultado.caja
            if not cv.imwrite(str(args.recorte), resultado.imagen[y1:y2, x1:x2]):
                raise ValueError("No se pudo guardar el recorte.")
        print(json.dumps({
            "estado": resultado.estado, "mensaje": resultado.mensaje,
            "placa": lectura.texto if lectura else None,
            "confianza": round(lectura.confianza, 3) if lectura else None,
            "caja": resultado.caja,
            "muestras": resultado.fotogramas,
        }, ensure_ascii=False))
    except (OSError, ValueError, cv.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
