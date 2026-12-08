"""Pestaña de inspección del OCR para la interfaz Tkinter."""
import tkinter as tk
from tkinter import ttk

import cv2 as cv
from PIL import Image, ImageTk


class VistaOCR(ttk.Frame):
    def __init__(self, padre):
        super().__init__(padre)
        panel, fondo, texto, secundario = "#172430", "#0c141b", "#f2f7f7", "#a8bdc8"
        self.pasos = []
        self.fotos = []
        self.mensaje = "Abre una foto o un video para ver el procesamiento del recorte."
        menu = tk.Frame(self, bg=panel)
        menu.pack(side="left", fill="y", padx=(0, 12))
        tk.Label(menu, text="Etapas del OCR", bg=panel, fg=texto,
                 font=("Helvetica", 14, "bold"), anchor="w").pack(fill="x", padx=12, pady=10)
        lista_panel = tk.Frame(menu, bg=panel)
        lista_panel.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        barra = ttk.Scrollbar(lista_panel, orient="vertical")
        barra.pack(side="right", fill="y")
        self.lista = tk.Listbox(
            lista_panel, width=29, bg=fondo, fg=texto, selectbackground="#386a62",
            selectforeground=texto, exportselection=False, highlightthickness=0,
            relief="flat", font=("Helvetica", 12), yscrollcommand=barra.set,
        )
        self.lista.pack(side="left", fill="both", expand=True)
        barra.configure(command=self.lista.yview)
        self.lista.bind("<<ListboxSelect>>", self.seleccionar)

        vista = tk.Frame(self, bg=panel)
        vista.pack(side="left", fill="both", expand=True)
        self.titulo = tk.Label(vista, text="Preprocesamiento", bg=panel, fg=texto,
                               font=("Helvetica", 16, "bold"), anchor="w")
        self.titulo.pack(fill="x", padx=14, pady=(12, 2))
        self.meta = tk.Label(vista, bg=panel, fg=secundario, anchor="w")
        self.meta.pack(fill="x", padx=14, pady=(0, 6))
        self.lienzo = tk.Canvas(vista, bg=fondo, highlightthickness=0, height=250)
        self.lienzo.pack(fill="both", expand=True, padx=14)
        self.lienzo.bind("<Configure>", self.redibujar)
        detalle_panel = tk.Frame(vista, bg=panel)
        detalle_panel.pack(fill="x", padx=14, pady=(7, 12))
        barra_detalle = ttk.Scrollbar(detalle_panel, orient="vertical")
        barra_detalle.pack(side="right", fill="y")
        self.detalle = tk.Text(
            detalle_panel, height=3, width=20, wrap="word", bg=panel, fg=texto,
            relief="flat", highlightthickness=0, font=("Helvetica", 12),
            yscrollcommand=barra_detalle.set, state="disabled",
        )
        self.detalle.pack(side="left", fill="both", expand=True)
        barra_detalle.configure(command=self.detalle.yview)

    def actualizar(self, pasos, mensaje="", contexto=""):
        self.pasos = pasos
        self.mensaje = mensaje
        self.contexto = contexto
        self.lista.delete(0, "end")
        for paso in pasos:
            self.lista.insert("end", paso.titulo)
        if pasos:
            self.lista.selection_set(0)
        self.seleccionar()

    def paso_actual(self):
        seleccion = self.lista.curselection()
        return self.pasos[seleccion[0]] if seleccion else None

    def seleccionar(self, _evento=None):
        paso = self.paso_actual()
        self.titulo.configure(text=paso.titulo if paso is not None else "Preprocesamiento")
        self.detalle.configure(state="normal")
        self.detalle.delete("1.0", "end")
        if paso is not None:
            alto, ancho = paso.imagen.shape[:2]
            unidades = f"{ancho} × {alto} px"
            self.meta.configure(text=f"{self.contexto}  ·  {unidades}" if self.contexto else unidades)
            lineas = [paso.detalle] if paso.detalle else []
            if paso.evaluada:
                lecturas = "  ·  ".join(dict.fromkeys(paso.lecturas))
                lineas.append(f"Lecturas de esta variante: {lecturas}" if lecturas
                              else "Esta variante no produjo una lectura.")
            self.detalle.insert("1.0", "\n".join(lineas))
        else:
            self.meta.configure(text="")
        self.detalle.configure(state="disabled")
        self.redibujar()

    def redibujar(self, _evento=None):
        self.lienzo.delete("all")
        self.fotos = []
        paso = self.paso_actual()
        ancho, alto = self.lienzo.winfo_width(), self.lienzo.winfo_height()
        if paso is None:
            self.lienzo.create_text(ancho / 2, alto / 2, text=self.mensaje,
                                   fill="#a8bdc8", justify="center", width=max(1, ancho - 28))
            return
        if paso.segmentacion is None:
            self.dibujar_imagen(paso.imagen, 0, 0, ancho, alto, nitida=paso.evaluada)
            return
        mitad = ancho // 2
        alto_glifos = min(100, alto // 3)
        for x, imagen, etiqueta in (
            (0, paso.imagen, "Máscara evaluada"),
            (mitad, paso.segmentacion, "Segmentación de una fila"),
        ):
            self.dibujar_imagen(imagen, x, 23, mitad, alto - alto_glifos - 23, nitida=True)
            self.lienzo.create_text(x + mitad / 2, 13, text=etiqueta, fill="#a8bdc8")
        self.lienzo.create_text(ancho / 2, alto - alto_glifos + 10,
                                text="Caracteres normalizados en orden de lectura", fill="#a8bdc8")
        self.dibujar_imagen(paso.glifos, 0, alto - alto_glifos + 20,
                            ancho, alto_glifos - 20, nitida=True)

    def dibujar_imagen(self, matriz, x, y, ancho, alto, nitida=False):
        if ancho <= 12 or alto <= 12:
            return
        if matriz.ndim == 3:
            matriz = cv.cvtColor(matriz, cv.COLOR_BGR2RGB)
        imagen = Image.fromarray(matriz)
        escala = min((ancho - 12) / imagen.width, (alto - 12) / imagen.height, 4)
        remuestreo = Image.Resampling.NEAREST if nitida else Image.Resampling.LANCZOS
        imagen = imagen.resize((max(1, round(imagen.width * escala)),
                                max(1, round(imagen.height * escala))), remuestreo)
        foto = ImageTk.PhotoImage(imagen, master=self.lienzo)
        self.fotos.append(foto)
        self.lienzo.create_image(x + ancho / 2, y + alto / 2, image=foto)
