"""Controles de reproducción para el visor de Captura."""
import time
import tkinter as tk
from tkinter import ttk

import cv2 as cv


class Reproductor(ttk.Frame):
    def __init__(self, padre, mostrar_fotograma):
        super().__init__(padre)
        self.mostrar_fotograma = mostrar_fotograma
        self.video = None
        self.temporal = None
        self.pendiente = None
        self.posicion = 0
        self.siguiente = 0
        self.total = 0
        self.fps = 24.0
        self.boton = ttk.Button(self, text="Reproducir", command=self.alternar)
        self.boton.pack(side="left", padx=(0, 8))
        self.valor = tk.DoubleVar(master=self)
        self.cursor = ttk.Scale(self, from_=0, to=1, variable=self.valor, command=self.mover)
        self.cursor.pack(side="left", fill="x", expand=True)
        self.tiempo = ttk.Label(self, width=15, anchor="e")
        self.tiempo.pack(side="right", padx=(8, 0))

    def abrir(self, ruta, temporal):
        self.cerrar()
        self.temporal = temporal
        self.video = cv.VideoCapture(str(ruta))
        self.total = int(self.video.get(cv.CAP_PROP_FRAME_COUNT))
        self.fps = self.video.get(cv.CAP_PROP_FPS) or 24.0
        if self.total < 1 or not self.mostrar(0):
            self.cerrar()
            raise ValueError("No se pudo abrir la reproducción marcada.")
        self.cursor.configure(to=max(1, self.total - 1))

    def mostrar(self, posicion):
        if self.video is None:
            return False
        if posicion != self.siguiente:
            self.video.set(cv.CAP_PROP_POS_FRAMES, posicion)
        ok, fotograma = self.video.read()
        if not ok:
            return False
        self.posicion, self.siguiente = posicion, posicion + 1
        self.valor.set(posicion)
        self.tiempo.configure(text=f"{posicion/self.fps:.1f} / {self.total/self.fps:.1f} s")
        self.mostrar_fotograma(fotograma, posicion)
        return True

    def alternar(self):
        if self.pendiente is not None:
            self.pausar()
            return
        if self.posicion >= self.total - 1:
            self.mostrar(0)
        self.boton.configure(text="Pausar")
        self.pendiente = self.after(round(1000 / self.fps), self.avanzar)

    def avanzar(self):
        self.pendiente = None
        inicio = time.monotonic()
        if self.siguiente >= self.total or not self.mostrar(self.siguiente):
            self.pausar()
            return
        espera = max(1, round(1000 * (1 / self.fps - (time.monotonic() - inicio))))
        self.pendiente = self.after(espera, self.avanzar)

    def mover(self, posicion):
        if self.video is not None:
            self.pausar()
            self.mostrar(min(self.total - 1, round(float(posicion))))

    def pausar(self):
        if self.pendiente is not None:
            self.after_cancel(self.pendiente)
            self.pendiente = None
        self.boton.configure(text="Reproducir")

    def cerrar(self):
        self.pausar()
        if self.video is not None:
            self.video.release()
            self.video = None
        if self.temporal is not None:
            self.temporal.cleanup()
            self.temporal = None
