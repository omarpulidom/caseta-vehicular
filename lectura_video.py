"""Vincula las lecturas del video original con los fotogramas del reproductor."""
from bisect import bisect_right


class LecturasEnReproduccion:
    def __init__(self, resultado, lecturas, origen_por_fotograma):
        self.resultado = resultado
        self.origen_por_fotograma = origen_por_fotograma
        self.indices = sorted(lecturas)
        self.lecturas = lecturas

    def en(self, posicion):
        indice = self.origen_por_fotograma[posicion]
        ultimo = posicion == len(self.origen_por_fotograma) - 1
        confirmado = self.resultado.confirmacion_video
        if ultimo:
            lectura = self.resultado.lectura
            estado = self.resultado.estado
        elif confirmado is not None and indice >= confirmado:
            lectura = self.lecturas[confirmado]
            estado = self.resultado.estado
        else:
            anterior = bisect_right(self.indices, indice) - 1
            lectura = self.lecturas[self.indices[anterior]] if anterior >= 0 else None
            estado = "ESPERANDO"
        indice_resultado = self.resultado.indice_video
        diagnostico_visible = indice_resultado is not None and indice >= indice_resultado
        return lectura, estado, diagnostico_visible, ultimo
