"""Convierte las anotaciones actuales y, opcionalmente, entrena YOLO."""
import argparse
import csv
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parent


def convertir(origen, destino):
    destino.mkdir(parents=True, exist_ok=True)
    for particion, carpeta in (("train", "train"), ("val", "valid"), ("test", "test")):
        datos = origen / carpeta / carpeta
        imagenes = destino / "images" / particion
        etiquetas = destino / "labels" / particion
        cajas = defaultdict(list)
        with (datos / "_annotations.csv").open(encoding="utf-8-sig", newline="") as archivo:
            for fila in csv.DictReader(archivo):
                nombre = fila["filename"]
                ancho, alto = int(fila["width"]), int(fila["height"])
                x1, y1, x2, y2 = (int(fila[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
                if (fila["class"] != "License_Plate" or Path(nombre).name != nombre
                        or not (0 <= x1 < x2 <= ancho and 0 <= y1 < y2 <= alto)):
                    raise ValueError(f"Anotación inválida en {particion}: {fila}")
                valores = ((x1 + x2) / (2 * ancho), (y1 + y2) / (2 * alto),
                           (x2 - x1) / ancho, (y2 - y1) / alto)
                cajas[nombre].append("0 " + " ".join(f"{v:.8f}" for v in valores))
        imagenes.mkdir(parents=True, exist_ok=True)
        etiquetas.mkdir(parents=True, exist_ok=True)
        for nombre, lineas in cajas.items():
            original, copia = datos / nombre, imagenes / nombre
            if not original.is_file():
                raise ValueError(f"Falta la imagen {original}")
            if not copia.exists():
                try:
                    os.link(original, copia)
                except OSError:
                    shutil.copy2(original, copia)
            (etiquetas / Path(nombre).with_suffix(".txt")).write_text(
                "\n".join(lineas) + "\n", encoding="ascii"
            )
        omitidas = sum(1 for p in datos.glob("*.jpg") if p.name not in cajas)
        print(f"{particion}: {len(cajas)} imágenes, {sum(map(len, cajas.values()))} cajas, "
              f"{omitidas} imágenes sin anotación omitidas")
    yaml = destino / "placas.yaml"
    yaml.write_text(
        f"path: {json.dumps(str(destino), ensure_ascii=False)}\n"
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: placa\n",
        encoding="utf-8",
    )
    return yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origen", type=Path, default=RAIZ / "archive")
    parser.add_argument("--destino", type=Path, default=RAIZ / "dataset_yolo")
    parser.add_argument("--entrenar", action="store_true")
    parser.add_argument("--modelo", default="yolo11n.pt")
    parser.add_argument("--epocas", type=int, default=30)
    parser.add_argument("--dispositivo", help="Por ejemplo mps, cpu o 0")
    args = parser.parse_args()
    yaml = convertir(args.origen.resolve(), args.destino.resolve())
    print(yaml)
    if args.entrenar:
        try:
            from ultralytics import YOLO
        except ImportError:
            parser.error("Para entrenar instala ultralytics.")
        parametros = {"device": args.dispositivo} if args.dispositivo else {}
        modelo = YOLO(args.modelo)
        modelo.train(data=str(yaml), epochs=args.epocas, imgsz=640,
                     project=str(RAIZ / "runs"), name="placas", **parametros)
        print(f"Pesos: {modelo.trainer.best}")


if __name__ == "__main__":
    main()
