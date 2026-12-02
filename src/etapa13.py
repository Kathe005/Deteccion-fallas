import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from nucleo import mse_por_bloques

TAM = 128
BLOQUE = 16
UMBRAL = 0.43   # fijado ANTES de ver estas fotos; NO cambiarlo despues
CARPETA = "imagenes_sesion3"
EXT = (".jpg", ".jpeg", ".png")

def suavizar(a):
    p = np.pad(a, 1, mode="edge")
    s = np.zeros_like(a)
    for i in range(3):
        for j in range(3):
            s += p[i:i + a.shape[0], j:j + a.shape[1]]
    return s / 9

def cargar_imagen(ruta):
    img = Image.open(ruta).convert("L").resize((TAM, TAM))
    a = suavizar(np.array(img, dtype=float))
    return (a - a.mean()) / a.std()

archivos = sorted(f for f in os.listdir(CARPETA) if f.lower().endswith(EXT))
patrones = [f for f in archivos if f.lower().startswith("patron")]
if len(patrones) != 1:
    raise SystemExit("Debe haber exactamente 1 foto 'patron' en " + CARPETA)
patron = cargar_imagen(os.path.join(CARPETA, patrones[0]))

filas = []
for nombre in archivos:
    bajo = nombre.lower()
    if bajo.startswith("buena"):
        real = "buena"
    elif bajo.startswith("mala"):
        real = "mala"
    else:
        continue
    img = cargar_imagen(os.path.join(CARPETA, nombre))
    interior = mse_por_bloques(img, patron, BLOQUE)[1:-1, 1:-1]
    mx = interior.max()
    veredicto = "RECHAZADO" if mx >= UMBRAL else "APROBADO"
    acierto = (veredicto == "RECHAZADO") == (real == "mala")
    filas.append((nombre, real, mx, veredicto, acierto, img, interior))

if not filas:
    raise SystemExit("No hay fotos buenaN o malaN en " + CARPETA)

print("Umbral fijo = %.2f" % UMBRAL)
print("%-14s %-7s %9s  %-10s %s" % ("foto", "real", "MSE max", "veredicto", "acierto"))
for nombre, real, mx, veredicto, acierto, img, interior in filas:
    print("%-14s %-7s %9.3f  %-10s %s" % (nombre, real, mx, veredicto, "si" if acierto else "NO"))

vn = sum(1 for f in filas if f[1] == "buena" and f[3] == "APROBADO")
fp = sum(1 for f in filas if f[1] == "buena" and f[3] == "RECHAZADO")
fn = sum(1 for f in filas if f[1] == "mala" and f[3] == "APROBADO")
vp = sum(1 for f in filas if f[1] == "mala" and f[3] == "RECHAZADO")
print("")
print("              Aprobada  Rechazada")
print("Real buena    %6d    %6d" % (vn, fp))
print("Real mala     %6d    %6d" % (fn, vp))
print("Aciertos: %d de %d" % (vn + vp, len(filas)))

b = [f[2] for f in filas if f[1] == "buena"]
m = [f[2] for f in filas if f[1] == "mala"]
if b and m:
    print("Peor buena: %.3f   Mejor mala: %.3f" % (max(b), min(m)))
    if max(b) < min(m):
        print("Las clases SI se separan con algun umbral entre esos dos valores.")
    else:
        print("Las clases se solapan: ningun umbral las separa.")

n = len(filas)
vmax = max(f[2] for f in filas)
fig, ejes = plt.subplots(2, n, figsize=(2.6 * n, 6), squeeze=False)
for k, (nombre, real, mx, veredicto, acierto, img, interior) in enumerate(filas):
    ejes[0, k].imshow(img, cmap="gray")
    ejes[0, k].set_title("%s\n%s" % (nombre, veredicto), fontsize=9)
    ejes[1, k].imshow(interior, cmap="hot", vmin=0, vmax=vmax)
    ejes[1, k].set_title("max %.2f" % mx, fontsize=9)
for ax in ejes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])

os.makedirs("resultados", exist_ok=True)
plt.savefig("resultados/etapa13_validacion.png", dpi=150)
plt.show()