import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from nucleo import mse_por_bloques

TAM = 128
BLOQUE = 16
UMBRAL = 5.64   # fijado en la etapa 9; NO se recalcula con las fotos nuevas
CARPETA = "imagenes_nuevas"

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

patron = cargar_imagen("imagenes/patron.jpg")

filas = []
for nombre in sorted(os.listdir(CARPETA)):
    if not nombre.lower().endswith((".jpg", ".jpeg", ".png")):
        continue
    if nombre.startswith("buena"):
        real = "buena"
    elif nombre.startswith("mala"):
        real = "mala"
    else:
        continue
    img = cargar_imagen(os.path.join(CARPETA, nombre))
    mapa = mse_por_bloques(img, patron, BLOQUE)
    mx = mapa.max()
    veredicto = "RECHAZADO" if mx >= UMBRAL else "APROBADO"
    acierto = (veredicto == "RECHAZADO") == (real == "mala")
    filas.append((nombre, real, mx, veredicto, acierto, img, mapa))

if not filas:
    raise SystemExit("No hay fotos buenaN.jpg o malaN.jpg en " + CARPETA)

print("Umbral fijo = %.2f" % UMBRAL)
print("%-12s %-7s %10s  %-10s %s" % ("foto", "real", "MSE max", "veredicto", "acierto"))
for nombre, real, mx, veredicto, acierto, img, mapa in filas:
    print("%-12s %-7s %10.3f  %-10s %s" % (nombre, real, mx, veredicto, "si" if acierto else "NO"))

vn = sum(1 for f in filas if f[1] == "buena" and f[3] == "APROBADO")
fp = sum(1 for f in filas if f[1] == "buena" and f[3] == "RECHAZADO")
fn = sum(1 for f in filas if f[1] == "mala" and f[3] == "APROBADO")
vp = sum(1 for f in filas if f[1] == "mala" and f[3] == "RECHAZADO")
print("")
print("              Aprobada  Rechazada")
print("Real buena    %6d    %6d" % (vn, fp))
print("Real mala     %6d    %6d" % (fn, vp))
print("Aciertos: %d de %d" % (vn + vp, len(filas)))

n = len(filas)
vmax = max(f[2] for f in filas)
fig, ejes = plt.subplots(2, n, figsize=(3 * n, 6), squeeze=False)
for k, (nombre, real, mx, veredicto, acierto, img, mapa) in enumerate(filas):
    ejes[0, k].imshow(img, cmap="gray")
    ejes[0, k].set_title("%s\n%s" % (nombre, veredicto))
    ejes[1, k].imshow(mapa, cmap="hot", vmin=0, vmax=vmax)
    ejes[1, k].set_title("max %.2f" % mx)
for ax in ejes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])

os.makedirs("resultados", exist_ok=True)
plt.savefig("resultados/etapa10_nuevas.png", dpi=150)
plt.show()