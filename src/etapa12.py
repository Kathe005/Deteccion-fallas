import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from nucleo import mse_por_bloques

TAM = 128
BLOQUE = 16
MARGEN = 1.5      # regla fijada ANTES de ver las fotos de prueba
CARPETA = "imagenes_sesion2"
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

def con_prefijo(prefijo):
    return [f for f in archivos if f.lower().startswith(prefijo)]

patrones = con_prefijo("patron")
if len(patrones) != 1:
    raise SystemExit("Debe haber exactamente 1 foto que empiece con 'patron' en " + CARPETA)
patron = cargar_imagen(os.path.join(CARPETA, patrones[0]))

def medir(nombre):
    img = cargar_imagen(os.path.join(CARPETA, nombre))
    mapa = mse_por_bloques(img, patron, BLOQUE)
    return mapa[1:-1, 1:-1].max(), img, mapa

# 1) Calibracion: el umbral sale SOLO de las fotos buenas de calibracion
calib = con_prefijo("calib")
if not calib:
    raise SystemExit("No hay fotos 'calib' en " + CARPETA)
print("Calibracion (fotos buenas):")
valores = []
for nombre in calib:
    mx = medir(nombre)[0]
    valores.append(mx)
    print("  %-14s MSE max = %.3f" % (nombre, mx))
UMBRAL = MARGEN * max(valores)
print("Umbral = %.1f x %.3f = %.3f" % (MARGEN, max(valores), UMBRAL))

# 2) Prueba con fotos que NO se usaron para el umbral
filas = []
for nombre in con_prefijo("pbuena") + con_prefijo("pmala"):
    real = "buena" if nombre.lower().startswith("pbuena") else "mala"
    mx, img, mapa = medir(nombre)
    veredicto = "RECHAZADO" if mx >= UMBRAL else "APROBADO"
    acierto = (veredicto == "RECHAZADO") == (real == "mala")
    filas.append((nombre, real, mx, veredicto, acierto, img, mapa))

if not filas:
    raise SystemExit("No hay fotos 'pbuena' ni 'pmala' en " + CARPETA)

print("")
print("%-14s %-7s %9s  %-10s %s" % ("foto", "real", "MSE max", "veredicto", "acierto"))
for nombre, real, mx, veredicto, acierto, img, mapa in filas:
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

# Diagnostico: ¿habria algun umbral que separe las clases de prueba?
b = [f[2] for f in filas if f[1] == "buena"]
m = [f[2] for f in filas if f[1] == "mala"]
if b and m:
    print("")
    print("Peor buena de prueba: %.3f   Mejor mala de prueba: %.3f" % (max(b), min(m)))
    if max(b) < min(m):
        print("Las clases SI se separan con algun umbral entre esos dos valores.")
    else:
        print("Las clases se solapan: ningun umbral las separa con este metodo.")

n = len(filas)
vmax = max(f[2] for f in filas)
fig, ejes = plt.subplots(2, n, figsize=(2.6 * n, 6), squeeze=False)
for k, (nombre, real, mx, veredicto, acierto, img, mapa) in enumerate(filas):
    ejes[0, k].imshow(img, cmap="gray")
    ejes[0, k].set_title("%s\n%s" % (nombre, veredicto), fontsize=9)
    ejes[1, k].imshow(mapa[1:-1, 1:-1], cmap="hot", vmin=0, vmax=vmax)
    ejes[1, k].set_title("max %.2f" % mx, fontsize=9)
for ax in ejes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])

os.makedirs("resultados", exist_ok=True)
plt.savefig("resultados/etapa11_prueba_justa.png", dpi=150)
plt.show()