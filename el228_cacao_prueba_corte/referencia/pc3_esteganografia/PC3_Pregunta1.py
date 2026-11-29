r"""
PRACTICA CALIFICADA N.° 03 - PREGUNTA 1
Encriptacion (esteganografia LSB) de la imagen "clave.jpg" dentro de
"machupichu.jpg" y reconstruccion de la clave secreta.

Uso:   python PC3_Pregunta1.py            (archivos en la misma carpeta)
       python PC3_Pregunta1.py C:\imagenes
Requiere: numpy, pillow, matplotlib
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
ruta = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
I = np.array(Image.open(ruta / 'machupichu.jpg').convert('RGB'))   # portadora
C = np.array(Image.open(ruta / 'clave.jpg').convert('RGB'))        # clave secreta
m, n, p = I.shape          # m: filas   n: columnas   p: componentes
mc, nc, pc = C.shape       # dimensiones de la imagen clave

# --------------------------------------------------------------------------
# 1) DESCOMPOSICION DE LA CLAVE EN BITS
#    Cada valor (R,G,B) de la clave es un byte. unpackbits separa sus 8 bits;
#    bitorder='little' -> primero el LSB (b=1) y al final el MSB (b=8),
#    igual que bitget(vc(i),b) en MATLAB.
# --------------------------------------------------------------------------
vc = C.flatten()                                  # clave vectorizada
NB = vc.size                                      # numero de bytes
bits = np.unpackbits(vc, bitorder='little')       # 8*NB bits (0/1)
Nbits = bits.size

# --------------------------------------------------------------------------
# 2) REDISTRIBUCION ESTRATEGICA: POSICIONES ALEATORIAS (LLAVE)
#    Se eligen Nbits posiciones distintas al azar en toda la imagen
#    (filas, columnas y canales). Sin estas posiciones no se recupera nada.
# --------------------------------------------------------------------------
TAM = m * n * p                                   # capacidad (bytes)
if Nbits > TAM:
    raise ValueError('La clave no entra en la imagen portadora')
semilla = 2026
rng = np.random.default_rng(semilla)
pos = rng.permutation(TAM)[:Nbits]                # equivale a randperm(TAM,Nbits)
np.savez(ruta / 'llave_P1.npz', pos=pos, mc=mc, nc=nc, pc=pc)

# --------------------------------------------------------------------------
# 3) ENCRIPTACION: INSERCION EN EL BIT MENOS SIGNIFICATIVO (LSB)
#    (valor & 11111110) borra el LSB y "| bit" escribe el bit secreto.
#    El pixel cambia como maximo +-1 nivel: imperceptible.
# --------------------------------------------------------------------------
vI = I.flatten()
vI[pos] = (vI[pos] & 0xFE) | bits
E = vI.reshape(m, n, p)
# PNG = sin perdidas. En JPG la compresion destruye los LSB.
Image.fromarray(E).save(ruta / 'machupichu_encriptada.png')

# --------------------------------------------------------------------------
# 4) EVALUACION DE LA CALIDAD
# --------------------------------------------------------------------------
D = E.astype(float) - I.astype(float)
porcentaje_modificado = 100 * np.count_nonzero(D) / TAM
dif_maxima = np.abs(D).max()
MSE = np.mean(D ** 2)
PSNR = 10 * np.log10(255 ** 2 / MSE)
print(f'Bits ocultos            : {Nbits}')
print(f'Porcentaje modificado   : {porcentaje_modificado:.2f} %')
print(f'Diferencia maxima       : {dif_maxima:.0f} nivel(es)')
print(f'MSE                     : {MSE:.4f}')
print(f'PSNR                    : {PSNR:.2f} dB  (> 40 dB: imperceptible)')

# --------------------------------------------------------------------------
# 5) DESENCRIPTACION: RECONSTRUCCION DE LA CLAVE
#    Solo se usan la imagen encriptada y la llave.
# --------------------------------------------------------------------------
del pos, mc, nc, pc
ER = np.array(Image.open(ruta / 'machupichu_encriptada.png'))
llave = np.load(ruta / 'llave_P1.npz')
pos, mc, nc, pc = llave['pos'], int(llave['mc']), int(llave['nc']), int(llave['pc'])
vE = ER.flatten()
bits_r = vE[pos] & 1                              # lee el LSB (bitget)
vr = np.packbits(bits_r, bitorder='little')       # 8 bits -> 1 byte
CR = vr.reshape(mc, nc, pc)                       # clave reconstruida
errores_clave = int(np.count_nonzero(CR != C))
print(f'Errores en la clave     : {errores_clave}')

# --------------------------------------------------------------------------
# 6) MEJORA PARA LA LECTURA: grises + binarizacion + escalado x3
# --------------------------------------------------------------------------
CG = (0.2989 * CR[:, :, 0] + 0.5870 * CR[:, :, 1] + 0.1140 * CR[:, :, 2]).round()
CB = np.where(CG <= 128, 0, 255).astype(np.uint8)  # umbral 128
CZ = np.kron(CB, np.ones((3, 3), dtype=np.uint8))  # zoom x3 (vecino mas cercano)
Image.fromarray(CR).save(ruta / 'clave_reconstruida.png')

# --------------------------------------------------------------------------
# GRAFICAS
# --------------------------------------------------------------------------
plt.figure(1, figsize=(11, 4))
plt.subplot(1, 2, 1); plt.imshow(I); plt.title('Machupichu original'); plt.axis('off')
plt.subplot(1, 2, 2); plt.imshow(E); plt.title(f'Machupichu encriptada (PSNR = {PSNR:.2f} dB)'); plt.axis('off')

plt.figure(2, figsize=(11, 4))
plt.subplot(1, 2, 1); plt.imshow(np.abs(D[:, :, 0]) * 255, cmap='gray'); plt.title('Diferencia canal R (amplificada x255)'); plt.axis('off')
cuentas = [np.sum(D == -1), np.sum(D == 0), np.sum(D == 1)]
plt.subplot(1, 2, 2); plt.bar(['-1', '0', '+1'], cuentas, color='0.6'); plt.title('Cambio en los pixeles (niveles)')
plt.xlabel('E - I'); plt.ylabel('N.° de valores')

plt.figure(3, figsize=(6, 6))
plt.subplot(3, 1, 1); plt.imshow(C); plt.title('Clave original (clave.jpg)'); plt.axis('off')
plt.subplot(3, 1, 2); plt.imshow(CR); plt.title(f'Clave reconstruida (errores = {errores_clave})'); plt.axis('off')
plt.subplot(3, 1, 3); plt.imshow(CZ, cmap='gray'); plt.title('Clave binarizada y escalada x3'); plt.axis('off')
plt.tight_layout()
plt.show()
