r"""
PRACTICA CALIFICADA N.° 03 - PREGUNTA 2
Encriptacion (esteganografia LSB) de la senal de voz "clave.dat" dentro de
"machupichu.jpg" y reconstruccion del audio.

Uso:   python PC3_Pregunta2.py            (archivos en la misma carpeta)
       python PC3_Pregunta2.py C:\imagenes
Requiere: numpy, pillow, matplotlib   (opcional: sounddevice para escuchar)
"""
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

ruta = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
fs = 8000               # frecuencia de muestreo (Hz)
r = 8                   # bits por muestra

# --------------------------------------------------------------------------
# 1) LECTURA DE LA SENAL DE VOZ (8 bits con signo: -128 ... 127)
# --------------------------------------------------------------------------
x = np.fromfile(ruta / 'clave.dat', dtype=np.int8).astype(np.int16)   # = fread(fid,'int8')
N = x.size
duracion = N / fs
t = np.arange(N) / fs
print(f'Muestras: {N}   Duracion: {duracion:.1f} s')

# --------------------------------------------------------------------------
# 2) LECTURA DE LA IMAGEN PORTADORA
# --------------------------------------------------------------------------
I = np.array(Image.open(ruta / 'machupichu.jpg').convert('RGB'))
m, n, p = I.shape
TAM = m * n * p

# --------------------------------------------------------------------------
# 3) ADAPTACION DE LOS VALORES DEL AUDIO AL FORMATO DE PIXEL
#    Audio int8 [-128,127]  ->  pixel uint8 [0,255]  sumando un DC de 128.
#    Ademas se ordenan las muestras como imagen (250 x 320).
# --------------------------------------------------------------------------
xa = (x + 128).astype(np.uint8)
fa, ca = 250, N // 250
XA = xa.reshape(ca, fa).T                          # = reshape(xa,250,320) de MATLAB

# --------------------------------------------------------------------------
# 4) DESCOMPOSICION EN BITS (LSB primero)
# --------------------------------------------------------------------------
bits = np.unpackbits(xa, bitorder='little')
Nbits = bits.size                                  # r*N = 640 000
if Nbits > TAM:
    raise ValueError('El audio no entra en la imagen portadora')

# --------------------------------------------------------------------------
# 5) REDISTRIBUCION ESTRATEGICA: POSICIONES ALEATORIAS (LLAVE)
# --------------------------------------------------------------------------
semilla = 3030
rng = np.random.default_rng(semilla)
pos = rng.permutation(TAM)[:Nbits]
np.savez(ruta / 'llave_P2.npz', pos=pos, N=N, fs=fs, r=r)

# --------------------------------------------------------------------------
# 6) ENCRIPTACION: INSERCION EN EL LSB DE LOS PIXELES
# --------------------------------------------------------------------------
vI = I.flatten()
vI[pos] = (vI[pos] & 0xFE) | bits
E = vI.reshape(m, n, p)
Image.fromarray(E).save(ruta / 'machupichu_audio.png')     # PNG: sin perdidas

# --------------------------------------------------------------------------
# 7) EVALUACION DE LA CALIDAD DE LA IMAGEN
# --------------------------------------------------------------------------
D = E.astype(float) - I.astype(float)
porcentaje_modificado = 100 * np.count_nonzero(D) / TAM
MSE = np.mean(D ** 2)
PSNR = 10 * np.log10(255 ** 2 / MSE)
print(f'Bits ocultos            : {Nbits}')
print(f'Porcentaje modificado   : {porcentaje_modificado:.2f} %')
print(f'Diferencia maxima       : {np.abs(D).max():.0f} nivel(es)')
print(f'MSE                     : {MSE:.4f}')
print(f'PSNR                    : {PSNR:.2f} dB')

# --------------------------------------------------------------------------
# 8) DESENCRIPTACION: EXTRACCION DE LOS VALORES DEL AUDIO
# --------------------------------------------------------------------------
del pos, N, fs, r
ER = np.array(Image.open(ruta / 'machupichu_audio.png'))
llave = np.load(ruta / 'llave_P2.npz')
pos, N, fs, r = llave['pos'], int(llave['N']), int(llave['fs']), int(llave['r'])
vE = ER.flatten()
xra = np.packbits(vE[pos] & 1, bitorder='little')  # LSB -> muestras uint8
xr = xra.astype(np.int16) - 128                     # se quita el DC -> [-128,127]
errores_audio = int(np.count_nonzero(xr != x))
print(f'Errores en el audio     : {errores_audio}')

# --------------------------------------------------------------------------
# 9) RECONSTRUCCION Y REPRODUCCION DEL AUDIO
#    La voz tiene poca amplitud: se normaliza antes de escucharla.
# --------------------------------------------------------------------------
xn = xr / 128.0
xs = 0.9 * xn / np.max(np.abs(xn))
with wave.open(str(ruta / 'clave_recuperada.wav'), 'wb') as w:   # WAV de 16 bits
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(fs)
    w.writeframes((xs * 32767).astype('<i2').tobytes())
print("Audio guardado en 'clave_recuperada.wav'")
try:                                                # reproducir la clave (equivale a sound)
    import sounddevice as sd                        # pip install sounddevice (opcional)
    sd.play(xs, fs); sd.wait()
except ImportError:
    try:
        import winsound                             # incluido en Python para Windows
        winsound.PlaySound(str(ruta / 'clave_recuperada.wav'), winsound.SND_FILENAME)
    except ImportError:
        print('Abra clave_recuperada.wav con cualquier reproductor para escuchar la clave.')
except Exception as e:
    print(f'No se pudo reproducir el audio ({e}); abra clave_recuperada.wav.')

# --------------------------------------------------------------------------
# GRAFICAS
# --------------------------------------------------------------------------
plt.figure(1, figsize=(11, 4))
plt.subplot(1, 2, 1); plt.imshow(I); plt.title('Machupichu original'); plt.axis('off')
plt.subplot(1, 2, 2); plt.imshow(E); plt.title(f'Machupichu con audio (PSNR = {PSNR:.2f} dB)'); plt.axis('off')

plt.figure(2, figsize=(11, 4))
plt.subplot(1, 2, 1); plt.imshow(XA, cmap='gray', aspect='auto'); plt.title('Audio adaptado visto como imagen (250x320)'); plt.axis('off')
plt.subplot(1, 2, 2); plt.imshow(np.abs(D[:, :, 0]) * 255, cmap='gray'); plt.title('Diferencia canal R (amplificada)'); plt.axis('off')

plt.figure(3, figsize=(11, 6))
plt.subplot(3, 1, 1); plt.plot(t, x, lw=0.5); plt.grid(True); plt.title('Voz original (clave.dat)'); plt.ylabel('amplitud')
plt.subplot(3, 1, 2); plt.plot(t, xr, lw=0.5); plt.grid(True); plt.title(f'Voz reconstruida (errores = {errores_audio})'); plt.ylabel('amplitud')
plt.subplot(3, 1, 3); plt.plot(t, x - xr, lw=0.8); plt.grid(True); plt.title('Error'); plt.xlabel('t (s)')
plt.tight_layout()

plt.figure(4, figsize=(11, 4))
with np.errstate(divide='ignore'):                  # los silencios valen 0 -> log(0)
    plt.specgram(xs, NFFT=256, Fs=fs, window=np.hamming(256), noverlap=192, cmap='gray_r')
plt.title('Espectrograma de la voz reconstruida'); plt.xlabel('t (s)'); plt.ylabel('Frecuencia (Hz)')
plt.show()
