import cv2
import numpy as np
import matplotlib.pyplot as plt

I = cv2.imread(r'c:\imagenes\naranja.jpg')
I = cv2.cvtColor(I, cv2.COLOR_BGR2RGB)   # OpenCV lee en BGR
m, n, p = I.shape

R = I[:, :, 0]
G = I[:, :, 1]
B = I[:, :, 2]

C = 255 - R
M = 255 - G
Y = 255 - B
CMY = np.dstack((C, M, Y))
RGB = np.dstack((R, G, B))

plt.figure(1)
plt.subplot(2, 3, 2), plt.imshow(RGB), plt.title('Imagen Original'), plt.axis('off')
plt.subplot(2, 3, 4), plt.imshow(R, cmap='gray', vmin=0, vmax=255), plt.title('Componente Roja'), plt.axis('off')
plt.subplot(2, 3, 5), plt.imshow(G, cmap='gray', vmin=0, vmax=255), plt.title('Componente Verde'), plt.axis('off')
plt.subplot(2, 3, 6), plt.imshow(B, cmap='gray', vmin=0, vmax=255), plt.title('Componente Azul'), plt.axis('off')

plt.figure(2)
plt.subplot(2, 3, 2), plt.imshow(CMY), plt.title('Imagen CMY'), plt.axis('off')
plt.subplot(2, 3, 4), plt.imshow(C, cmap='gray', vmin=0, vmax=255), plt.title('Componente Cyan'), plt.axis('off')
plt.subplot(2, 3, 5), plt.imshow(M, cmap='gray', vmin=0, vmax=255), plt.title('Componente Magenta'), plt.axis('off')
plt.subplot(2, 3, 6), plt.imshow(Y, cmap='gray', vmin=0, vmax=255), plt.title('Componente Yellow'), plt.axis('off')

plt.show()
