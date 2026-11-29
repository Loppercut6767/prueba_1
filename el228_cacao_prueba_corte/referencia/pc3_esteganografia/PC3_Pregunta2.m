clc;
clear all;
close all;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% PRACTICA CALIFICADA N°03 - PREGUNTA 2
% Encriptacion (esteganografia LSB) de la senal de voz "clave.dat" dentro
% de la imagen "Machupichu.jpg" y reconstruccion del audio.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
ruta = 'c:\imagenes\';
fs = 8000;              % frecuencia de muestreo (Hz)
r = 8;                  % bits por muestra
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 1) LECTURA DE LA SENAL DE VOZ (8 bits con signo: -128 ... 127)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fid = fopen([ruta 'clave.dat'],'r');
x = fread(fid,'int8');  % muestras de la voz
fclose(fid);
N = length(x);          % numero de muestras
duracion = N/fs         % duracion en segundos
t = (0:N-1)/fs;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 2) LECTURA DE LA IMAGEN PORTADORA
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
I = imread([ruta 'machupichu.jpg']);
[m,n,p] = size(I);      % m: filas   n: columnas   p: componentes
TAM = m*n*p;            % capacidad (bytes de la imagen)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 3) ADAPTACION DE LOS VALORES DEL AUDIO AL FORMATO DE PIXEL
%    El audio esta en [-128,127] (int8) y un pixel esta en [0,255] (uint8).
%    Se suma un nivel DC de 128 para trasladar el rango:
%       xa = x + 128   ->   [0,255]
%    Ademas se ordenan las muestras como una matriz (imagen del audio).
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
xa = uint8(x + 128);
fa = 250;  ca = N/fa;                 % 80000 = 250 x 320
XA = reshape(xa,fa,ca);               % audio visto como imagen
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 4) DESCOMPOSICION EN BITS
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
Nbits = r*N;
if(Nbits > TAM)
    error('El audio no entra en la imagen portadora');
end
bits = zeros(Nbits,1,'uint8');
k = 0;
for i=1:N
    for b=1:r
        k = k + 1;
        bits(k) = bitget(xa(i),b);
    end
end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 5) REDISTRIBUCION ESTRATEGICA: POSICIONES ALEATORIAS (LLAVE)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
semilla = 3030;
rng(semilla);
pos = randperm(TAM,Nbits);
save([ruta 'llave_P2.mat'],'pos','N','fs','r');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 6) ENCRIPTACION: INSERCION EN EL LSB DE LOS PIXELES
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
vI = I(:);
for k=1:Nbits
    vI(pos(k)) = bitset(vI(pos(k)),1,bits(k));
end
E = reshape(vI,m,n,p);
imwrite(E,[ruta 'machupichu_audio.png']);   % PNG: sin perdidas
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 7) EVALUACION DE LA CALIDAD DE LA IMAGEN
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
D = abs(double(E) - double(I));
porcentaje_modificado = 100*sum(D(:)~=0)/TAM
dif_maxima = max(D(:))
MSE  = sum(D(:).^2)/TAM
PSNR = 10*log10(255^2/MSE)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 8) DESENCRIPTACION: EXTRACCION DE LOS VALORES DEL AUDIO
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clear pos N fs r
ER = imread([ruta 'machupichu_audio.png']);
load([ruta 'llave_P2.mat']);          % recupera pos, N, fs, r
vE = ER(:);
xra = zeros(N,1,'uint8');
k = 0;
for i=1:N
    muestra = uint8(0);
    for b=1:r
        k = k + 1;
        muestra = bitset(muestra,b,bitget(vE(pos(k)),1));
    end
    xra(i) = muestra;
end
xr = double(xra) - 128;               % se quita el nivel DC -> [-128,127]
errores_audio = sum(xr ~= x)          % debe ser 0
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 9) RECONSTRUCCION Y REPRODUCCION DEL AUDIO
%    La voz tiene poca amplitud (pocos niveles de los 256), por eso se
%    normaliza antes de escucharla.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
xn = xr/128;                          % rango [-1,1)
xs = 0.9*xn/max(abs(xn));             % normalizacion para escuchar
audiowrite([ruta 'clave_recuperada.wav'],xs,fs);
sound(xs,fs);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% GRAFICAS
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
figure(1)
subplot(1,2,1),imshow(I),title('Machupichu original');
subplot(1,2,2),imshow(E),title(sprintf('Machupichu con audio (PSNR = %.2f dB)',PSNR));
figure(2)
subplot(1,2,1),imshow(XA,[]),title('Audio adaptado visto como imagen (250x320, contraste ajustado)');
subplot(1,2,2),imshow(uint8(255*D(:,:,1))),title('Diferencia canal R (amplificada)');
figure(3)
subplot(3,1,1),plot(t,x),grid on,title('Voz original (clave.dat)'),xlabel('t (s)'),ylabel('amplitud');
subplot(3,1,2),plot(t,xr),grid on,title(sprintf('Voz reconstruida (errores = %d)',errores_audio)),xlabel('t (s)'),ylabel('amplitud');
subplot(3,1,3),plot(t,x - xr),grid on,title('Error'),xlabel('t (s)');
figure(4)
spectrogram(xs,hamming(256),192,256,fs,'yaxis'),title('Espectrograma de la voz reconstruida');
