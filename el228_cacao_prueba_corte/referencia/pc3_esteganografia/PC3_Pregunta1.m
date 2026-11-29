clc;
clear all;
close all;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% PRACTICA CALIFICADA N°03 - PREGUNTA 1
% Encriptacion (esteganografia LSB) de la imagen "clave.jpg" dentro de
% "Machupichu.jpg" y reconstruccion de la clave secreta.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
ruta = 'c:\imagenes\';
I = imread([ruta 'machupichu.jpg']);   % imagen portadora
C = imread([ruta 'clave.jpg']);        % imagen con la clave secreta
[m,n,p] = size(I);      % m: filas   n: columnas   p: componentes
[mc,nc,pc] = size(C);   % dimensiones de la imagen clave
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 1) DESCOMPOSICION DE LA CLAVE EN BITS
%    Cada pixel (R,G,B) de la clave es un byte de 8 bits. Se separan sus
%    8 bits para luego esconderlos uno por uno.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
vc = C(:);                    % clave vectorizada (mc*nc*pc bytes)
NB = length(vc);              % numero de bytes de la clave
Nbits = 8*NB;                 % numero de bits a ocultar
bits = zeros(Nbits,1,'uint8');
k = 0;
for i=1:NB
    for b=1:8
        k = k + 1;
        bits(k) = bitget(vc(i),b);    % b=1 -> LSB ... b=8 -> MSB
    end
end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 2) REDISTRIBUCION ESTRATEGICA: POSICIONES ALEATORIAS (LLAVE)
%    Los bits se dispersan en posiciones pseudoaleatorias de toda la
%    imagen (filas, columnas y componentes R,G,B). Las posiciones se
%    guardan en un archivo: sin esa llave no se puede reconstruir la clave.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
TAM = m*n*p;                          % capacidad de la portadora (bytes)
if(Nbits > TAM)
    error('La clave no entra en la imagen portadora');
end
semilla = 2026;                       % semilla secreta
rng(semilla);
pos = randperm(TAM,Nbits);            % posicion de cada bit (sin repetir)
save([ruta 'llave_P1.mat'],'pos','mc','nc','pc');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 3) ENCRIPTACION: INSERCION EN EL BIT MENOS SIGNIFICATIVO (LSB)
%    Cambiar el LSB modifica el pixel como maximo en +-1 nivel de gris
%    (de 256), cambio imperceptible para el ojo humano.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
vI = I(:);
for k=1:Nbits
    vI(pos(k)) = bitset(vI(pos(k)),1,bits(k));
end
E = reshape(vI,m,n,p);                % imagen encriptada
% Se guarda en PNG (sin perdidas). Si se guarda en JPG la compresion
% destruye los LSB y la clave se pierde.
imwrite(E,[ruta 'machupichu_encriptada.png']);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 4) EVALUACION DE LA CALIDAD (diferencia con la imagen original)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
D = abs(double(E) - double(I));       % diferencia pixel a pixel
conta = 0;
for k=1:TAM
    if(D(k) ~= 0)
        conta = conta + 1;
    end
end
porcentaje_modificado = 100*(conta/TAM)
dif_maxima = max(D(:))
MSE  = sum(D(:).^2)/TAM
PSNR = 10*log10(255^2/MSE)            % > 40 dB: diferencia imperceptible
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 5) DESENCRIPTACION: RECONSTRUCCION DE LA CLAVE
%    Solo se necesita la imagen encriptada y la llave (posiciones).
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clear pos mc nc pc
ER = imread([ruta 'machupichu_encriptada.png']);
load([ruta 'llave_P1.mat']);          % recupera pos, mc, nc, pc
vE = ER(:);
NB = mc*nc*pc;
vr = zeros(NB,1,'uint8');
k = 0;
for i=1:NB
    byte = uint8(0);
    for b=1:8
        k = k + 1;
        byte = bitset(byte,b,bitget(vE(pos(k)),1));   % lee el LSB
    end
    vr(i) = byte;
end
CR = reshape(vr,mc,nc,pc);            % clave reconstruida
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Verificacion: numero de pixeles distintos entre clave original y
% reconstruida (debe ser 0)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
errores_clave = sum(double(CR(:)) ~= double(C(:)))
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 6) MEJORA PARA LA LECTURA: escala de grises + binarizacion + escalado
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
CG = rgb2gray(CR);
CB = zeros(mc,nc);
for i=1:mc
    for j=1:nc
        if(CG(i,j) <= 128)
            CB(i,j) = 0;
        else
            CB(i,j) = 255;
        end
    end
end
CB = uint8(CB);
CZ = imresize(CB,3,'nearest');        % zoom x3 para leer mejor
imwrite(CR,[ruta 'clave_reconstruida.png']);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% GRAFICAS
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
figure(1)
subplot(1,2,1),imshow(I),title('Machupichu original');
subplot(1,2,2),imshow(E),title(sprintf('Machupichu encriptada (PSNR = %.2f dB)',PSNR));
figure(2)
subplot(1,2,1),imshow(uint8(255*D(:,:,1))),title('Diferencia canal R (amplificada x255)');
Ds = double(E) - double(I);           % diferencia con signo
cuentas = [sum(Ds(:)==-1) sum(Ds(:)==0) sum(Ds(:)==1)];
subplot(1,2,2),bar([-1 0 1],cuentas),title('Cambio en los pixeles (niveles)');
xlabel('E - I'),ylabel('N° de valores');
figure(3)
subplot(3,1,1),imshow(C),title('Clave original (clave.jpg)');
subplot(3,1,2),imshow(CR),title(sprintf('Clave reconstruida (errores = %d)',errores_clave));
subplot(3,1,3),imshow(CZ),title('Clave binarizada y escalada x3');
