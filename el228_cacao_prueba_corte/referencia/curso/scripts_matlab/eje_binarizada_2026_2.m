clc;
clear all;
close all;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
I = imread('c:\imagenes\naranja.jpg','jpg');
[m,n,p]=size(I);  % m: filas   n: columnas   p: componentes
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
R = I(:,:,1);
G = I(:,:,2);
B = I(:,:,3);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
IG = rgb2gray(I);
IB = im2bw(IG,0.902);
IBB = zeros(m,n);
error = zeros(m,n);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
TAM = m*n;
conta = 0;
for i=1:m
    for j=1:n
        if(IG(i,j) <= 230)
           IBB(i,j) = 0;
        else
           IBB(i,j) = 255;
        end
        error(i,j) = abs(IBB(i,j) - 255*IB(i,j));
        if(error(i,j) ~= 0)
          conta = conta + 1;
        end
    end
end
IBB = uint8(IBB);
conta;
porcentaje = 100*(conta/TAM)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
figure(1)
subplot(1,3,1),imshow(I),title('Imagen RGB');
subplot(1,3,2),imshow(IG),title('Imagen Escala Grises');
subplot(1,3,3),imshow(IBB),title('Imagen Binarizada');
figure(2)
subplot(1,2,1),imshow(IB),title('Imagen Binarizada - MATLAB');
subplot(1,2,2),imshow(IBB),title('Imagen Binarizada - Código');
