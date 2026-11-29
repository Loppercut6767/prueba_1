clc;
clear all;
close all;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
I = imread('c:\imagenes\naranja.jpg','jpg');
[m,n,p]=size(I);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
R = I(:,:,1);
G = I(:,:,2);
B = I(:,:,3);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
C =  uint8(ones(m,n).*255) - R;
M =  uint8(ones(m,n).*255) - G;
Y =  uint8(ones(m,n).*255) - B;
CMY = cat(3,C,M,Y);
RGB = cat(3,R,G,B);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
figure(1)
subplot(2,3,2),imshow(RGB),title('Imagen Original');
subplot(2,3,4),imshow(R),title('Componente Roja');
subplot(2,3,5),imshow(G),title('Componente Verde');
subplot(2,3,6),imshow(B),title('Componente Azul');
figure(2)
subplot(2,3,2),imshow(CMY),title('Imagen CMY');
subplot(2,3,4),imshow(C),title('Componente Cyan');
subplot(2,3,5),imshow(M),title('Componente Magenta');
subplot(2,3,6),imshow(Y),title('Componente Yellow');
