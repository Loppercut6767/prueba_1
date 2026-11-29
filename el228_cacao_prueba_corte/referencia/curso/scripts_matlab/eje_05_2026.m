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
error = zeros(m,n);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
IGG = zeros(m,n);
conta = 0;
TAM = m*n;
for i=1:m
    for j=1:n
        IGG(i,j) = 0.299*R(i,j) + 0.587*G(i,j) + 0.114*B(i,j);
        error(i,j) = abs(IG(i,j)-IGG(i,j));
        if (error(i,j)~= 0)
           conta = conta + 1;
        end
    end
end
conta;
porcentaje = 100*(conta/TAM)
IGG = uint8(IGG);
error = uint8(error);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
figure(1)
subplot(1,2,1),imshow(I),title('Imagen RGB');
subplot(1,2,2),imshow(IG),title('Imagen Escala Grises - MATLAB');
figure(2)
subplot(2,3,2),imshow(I),title('Imagen RGB');
subplot(2,3,4),imshow(R),title('Componente R');
subplot(2,3,5),imshow(G),title('Componente G');
subplot(2,3,6),imshow(B),title('Componente B');
figure(3)
subplot(2,3,2),imshow(I),title('Imagen RGB');
subplot(2,3,4),imshow(IG),title('Escala Grises - MATLAB');
subplot(2,3,6),imshow(IGG),title('Escala Grises - Modelo');
figure(4)
subplot(1,2,1),imshow(IG),title('Escala Grises - MATLAB');
subplot(1,2,2),imshow(IGG),title('Escala Grises - Modelo');
