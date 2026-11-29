clc;
clear all;
close all;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
I = imread('c:\imagenes\naranja.jpg','jpg');
[m,n,p]=size(I);  % m: filas   n: columnas   p: componentes
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
IS = I(1:2:end,1:2:end,1:1:end);
ISS = IS;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
f=1;
c=1;
for i=1:m
    for j=1:n
        if(mod(i,2)==1 && mod(j,2)==1)
           ISS(f,c,:) = I(i,j,:);
           c = c + 1;
        end
    end
    if(mod(i,2)==1)
      f = f + 1;
      c = 1;
    end
end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
figure(1)
imshow(I),title('Imagen RGB');
figure(2)
imshow(IS),title('Imagen Submestreada - MATLAB');
figure(3)
imshow(ISS),title('Imagen Submestreada - Código');
figure(4)
subplot(1,2,1),imshow(IS),title('Imagen Submestreada - MATLAB');
subplot(1,2,2),imshow(ISS),title('Imagen Submestreada - Código');
