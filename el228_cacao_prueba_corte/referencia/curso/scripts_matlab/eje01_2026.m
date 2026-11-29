clc;
clear all;
close all;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
I = imread('c:\imagenes\fido.jpg','jpg');
[m,n,p]=size(I);  % m: filas   n: columnas   p: componentes
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
IR = I(:,:,1);
IG = I(:,:,2);
IB = I(:,:,3);
I_Roja = I;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
for i=1:m
    for j=1:n
        if(I(i,j,1)<=200)
           I_Roja(i,j,1)=255;
           I_Roja(i,j,2)=0;
           I_Roja(i,j,3)=0;
        else
           I_Roja(i,j,1)=255;
           I_Roja(i,j,2)=255;
           I_Roja(i,j,3)=255;
        end
    end
end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
figure(1)
subplot(2,3,2),imshow(I),title('Imagen RGB');
subplot(2,3,4),imshow(IR),title('Componente R');
subplot(2,3,5),imshow(IG),title('Componente G');
subplot(2,3,6),imshow(IB),title('Componente B');
figure(2)
imshow(I_Roja),title('Imagen Roja');
