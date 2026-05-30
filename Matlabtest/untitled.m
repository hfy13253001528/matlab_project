clear all; clc;
img=imread("test.jpg");
figure(1),imshow(img);
img_grey=rgb2gray(img);
figure(2),imshow(img_grey);
imwrite(img_grey,"test_grey.jpg");