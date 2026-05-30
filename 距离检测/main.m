function F=distance_transform(img_path,type)
% 距离变换/斜切算法
% 输入:
%   img_path
%   type: 距离度量类型, 'D4'=城区距离, 'D8'=棋盘距离
% 输出:
%   变换之后的图像
I=imread(img_path);%读取图片
if size(I, 3) == 3
   I = rgb2gray(I);
end%如果照片的通道数为3(图片为彩色的)，将图片转化为灰度图
S = imbinarize(I, graythresh(I));  %自动二值化的标准写法，用来把灰度图转成只有 0/1 的二值图
[M,N]=size(S);
%初始化:创建一个M行N列的数组F
F=inf(M,N);
F(S==1)=0;%前景距离设为0，背景距离无穷大
for i = 1:M
    for j = 1:N
        if strcmp(type, 'D4')
            % D4: 上下左右, AL邻域为 上(i-1,j)、左(i,j-1)
            if i > 1
                F(i,j) = min(F(i,j), 1 + F(i-1,j));
            end
            if j > 1
                F(i,j) = min(F(i,j), 1 + F(i,j-1));
            end
        elseif strcmp(type, 'D8')
            % D8: 8邻域, AL邻域为 上、左上、左、左下(需i>1且j>1)
            if i > 1
                F(i,j) = min(F(i,j), 1 + F(i-1,j));    % 上
            end
            if j > 1
                F(i,j) = min(F(i,j), 1 + F(i,j-1));    % 左
            end
            if i > 1 && j > 1
                F(i,j) = min(F(i,j), 1 + F(i-1,j-1));  % 左上
            end
            if i > 1 && j < N
                F(i,j) = min(F(i,j), 1 + F(i-1,j+1));  % 右上 (补充AL邻域)
            end
        end
    end
end

% 3. 反向扫描: 从下到上, 从右至左 (BR邻域: 下、右下、右)
for i = M:-1:1
    for j = N:-1:1
        if strcmp(type, 'D4')
            % D4: BR邻域为 下(i+1,j)、右(i,j+1)
            if i < M
                F(i,j) = min(F(i,j), 1 + F(i+1,j));
            end
            if j < N
                F(i,j) = min(F(i,j), 1 + F(i,j+1));
            end
        elseif strcmp(type, 'D8')
            % D8: BR邻域为 下、右下、右、左下
            if i < M
                F(i,j) = min(F(i,j), 1 + F(i+1,j));    % 下
            end
            if j < N
                F(i,j) = min(F(i,j), 1 + F(i,j+1));    % 右
            end
            if i < M && j < N
                F(i,j) = min(F(i,j), 1 + F(i+1,j+1));  % 右下
            end
            if i < M && j > 1
                F(i,j) = min(F(i,j), 1 + F(i+1,j-1));  % 左下 (补充BR邻域)
            end
        end
    end
end
figure('Name', 'Show');
imshow(F, []); title([type '距离变换结果']);
end
imshow('testimg.jpg');
F_D4 = distance_transform('testimg.jpg','D4');
F_D8 = distance_transform('testimg.jpg','D8');
% 3. 预处理（和你代码完全一致）
I = imread('testimg.jpg');
if size(I,3)==3
    I = rgb2gray(I);
end
S = imbinarize(I, graythresh(I));

% ==================== MATLAB 自带 bwdist 4 种距离 ====================

% 2. 城市街区距离 (D4)
F_cityblock = bwdist(S, 'cityblock');
figure('Name','MATLAB 城市街区(D4)');
imshow(F_cityblock, []); title('MATLAB bwdist — 城市街区(D4)');

% 3. 棋盘距离 (D8)
F_chessboard = bwdist(S, 'chessboard');
figure('Name','MATLAB 棋盘距离(D8)');
imshow(F_chessboard, []); title('MATLAB bwdist — 棋盘距离(D8)');