function feature = Feature(img)
%% ================== 统一图像大小 ==================
img = imresize(img, [64 64]);
% 把所有图片统一缩放到 64x64，保证特征计算一致
%% ================== 灰度化 ==================
if size(img,3)==3
    img_gray = rgb2gray(img);
else
    img_gray = img;
end
%% ================== 二值化（黑白图） ==================
level = graythresh(img_gray); % 自动计算二值化阈值
img_bin = imbinarize(img_gray, level);% 根据阈值将图像转为二值图
img_bin = ~img_bin;  % 让手势变成白色，背景变成黑色
%% ================== 形态学去噪（去除干扰） ==================
se = strel('disk',2); % 创建圆形结构元素，用于形态学操作
img_bin = bwareaopen(img_bin, 300);  % 去除面积小于300的小白点（噪声）
img_bin = imclose(img_bin, se);  % 闭运算：填充小孔、让手势轮廓更平滑
%% ================== 提取连通域（找到手势区域） ==================
stats = regionprops(img_bin, 'Area','Perimeter','BoundingBox');
% 获取所有白色区域的属性：面积、周长、外接矩形
% 如果没有找到任何连通域，返回全0特征
if isempty(stats)
    feature = zeros(1,5);
    return;
end
[~,max_idx] = max([stats.Area]);% 找到面积最大的连通域（就是手势）
% 取出最大连通域的特征值
area = stats(max_idx).Area;  % 面积
perim = stats(max_idx).Perimeter;% 周长
bdbox = stats(max_idx).BoundingBox;  % 外接矩形 [x,y,w,h]
% 取出外接矩形的宽和高
w = bdbox(3);
h = bdbox(4);
%% ================== 计算5维手势特征 ==================
whr = w / (h + eps); % 宽高比
cir = 4*pi*area/(perim^2 + eps);% 圆形度
% 最终5维特征
feature = [area, perim, whr, cir, w*h];
end