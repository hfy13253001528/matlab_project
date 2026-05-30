%% 对全部的4种手势进行识别
data_root = 'Hand_Posture_Easy_Stu';% 训练集路径
gesture_class = {'A','C','Five','V'};% 手势类别
% 初始化变量：存储所有特征、所有标签、样本计数
feature_all = [];
label = [];
sample_count = 0;
disp('开始训练...');
%遍历每一类手势 
for label_idx = 1:length(gesture_class)
    class_name = gesture_class{label_idx};  % 获取当前类别的名称
    img_path = fullfile(data_root, class_name, '*.png');  % 拼接该类别下所有.png 图片的路径(要保证文件夹的名称与类名相同)
    img_list = dir(img_path);  % 获取该路径下所有图片文件列表
    % 遍历当前类别下的每一张图片
    for i = 1:length(img_list)
        img = imread(fullfile(data_root, class_name, img_list(i).name));
        f = Feature(img); % 调用函数提取当前图片的手势特征
        feature_all = [feature_all; f];  % 将提取的特征追加到总特征矩阵中
        label = [label; label_idx]; % 将当前标签（类别编号）追加到标签向量
        sample_count = sample_count + 1; % 样本总数 +1
    end
end
% 特征归一化(把所有特征缩到0~1之间)
min_val = min(feature_all, [], 1);% 计算每一列特征的最小值
max_val = max(feature_all, [], 1);% 计算每一列特征的最大值
range_val = max_val - min_val;% 计算每一列的取值范围
range_val(range_val == 0) = 1;% 防止除零错误：如果范围为0，设为1
feature_all = (feature_all - min_val) ./ range_val;% 执行归一化公式：(x - min) / (max - min)
save('model.mat', ...
    'feature_all','label','gesture_class','min_val','range_val');
% 保存内容：所有特征、标签、类别名、归一化参数
fprintf('训练完成，共提取样本：%d 张图像\n', sample_count);
disp('训练特征已保存为：model.mat'); 