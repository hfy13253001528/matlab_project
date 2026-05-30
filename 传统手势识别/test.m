%% 对全部的4种手势进行识别
% 加载训练阶段保存的所有特征、标签、类别名、归一化参数
load('model.mat');
k = 1;% KNN的近邻数，这里设置为1（最近邻）
test_root = 'test';% 测试图片所在文件夹
img_list = dir(fullfile(test_root,'*.png'));% 获取test文件夹下所有 .png 图片的列表
classTotal = zeros(1, length(gesture_class));% 每个类别的总样本数
classCorrect = zeros(1, length(gesture_class));% 每个类别的识别正确数

disp('===== 手势识别结果开始 =====');

for i = 1:length(img_list)
    img_name = img_list(i).name; % 获取当前图片的文件名
    img = imread(fullfile(test_root, img_name));  % 读取图片
    feature = Feature(img);  %特征提取
    if sum(feature)==0
        res = '未知';  % 识别结果为未知
        trueClass = '未知'; % 真实标签也设为未知
    else
        feature = (feature - min_val) ./ range_val;   % 特征归一化
        % KNN
        dist = sum((feature_all - feature).^2, 2);  % 计算测试特征与所有训练特征的欧氏距离平方
        [~, idx] = sort(dist);  % 对距离从小到大排序，得到索引
        nearest = label(idx(1:k));   % 取距离最近的 k 个样本的标签
        predict = mode(nearest);  % 取出现次数最多的标签作为预测结果
        res = gesture_class{predict};% 根据编号得到手势名称
    end

    % 从文件名获取真实类别
    trueClass = strtok(img_name, '-');% strtok按'-'分割，取前面的类别名
    id = find(strcmp(gesture_class, trueClass));% 查找真实类别在 gesture_class 中的编号
    % 统计分类结果 
    if ~isempty(id)% 如果类别有效
        classTotal(id) = classTotal(id) + 1;
        if strcmp(res, trueClass)% 如果预测正确
            classCorrect(id) = classCorrect(id) + 1;
        end
    end
    fprintf('图片：%-20s → %s\n', img_name, res);   % 输出当前图片的识别结果
end
disp('===== 手势识别结束 =====');
% 计算准确率
acc = classCorrect ./ (classTotal + eps) * 100;% 加eps防止除0
disp('===== 分类结果 =====');
for i = 1:length(gesture_class)
    fprintf('%s : %.2f%%\n', gesture_class{i}, acc(i));
end
fprintf('总准确率：%.2f%%\n', sum(classCorrect)/sum(classTotal)*100);

% 准确率柱状图绘制 
figure;
bar(acc); % 画柱状图
xticks(1:length(gesture_class));
xticklabels(gesture_class);
xlabel('Class');
ylabel('Accuracy (%)');
title('Gesture Recognition Accuracy');
ylim([0 100]);
grid on;
% 在每个柱子上方显示准确率数值
for i = 1:length(gesture_class)
    text(i, acc(i)+3, sprintf('%.1f%%', acc(i)), ...
        'HorizontalAlignment','center');
end