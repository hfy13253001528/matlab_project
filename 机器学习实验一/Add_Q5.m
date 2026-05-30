 n = 100;                % 样本量大小
 dim=100;                %数据维度100
center1 = ones(1,dim);        % 第一类数据中心(1,1,...1)
center2 = ones(1,dim)*5;        % 第二类数据中心(5,5,...5)
X = zeros(2*n,dim);       % 2n * dim的数据矩阵，每一行表示一个数据点，第一列表示x轴坐标，第二列表示y轴坐标
Y = zeros(2*n,1);       % 类别标签
X(1:n,:) = ones(n,1)*center1 + randn(n,dim);           %生成数据：中心点+高斯噪声
X(n+1:2*n,:) = ones(n,1)*center2 + randn(n,dim);       %矩阵X的前n行表示类别1中数据，后n行表示类别2中数据
Y(1:n) = 1; 
Y(n+1:2*n) = -1;        % 第一类数据标签为1，第二类为-1 
w = zeros(dim,1);
b = zeros(1);% 感知机模型 y = x*w + b
l = 0.005;%步长η
max_epoch = 1000;  % 最大迭代次数
for epoch = 1:max_epoch
    err_num = 0;  % 误分类点数量
    idx = randperm(2*n); %每轮随机打乱样本顺序 → 极大提升稳定性和收敛速度
     for j = 1:2*n
        i = idx(j); % 取打乱后的下标
        x_i = X(i,:)';%将行向量转成列向量
        y_i = Y(i);
        % 判断是否误分类：y_i*(w'*x_i + b) <= 0
        if y_i * (w' * x_i + b) <= 0
            % 更新权重
            w = w + l * y_i * x_i;
            b = b + l * y_i;
            err_num = err_num + 1;
        end
     end
    if err_num == 0
        fprintf('感知机训练完成！迭代次数：%d\n', epoch);
         break;
    end
end
m = 10;                % 测试样本量大小
Xt = zeros(2*m,dim);       % 2n * dim的数据矩阵
Yt = zeros(2*m,1);       % 类别标签
Xt(1:m,:) = ones(m,1)*center1 + randn(m,dim);
Xt(m+1:2*m,:) = ones(m,1)*center2 + randn(m,dim);       %矩阵X的前n行表示类别1中数据，后n行表示类别2中数据
Yt(1:m) = 1; 
Yt(m+1:2*m) = -1;        % 第一类数据标签为1，第二类为-1 
err_count = 0;
for i = 1:total_test
    score = w' * Xt(i,:)' + b;
    if score >= 0
        pre = 1;
    else
        pre = -1;
    end
    if pre ~= Yt(i)
        err_count = err_count + 1;
    end
end
error_rate = err_count / total_test;
fprintf('测试样本总数：%d\n', total_test);
fprintf('测试错误个数：%d\n', err_count);
fprintf('测试准确率：%.2f%%\n', (1-error_rate)*100);