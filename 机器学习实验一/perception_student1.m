%%%%%%%%%%%%%%%%%%% 数据生成 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

n = 100;                % 样本量大小
center1 = [1,1];        % 第一类数据中心
center2 = [3,4];        % 第二类数据中心
X = zeros(2*n,2);       % 2n * 2的数据矩阵，每一行表示一个数据点，第一列表示x轴坐标，第二列表示y轴坐标
Y = zeros(2*n,1);       % 类别标签
X(1:n,:) = ones(n,1)*center1 + randn(n,2);           %生成数据：中心点+高斯噪声
X(n+1:2*n,:) = ones(n,1)*center2 + randn(n,2);       %矩阵X的前n行表示类别1中数据，后n行表示类别2中数据
Y(1:n) = 1; 
Y(n+1:2*n) = -1;        % 第一类数据标签为1，第二类为-1 

figure(1)
set (gcf,'Position',[1,1,700,600], 'color','w')
set(gca,'Fontsize',18)
plot(X(1:n,1),X(1:n,2),'ro','LineWidth',1,'MarkerSize',10);            % 画第一类数据点
hold on;
plot(X(n+1:2*n,1),X(n+1:2*n,2),'b*','LineWidth',1,'MarkerSize',10);    % 画第二类数据点
hold on;
xlabel('x axis');
ylabel('y axis');
legend('class 1','class 2');

%%%%%%%%%%%%%%%%%%  感知机模型   %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%  学生实现,训练感知机模型的参数(w,b)     %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

w = zeros(2,1);
b = zeros(1);% 感知机模型 y = x*w + b
l = 0.005;%步长η
max_epoch = 1000;  % 最大迭代次数
for epoch = 1:max_epoch
    err_num = 0;  % 误分类点数量
    idx = randperm(2*n); %每轮随机打乱样本顺序 → 极大提升稳定性和收敛速度
     for j = 1:2*n
        i = idx(j); % 取打乱后的下标
        x_i = X(i,:)';%将行向量转成列向量(保证1行2列的w乘2行1列的x，这样得到的结果是常数方便与b相加)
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

%%%%%%%%%%%%%%%%  分类器可视图  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%% 即画出 x*w + b =0 的图像 %%%%%%%%%%%%%%%%%%%%%%%%%%%%
x1 = -2 : 0.00001 : 7;                    %生成一个行向量 x1，从 -2 到 7，步长为 0.00001。
y1 = ( -b * ones(1,length(x1)) - w(1) * x1 )/w(2);         % 分类界面,length()表示向量长度
                                                            % x1为分类界面横轴，y1为纵轴(这里的y1实际上是x2)
figure(2)
set (gcf,'Position',[1,1,700,600], 'color','w')
set(gca,'Fontsize',18)
plot(X(1:n,1),X(1:n,2),'ro','LineWidth',1,'MarkerSize',10);            % 画第一类数据点
hold on;
plot(X(n+1:2*n,1),X(n+1:2*n,2),'b*','LineWidth',1,'MarkerSize',10);    % 画第二类数据点
hold on;
plot( x1,y1,'k','LineWidth',1,'MarkerSize',10);                         % 画分类界面
xlabel('x axis');
ylabel('y axis');
legend('class 1','class 2','classification surface');

%%%%%%%%%%%%%%%%%%%  测试  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%% 生成测试数据:与训练数据同分布 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
m = 10;                % 测试样本量大小
Xt = zeros(2*m,2);       % 2n * 2的数据矩阵，每一行表示一个数据点，第一列表示x轴坐标，第二列表示y轴坐标
Yt = zeros(2*m,1);       % 类别标签
Xt(1:m,:) = ones(m,1)*center1 + randn(m,2);
Xt(m+1:2*m,:) = ones(m,1)*center2 + randn(m,2);       %矩阵X的前n行表示类别1中数据，后n行表示类别2中数据
Yt(1:m) = 1; 
Yt(m+1:2*m) = -1;        % 第一类数据标签为1，第二类为-1 


figure(3)
set (gcf,'Position',[1,1,700,600], 'color','w')
set(gca,'Fontsize',18)
plot(Xt(1:m,1),Xt(1:m,2),'go','LineWidth',1,'MarkerSize',10);            % 画第一类数据点
hold on;
plot(Xt(m+1:2*m,1),Xt(m+1:2*m,2),'g*','LineWidth',1,'MarkerSize',10);    % 画第二类数据点
hold on;
plot( x1,y1,'k','LineWidth',1,'MarkerSize',10);                           % 画分类界面
xlabel('x axis');
ylabel('y axis');
legend('class 1: test','class 2: test','classification surface');

figure(4)
set (gcf,'Position',[1,1,700,600], 'color','w')
set(gca,'Fontsize',18)
plot(X(1:n,1),X(1:n,2),'ro','LineWidth',1,'MarkerSize',10);              % 画第一类数据点
hold on;
plot(X(n+1:2*n,1),X(n+1:2*n,2),'b*','LineWidth',1,'MarkerSize',10);      % 画第二类数据点
hold on;
plot(Xt(1:m,1),Xt(1:m,2),'go','LineWidth',1,'MarkerSize',10);            % 画第一类数据点
hold on;
plot(Xt(m+1:2*m,1),Xt(m+1:2*m,2),'g*','LineWidth',1,'MarkerSize',10);    % 画第二类数据点
hold on;
plot( x1,y1,'k','LineWidth',1,'MarkerSize',10);                           % 画分类界面
xlabel('x axis');
ylabel('y axis');
legend('class 1: train','class 2: train','class 1: test','class 2: test','classification surface');

%%%%%%%%%%%%%%%%%%  学生实现     %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%  给出模型的预测输出，并与测试数据的真实输出比较，计算错误率     %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

err_count = 0;       % 统计预测错误个数
total_test = 2*m;    % 测试总样本数

for i = 1 : total_test
    % 感知机预测
    pre = sign( w' * Xt(i,:)' + b );
    % 和真实标签对比
    if pre ~= Yt(i)
        err_count = err_count + 1;
    end
end
error_rate = err_count / total_test;
fprintf('测试样本总数：%d\n', total_test);
fprintf('测试错误个数：%d\n', err_count);
fprintf('测试准确率：%.f%%\n', (1-error_rate)*100);