%%%%%%%%%%%%%%%%%%% SVM %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%% 数据生成 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

n = 100;                % 样本量大小
center1 = [1,1];        % 第一类数据中心
center2 = [6,6];        % 第二类数据中心
X = zeros(2*n,2);       % 2n * 2的数据矩阵，每一行表示一个数据点，第一列表示x轴坐标，第二列表示y轴坐标
Y = zeros(2*n,1);       % 类别标签
X(1:n,:) = ones(n,1)*center1 + randn(n,2);
X(n+1:2*n,:) = ones(n,1)*center2 + randn(n,2);       %矩阵X的前n行表示类别1中数据，后n行表示类别2中数据
Y(1:n) = 1; 
Y(n+1:2*n) = -1;        % 第一类数据标签为1，第二类为-1 

figure(1)
set (gcf,'Position',[1,1,700,600], 'color','w')
set(gca,'Fontsize',18)
plot(X(1:n,1),X(1:n,2),'go','LineWidth',1,'MarkerSize',10);            % 画第一类数据点
hold on;
plot(X(n+1:2*n,1),X(n+1:2*n,2),'b*','LineWidth',1,'MarkerSize',10);    % 画第二类数据点
hold on;
xlabel('x axis');
ylabel('y axis');
legend('class 1','class 2');

%%%%%%%%%%%%%%%%%%  SVM模型   %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%  学生实现,求出SVM的参数(w,b)     %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

w = zeros(2,1);
b = zeros(1);               % SVM: y = x*w + b
alpha = zeros(2*n,1);       % 对偶问题变量

%%%%%%%% %%%%%%%% 使用线性增广拉格朗日法训练模型

C = 3;            % 惩罚参数
beta = 1;         % 增广参数
eta = 0.0001;      % 步长
lambda = 0;       
max_iter = 10000000;  %迭代次数
tol = 1e-6;
X_hat = diag(Y) * X;% 构造 X_hat = diag(y)*X
H = X_hat * X_hat';% 计算 H = X_hat * X_hat'
for k = 1:max_iter
    alpha_old = alpha;
    grad = H * alpha - ones(2*n,1) ...
           + lambda * Y ...
           + beta * (Y' * alpha) * Y; % 梯度   
    alpha_hat = alpha - eta * grad;  % 梯度下降 
    alpha = max(0, min(C, alpha_hat));% 投影到 [0, C] 
    lambda = lambda + beta * (Y' * alpha); % 更新 lambda
    if mod(k, 1000) == 0
        delta = norm(alpha - alpha_old);
        if delta < tol
            fprintf('迭代提前收敛，次数：%d\n', k);
            break;
        end
        alpha_old = alpha;
    end
end
%%%%%%%%%%%%%%% 计算 w 和 b %%%%%%%%%%%%%%%%%
w = sum((alpha .* Y) .* X)';
% 只选真正的边界支持向量（0 < α < C）
idx_boundary_sv = find(alpha > 1e-4 & alpha < C - 1e-4);
if ~isempty(idx_boundary_sv)
    % 用边界支持向量计算b，理论上y_i(w·x_i + b)=1，所以b = y_i - w·x_i
    b_values = Y(idx_boundary_sv) - X(idx_boundary_sv,:) * w;
    b = mean(b_values);
else
    % 没有边界支持向量时，用所有支持向量的平均值兜底
    idx_all_sv = find(alpha > 1e-4);
    b_values = Y(idx_all_sv) - X(idx_all_sv,:) * w;
    b = mean(b_values);
end

%%%%%%%%%%%%%%%%  分类器可视图  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%% 即画出 x*w + b =0 的图像 %%%%%%%%%%%%%%%%%%%%%%%%%%%%  

x1 = -2 : 0.00001 : 7;
y1 = ( -b * ones(1,length(x1)) - w(1) * x1 )/w(2);         % 分类界面
                                                           % x1为分类界面横轴，y1为纵轴
y2 = ( ones(1,length(x1)) - b * ones(1,length(x1)) - w(1) * x1 )/w(2);
y3 = ( -ones(1,length(x1)) - b * ones(1,length(x1)) - w(1) * x1 )/w(2);  %画出间隔边界

figure(4)
set (gcf,'Position',[1,1,700,600], 'color','w')
set(gca,'Fontsize',18)
plot(X(1:n,1),X(1:n,2),'go','LineWidth',1,'MarkerSize',10);            % 画第一类数据点
hold on;
plot(X(n+1:2*n,1),X(n+1:2*n,2),'b*','LineWidth',1,'MarkerSize',10);    % 画第二类数据点
hold on;
plot( x1,y1,'k','LineWidth',1,'MarkerSize',10);                         % 画分类界面
hold on;
plot( x1,y2,'k-.','LineWidth',1,'MarkerSize',10);                         % 画分间隔边界
hold on;
plot( x1,y3,'k-.','LineWidth',1,'MarkerSize',10);                         % 画分间隔边界
hold on;
plot(X(alpha>0,1),X(alpha>0,2),'rs','LineWidth',1,'MarkerSize',10);    % 画支持向量
hold on;
xlabel('x axis');
ylabel('y axis');
set(gca,'Fontsize',10)
legend('class 1','class 2','classification surface','boundary','boundary','support vectors');
