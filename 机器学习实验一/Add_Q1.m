n = 100;               
center1 = [1,1];        
center2 = [3,4];        
X = zeros(2*n,2);       
Y = zeros(2*n,1);       
X(1:n,:) = ones(n,1)*center1 + randn(n,2);           
X(n+1:2*n,:) = ones(n,1)*center2 + randn(n,2);       
Y(1:n) = 1; 
Y(n+1:2*n) = -1;     

lr_list = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5];  
max_epoch=1000;

% 遍历每一个步长
for lr = lr_list
    % 每次重新初始化 w, b
    w = zeros(2,1);
    b = 0;
    % 开始训练
    for epoch = 1:max_epoch
        err_num = 0;
        idx = randperm(2*n);  % 随机打乱样本
        for j = 1:2*n
            i = idx(j);
            x_i = X(i,:)';
            y_i = Y(i);
            if y_i * (w'*x_i + b) <= 0
                w = w + lr * y_i * x_i;  % 用当前步长更新
                b = b + lr * y_i;
                err_num = err_num + 1;
            end
        end
        if err_num == 0
            fprintf('步长 %.4f，迭代 %d 轮就收敛了。\n', lr, epoch);
            break;
        end
    end
    x1 = -2:0.00001:7;
    y1 = (-b - w(1)*x1) / w(2);

    figure
    set(gcf,'Position',[100,100,700,600],'color','w')
    plot(X(1:n,1), X(1:n,2), 'ro', 'MarkerSize',8); 
    hold on
    plot(X(n+1:2*n,1), X(n+1:2*n,2), 'b*', 'MarkerSize',8);
    plot(x1, y1, 'k-', 'LineWidth',2);
    title(sprintf('步长 = %.4f | 迭代次数 = %d', lr, max_epoch))
    legend('类别1','类别2','分类边界')
    
end