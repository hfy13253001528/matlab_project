 n = 100;               
center1 = [1,1];        
center2 = [3,4];        
X = zeros(2*n,2);       
Y = zeros(2*n,1);       
X(1:n,:) = ones(n,1)*center1 + randn(n,2);           
X(n+1:2*n,:) = ones(n,1)*center2 + randn(n,2);       
Y(1:n) = 1; 
Y(n+1:2*n) = -1;     

lr=0.005;
epoch_list = [10, 50, 100, 200, 500, 1000];  


for max_epoch = epoch_list
    w = zeros(2,1);
    b = 0;
    for epoch = 1:max_epoch
        err_num = 0;
        idx = randperm(2*n);  
        for j = 1:2*n
            i = idx(j);
            x_i = X(i,:)';
            y_i = Y(i);
            if y_i * (w'*x_i + b) <= 0
                w = w + lr * y_i * x_i;
                b = b + lr * y_i;
                err_num = err_num + 1;
            end
        end
        if err_num == 0
            fprintf('迭代次数 %d，%d 轮提前收敛。\n', max_epoch, epoch);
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