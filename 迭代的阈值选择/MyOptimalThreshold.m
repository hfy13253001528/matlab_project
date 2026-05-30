function OptimalThreshold_result=MyOptimalThreshold(img)
    img=double(img);
    [rows, cols] = size(img);
    %设定初始阈值t0（最大最小灰度的中间值）
    min_gray = min(img(:));
    max_gray = max(img(:));
    t_old = (min_gray + max_gray) / 2;  % 初始阈值
    eps = 1e-3;  % 收敛精度：阈值变化小于该值则停止迭代
    t_history = [];   % 保存每一次迭代的阈值
    t_history = [t_history, t_old];
    %迭代计算最优阈值
     while true
        % 用当前阈值分割图像，分离G1和G2
        G1 = img(img>= t_old); % 前景：≥t_old的像素
        G2 = img(img < t_old); % 背景：<t_old的像素 
        % 计算G1和G2的平均灰度μ1、μ2
        mu1 = mean(G1);
        mu2 = mean(G2);
        t_new = (mu1 + mu2) / 2;
        t_history = [t_history, t_new];
        if abs(t_new - t_old) < eps
            break;  % 收敛，停止迭代
        end
        t_old = t_new;% 更新阈值，进入下一轮迭代
     end
        t_final = round(t_new);  % 取整为整数灰度值（0-255）
    figure;
    plot(0:length(t_history)-1, t_history, 'b-o', 'LineWidth',2,'MarkerSize',6);
    xlabel('迭代次数');
    ylabel('阈值 t');
    title('迭代最优阈值法 - 阈值变化曲线');
    grid on;
    OptimalThreshold_result=zeros(rows, cols, 'uint8');
         for i = 1:rows
            for j = 1:cols
                 if img(i, j) >= t_final
                OptimalThreshold_result(i, j) = 255;  % 前景：白色
                 else
                OptimalThreshold_result(i, j) = 0;    % 背景：黑色
                end
            end
         end
end
