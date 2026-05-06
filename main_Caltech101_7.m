clear;
clc; close all;
rng(1);

addpath(genpath(pwd));

% % % % % % % % % % % % % % % % %
load Caltech101-7.mat
X{1}=X{1}';
X{2}=X{2}';
X{3}=X{3}';
X{4}=X{4}';
X{5}=X{5}';
X{6}=X{6}';
truth=y;
% % % % % % % % % % % % % % % % % % 

class_num = length(unique(truth)); 
maxiter = 1000;

layer_value = cell(1, 3);
layer_value{1} = [50, class_num];
layer_value{2} = [100, class_num];
layer_value{3} = [100, 50, class_num];

fileID = fopen('result/Caltech101_7.txt','a');
replic = 10;

layer_idx = 3;
layers = layer_value{layer_idx};
lambda =100;
gamma = 100;
gamma2=100;

AC_ = zeros(1, replic);
NMI_ = zeros(1, replic);
purity_ = zeros(1, replic);
Fscore_ = zeros(1, replic);
Precision_ = zeros(1, replic);
Recall_ = zeros(1, replic);
AR_ = zeros(1, replic);

res_record = zeros(7, replic); % 1.clustering result 2.objective function value 3.V_star
V_star_record = cell(1, replic);

for i = 1: replic
    [V_star, obj, cnt] = MRDNMF_update(X, layers, 'lambda', lambda, 'gamma', gamma,'gamma2', gamma2 ,'maxiter', maxiter);
    idx = litekmeans(V_star', class_num, 'Replicates', 20);
    result = EvaluationMetrics(truth, idx);
    AC_(i) = result(1);
    NMI_(i) = result(2);
    purity_(i) = result(3);
    Fscore_(i) = result(4);
    Precision_(i) = result(5);
    Recall_(i) = result(6);
    AR_(i) = result(7);
    res_record(:, i) = result;
    V_star_record{i} = V_star;
end

AC(1) = mean(AC_); AC(2) = std(AC_);
NMI(1) = mean(NMI_); NMI(2) = std(NMI_);
purity(1) = mean(purity_); purity(2) = std(purity_);
Fscore(1) = mean(Fscore_); Fscore(2) = std(Fscore_);
Precision(1) = mean(Precision_); Precision(2) = std(Precision_);
Recall(1) = mean(Recall_); Recall(2) = std(Recall_);
AR(1) = mean(AR_); AR(2) = std(AR_);


% plot(obj);
plot(obj,'k','linewidth',2);
ylabel('Objective function value','fontsize',14)
xlabel('Number of iteration','fontsize',14)
%  axis([0 214 -5 5]);
set(gca,'fontsize',14);
% legend('HW2sources','fontsize',14)
obj_Caltech101_7=obj;
save data_obj_Caltech101_7 obj obj_Caltech101_7;