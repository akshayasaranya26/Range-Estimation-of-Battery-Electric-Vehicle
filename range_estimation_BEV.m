clc;
clear;
close all;

%% ==========================================
% EV BATTERY SOC + RANGE PREDICTION
% RANDOM FOREST + 1RC DYNAMIC MODEL
%% ==========================================

%% 1. RUN SIMULINK MODEL
out = sim('range');

%% 2. EXTRACT SIGNALS
time = out.tout(:);

SOC = out.SOCbatt.Data(:);
V   = out.Vbatt(:);
I   = out.Ibatt(:);
T   = out.Tbatt(:);

vel = out.RefSpeed.Data(:);
acc = out.RefAcc.Data(:);

%% 3. BATTERY TABLE PARAMETERS
SOC_bp = [0 0.1 0.2 0.4 0.6 0.8 1.0];
T_bp   = [278 298 318];

R1_table = [
0.0109 0.0029 0.0013;
0.0069 0.0024 0.0012;
0.0047 0.0026 0.0013;
0.0034 0.0016 0.0010;
0.0033 0.0023 0.0014;
0.0033 0.0018 0.0011;
0.0028 0.0017 0.0011];

tau1_table = [
20 36 39;
31 45 39;
109 105 61;
36 29 26;
59 77 67;
40 33 29;
25 39 33];

%% 4. INTERPOLATE R1 & TAU1
R1   = zeros(length(SOC),1);
tau1 = zeros(length(SOC),1);

for k = 1:length(SOC)
    soc_k  = max(min(SOC(k),1),0);
    temp_k = max(min(T(k),318),278);
    R1(k)   = interp2(T_bp, SOC_bp, R1_table, temp_k, soc_k);
    tau1(k) = interp2(T_bp, SOC_bp, tau1_table, temp_k, soc_k);
end

%% 5. COMPUTE V1 (1RC MODEL)
dt_vec = [diff(time); mean(diff(time))];
V1 = zeros(length(I),1);

for k = 2:length(I)
    dt_k  = dt_vec(k-1);
    V1(k) = V1(k-1) + (-V1(k-1)/tau1(k-1) + (R1(k-1)/tau1(k-1))*I(k-1))*dt_k;
end

%% 6. VEHICLE DYNAMICS
m=120; Cr=0.015; Cd=0.6; A=0.8; rho=1.225; g=9.81; eta=0.9;

Fr = Cr*m*g*ones(size(vel));
Fd = 0.5*rho*Cd*A.*vel.^2;
Fa = m.*acc;

Ftotal = Fr + Fd + Fa;

%% 7. DYNAMIC ENERGY CALCULATION
P = (Ftotal.*vel)/eta;
P(P<0)=0;

dt_vec = [diff(time); mean(diff(time))];

E_inst = P.*dt_vec/3600;
CumEnergy = cumsum(E_inst);

CumDist = cumsum(vel.*dt_vec)/1000;
CumDist(CumDist<0.001)=0.001;

Wh_km = CumEnergy./CumDist;
Wh_km = movmean(Wh_km,20);
Wh_km(~isfinite(Wh_km)) = mean(Wh_km(isfinite(Wh_km)));
Wh_km(Wh_km<1)=1;

%% 8. PREPROCESSING
SOC_f = movmean(SOC,20);
V_f   = movmean(V,20);
I_f   = movmean(I,20);
T_f   = movmean(T,20);
vel_f = movmean(vel,20);
acc_f = movmean(acc,20);
V1_f  = movmean(V1,20);
Fr_f  = movmean(Fr,20);
Fd_f  = movmean(Fd,20);

SOC_n = normalize(SOC_f);
V_n   = normalize(V_f);
I_n   = normalize(I_f);
T_n   = normalize(T_f);
vel_n = normalize(vel_f);
acc_n = normalize(acc_f);
V1_n  = normalize(V1_f);
Fr_n  = normalize(Fr_f);
Fd_n  = normalize(Fd_f);

%% 9. MATCH LENGTH
min_len = min([length(SOC_n),length(V_n),length(I_n),length(T_n),...
               length(vel_n),length(acc_n),length(V1_n),...
               length(Fr_n),length(Fd_n)]);

time=time(1:min_len);
SOC=SOC(1:min_len);

SOC_n=SOC_n(1:min_len);
V_n=V_n(1:min_len);
I_n=I_n(1:min_len);
T_n=T_n(1:min_len);
vel_n=vel_n(1:min_len);
acc_n=acc_n(1:min_len);
V1_n=V1_n(1:min_len);
Fr_n=Fr_n(1:min_len);
Fd_n=Fd_n(1:min_len);
Wh_km=Wh_km(1:min_len);

%% 10. TRAIN TEST SPLIT
cv=cvpartition(min_len,'HoldOut',0.2);
tr=training(cv); te=test(cv);

%% 11. SOC MODEL (RF)
X_soc=[V_n I_n T_n V1_n];

RF_SOC=TreeBagger(100,X_soc(tr,:),SOC(tr),'Method','regression');

SOC_pred_full=double(predict(RF_SOC,X_soc));
%% ================= SOC PERFORMANCE =================

% Train/Test split already defined as tr, te

SOC_train = SOC(tr);
SOC_test  = SOC(te);

SOC_pred_train = SOC_pred_full(tr);
SOC_pred_test  = SOC_pred_full(te);

% RMSE
soc_rmse_train = sqrt(mean((SOC_train - SOC_pred_train).^2));
soc_rmse_test  = sqrt(mean((SOC_test  - SOC_pred_test ).^2));

% R²
soc_R2_train = 1 - sum((SOC_train - SOC_pred_train).^2)/sum((SOC_train - mean(SOC_train)).^2);
soc_R2_test  = 1 - sum((SOC_test  - SOC_pred_test ).^2)/sum((SOC_test  - mean(SOC_test)).^2);

% Fit %
soc_fit_train = 100*(1 - norm(SOC_train - SOC_pred_train)/norm(SOC_train - mean(SOC_train)));
soc_fit_test  = 100*(1 - norm(SOC_test  - SOC_pred_test )/norm(SOC_test  - mean(SOC_test)));

%% 12. USE PREDICTED SOC FOR RANGE
BatteryCapacity=27;
NominalVoltage=48;

EnergyRemaining = SOC_pred_full .* BatteryCapacity .* NominalVoltage;
Range = EnergyRemaining ./ Wh_km;
Range(~isfinite(Range)) = mean(Range(isfinite(Range)));

Y_range = Range;

%% 13. RANGE MODEL (RF)
X_range=[SOC_n V_n I_n T_n vel_n acc_n V1_n Fr_n Fd_n];

RF_RANGE=TreeBagger(150,X_range(tr,:),Y_range(tr),'Method','regression');

Y_pred_full=double(predict(RF_RANGE,X_range));
%% ================= RANGE PERFORMANCE =================

Y_train = Y_range(tr);
Y_test  = Y_range(te);

Y_pred_train = Y_pred_full(tr);
Y_pred_test  = Y_pred_full(te);

% RMSE
range_rmse_train = sqrt(mean((Y_train - Y_pred_train).^2))
range_rmse_test  = sqrt(mean((Y_test  - Y_pred_test ).^2))

% MAE
range_mae_test = mean(abs(Y_test - Y_pred_test));

% R²
range_R2_train = 1 - sum((Y_train - Y_pred_train).^2)/sum((Y_train - mean(Y_train)).^2);
range_R2_test  = 1 - sum((Y_test  - Y_pred_test ).^2)/sum((Y_test  - mean(Y_test)).^2);

% Fit %
range_fit_train = 100*(1 - norm(Y_train - Y_pred_train)/norm(Y_train - mean(Y_train)));
range_fit_test  = 100*(1 - norm(Y_test  - Y_pred_test )/norm(Y_test  - mean(Y_test)));

%% 14. METRICS
rmse_range = sqrt(mean((Y_range(te)-Y_pred_full(te)).^2))
fit_range  = 100*(1 - norm(Y_range(te)-Y_pred_full(te))/norm(Y_range(te)-mean(Y_range(te))))

%% 15. 6-HOUR RESULTS
target_time = 21600;
[~,idx6]=min(abs(time-target_time));

fprintf('\n=========== 6 HOUR RESULTS ===========\n');
fprintf('Real SOC      = %.2f %%\n',SOC(idx6)*100);
fprintf('Predicted SOC = %.2f %%\n',SOC_pred_full(idx6)*100);
fprintf('SOC_RMSE    = %.2f \n',soc_rmse_test);
fprintf('SOC_R2 = %.2f \n',soc_R2_test);
fprintf('SOC fit% = %.2f %%\n',soc_fit_test);
fprintf('Range         = %.2f km\n',Y_pred_full(end));


%% FINAL OUTPUT
fprintf('\n=========== FINAL OUTPUT ===========\n');
fprintf('Final SOC     = %.2f %%\n',SOC(end)*100);
fprintf('Pred Range    = %.2f km\n',Y_pred_full(end));
fprintf('R2 _train   = %.2f \n',range_R2_train);
fprintf('R2_test   = %.2f \n',range_R2_test);
fprintf('Range MAE   = %.2f \n',range_mae_test);
fprintf('Rnage RMSE   = %.2f \n',range_rmse_test);

fprintf('Range Fit %%   = %.2f %%\n',fit_range);

%% 16. PLOTS
figure;
plot(time,SOC,'b'); hold on;
plot(time,SOC_pred_full,'r');
legend('Actual SOC','Predicted SOC');
title('SOC Prediction');

figure;
plot(time,Y_range,'b'); hold on;
plot(time,Y_pred_full,'r');
legend('Actual Range','Predicted Range');
title('Range Prediction');