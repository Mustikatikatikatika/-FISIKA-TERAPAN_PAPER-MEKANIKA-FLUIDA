%% UJI MODEL SPRINKLER REAKSI DUA LENGAN
% Model yang sama dengan model_sprinkler.py.
% Tidak memerlukan toolbox tambahan; integrasi menggunakan RK4.
% Semua parameter menggunakan satuan SI.

clear; clc; close all;

% ---------------- Parameter model ----------------
rho = 998.2;       % kg/m^3, pendekatan air 20 degC
n = 2;             % jumlah nozzle
d0 = 2.8e-3;       % m, ASUMSI diameter nozzle virtual
R = 0.15;          % m, ASUMSI radius lengan
beta_deg = 15.0;   % derajat, sudut dari arah tangensial ke belakang
Cd = 0.90;         % ASUMSI koefisien debit
Cv = 0.95;         % ASUMSI koefisien kecepatan
I = 0.010;         % kg m^2, ASUMSI momen inersia
b = 0.060;         % N m s/rad, ASUMSI redaman rotasi ekuivalen
omega0 = 0.0;      % rad/s

dt = 0.001;        % s
Tend = 3.0;        % s
t = (0:dt:Tend)';

% ---------------- 1. Variasi tekanan ----------------
pressures_kPa = [70 140 210];
diameter_m = d0;
pressureResult = zeros(numel(pressures_kPa), 8);
Wpressure = zeros(numel(t), numel(pressures_kPa));

for j = 1:numel(pressures_kPa)
    P = pressures_kPa(j) * 1000;    % Pa
    A = pi*diameter_m^2/4;
    vIdeal = sqrt(2*P/rho);
    vJet = Cv*vIdeal;
    Q = n*Cd*A*vIdeal;
    mdot = rho*Q;
    beta = deg2rad(beta_deg);

    torque0 = mdot*R*vJet*cos(beta);
    damping = mdot*R^2 + b;
    omegaSS = torque0/damping;
    tau = I/damping;

    % RK4 untuk ODE: d(omega)/dt = [mdot*R*(vJet*cos(beta)-R*omega)-b*omega]/I
    omega = omega0;
    Wpressure(1,j) = omega;
    for k = 1:(numel(t)-1)
        k1 = f(omega, mdot, R, vJet, beta, b, I);
        k2 = f(omega + 0.5*dt*k1, mdot, R, vJet, beta, b, I);
        k3 = f(omega + 0.5*dt*k2, mdot, R, vJet, beta, b, I);
        k4 = f(omega + dt*k3, mdot, R, vJet, beta, b, I);
        omega = omega + dt*(k1 + 2*k2 + 2*k3 + k4)/6;
        Wpressure(k+1,j) = omega;
    end

    pressureResult(j,:) = [pressures_kPa(j), vJet, Q, Q*3600, mdot, ...
        torque0, omegaSS, omegaSS*60/(2*pi)];
end

% Tulis data sweep tekanan.
Tpressure = array2table(pressureResult, 'VariableNames', ...
    {'pressure_kPa','jet_velocity_m_s','flow_m3_s','flow_m3_h', ...
     'mass_flow_kg_s','initial_torque_Nm','omega_ss_rad_s','omega_ss_rpm'});
writetable(Tpressure, 'matlab_pressure_sweep.csv');

% Tulis data transien tekanan.
transPressure = table(t, Wpressure(:,1)*60/(2*pi), ...
    Wpressure(:,2)*60/(2*pi), Wpressure(:,3)*60/(2*pi), ...
    'VariableNames', {'time_s','omega_70kPa_rpm','omega_140kPa_rpm','omega_210kPa_rpm'});
writetable(transPressure, 'matlab_transient_pressure.csv');

% ---------------- 2. Variasi diameter nozzle ----------------
diameters_mm = [2.4 2.8 3.2];
Pfixed_kPa = 140;
P = Pfixed_kPa*1000;
vIdeal = sqrt(2*P/rho);
vJet = Cv*vIdeal;
beta = deg2rad(beta_deg);
Wdiameter = zeros(numel(t), numel(diameters_mm));
diameterResult = zeros(numel(diameters_mm), 8);

for j = 1:numel(diameters_mm)
    diameter_m = diameters_mm(j)/1000;
    A = pi*diameter_m^2/4;
    Q = n*Cd*A*vIdeal;
    mdot = rho*Q;
    torque0 = mdot*R*vJet*cos(beta);
    damping = mdot*R^2 + b;
    omegaSS = torque0/damping;
    tau = I/damping;

    omega = omega0;
    Wdiameter(1,j) = omega;
    for k = 1:(numel(t)-1)
        k1 = f(omega, mdot, R, vJet, beta, b, I);
        k2 = f(omega + 0.5*dt*k1, mdot, R, vJet, beta, b, I);
        k3 = f(omega + 0.5*dt*k2, mdot, R, vJet, beta, b, I);
        k4 = f(omega + dt*k3, mdot, R, vJet, beta, b, I);
        omega = omega + dt*(k1 + 2*k2 + 2*k3 + k4)/6;
        Wdiameter(k+1,j) = omega;
    end

    diameterResult(j,:) = [diameters_mm(j), Pfixed_kPa, vJet, Q, Q*3600, ...
        mdot, torque0, omegaSS*60/(2*pi)];
end

Tdiameter = array2table(diameterResult, 'VariableNames', ...
    {'diameter_mm','pressure_kPa','jet_velocity_m_s','flow_m3_s', ...
     'flow_m3_h','mass_flow_kg_s','initial_torque_Nm','omega_ss_rpm'});
writetable(Tdiameter, 'matlab_diameter_sweep.csv');

% ---------------- 3. Verifikasi dengan solusi analitik ----------------
P = 140e3;
A = pi*d0^2/4;
vIdeal = sqrt(2*P/rho);
vJet = Cv*vIdeal;
Q = n*Cd*A*vIdeal;
mdot = rho*Q;
beta = deg2rad(beta_deg);
torque0 = mdot*R*vJet*cos(beta);
damping = mdot*R^2 + b;
omegaSS = torque0/damping;
tau = I/damping;
omegaAnalytic = omegaSS + (omega0-omegaSS).*exp(-t/tau);
omegaRK4 = Wpressure(:,2);
maxError = max(abs(omegaRK4 - omegaAnalytic));
fprintf('\n=== HASIL BASELINE MATLAB ===\n');
fprintf('Tekanan masuk       : %.1f kPa\n', 140);
fprintf('Diameter nozzle     : %.2f mm\n', d0*1000);
fprintf('Kecepatan jet       : %.4f m/s\n', vJet);
fprintf('Debit total         : %.4f m^3/jam\n', Q*3600);
fprintf('Laju massa          : %.5f kg/s\n', mdot);
fprintf('Torsi reaksi awal   : %.5f N m\n', torque0);
fprintf('Kecepatan tunak     : %.3f rpm\n', omegaSS*60/(2*pi));
fprintf('Konstanta waktu     : %.4f s\n', tau);
fprintf('Galat maksimum RK4  : %.3e rad/s\n', maxError);

% ---------------- Grafik hasil MATLAB ----------------
figure;
plot(t, Wpressure*60/(2*pi), 'LineWidth', 1.5);
grid on; xlabel('Waktu (s)'); ylabel('Kecepatan sudut (rpm)');
legend('70 kPa','140 kPa','210 kPa','Location','southeast');
title('Respons putaran terhadap variasi tekanan');

figure;
plot(pressures_kPa, pressureResult(:,8), '-o', 'LineWidth', 1.5);
grid on; xlabel('Tekanan masuk (kPa)');
ylabel('Kecepatan sudut keadaan tunak (rpm)');
title('Pengaruh tekanan masuk');

figure;
plot(diameters_mm, diameterResult(:,8), '-o', 'LineWidth', 1.5);
grid on; xlabel('Diameter nozzle (mm)');
ylabel('Kecepatan sudut keadaan tunak (rpm)');
title('Pengaruh diameter nozzle');

% ---------------- Fungsi turunan ----------------
function domega = f(omega, mdot, R, vJet, beta, b, I)
    torqueJet = mdot*R*(vJet*cos(beta) - R*omega);
    torqueBearing = b*omega;
    domega = (torqueJet - torqueBearing)/I;
end
