% Code for tone frequency at 600 Hz. Noise centers are 600,400,800 in
% addition to white noise. Butterworth filter width=150
function calcReleaseProbs_broadnoise_midf(dB)

% noise dB
dBn=dB;

addpath (['.' filesep 'neural-representations-of-speech-master/Scripts/Auditory Nerve Model']);

paramnames={'GP_LSR','GP_MSR','GP_HSR'};  %low, medium and high spontaneous rate synapses (aka HT, MT and LT) 
BF=round(greenwood(101,150,1500)); %define the frequencies of channels based on greenwood function

freq=600;  %sound frequency in Hz
snr=0;

%define timestep based on the sound frequency
fs=freq*100;
dt=1/fs; 
dtname=strcat('timestep_',num2str(freq),'Hz.mat');
save(dtname,'dt')

trials=6:1:6;

for trial_no=trials

    trial_no
    %start the simulation with 40ms sound
    time1=dt:dt:0.04;
    signal1=sum(sin(2*pi*freq'*time1), 1);
    sig1=setleveldb(signal1,dB);
    sig_awgn1 = awgn(sig1,snr,'measured',trial_no);
    noise1=sig_awgn1-sig1;

    %60 ms after tone onset 
    dur=0.06;    %duration of sound stimulus in seconds
    time2=time1(end)+dt:dt:time1(end)+dur;
    signal2=sum(sin(2*pi*freq'*time2), 1);
    sig2=setleveldb(signal2,dB); 
    sig_awgn = awgn(sig2,snr,'measured',trial_no);
    noise2=sig_awgn-sig2;


    %%% silence %%%
    %combine time and signal vectors
    time=[time1,time2];
    sig=[sig1-sig1,sig2];

    if trial_no==6
        figure;
        plot(time,sig,'LineWidth',2)
        xlabel('Time (sec)', 'FontSize',22, 'FontName', 'DejaVuSans')
        ylabel('Amplitude (Pa)','FontSize',22,'FontName', 'DejaVuSans')
        ylim([-8200,8200])
        set(gca, 'FontSize', 22, 'FontName', 'DejaVuSans');
        title('No noise','FontSize',22, 'FontName', 'DejaVuSans')
        pbaspect([1.7 1 1]);  
        
        sig2long=repmat(sig2,1,20);
        stim_control=sig2long;
    end

    ANprob=zeros(length(BF)*length(paramnames),length(time));

    %calculate release probabilities based on the sound stimulus and type of synapse (HSR, MSR, LSR)
    for i=1:numel(paramnames)
      modeldata=runmodel_prob(sig,fs,BF,paramnames{i});
      j=length(BF)*i;
      ANprob(j-(length(BF)-1):j,:)=modeldata;
    end

    probname=strcat('relprobs_0.6k_silence_',num2str(trial_no),'_',num2str(dB),'dB.mat');
    save(probname,'ANprob')


    %%% white %%%
    %combine time and signal vectors
    time=[time1,time2];
    sig=[sig_awgn1-sig1,sig_awgn];

    if trial_no==6
        figure;
        plot(time,sig,'LineWidth',2)
        xlabel('Time (sec)', 'FontSize',22, 'FontName', 'DejaVuSans')
        ylabel('')
        yticklabels({})
        ylim([-8200,8200])
        set(gca, 'FontSize', 22, 'FontName', 'DejaVuSans');
        title('White noise','FontSize',22, 'FontName', 'DejaVuSans')
        pbaspect([1.7 1 1]); 
        
        stim_white=sig_awgn;
    end

    ANprob=zeros(length(BF)*length(paramnames),length(time));

    %calculate release probabilities based on the sound stimulus and type of synapse (HSR, MSR, LSR)
    for i=1:numel(paramnames)
      modeldata=runmodel_prob(sig,fs,BF,paramnames{i});
      j=length(BF)*i;
      ANprob(j-(length(BF)-1):j,:)=modeldata;
    end

    % % probname=strcat('probsfin_noise_large_0.6k_',num2str(peak),'_',num2str(dB),'dB.mat');
    probname=strcat('relprobs_0.6k_white_',num2str(trial_no),'_',num2str(dB),'dB.mat');
    save(probname,'ANprob')


    %%% 600 %%%
    % upper and lower limites of bandpass
    fu=600+75;
    fd=600-75;
   
    fn=0.5*fs;    
    % Design a Butterworth bandpass filter
    order = 4; % Filter order
    Wn = [fd, fu] / fn; % Normalized cutoff frequencies
    [B, A] = butter(order, Wn, 'bandpass'); % Bandpass Butterworth filter design  
    % Apply the filter to the signal
    noise_limited1 = filter(B, A, noise1); 
    % Adjust the level of the filtered signal
    nl1 = setleveldb(noise_limited1, dBn);
   
    noise_limited2 = filter(B, A, noise2); 
    % Adjust the level of the filtered signal
    nl2 = setleveldb(noise_limited2, dBn);

    heredB=mag2db(rms(nl2+sig2))
    
    %combine time and signal vectors
    time=[time1,time2];
    sig=[nl1,nl2+sig2];
    
    if trial_no==6
        figure;
        plot(time,sig,'LineWidth',2)
        xlabel('Time (sec)', 'FontSize',22, 'FontName', 'DejaVuSans')
        ylabel('')
        yticklabels({})
        ylim([-8200,8200])
        set(gca, 'FontSize', 22, 'FontName', 'DejaVuSans');
        title('Noise center at tone freq','FontSize',22, 'FontName', 'DejaVuSans')
        pbaspect([1.7 1 1]); 
        
        noise_main=nl2;
        stim_main=nl2+sig2;
    end
    
    ANprob=zeros(length(BF)*length(paramnames),length(time));
    
    %calculate release probabilities based on the sound stimulus and type of synapse (HSR, MSR, LSR)
    for i=1:numel(paramnames)
      modeldata=runmodel_prob(sig,fs,BF,paramnames{i});
      j=length(BF)*i;
      ANprob(j-(length(BF)-1):j,:)=modeldata;
    end
    
    % % probname=strcat('probsfin_noise_large_0.6k_',num2str(peak),'_',num2str(dB),'dB.mat');
    probname=strcat('relprobs_0.6k_600_',num2str(trial_no),'_',num2str(dB),'dB.mat');
    save(probname,'ANprob')


    %%% 800 %%%
    % upper and lower limites of bandpass
    fu=800+75;
    fd=800-75;
   
    fn=0.5*fs;    
    % Design a Butterworth bandpass filter
    order = 4; % Filter order
    Wn = [fd, fu] / fn; % Normalized cutoff frequencies
    [B, A] = butter(order, Wn, 'bandpass'); % Bandpass Butterworth filter design  
    % Apply the filter to the signal
    noise_limited1 = filter(B, A, noise1); 
    % Adjust the level of the filtered signal
    nl1 = setleveldb(noise_limited1, dBn);
   
    noise_limited2 = filter(B, A, noise2); 
    % Adjust the level of the filtered signal
    nl2 = setleveldb(noise_limited2, dBn);

    heredB=mag2db(rms(nl2+sig2))
    
    %combine time and signal vectors
    time=[time1,time2];
    sig=[nl1,nl2+sig2];
    
    if trial_no==6
        figure;
        plot(time,sig,'LineWidth',2)
        xlabel('Time (sec)', 'FontSize',22, 'FontName', 'DejaVuSans')
        ylabel('')
        yticklabels({})
        ylim([-8200,8200])
        set(gca, 'FontSize', 22, 'FontName', 'DejaVuSans');
        title('Noise center above tone freq','FontSize',22, 'FontName', 'DejaVuSans')
        pbaspect([1.7 1 1]); 
        
        noise_high=nl2;
        stim_high=nl2+sig2;
    end
    
    ANprob=zeros(length(BF)*length(paramnames),length(time));
    
    %calculate release probabilities based on the sound stimulus and type of synapse (HSR, MSR, LSR)
    for i=1:numel(paramnames)
      modeldata=runmodel_prob(sig,fs,BF,paramnames{i});
      j=length(BF)*i;
      ANprob(j-(length(BF)-1):j,:)=modeldata;
    end
    
    % % probname=strcat('probsfin_noise_large_0.6k_',num2str(peak),'_',num2str(dB),'dB.mat');
    probname=strcat('relprobs_0.6k_800_',num2str(trial_no),'_',num2str(dB),'dB.mat');
    save(probname,'ANprob')


    %%% 400 %%%
    % upper and lower limites of bandpass
    fu=400+75;
    fd=400-75;
   
    fn=0.5*fs;    
    % Design a Butterworth bandpass filter
    order = 4; % Filter order
    Wn = [fd, fu] / fn; % Normalized cutoff frequencies
    [B, A] = butter(order, Wn, 'bandpass'); % Bandpass Butterworth filter design  
    % Apply the filter to the signal
    noise_limited1 = filter(B, A, noise1); 
    % Adjust the level of the filtered signal
    nl1 = setleveldb(noise_limited1, dBn);
   
    noise_limited2 = filter(B, A, noise2); 
    % Adjust the level of the filtered signal
    nl2 = setleveldb(noise_limited2, dBn);

    heredB=mag2db(rms(nl2+sig2))
    
    %combine time and signal vectors
    time=[time1,time2];
    sig=[nl1,nl2+sig2];
    
    if trial_no==6
        figure;
        plot(time,sig,'LineWidth',2)
        xlabel('Time (sec)', 'FontSize',22, 'FontName', 'DejaVuSans')
        ylabel('')
        yticklabels({})
        ylim([-8200,8200])
        set(gca, 'FontSize', 22, 'FontName', 'DejaVuSans');
        title('Noise center below tone freq','FontSize',22, 'FontName', 'DejaVuSans')
        pbaspect([1.7 1 1]); 
        
        noise_low=nl2;
        stim_low=nl2+sig2;
    end
    
    ANprob=zeros(length(BF)*length(paramnames),length(time));
    
    %calculate release probabilities based on the sound stimulus and type of synapse (HSR, MSR, LSR)
    for i=1:numel(paramnames)
      modeldata=runmodel_prob(sig,fs,BF,paramnames{i});
      j=length(BF)*i;
      ANprob(j-(length(BF)-1):j,:)=modeldata;
    end
    
    % % probname=strcat('probsfin_noise_large_0.6k_',num2str(peak),'_',num2str(dB),'dB.mat');
    probname=strcat('relprobs_0.6k_400_',num2str(trial_no),'_',num2str(dB),'dB.mat');
    save(probname,'ANprob')  

end


% % Plot spectra for 3 noise centers together 
% % Compute spectra
% [P_low, F_low] = pspectrum(noise_low, fs, 'power');
% [P_main, F_main] = pspectrum(noise_main, fs, 'power');
% [P_high, F_high] = pspectrum(noise_high, fs, 'power');
% 
% % Convert power to dB
% P_low_dB = 10*log10(P_low);
% P_main_dB = 10*log10(P_main);
% P_high_dB = 10*log10(P_high);
% 
% % Plot
% figure;
% hold on;
% plot(F_main, P_main_dB, 'red', 'LineWidth', 4.5);   % Main in red
% plot(F_low,  P_low_dB,  'blue', 'LineWidth', 4.5);   % Low in blue
% plot(F_high, P_high_dB, 'Color', '#008000', 'LineWidth', 4.5);   % High in green
% xline(600, '-', 'Color', [0.1 0.1 0.1],'LineWidth',4.5);
% pbaspect([1.5 1 1]);  
% xlim([0,2500])
% ylim([-40,75])
% box on
% hold off;
% 
% xlabel('Frequency (Hz)', 'FontSize', 22);
% ylabel('Stimulus power spectrum (dB)', 'FontSize', 22);
% set(gca, 'FontSize', 22);
% legend({'600 Hz', '400 Hz','800 Hz'}, FontSize=24);
% annotation('textbox', [0.47 0.75 0.3 0.1], 'String', 'Noise ctr:', 'EdgeColor', 'none','FontSize',24)


% Plot spectra for all 5 stimulus cases 
% Compute spectra
[P_control, F_control] = pspectrum(stim_control, fs/3, 'power');
[P_white, F_white] = pspectrum(stim_white, fs, 'power');
[P_low, F_low] = pspectrum(stim_low, fs, 'power');
[P_main, F_main] = pspectrum(stim_main, fs, 'power');
[P_high, F_high] = pspectrum(stim_high, fs, 'power');

% Convert power to dB
P_control_dB = 10*log10(P_control);
P_white_dB = 10*log10(P_white);
P_low_dB = 10*log10(P_low);
P_main_dB = 10*log10(P_main);
P_high_dB = 10*log10(P_high);
F_control = 3*F_control;

% Plot
figure;
hold on;
h1=plot(F_control, P_control_dB, 'black', 'LineWidth', 4.5);   % Control in black
h2=plot(F_white, P_white_dB, 'Color', [.7,.7,.7], 'LineWidth', 4.5);   % White in gray
h3=plot(F_main, P_main_dB, 'red', 'LineWidth', 4.5);   % Main in red
h4=plot(F_low,  P_low_dB,  'blue', 'LineWidth', 4.5);   % Low in blue
h5=plot(F_high, P_high_dB, 'Color','#008000', 'LineWidth', 4.5);   % High in green
uistack(h1,'top');
xline(600, '--', 'Color', [0.5 0.5 0.5],'LineWidth',4.5);
pbaspect([1.5 1 1]);  
xlim([0,2500])
ylim([-40,80])
box on
hold off;

xlabel('Frequency (Hz)', 'FontSize', 22, 'FontName', 'DejaVuSans');
ylabel('Stimulus power (dB)', 'FontSize', 22, 'FontName', 'DejaVuSans');
set(gca, 'FontSize', 22, 'FontName', 'DejaVuSans');
legend([h1,h2,h3,h4,h5],{'No noise', 'White', 'Ctr:600 Hz', 'Ctr:400 Hz','Ctr:800 Hz'}, FontSize=22, FontName='DejaVuSans');
annotation('textbox', [0.375 0.745 0.3 0.1], 'String', 'Noise case:', 'EdgeColor', 'none','FontSize',22, 'FontName','DejaVuSans')


end
