# Generate VS measures for plotting
from __future__ import division
import matplotlib
# matplotlib.use('Agg')
import sys
from matplotlib import cm
from matplotlib.pylab import norm
import numpy as np
from neuron import h
import matplotlib.pyplot as plt
import random
from scipy.io import loadmat
import os
from scipy.fft import fft, fftfreq
import time
from scipy.signal import hilbert
from scipy import signal
from scipy.signal import find_peaks
from scipy.stats import sem, circmean, circstd


def vecstrength(freq, spikes):
    # create sinusoidal sound signal with frequency = freq, length 110ms and size same as voltage
    # N=22001
    N=12001
    t = np.linspace(0, 0.06, N)
    sound = np.sin(2 * np.pi * freq * t)
    # truancate spikes to contain only elements > 50 
    spikes=np.array(spikes)
    spikes=spikes[spikes>55]
    spikes=spikes-50
    spikes=spikes/1000
    # compute vector strength between  sound and voltage_clip
    # find peaks in sound and voltage_clip
    peaks_sound=find_peaks(sound,rel_height=0.5)[0]
    times_peak_sound=t[peaks_sound]
    time_peak_sound_diff=times_peak_sound[1]-times_peak_sound[0]

    cos_sum=0
    sin_sum=0
    theta_arr=np.array([])
    theta_sum=0
    for i in spikes:
        # find previous peak in sound using numpy
        index=np.where(times_peak_sound<i)[0][-1]
        time_peak_sound=times_peak_sound[index]
        theta=2*np.pi*(i-time_peak_sound)/time_peak_sound_diff
        cos_sum+=np.cos(theta)
        sin_sum+=np.sin(theta)
        theta_sum+=theta
        # theta=theta*180/np.pi
        # if theta>180:
        #     theta=360-theta
        theta_arr=np.append(theta_arr,theta)

    if len(theta_arr)>0:
        mean_theta=circmean(theta_arr, high=2*np.pi, low=0)
        std_theta=circstd(theta_arr, high=2*np.pi, low=0)
    else:
        mean_theta=0
        std_theta=0
    cos_sin_sum_arr=np.array([cos_sum,sin_sum,len(spikes), theta_sum*180/np.pi, mean_theta, std_theta])
    return cos_sin_sum_arr


currentPath=os.getcwd()

fr=sys.argv[1] if len(sys.argv) > 1 else None
if fr=='0.2k':
    # cases_arr=np.array(['silence','white','200','100','300'])
    cases_arr=np.array(['300'])
    spl=72
elif fr=='0.6k':
    cases_arr=np.array(['silence','white','600','400','800'])
    spl=66
elif fr=='1.0k':
    cases_arr=np.array(['silence','white','1000','800','1200'])
    spl=66

length_Lu_min=6.0
length_Lh_max=1.0
length_Lh_min=1.0

freq=int(float(fr[:-1])*1000)

# create Best Frequency array
nchans=101
f1=150
f2=1500
A=350
a=2.1/18.5
k=0.85
x=np.linspace(np.log10((f1/A)+k)/a,np.log10((f2/A)+k)/a,nchans)
F=np.round(A*(10**(a*x)-k)).astype(int)

trials_tot=10 # total number of trials

for casehere in cases_arr:

    vs_trend_full_h=np.zeros((trials_tot,101)) # vector strength trend for all fibers, healthy
    vs_trend_full_h_HT=np.zeros((trials_tot,101)) # vector strength trend for all fibers, healthy, HT
    vs_trend_full_h_MT=np.zeros((trials_tot,101)) # vector strength trend for all fibers, healthy, MT
    vs_trend_full_h_LT=np.zeros((trials_tot,101)) # vector strength trend for all fibers, healthy, LT

    vs_trend_full_m=np.zeros((trials_tot,101)) # vector strength trend for all fibers, myelinopathy
    vs_trend_full_m_HT=np.zeros((trials_tot,101)) # vector strength trend for all fibers, myelinopathy, HT
    vs_trend_full_m_MT=np.zeros((trials_tot,101)) # vector strength trend for all fibers, myelinopathy, MT
    vs_trend_full_m_LT=np.zeros((trials_tot,101)) # vector strength trend for all fibers, myelinopathy, LT

    vs_trend_full_m_l6=np.zeros((trials_tot,101)) # vector strength trend for all fibers, myelinopathy, length_Lu=6
    vs_trend_full_m_l8=np.zeros((trials_tot,101)) # vector strength trend for all fibers, myelinopathy, length_Lu=8
    vs_trend_full_m_l10=np.zeros((trials_tot,101)) # vector strength trend for all fibers, myelinopathy, length_Lu=10
    vs_trend_full_m_l12=np.zeros((trials_tot,101)) # vector strength trend for all fibers, myelinopathy, length_Lu=12 

    vphase_trend_full_h=np.zeros((trials_tot,101)) # vector phase trend for all fibers, healthy
    vphase_trend_full_m=np.zeros((trials_tot,101)) # vector phase trend for all fibers, myelinopathy
    vphase_trend_full_m_l6=np.zeros((trials_tot,101)) # vector phase trend for all fibers, myelinopathy, length_Lu=6
    vphase_trend_full_m_l8=np.zeros((trials_tot,101)) # vector phase trend for all fibers, myelinopathy, length_Lu=8
    vphase_trend_full_m_l10=np.zeros((trials_tot,101)) # vector phase trend for all fibers, myelinopathy, length_Lu=10
    vphase_trend_full_m_l12=np.zeros((trials_tot,101)) # vector phase trend for all fibers, myelinopathy, length_Lu=12

    vjittercycle_trend_full_h=np.zeros((trials_tot,101)) # vector jitter trend across cycles for all fibers, healthy
    vjittercycle_trend_full_m=np.zeros((trials_tot,101)) # vector jitter trend across cycles for all fibers, myelinopathy
    vjittercycle_trend_full_m_l6=np.zeros((trials_tot,101)) # vector jitter trend across cycles for all fibers, myelinopathy, length_Lu=6
    vjittercycle_trend_full_m_l8=np.zeros((trials_tot,101)) # vector jitter trend across cycles for all fibers, myelinopathy, length_Lu=8
    vjittercycle_trend_full_m_l10=np.zeros((trials_tot,101)) # vector jitter trend across cycles for all fibers, myelinopathy, length_Lu=10
    vjittercycle_trend_full_m_l12=np.zeros((trials_tot,101)) # vector jitter trend across cycles for all fibers, myelinopathy, length_Lu=12

    vjitterfiber_trend_full_h=np.zeros((trials_tot,101)) # vector jitter trend across fibers for all fibers, healthy
    vjitterfiber_trend_full_m=np.zeros((trials_tot,101)) # vector jitter trend across fibers for all fibers, myelinopathy
    vjitterfiber_trend_full_m_l6=np.zeros((trials_tot,101)) # vector jitter trend across fibers for all fibers, myelinopathy, length_Lu=6
    vjitterfiber_trend_full_m_l8=np.zeros((trials_tot,101)) # vector jitter trend across fibers for all fibers, myelinopathy, length_Lu=8
    vjitterfiber_trend_full_m_l10=np.zeros((trials_tot,101)) # vector jitter trend across fibers for all fibers, myelinopathy, length_Lu=10
    vjitterfiber_trend_full_m_l12=np.zeros((trials_tot,101)) # vector jitter trend across fibers for all fibers, myelinopathy, length_Lu=12

    len_trend_full_h=np.zeros((trials_tot,101)) # number of spikes trend for all fibers, healthy
    len_trend_full_h_HT=np.zeros((trials_tot,101)) # number of spikes trend for all fibers, healthy, HT
    len_trend_full_h_MT=np.zeros((trials_tot,101)) # number of spikes trend for all fibers, healthy, MT
    len_trend_full_h_LT=np.zeros((trials_tot,101)) # number of spikes trend for all fibers, healthy, LT
    
    len_trend_full_m=np.zeros((trials_tot,101)) # number of spikes trend for all fibers, myelinopathy
    len_trend_full_m_HT=np.zeros((trials_tot,101)) # number of spikes trend for all fibers, myelinopathy, HT
    len_trend_full_m_MT=np.zeros((trials_tot,101)) # number of spikes trend for all fibers, myelinopathy, MT
    len_trend_full_m_LT=np.zeros((trials_tot,101)) # number of spikes trend for all fibers, myelinopathy, LT

    len_trend_full_m_l6=np.zeros((trials_tot,101)) # number of spikes trend for all fibers, myelinopathy, length_Lu=6
    len_trend_full_m_l8=np.zeros((trials_tot,101)) # number of spikes trend for all fibers, myelinopathy, length_Lu=8
    len_trend_full_m_l10=np.zeros((trials_tot,101)) # number of spikes trend for all fibers, myelinopathy, length_Lu=10
    len_trend_full_m_l12=np.zeros((trials_tot,101)) # number of spikes trend for all fibers, myelinopathy, length_Lu=12


    for trial_no in range(trials_tot): 
        print('case:', casehere, ', trial:', trial_no)

        # load spikes file
        spikes_h=np.load(currentPath+'/'+fr+'/spikes_VSanalysis_'+fr+'_Lumax'+str(6.0)+'_'+casehere+'_'+str(trial_no)+'_'+str(spl)+'dB.npy',allow_pickle=True)[0]
        spikes_m=np.load(currentPath+'/'+fr+'/spikes_VSanalysis_'+fr+'_Lumax'+str(12.0)+'_'+casehere+'_'+str(trial_no)+'_'+str(spl)+'dB.npy',allow_pickle=True)[0]

        sum_cos_arr_full_h=np.zeros(101)
        sum_sin_arr_full_h=np.zeros(101)
        sum_len_arr_full_h=np.zeros(101)
        sum_theta_arr_full_h=np.zeros(101)
        jittercycle_arr_full_h=np.empty(101,dtype=object)
        jittercycle_arr_full_h.fill(np.array([]))
        jitterfiber_arr_full_h=np.empty(101,dtype=object)
        jitterfiber_arr_full_h.fill(np.array([]))

        # HT, MT, LT separately
        sum_cos_arr_full_h_HT=np.zeros(101)
        sum_sin_arr_full_h_HT=np.zeros(101)
        sum_len_arr_full_h_HT=np.zeros(101)

        sum_cos_arr_full_h_MT=np.zeros(101)
        sum_sin_arr_full_h_MT=np.zeros(101)
        sum_len_arr_full_h_MT=np.zeros(101)

        sum_cos_arr_full_h_LT=np.zeros(101)
        sum_sin_arr_full_h_LT=np.zeros(101)
        sum_len_arr_full_h_LT=np.zeros(101)

        # myelinopathy
        sum_cos_arr_full_m=np.zeros(101)
        sum_sin_arr_full_m=np.zeros(101)
        sum_len_arr_full_m=np.zeros(101)
        sum_theta_arr_full_m=np.zeros(101)
        jittercycle_arr_full_m=np.empty(101,dtype=object)
        jittercycle_arr_full_m.fill(np.array([]))
        jitterfiber_arr_full_m=np.empty(101,dtype=object)
        jitterfiber_arr_full_m.fill(np.array([]))

        # HT, MT, LT separately
        sum_cos_arr_full_m_HT=np.zeros(101)
        sum_sin_arr_full_m_HT=np.zeros(101)
        sum_len_arr_full_m_HT=np.zeros(101)

        sum_cos_arr_full_m_MT=np.zeros(101)
        sum_sin_arr_full_m_MT=np.zeros(101)
        sum_len_arr_full_m_MT=np.zeros(101)

        sum_cos_arr_full_m_LT=np.zeros(101)
        sum_sin_arr_full_m_LT=np.zeros(101)
        sum_len_arr_full_m_LT=np.zeros(101)
        
        sum_cos_arr_full_m_l6=np.zeros(101)
        sum_sin_arr_full_m_l6=np.zeros(101)
        sum_len_arr_full_m_l6=np.zeros(101)
        sum_theta_arr_full_m_l6=np.zeros(101) 
        jittercycle_arr_full_m_l6=np.empty(101,dtype=object)
        jittercycle_arr_full_m_l6.fill(np.array([]))
        jitterfiber_arr_full_m_l6=np.empty(101,dtype=object)
        jitterfiber_arr_full_m_l6.fill(np.array([]))
        
        sum_cos_arr_full_m_l8=np.zeros(101)
        sum_sin_arr_full_m_l8=np.zeros(101)
        sum_len_arr_full_m_l8=np.zeros(101)
        sum_theta_arr_full_m_l8=np.zeros(101)
        jittercycle_arr_full_m_l8=np.empty(101,dtype=object)
        jittercycle_arr_full_m_l8.fill(np.array([]))
        jitterfiber_arr_full_m_l8=np.empty(101,dtype=object)
        jitterfiber_arr_full_m_l8.fill(np.array([]))
        
        sum_cos_arr_full_m_l10=np.zeros(101)
        sum_sin_arr_full_m_l10=np.zeros(101)
        sum_len_arr_full_m_l10=np.zeros(101)
        sum_theta_arr_full_m_l10=np.zeros(101)
        jittercycle_arr_full_m_l10=np.empty(101,dtype=object)
        jittercycle_arr_full_m_l10.fill(np.array([]))
        jitterfiber_arr_full_m_l10=np.empty(101,dtype=object)
        jitterfiber_arr_full_m_l10.fill(np.array([]))
        
        sum_cos_arr_full_m_l12=np.zeros(101)
        sum_sin_arr_full_m_l12=np.zeros(101)
        sum_len_arr_full_m_l12=np.zeros(101)
        sum_theta_arr_full_m_l12=np.zeros(101)
        jittercycle_arr_full_m_l12=np.empty(101,dtype=object)
        jittercycle_arr_full_m_l12.fill(np.array([]))
        jitterfiber_arr_full_m_l12=np.empty(101,dtype=object)
        jitterfiber_arr_full_m_l12.fill(np.array([]))
        
        for j in range(len(spikes_h)):
            BF_neuron=int((j%2020)/20)
            length=int((j%20)/5)
            type_neuron=int(j/2020) # 0: HT, 1: MT, 2: LT
            spiketrain_h=np.array(spikes_h[j])
            spiketrain_m=np.array(spikes_m[j])

            if len(spiketrain_h[spiketrain_h>60])>0:
                vecstrength_arr_h=vecstrength(freq, spiketrain_h)
                sum_cos_arr_full_h[BF_neuron]+=vecstrength_arr_h[0]
                sum_sin_arr_full_h[BF_neuron]+=vecstrength_arr_h[1]
                sum_len_arr_full_h[BF_neuron]+=vecstrength_arr_h[2]
                sum_theta_arr_full_h[BF_neuron]+=vecstrength_arr_h[3]
                jittercycle_arr_full_h[BF_neuron]=np.append(jittercycle_arr_full_h[BF_neuron],vecstrength_arr_h[5])
                jitterfiber_arr_full_h[BF_neuron]=np.append(jitterfiber_arr_full_h[BF_neuron],vecstrength_arr_h[4])

                if type_neuron==0:
                    sum_cos_arr_full_h_HT[BF_neuron]+=vecstrength_arr_h[0]
                    sum_sin_arr_full_h_HT[BF_neuron]+=vecstrength_arr_h[1]
                    sum_len_arr_full_h_HT[BF_neuron]+=vecstrength_arr_h[2]
                elif type_neuron==1:
                    sum_cos_arr_full_h_MT[BF_neuron]+=vecstrength_arr_h[0]
                    sum_sin_arr_full_h_MT[BF_neuron]+=vecstrength_arr_h[1]
                    sum_len_arr_full_h_MT[BF_neuron]+=vecstrength_arr_h[2]
                elif type_neuron==2:
                    sum_cos_arr_full_h_LT[BF_neuron]+=vecstrength_arr_h[0]
                    sum_sin_arr_full_h_LT[BF_neuron]+=vecstrength_arr_h[1]
                    sum_len_arr_full_h_LT[BF_neuron]+=vecstrength_arr_h[2]

            if len(spiketrain_m[spiketrain_m>60])>0:
                vecstrength_arr_m=vecstrength(freq, spiketrain_m)
                sum_cos_arr_full_m[BF_neuron]+=vecstrength_arr_m[0]
                sum_sin_arr_full_m[BF_neuron]+=vecstrength_arr_m[1]
                sum_len_arr_full_m[BF_neuron]+=vecstrength_arr_m[2]
                sum_theta_arr_full_m[BF_neuron]+=vecstrength_arr_m[3]
                jittercycle_arr_full_m[BF_neuron]=np.append(jittercycle_arr_full_m[BF_neuron],vecstrength_arr_m[5])
                jitterfiber_arr_full_m[BF_neuron]=np.append(jitterfiber_arr_full_m[BF_neuron],vecstrength_arr_m[4])

                if type_neuron==0:
                    sum_cos_arr_full_m_HT[BF_neuron]+=vecstrength_arr_m[0]
                    sum_sin_arr_full_m_HT[BF_neuron]+=vecstrength_arr_m[1]
                    sum_len_arr_full_m_HT[BF_neuron]+=vecstrength_arr_m[2]
                elif type_neuron==1:
                    sum_cos_arr_full_m_MT[BF_neuron]+=vecstrength_arr_m[0]
                    sum_sin_arr_full_m_MT[BF_neuron]+=vecstrength_arr_m[1]
                    sum_len_arr_full_m_MT[BF_neuron]+=vecstrength_arr_m[2]
                elif type_neuron==2:
                    sum_cos_arr_full_m_LT[BF_neuron]+=vecstrength_arr_m[0]
                    sum_sin_arr_full_m_LT[BF_neuron]+=vecstrength_arr_m[1]
                    sum_len_arr_full_m_LT[BF_neuron]+=vecstrength_arr_m[2]
    
                if length==0:
                    sum_cos_arr_full_m_l6[BF_neuron]+=vecstrength_arr_m[0]
                    sum_sin_arr_full_m_l6[BF_neuron]+=vecstrength_arr_m[1]
                    sum_len_arr_full_m_l6[BF_neuron]+=vecstrength_arr_m[2]
                    sum_theta_arr_full_m_l6[BF_neuron]+=vecstrength_arr_m[3]
                    jittercycle_arr_full_m_l6[BF_neuron]=np.append(jittercycle_arr_full_m_l6[BF_neuron],vecstrength_arr_m[5])
                    jitterfiber_arr_full_m_l6[BF_neuron]=np.append(jitterfiber_arr_full_m_l6[BF_neuron],vecstrength_arr_m[4])
                elif length==1:
                    sum_cos_arr_full_m_l8[BF_neuron]+=vecstrength_arr_m[0]
                    sum_sin_arr_full_m_l8[BF_neuron]+=vecstrength_arr_m[1]
                    sum_len_arr_full_m_l8[BF_neuron]+=vecstrength_arr_m[2]
                    sum_theta_arr_full_m_l8[BF_neuron]+=vecstrength_arr_m[3]
                    jittercycle_arr_full_m_l8[BF_neuron]=np.append(jittercycle_arr_full_m_l8[BF_neuron],vecstrength_arr_m[5])
                    jitterfiber_arr_full_m_l8[BF_neuron]=np.append(jitterfiber_arr_full_m_l8[BF_neuron],vecstrength_arr_m[4])
                elif length==2:
                    sum_cos_arr_full_m_l10[BF_neuron]+=vecstrength_arr_m[0]
                    sum_sin_arr_full_m_l10[BF_neuron]+=vecstrength_arr_m[1]
                    sum_len_arr_full_m_l10[BF_neuron]+=vecstrength_arr_m[2]
                    sum_theta_arr_full_m_l10[BF_neuron]+=vecstrength_arr_m[3]
                    jittercycle_arr_full_m_l10[BF_neuron]=np.append(jittercycle_arr_full_m_l10[BF_neuron],vecstrength_arr_m[5])
                    jitterfiber_arr_full_m_l10[BF_neuron]=np.append(jitterfiber_arr_full_m_l10[BF_neuron],vecstrength_arr_m[4])
                elif length==3:
                    sum_cos_arr_full_m_l12[BF_neuron]+=vecstrength_arr_m[0]
                    sum_sin_arr_full_m_l12[BF_neuron]+=vecstrength_arr_m[1]
                    sum_len_arr_full_m_l12[BF_neuron]+=vecstrength_arr_m[2]
                    sum_theta_arr_full_m_l12[BF_neuron]+=vecstrength_arr_m[3]
                    jittercycle_arr_full_m_l12[BF_neuron]=np.append(jittercycle_arr_full_m_l12[BF_neuron],vecstrength_arr_m[5])
                    jitterfiber_arr_full_m_l12[BF_neuron]=np.append(jitterfiber_arr_full_m_l12[BF_neuron],vecstrength_arr_m[4])
                    

        for index in range(101):
            if sum_len_arr_full_h[index]>0:
                vs_trend_full_h[trial_no,index]=np.sqrt(sum_cos_arr_full_h[index]**2+sum_sin_arr_full_h[index]**2)/sum_len_arr_full_h[index]
                vphase_trend_full_h[trial_no,index]=sum_theta_arr_full_h[index]/sum_len_arr_full_h[index]
                len_trend_full_h[trial_no,index]=(sum_len_arr_full_h[index]/(len(spikes_h)/nchans))*1000/55 # Hz
                vjittercycle_trend_full_h[trial_no,index]=circmean(jittercycle_arr_full_h[index], high=2*np.pi, low=0)
                vjitterfiber_trend_full_h[trial_no,index]=circstd(jitterfiber_arr_full_h[index], high=2*np.pi, low=0)
            else:
                vs_trend_full_h[trial_no,index]=0
                vphase_trend_full_h[trial_no,index]=0
                len_trend_full_h[trial_no,index]=0

            if sum_len_arr_full_h_HT[index]>0:
                vs_trend_full_h_HT[trial_no,index]=np.sqrt(sum_cos_arr_full_h_HT[index]**2+sum_sin_arr_full_h_HT[index]**2)/sum_len_arr_full_h_HT[index]
                len_trend_full_h_HT[trial_no,index]=(sum_len_arr_full_h_HT[index]/(len(spikes_h)/(nchans*3)))*1000/55 # Hz
            else:
                vs_trend_full_h_HT[trial_no,index]=0
                len_trend_full_h_HT[trial_no,index]=0

            if sum_len_arr_full_h_MT[index]>0:
                vs_trend_full_h_MT[trial_no,index]=np.sqrt(sum_cos_arr_full_h_MT[index]**2+sum_sin_arr_full_h_MT[index]**2)/sum_len_arr_full_h_MT[index]
                len_trend_full_h_MT[trial_no,index]=(sum_len_arr_full_h_MT[index]/(len(spikes_h)/(nchans*3)))*1000/55 # Hz
            else:
                vs_trend_full_h_MT[trial_no,index]=0
                len_trend_full_h_MT[trial_no,index]=0

            if sum_len_arr_full_h_LT[index]>0:
                vs_trend_full_h_LT[trial_no,index]=np.sqrt(sum_cos_arr_full_h_LT[index]**2+sum_sin_arr_full_h_LT[index]**2)/sum_len_arr_full_h_LT[index]
                len_trend_full_h_LT[trial_no,index]=(sum_len_arr_full_h_LT[index]/(len(spikes_h)/(nchans*3)))*1000/55 # Hz
            else:
                vs_trend_full_h_LT[trial_no,index]=0
                len_trend_full_h_LT[trial_no,index]=0

            if sum_len_arr_full_m[index]>0:
                vs_trend_full_m[trial_no,index]=np.sqrt(sum_cos_arr_full_m[index]**2+sum_sin_arr_full_m[index]**2)/sum_len_arr_full_m[index]
                vphase_trend_full_m[trial_no,index]=sum_theta_arr_full_m[index]/sum_len_arr_full_m[index]
                len_trend_full_m[trial_no,index]=(sum_len_arr_full_m[index]/(len(spikes_m)/nchans))*1000/55 # Hz
                vjittercycle_trend_full_m[trial_no,index]=circmean(jittercycle_arr_full_m[index], high=2*np.pi, low=0)
                vjitterfiber_trend_full_m[trial_no,index]=circstd(jitterfiber_arr_full_m[index], high=2*np.pi, low=0)
            else:
                vs_trend_full_m[trial_no,index]=0
                vphase_trend_full_m[trial_no,index]=0
                len_trend_full_m[trial_no,index]=0

            if sum_len_arr_full_m_HT[index]>0:
                vs_trend_full_m_HT[trial_no,index]=np.sqrt(sum_cos_arr_full_m_HT[index]**2+sum_sin_arr_full_m_HT[index]**2)/sum_len_arr_full_m_HT[index]
                len_trend_full_m_HT[trial_no,index]=(sum_len_arr_full_m_HT[index]/(len(spikes_m)/(nchans*3)))*1000/55 # Hz
            else:
                vs_trend_full_m_HT[trial_no,index]=0
                len_trend_full_m_HT[trial_no,index]=0

            if sum_len_arr_full_m_MT[index]>0:
                vs_trend_full_m_MT[trial_no,index]=np.sqrt(sum_cos_arr_full_m_MT[index]**2+sum_sin_arr_full_m_MT[index]**2)/sum_len_arr_full_m_MT[index]
                len_trend_full_m_MT[trial_no,index]=(sum_len_arr_full_m_MT[index]/(len(spikes_m)/(nchans*3)))*1000/55 # Hz
            else:
                vs_trend_full_m_MT[trial_no,index]=0
                len_trend_full_m_MT[trial_no,index]=0

            if sum_len_arr_full_m_LT[index]>0:
                vs_trend_full_m_LT[trial_no,index]=np.sqrt(sum_cos_arr_full_m_LT[index]**2+sum_sin_arr_full_m_LT[index]**2)/sum_len_arr_full_m_LT[index]
                len_trend_full_m_LT[trial_no,index]=(sum_len_arr_full_m_LT[index]/(len(spikes_m)/(nchans*3)))*1000/55 # Hz
            else:
                vs_trend_full_m_LT[trial_no,index]=0
                len_trend_full_m_LT[trial_no,index]=0
    
            if sum_len_arr_full_m_l6[index]>0:
                vs_trend_full_m_l6[trial_no,index]=np.sqrt(sum_cos_arr_full_m_l6[index]**2+sum_sin_arr_full_m_l6[index]**2)/sum_len_arr_full_m_l6[index]
                vphase_trend_full_m_l6[trial_no,index]=sum_theta_arr_full_m_l6[index]/sum_len_arr_full_m_l6[index]
                len_trend_full_m_l6[trial_no,index]=(sum_len_arr_full_m_l6[index]/(len(spikes_m)/nchans))*1000/55 # Hz
                vjittercycle_trend_full_m_l6[trial_no,index]=circmean(jittercycle_arr_full_m_l6[index], high=2*np.pi, low=0)
                vjitterfiber_trend_full_m_l6[trial_no,index]=circstd(jitterfiber_arr_full_m_l6[index], high=2*np.pi, low=0)
            else:
                vs_trend_full_m_l6[trial_no,index]=0
                vphase_trend_full_m_l6[trial_no,index]=0
                len_trend_full_m_l6[trial_no,index]=0
            if sum_len_arr_full_m_l8[index]>0:
                vs_trend_full_m_l8[trial_no,index]=np.sqrt(sum_cos_arr_full_m_l8[index]**2+sum_sin_arr_full_m_l8[index]**2)/sum_len_arr_full_m_l8[index]
                vphase_trend_full_m_l8[trial_no,index]=sum_theta_arr_full_m_l8[index]/sum_len_arr_full_m_l8[index]
                len_trend_full_m_l8[trial_no,index]=(sum_len_arr_full_m_l8[index]/(len(spikes_m)/nchans))*1000/55 # Hz
                vjittercycle_trend_full_m_l8[trial_no,index]=circmean(jittercycle_arr_full_m_l8[index], high=2*np.pi, low=0)
                vjitterfiber_trend_full_m_l8[trial_no,index]=circstd(jitterfiber_arr_full_m_l8[index], high=2*np.pi, low=0)
            else:
                vs_trend_full_m_l8[trial_no,index]=0
                vphase_trend_full_m_l8[trial_no,index]=0
                len_trend_full_m_l8[trial_no,index]=0
            if sum_len_arr_full_m_l10[index]>0:
                vs_trend_full_m_l10[trial_no,index]=np.sqrt(sum_cos_arr_full_m_l10[index]**2+sum_sin_arr_full_m_l10[index]**2)/sum_len_arr_full_m_l10[index]
                vphase_trend_full_m_l10[trial_no,index]=sum_theta_arr_full_m_l10[index]/sum_len_arr_full_m_l10[index]
                len_trend_full_m_l10[trial_no,index]=(sum_len_arr_full_m_l10[index]/(len(spikes_m)/nchans))*1000/55 # Hz
                vjittercycle_trend_full_m_l10[trial_no,index]=circmean(jittercycle_arr_full_m_l10[index], high=2*np.pi, low=0)
                vjitterfiber_trend_full_m_l10[trial_no,index]=circstd(jitterfiber_arr_full_m_l10[index], high=2*np.pi, low=0)
            else:
                vs_trend_full_m_l10[trial_no,index]=0
                vphase_trend_full_m_l10[trial_no,index]=0
                len_trend_full_m_l10[trial_no,index]=0
            if sum_len_arr_full_m_l12[index]>0:
                vs_trend_full_m_l12[trial_no,index]=np.sqrt(sum_cos_arr_full_m_l12[index]**2+sum_sin_arr_full_m_l12[index]**2)/sum_len_arr_full_m_l12[index]
                vphase_trend_full_m_l12[trial_no,index]=sum_theta_arr_full_m_l12[index]/sum_len_arr_full_m_l12[index]
                len_trend_full_m_l12[trial_no,index]=(sum_len_arr_full_m_l12[index]/(len(spikes_m)/nchans))*1000/55 # Hz
                vjittercycle_trend_full_m_l12[trial_no,index]=circmean(jittercycle_arr_full_m_l12[index], high=2*np.pi, low=0)
                vjitterfiber_trend_full_m_l12[trial_no,index]=circstd(jitterfiber_arr_full_m_l12[index], high=2*np.pi, low=0)
            else:
                vs_trend_full_m_l12[trial_no,index]=0
                vphase_trend_full_m_l12[trial_no,index]=0
                len_trend_full_m_l12[trial_no,index]=0

    # mean and standard deviation of cmax for each channel
    vs_mean_full_h=np.mean(vs_trend_full_h,axis=0)
    vs_std_full_h=sem(vs_trend_full_h,axis=0)
    vs_mean_full_h_HT=np.mean(vs_trend_full_h_HT,axis=0)
    vs_std_full_h_HT=sem(vs_trend_full_h_HT,axis=0)
    vs_mean_full_h_MT=np.mean(vs_trend_full_h_MT,axis=0)
    vs_std_full_h_MT=sem(vs_trend_full_h_MT,axis=0)
    vs_mean_full_h_LT=np.mean(vs_trend_full_h_LT,axis=0)
    vs_std_full_h_LT=sem(vs_trend_full_h_LT,axis=0)

    vs_mean_full_m=np.mean(vs_trend_full_m,axis=0)
    vs_std_full_m=sem(vs_trend_full_m,axis=0)
    vs_mean_full_m_HT=np.mean(vs_trend_full_m_HT,axis=0)
    vs_std_full_m_HT=sem(vs_trend_full_m_HT,axis=0)
    vs_mean_full_m_MT=np.mean(vs_trend_full_m_MT,axis=0)
    vs_std_full_m_MT=sem(vs_trend_full_m_MT,axis=0)
    vs_mean_full_m_LT=np.mean(vs_trend_full_m_LT,axis=0)
    vs_std_full_m_LT=sem(vs_trend_full_m_LT,axis=0)

    vs_mean_full_m_l6=np.mean(vs_trend_full_m_l6,axis=0)
    vs_std_full_m_l6=sem(vs_trend_full_m_l6,axis=0)
    vs_mean_full_m_l8=np.mean(vs_trend_full_m_l8,axis=0)
    vs_std_full_m_l8=sem(vs_trend_full_m_l8,axis=0)
    vs_mean_full_m_l10=np.mean(vs_trend_full_m_l10,axis=0)
    vs_std_full_m_l10=sem(vs_trend_full_m_l10,axis=0)
    vs_mean_full_m_l12=np.mean(vs_trend_full_m_l12,axis=0)
    vs_std_full_m_l12=sem(vs_trend_full_m_l12,axis=0)

    vphase_mean_full_h=np.mean(vphase_trend_full_h,axis=0)
    vphase_std_full_h=sem(vphase_trend_full_h,axis=0)
    vphase_mean_full_m=np.mean(vphase_trend_full_m,axis=0)
    vphase_std_full_m=sem(vphase_trend_full_m,axis=0)
    vphase_mean_full_m_l6=np.mean(vphase_trend_full_m_l6,axis=0)
    vphase_std_full_m_l6=sem(vphase_trend_full_m_l6,axis=0)
    vphase_mean_full_m_l8=np.mean(vphase_trend_full_m_l8,axis=0)
    vphase_std_full_m_l8=sem(vphase_trend_full_m_l8,axis=0)
    vphase_mean_full_m_l10=np.mean(vphase_trend_full_m_l10,axis=0)
    vphase_std_full_m_l10=sem(vphase_trend_full_m_l10,axis=0)
    vphase_mean_full_m_l12=np.mean(vphase_trend_full_m_l12,axis=0)
    vphase_std_full_m_l12=sem(vphase_trend_full_m_l12,axis=0)

    vjittercycle_mean_full_h=np.mean(vjittercycle_trend_full_h,axis=0)*180/np.pi  
    vjittercycle_std_full_h=sem(vjittercycle_trend_full_h,axis=0)*180/np.pi
    vjittercycle_mean_full_m=np.mean(vjittercycle_trend_full_m,axis=0)*180/np.pi
    vjittercycle_std_full_m=sem(vjittercycle_trend_full_m,axis=0)*180/np.pi
    vjittercycle_mean_full_m_l6=np.mean(vjittercycle_trend_full_m_l6,axis=0)*180/np.pi
    vjittercycle_std_full_m_l6=sem(vjittercycle_trend_full_m_l6,axis=0)*180/np.pi
    vjittercycle_mean_full_m_l8=np.mean(vjittercycle_trend_full_m_l8,axis=0)*180/np.pi
    vjittercycle_std_full_m_l8=sem(vjittercycle_trend_full_m_l8,axis=0)*180/np.pi
    vjittercycle_mean_full_m_l10=np.mean(vjittercycle_trend_full_m_l10,axis=0)*180/np.pi
    vjittercycle_std_full_m_l10=sem(vjittercycle_trend_full_m_l10,axis=0)*180/np.pi
    vjittercycle_mean_full_m_l12=np.mean(vjittercycle_trend_full_m_l12,axis=0)*180/np.pi
    vjittercycle_std_full_m_l12=sem(vjittercycle_trend_full_m_l12,axis=0)*180/np.pi

    vjitterfiber_mean_full_h=np.mean(vjitterfiber_trend_full_h,axis=0)*180/np.pi
    vjitterfiber_std_full_h=sem(vjitterfiber_trend_full_h,axis=0)*180/np.pi
    vjitterfiber_mean_full_m=np.mean(vjitterfiber_trend_full_m,axis=0)*180/np.pi
    vjitterfiber_std_full_m=sem(vjitterfiber_trend_full_m,axis=0)*180/np.pi
    vjitterfiber_mean_full_m_l6=np.mean(vjitterfiber_trend_full_m_l6,axis=0)*180/np.pi
    vjitterfiber_std_full_m_l6=sem(vjitterfiber_trend_full_m_l6,axis=0)*180/np.pi
    vjitterfiber_mean_full_m_l8=np.mean(vjitterfiber_trend_full_m_l8,axis=0)*180/np.pi
    vjitterfiber_std_full_m_l8=sem(vjitterfiber_trend_full_m_l8,axis=0)*180/np.pi
    vjitterfiber_mean_full_m_l10=np.mean(vjitterfiber_trend_full_m_l10,axis=0)*180/np.pi
    vjitterfiber_std_full_m_l10=sem(vjitterfiber_trend_full_m_l10,axis=0)*180/np.pi
    vjitterfiber_mean_full_m_l12=np.mean(vjitterfiber_trend_full_m_l12,axis=0)*180/np.pi
    vjitterfiber_std_full_m_l12=sem(vjitterfiber_trend_full_m_l12,axis=0)*180/np.pi

    len_mean_full_h=np.mean(len_trend_full_h,axis=0)
    len_std_full_h=sem(len_trend_full_h,axis=0)
    len_mean_full_h_HT=np.mean(len_trend_full_h_HT,axis=0)
    len_std_full_h_HT=sem(len_trend_full_h_HT,axis=0)
    len_mean_full_h_MT=np.mean(len_trend_full_h_MT,axis=0)
    len_std_full_h_MT=sem(len_trend_full_h_MT,axis=0)
    len_mean_full_h_LT=np.mean(len_trend_full_h_LT,axis=0)
    len_std_full_h_LT=sem(len_trend_full_h_LT,axis=0)

    len_mean_full_m=np.mean(len_trend_full_m,axis=0)
    len_std_full_m=sem(len_trend_full_m,axis=0)
    len_mean_full_m_HT=np.mean(len_trend_full_m_HT,axis=0)
    len_std_full_m_HT=sem(len_trend_full_m_HT,axis=0)
    len_mean_full_m_MT=np.mean(len_trend_full_m_MT,axis=0)
    len_std_full_m_MT=sem(len_trend_full_m_MT,axis=0)
    len_mean_full_m_LT=np.mean(len_trend_full_m_LT,axis=0)
    len_std_full_m_LT=sem(len_trend_full_m_LT,axis=0)

    len_mean_full_m_l6=np.mean(len_trend_full_m_l6,axis=0)
    len_std_full_m_l6=sem(len_trend_full_m_l6,axis=0)
    len_mean_full_m_l8=np.mean(len_trend_full_m_l8,axis=0)
    len_std_full_m_l8=sem(len_trend_full_m_l8,axis=0)
    len_mean_full_m_l10=np.mean(len_trend_full_m_l10,axis=0)
    len_std_full_m_l10=sem(len_trend_full_m_l10,axis=0)
    len_mean_full_m_l12=np.mean(len_trend_full_m_l12,axis=0)
    len_std_full_m_l12=sem(len_trend_full_m_l12,axis=0)

    # save arrays 
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_mean_full_h_'+casehere+'_'+str(spl)+'dB',vs_mean_full_h)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_std_full_h_'+casehere+'_'+str(spl)+'dB',vs_std_full_h)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_mean_full_h_HT_'+casehere+'_'+str(spl)+'dB',vs_mean_full_h_HT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_std_full_h_HT_'+casehere+'_'+str(spl)+'dB',vs_std_full_h_HT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_mean_full_h_MT_'+casehere+'_'+str(spl)+'dB',vs_mean_full_h_MT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_std_full_h_MT_'+casehere+'_'+str(spl)+'dB',vs_std_full_h_MT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_mean_full_h_LT_'+casehere+'_'+str(spl)+'dB',vs_mean_full_h_LT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_std_full_h_LT_'+casehere+'_'+str(spl)+'dB',vs_std_full_h_LT)

    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_mean_full_m_'+casehere+'_'+str(spl)+'dB',vs_mean_full_m)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_std_full_m_'+casehere+'_'+str(spl)+'dB',vs_std_full_m)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_mean_full_m_HT_'+casehere+'_'+str(spl)+'dB',vs_mean_full_m_HT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_std_full_m_HT_'+casehere+'_'+str(spl)+'dB',vs_std_full_m_HT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_mean_full_m_MT_'+casehere+'_'+str(spl)+'dB',vs_mean_full_m_MT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_std_full_m_MT_'+casehere+'_'+str(spl)+'dB',vs_std_full_m_MT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_mean_full_m_LT_'+casehere+'_'+str(spl)+'dB',vs_mean_full_m_LT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_std_full_m_LT_'+casehere+'_'+str(spl)+'dB',vs_std_full_m_LT)

    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_mean_full_m_l6_'+casehere+'_'+str(spl)+'dB',vs_mean_full_m_l6)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_std_full_m_l6_'+casehere+'_'+str(spl)+'dB',vs_std_full_m_l6)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_mean_full_m_l8_'+casehere+'_'+str(spl)+'dB',vs_mean_full_m_l8)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_std_full_m_l8_'+casehere+'_'+str(spl)+'dB',vs_std_full_m_l8)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_mean_full_m_l10_'+casehere+'_'+str(spl)+'dB',vs_mean_full_m_l10)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_std_full_m_l10_'+casehere+'_'+str(spl)+'dB',vs_std_full_m_l10)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_mean_full_m_l12_'+casehere+'_'+str(spl)+'dB',vs_mean_full_m_l12)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vs_std_full_m_l12_'+casehere+'_'+str(spl)+'dB',vs_std_full_m_l12)

    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vphase_mean_full_h_'+casehere+'_'+str(spl)+'dB',vphase_mean_full_h)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vphase_std_full_h_'+casehere+'_'+str(spl)+'dB',vphase_std_full_h)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vphase_mean_full_m_'+casehere+'_'+str(spl)+'dB',vphase_mean_full_m)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vphase_std_full_m_'+casehere+'_'+str(spl)+'dB',vphase_std_full_m)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vphase_mean_full_m_l6_'+casehere+'_'+str(spl)+'dB',vphase_mean_full_m_l6)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vphase_std_full_m_l6_'+casehere+'_'+str(spl)+'dB',vphase_std_full_m_l6)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vphase_mean_full_m_l8_'+casehere+'_'+str(spl)+'dB',vphase_mean_full_m_l8)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vphase_std_full_m_l8_'+casehere+'_'+str(spl)+'dB',vphase_std_full_m_l8)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vphase_mean_full_m_l10_'+casehere+'_'+str(spl)+'dB',vphase_mean_full_m_l10)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vphase_std_full_m_l10_'+casehere+'_'+str(spl)+'dB',vphase_std_full_m_l10)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vphase_mean_full_m_l12_'+casehere+'_'+str(spl)+'dB',vphase_mean_full_m_l12)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vphase_std_full_m_l12_'+casehere+'_'+str(spl)+'dB',vphase_std_full_m_l12)

    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjittercycle_mean_full_h_'+casehere+'_'+str(spl)+'dB',vjittercycle_mean_full_h)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjittercycle_std_full_h_'+casehere+'_'+str(spl)+'dB',vjittercycle_std_full_h)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjittercycle_mean_full_m_'+casehere+'_'+str(spl)+'dB',vjittercycle_mean_full_m)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjittercycle_std_full_m_'+casehere+'_'+str(spl)+'dB',vjittercycle_std_full_m)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjittercycle_mean_full_m_l6_'+casehere+'_'+str(spl)+'dB',vjittercycle_mean_full_m_l6)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjittercycle_std_full_m_l6_'+casehere+'_'+str(spl)+'dB',vjittercycle_std_full_m_l6)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjittercycle_mean_full_m_l8_'+casehere+'_'+str(spl)+'dB',vjittercycle_mean_full_m_l8)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjittercycle_std_full_m_l8_'+casehere+'_'+str(spl)+'dB',vjittercycle_std_full_m_l8)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjittercycle_mean_full_m_l10_'+casehere+'_'+str(spl)+'dB',vjittercycle_mean_full_m_l10)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjittercycle_std_full_m_l10_'+casehere+'_'+str(spl)+'dB',vjittercycle_std_full_m_l10)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjittercycle_mean_full_m_l12_'+casehere+'_'+str(spl)+'dB',vjittercycle_mean_full_m_l12)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjittercycle_std_full_m_l12_'+casehere+'_'+str(spl)+'dB',vjittercycle_std_full_m_l12)

    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjitterfiber_mean_full_h_'+casehere+'_'+str(spl)+'dB',vjitterfiber_mean_full_h)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjitterfiber_std_full_h_'+casehere+'_'+str(spl)+'dB',vjitterfiber_std_full_h)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjitterfiber_mean_full_m_'+casehere+'_'+str(spl)+'dB',vjitterfiber_mean_full_m)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjitterfiber_std_full_m_'+casehere+'_'+str(spl)+'dB',vjitterfiber_std_full_m)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjitterfiber_mean_full_m_l6_'+casehere+'_'+str(spl)+'dB',vjitterfiber_mean_full_m_l6)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjitterfiber_std_full_m_l6_'+casehere+'_'+str(spl)+'dB',vjitterfiber_std_full_m_l6)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjitterfiber_mean_full_m_l8_'+casehere+'_'+str(spl)+'dB',vjitterfiber_mean_full_m_l8)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjitterfiber_std_full_m_l8_'+casehere+'_'+str(spl)+'dB',vjitterfiber_std_full_m_l8)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjitterfiber_mean_full_m_l10_'+casehere+'_'+str(spl)+'dB',vjitterfiber_mean_full_m_l10)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjitterfiber_std_full_m_l10_'+casehere+'_'+str(spl)+'dB',vjitterfiber_std_full_m_l10)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjitterfiber_mean_full_m_l12_'+casehere+'_'+str(spl)+'dB',vjitterfiber_mean_full_m_l12)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_vjitterfiber_std_full_m_l12_'+casehere+'_'+str(spl)+'dB',vjitterfiber_std_full_m_l12)

    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_mean_full_h_'+casehere+'_'+str(spl)+'dB',len_mean_full_h)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_std_full_h_'+casehere+'_'+str(spl)+'dB',len_std_full_h)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_mean_full_h_HT_'+casehere+'_'+str(spl)+'dB',len_mean_full_h_HT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_std_full_h_HT_'+casehere+'_'+str(spl)+'dB',len_std_full_h_HT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_mean_full_h_MT_'+casehere+'_'+str(spl)+'dB',len_mean_full_h_MT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_std_full_h_MT_'+casehere+'_'+str(spl)+'dB',len_std_full_h_MT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_mean_full_h_LT_'+casehere+'_'+str(spl)+'dB',len_mean_full_h_LT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_std_full_h_LT_'+casehere+'_'+str(spl)+'dB',len_std_full_h_LT)

    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_mean_full_m_'+casehere+'_'+str(spl)+'dB',len_mean_full_m)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_std_full_m_'+casehere+'_'+str(spl)+'dB',len_std_full_m)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_mean_full_m_HT_'+casehere+'_'+str(spl)+'dB',len_mean_full_m_HT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_std_full_m_HT_'+casehere+'_'+str(spl)+'dB',len_std_full_m_HT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_mean_full_m_MT_'+casehere+'_'+str(spl)+'dB',len_mean_full_m_MT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_std_full_m_MT_'+casehere+'_'+str(spl)+'dB',len_std_full_m_MT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_mean_full_m_LT_'+casehere+'_'+str(spl)+'dB',len_mean_full_m_LT)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_std_full_m_LT_'+casehere+'_'+str(spl)+'dB',len_std_full_m_LT)

    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_mean_full_m_l6_'+casehere+'_'+str(spl)+'dB',len_mean_full_m_l6)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_std_full_m_l6_'+casehere+'_'+str(spl)+'dB',len_std_full_m_l6)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_mean_full_m_l8_'+casehere+'_'+str(spl)+'dB',len_mean_full_m_l8)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_std_full_m_l8_'+casehere+'_'+str(spl)+'dB',len_std_full_m_l8)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_mean_full_m_l10_'+casehere+'_'+str(spl)+'dB',len_mean_full_m_l10)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_std_full_m_l10_'+casehere+'_'+str(spl)+'dB',len_std_full_m_l10)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_mean_full_m_l12_'+casehere+'_'+str(spl)+'dB',len_mean_full_m_l12)
    np.save(currentPath+'/'+fr+'/VSanalysis_arrs/ofin_len_std_full_m_l12_'+casehere+'_'+str(spl)+'dB',len_std_full_m_l12)


















