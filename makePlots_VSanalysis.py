#Make VS plots
from __future__ import division
import matplotlib
# matplotlib.use('Agg')
import sys
from matplotlib import cm
from matplotlib.pylab import norm
import numpy as np
from neuron import h
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import random
from scipy.io import loadmat
import os
from scipy.fft import fft, fftfreq
import time
from scipy.signal import hilbert
from scipy import signal
from scipy.signal import find_peaks
from scipy.stats import sem
import matplotlib.font_manager

plt.rcParams.update({'font.size': 18})
plt.rcParams['legend.handlelength'] = 1.0 
plt.rcParams['lines.linewidth'] = 3.0 
plt.rcParams['legend.handletextpad'] = 0.2
plt.rcParams['legend.labelspacing'] = 0.1
plt.rcParams['axes.labelpad'] = 0.1         # Reduce space between axis label and axis
plt.rcParams['xtick.major.pad'] = 0.5       # Reduce space between x-tick labels and axis
plt.rcParams['ytick.major.pad'] = 0.5  


currentPath=os.getcwd()

fr=sys.argv[1] if len(sys.argv) > 1 else None
if fr=='0.2k':
    cases_arr=np.array(['silence','white','200','100','300'])
    cases_label_arr=cases_arr.copy()
    spl=72
elif fr=='0.6k':
    cases_arr=np.array(['silence','white','600','400','800'])
    cases_label_arr=cases_arr.copy()
    spl=66
elif fr=='1.0k':
    cases_arr=np.array(['silence','white','1000','800','1200'])
    cases_label_arr=np.array(['silence','white','1k','800','1.2k'])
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

# find best frequency index closest to freq
BF_index = np.where(F >= freq)[0][0]


# load all the saved arrays
vs_mean_full_h_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_silence_'+str(spl)+'dB.npy')
vs_std_full_h_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_silence_'+str(spl)+'dB.npy')
vs_mean_full_h_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_white_'+str(spl)+'dB.npy')
vs_std_full_h_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_white_'+str(spl)+'dB.npy')
vs_mean_full_h_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_std_full_h_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_mean_full_h_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_std_full_h_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_mean_full_h_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vs_std_full_h_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vs_mean_full_h_HT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_HT_silence_'+str(spl)+'dB.npy')
vs_std_full_h_HT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_HT_silence_'+str(spl)+'dB.npy')
vs_mean_full_h_HT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_HT_white_'+str(spl)+'dB.npy')
vs_std_full_h_HT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_HT_white_'+str(spl)+'dB.npy')
vs_mean_full_h_HT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_HT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_std_full_h_HT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_HT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_mean_full_h_HT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_HT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_std_full_h_HT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_HT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_mean_full_h_HT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_HT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vs_std_full_h_HT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_HT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vs_mean_full_h_MT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_MT_silence_'+str(spl)+'dB.npy')
vs_std_full_h_MT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_MT_silence_'+str(spl)+'dB.npy')
vs_mean_full_h_MT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_MT_white_'+str(spl)+'dB.npy')
vs_std_full_h_MT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_MT_white_'+str(spl)+'dB.npy')
vs_mean_full_h_MT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_MT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_std_full_h_MT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_MT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_mean_full_h_MT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_MT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_std_full_h_MT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_MT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_mean_full_h_MT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_MT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vs_std_full_h_MT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_MT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vs_mean_full_h_LT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_LT_silence_'+str(spl)+'dB.npy')
vs_std_full_h_LT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_LT_silence_'+str(spl)+'dB.npy')
vs_mean_full_h_LT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_LT_white_'+str(spl)+'dB.npy')
vs_std_full_h_LT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_LT_white_'+str(spl)+'dB.npy')
vs_mean_full_h_LT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_LT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_std_full_h_LT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_LT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_mean_full_h_LT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_LT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_std_full_h_LT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_LT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_mean_full_h_LT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_h_LT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vs_std_full_h_LT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_h_LT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vs_std_full_m_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_silence_'+str(spl)+'dB.npy')
vs_mean_full_m_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_silence_'+str(spl)+'dB.npy')
vs_std_full_m_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_white_'+str(spl)+'dB.npy')
vs_mean_full_m_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_white_'+str(spl)+'dB.npy')
vs_std_full_m_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_std_full_m_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_std_full_m_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vs_mean_full_m_HT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_HT_silence_'+str(spl)+'dB.npy')
vs_std_full_m_HT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_HT_silence_'+str(spl)+'dB.npy')
vs_mean_full_m_HT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_HT_white_'+str(spl)+'dB.npy')
vs_std_full_m_HT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_HT_white_'+str(spl)+'dB.npy')
vs_mean_full_m_HT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_HT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_std_full_m_HT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_HT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_HT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_HT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_std_full_m_HT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_HT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_HT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_HT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vs_std_full_m_HT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_HT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vs_mean_full_m_MT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_MT_silence_'+str(spl)+'dB.npy')
vs_std_full_m_MT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_MT_silence_'+str(spl)+'dB.npy')
vs_mean_full_m_MT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_MT_white_'+str(spl)+'dB.npy')
vs_std_full_m_MT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_MT_white_'+str(spl)+'dB.npy')
vs_mean_full_m_MT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_MT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_std_full_m_MT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_MT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_MT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_MT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_std_full_m_MT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_MT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_MT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_MT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vs_std_full_m_MT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_MT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vs_mean_full_m_LT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_LT_silence_'+str(spl)+'dB.npy')
vs_std_full_m_LT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_LT_silence_'+str(spl)+'dB.npy')
vs_mean_full_m_LT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_LT_white_'+str(spl)+'dB.npy')
vs_std_full_m_LT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_LT_white_'+str(spl)+'dB.npy')
vs_mean_full_m_LT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_LT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_std_full_m_LT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_LT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_LT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_LT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_std_full_m_LT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_LT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_LT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_LT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vs_std_full_m_LT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_LT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vs_std_full_m_l6_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l6_silence_'+str(spl)+'dB.npy')
vs_mean_full_m_l6_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l6_silence_'+str(spl)+'dB.npy')
vs_std_full_m_l6_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l6_white_'+str(spl)+'dB.npy')
vs_mean_full_m_l6_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l6_white_'+str(spl)+'dB.npy')
vs_std_full_m_l6_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l6_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_l6_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l6_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_std_full_m_l6_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l6_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_l6_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l6_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_std_full_m_l6_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l6_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_l6_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l6_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vs_std_full_m_l8_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l8_silence_'+str(spl)+'dB.npy')
vs_mean_full_m_l8_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l8_silence_'+str(spl)+'dB.npy')
vs_std_full_m_l8_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l8_white_'+str(spl)+'dB.npy')
vs_mean_full_m_l8_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l8_white_'+str(spl)+'dB.npy')
vs_std_full_m_l8_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l8_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_l8_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l8_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_std_full_m_l8_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l8_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_l8_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l8_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_std_full_m_l8_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l8_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_l8_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l8_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vs_std_full_m_l10_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l10_silence_'+str(spl)+'dB.npy')
vs_mean_full_m_l10_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l10_silence_'+str(spl)+'dB.npy')
vs_std_full_m_l10_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l10_white_'+str(spl)+'dB.npy')
vs_mean_full_m_l10_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l10_white_'+str(spl)+'dB.npy')
vs_std_full_m_l10_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l10_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_l10_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l10_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_std_full_m_l10_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l10_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_l10_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l10_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_std_full_m_l10_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l10_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_l10_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l10_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vs_std_full_m_l12_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l12_silence_'+str(spl)+'dB.npy')
vs_mean_full_m_l12_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l12_silence_'+str(spl)+'dB.npy')
vs_std_full_m_l12_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l12_white_'+str(spl)+'dB.npy')
vs_mean_full_m_l12_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l12_white_'+str(spl)+'dB.npy')
vs_std_full_m_l12_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l12_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_l12_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l12_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vs_std_full_m_l12_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l12_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_l12_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l12_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vs_std_full_m_l12_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_std_full_m_l12_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vs_mean_full_m_l12_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vs_mean_full_m_l12_'+cases_arr[3]+'_'+str(spl)+'dB.npy')


vphase_mean_full_h_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_h_silence_'+str(spl)+'dB.npy')
vphase_std_full_h_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_h_silence_'+str(spl)+'dB.npy')
vphase_mean_full_h_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_h_white_'+str(spl)+'dB.npy')
vphase_std_full_h_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_h_white_'+str(spl)+'dB.npy')
vphase_mean_full_h_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_h_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vphase_std_full_h_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_h_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vphase_mean_full_h_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_h_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vphase_std_full_h_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_h_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vphase_mean_full_h_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_h_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vphase_std_full_h_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_h_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vphase_std_full_m_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_silence_'+str(spl)+'dB.npy')
vphase_mean_full_m_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_silence_'+str(spl)+'dB.npy')
vphase_std_full_m_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_white_'+str(spl)+'dB.npy')
vphase_mean_full_m_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_white_'+str(spl)+'dB.npy')
vphase_std_full_m_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vphase_mean_full_m_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vphase_std_full_m_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vphase_mean_full_m_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vphase_std_full_m_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vphase_mean_full_m_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vphase_std_full_m_l6_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l6_silence_'+str(spl)+'dB.npy')
vphase_mean_full_m_l6_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l6_silence_'+str(spl)+'dB.npy')
vphase_std_full_m_l6_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l6_white_'+str(spl)+'dB.npy')
vphase_mean_full_m_l6_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l6_white_'+str(spl)+'dB.npy')
vphase_std_full_m_l6_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l6_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vphase_mean_full_m_l6_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l6_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vphase_std_full_m_l6_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l6_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vphase_mean_full_m_l6_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l6_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vphase_std_full_m_l6_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l6_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vphase_mean_full_m_l6_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l6_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vphase_std_full_m_l8_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l8_silence_'+str(spl)+'dB.npy')
vphase_mean_full_m_l8_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l8_silence_'+str(spl)+'dB.npy')
vphase_std_full_m_l8_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l8_white_'+str(spl)+'dB.npy')
vphase_mean_full_m_l8_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l8_white_'+str(spl)+'dB.npy')
vphase_std_full_m_l8_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l8_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vphase_mean_full_m_l8_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l8_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vphase_std_full_m_l8_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l8_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vphase_mean_full_m_l8_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l8_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vphase_std_full_m_l8_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l8_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vphase_mean_full_m_l8_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l8_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vphase_std_full_m_l10_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l10_silence_'+str(spl)+'dB.npy')
vphase_mean_full_m_l10_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l10_silence_'+str(spl)+'dB.npy')
vphase_std_full_m_l10_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l10_white_'+str(spl)+'dB.npy')
vphase_mean_full_m_l10_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l10_white_'+str(spl)+'dB.npy')
vphase_std_full_m_l10_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l10_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vphase_mean_full_m_l10_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l10_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vphase_std_full_m_l10_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l10_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vphase_mean_full_m_l10_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l10_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vphase_std_full_m_l10_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l10_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vphase_mean_full_m_l10_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l10_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vphase_std_full_m_l12_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l12_silence_'+str(spl)+'dB.npy')
vphase_mean_full_m_l12_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l12_silence_'+str(spl)+'dB.npy')
vphase_std_full_m_l12_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l12_white_'+str(spl)+'dB.npy')
vphase_mean_full_m_l12_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l12_white_'+str(spl)+'dB.npy')
vphase_std_full_m_l12_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l12_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vphase_mean_full_m_l12_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l12_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vphase_std_full_m_l12_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l12_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vphase_mean_full_m_l12_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l12_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vphase_std_full_m_l12_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_std_full_m_l12_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vphase_mean_full_m_l12_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vphase_mean_full_m_l12_'+cases_arr[3]+'_'+str(spl)+'dB.npy')


vjittercycle_mean_full_h_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_h_silence_'+str(spl)+'dB.npy')
vjittercycle_std_full_h_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_h_silence_'+str(spl)+'dB.npy')
vjittercycle_mean_full_h_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_h_white_'+str(spl)+'dB.npy')
vjittercycle_std_full_h_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_h_white_'+str(spl)+'dB.npy')
vjittercycle_mean_full_h_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_h_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjittercycle_std_full_h_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_h_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_h_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_h_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjittercycle_std_full_h_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_h_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_h_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_h_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vjittercycle_std_full_h_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_h_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vjittercycle_std_full_m_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_silence_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_silence_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_white_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_white_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vjittercycle_std_full_m_l6_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l6_silence_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l6_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l6_silence_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_l6_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l6_white_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l6_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l6_white_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_l6_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l6_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l6_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l6_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_l6_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l6_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l6_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l6_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_l6_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l6_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l6_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l6_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vjittercycle_std_full_m_l8_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l8_silence_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l8_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l8_silence_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_l8_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l8_white_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l8_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l8_white_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_l8_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l8_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l8_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l8_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_l8_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l8_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l8_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l8_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_l8_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l8_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l8_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l8_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vjittercycle_std_full_m_l10_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l10_silence_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l10_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l10_silence_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_l10_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l10_white_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l10_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l10_white_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_l10_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l10_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l10_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l10_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_l10_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l10_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l10_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l10_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_l10_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l10_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l10_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l10_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vjittercycle_std_full_m_l12_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l12_silence_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l12_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l12_silence_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_l12_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l12_white_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l12_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l12_white_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_l12_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l12_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l12_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l12_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_l12_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l12_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l12_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l12_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjittercycle_std_full_m_l12_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_std_full_m_l12_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vjittercycle_mean_full_m_l12_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjittercycle_mean_full_m_l12_'+cases_arr[3]+'_'+str(spl)+'dB.npy')


vjitterfiber_mean_full_h_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_h_silence_'+str(spl)+'dB.npy')
vjitterfiber_std_full_h_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_h_silence_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_h_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_h_white_'+str(spl)+'dB.npy')
vjitterfiber_std_full_h_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_h_white_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_h_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_h_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjitterfiber_std_full_h_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_h_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_h_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_h_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjitterfiber_std_full_h_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_h_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_h_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_h_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vjitterfiber_std_full_h_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_h_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vjitterfiber_std_full_m_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_silence_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_silence_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_white_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_white_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vjitterfiber_std_full_m_l6_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l6_silence_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l6_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l6_silence_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_l6_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l6_white_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l6_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l6_white_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_l6_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l6_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l6_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l6_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_l6_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l6_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l6_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l6_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_l6_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l6_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l6_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l6_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vjitterfiber_std_full_m_l8_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l8_silence_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l8_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l8_silence_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_l8_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l8_white_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l8_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l8_white_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_l8_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l8_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l8_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l8_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_l8_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l8_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l8_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l8_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_l8_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l8_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l8_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l8_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vjitterfiber_std_full_m_l10_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l10_silence_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l10_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l10_silence_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_l10_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l10_white_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l10_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l10_white_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_l10_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l10_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l10_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l10_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_l10_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l10_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l10_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l10_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_l10_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l10_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l10_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l10_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

vjitterfiber_std_full_m_l12_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l12_silence_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l12_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l12_silence_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_l12_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l12_white_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l12_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l12_white_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_l12_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l12_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l12_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l12_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_l12_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l12_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l12_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l12_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
vjitterfiber_std_full_m_l12_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_std_full_m_l12_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
vjitterfiber_mean_full_m_l12_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_vjitterfiber_mean_full_m_l12_'+cases_arr[3]+'_'+str(spl)+'dB.npy')


len_mean_full_h_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_silence_'+str(spl)+'dB.npy')
len_std_full_h_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_silence_'+str(spl)+'dB.npy')
len_mean_full_h_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_white_'+str(spl)+'dB.npy')
len_std_full_h_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_white_'+str(spl)+'dB.npy')
len_mean_full_h_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_std_full_h_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_mean_full_h_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_std_full_h_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_mean_full_h_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
len_std_full_h_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

len_mean_full_h_HT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_HT_silence_'+str(spl)+'dB.npy')
len_std_full_h_HT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_HT_silence_'+str(spl)+'dB.npy')
len_mean_full_h_HT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_HT_white_'+str(spl)+'dB.npy')
len_std_full_h_HT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_HT_white_'+str(spl)+'dB.npy')
len_mean_full_h_HT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_HT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_std_full_h_HT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_HT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_mean_full_h_HT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_HT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_std_full_h_HT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_HT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_mean_full_h_HT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_HT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
len_std_full_h_HT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_HT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

len_mean_full_h_MT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_MT_silence_'+str(spl)+'dB.npy')
len_std_full_h_MT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_MT_silence_'+str(spl)+'dB.npy')
len_mean_full_h_MT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_MT_white_'+str(spl)+'dB.npy')
len_std_full_h_MT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_MT_white_'+str(spl)+'dB.npy')
len_mean_full_h_MT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_MT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_std_full_h_MT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_MT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_mean_full_h_MT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_MT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_std_full_h_MT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_MT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_mean_full_h_MT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_MT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
len_std_full_h_MT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_MT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

len_mean_full_h_LT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_LT_silence_'+str(spl)+'dB.npy')
len_std_full_h_LT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_LT_silence_'+str(spl)+'dB.npy')
len_mean_full_h_LT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_LT_white_'+str(spl)+'dB.npy')
len_std_full_h_LT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_LT_white_'+str(spl)+'dB.npy')
len_mean_full_h_LT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_LT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_std_full_h_LT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_LT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_mean_full_h_LT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_LT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_std_full_h_LT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_LT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_mean_full_h_LT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_h_LT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
len_std_full_h_LT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_h_LT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

len_std_full_m_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_silence_'+str(spl)+'dB.npy')
len_mean_full_m_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_silence_'+str(spl)+'dB.npy')
len_std_full_m_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_white_'+str(spl)+'dB.npy')
len_mean_full_m_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_white_'+str(spl)+'dB.npy')
len_std_full_m_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_mean_full_m_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_std_full_m_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_mean_full_m_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_std_full_m_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
len_mean_full_m_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

len_mean_full_m_HT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_HT_silence_'+str(spl)+'dB.npy')
len_std_full_m_HT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_HT_silence_'+str(spl)+'dB.npy')
len_mean_full_m_HT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_HT_white_'+str(spl)+'dB.npy')
len_std_full_m_HT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_HT_white_'+str(spl)+'dB.npy')
len_mean_full_m_HT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_HT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_std_full_m_HT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_HT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_mean_full_m_HT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_HT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_std_full_m_HT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_HT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_mean_full_m_HT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_HT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
len_std_full_m_HT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_HT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

len_mean_full_m_MT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_MT_silence_'+str(spl)+'dB.npy')
len_std_full_m_MT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_MT_silence_'+str(spl)+'dB.npy')
len_mean_full_m_MT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_MT_white_'+str(spl)+'dB.npy')
len_std_full_m_MT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_MT_white_'+str(spl)+'dB.npy')
len_mean_full_m_MT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_MT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_std_full_m_MT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_MT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_mean_full_m_MT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_MT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_std_full_m_MT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_MT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_mean_full_m_MT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_MT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
len_std_full_m_MT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_MT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

len_mean_full_m_LT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_LT_silence_'+str(spl)+'dB.npy')
len_std_full_m_LT_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_LT_silence_'+str(spl)+'dB.npy')
len_mean_full_m_LT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_LT_white_'+str(spl)+'dB.npy')
len_std_full_m_LT_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_LT_white_'+str(spl)+'dB.npy')
len_mean_full_m_LT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_LT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_std_full_m_LT_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_LT_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_mean_full_m_LT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_LT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_std_full_m_LT_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_LT_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_mean_full_m_LT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_LT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
len_std_full_m_LT_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_LT_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

len_std_full_m_l6_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l6_silence_'+str(spl)+'dB.npy')
len_mean_full_m_l6_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l6_silence_'+str(spl)+'dB.npy')
len_std_full_m_l6_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l6_white_'+str(spl)+'dB.npy')
len_mean_full_m_l6_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l6_white_'+str(spl)+'dB.npy')
len_std_full_m_l6_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l6_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_mean_full_m_l6_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l6_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_std_full_m_l6_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l6_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_mean_full_m_l6_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l6_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_std_full_m_l6_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l6_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
len_mean_full_m_l6_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l6_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

len_std_full_m_l8_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l8_silence_'+str(spl)+'dB.npy')
len_mean_full_m_l8_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l8_silence_'+str(spl)+'dB.npy')
len_std_full_m_l8_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l8_white_'+str(spl)+'dB.npy')
len_mean_full_m_l8_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l8_white_'+str(spl)+'dB.npy')
len_std_full_m_l8_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l8_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_mean_full_m_l8_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l8_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_std_full_m_l8_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l8_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_mean_full_m_l8_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l8_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_std_full_m_l8_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l8_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
len_mean_full_m_l8_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l8_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

len_std_full_m_l10_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l10_silence_'+str(spl)+'dB.npy')
len_mean_full_m_l10_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l10_silence_'+str(spl)+'dB.npy')
len_std_full_m_l10_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l10_white_'+str(spl)+'dB.npy')
len_mean_full_m_l10_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l10_white_'+str(spl)+'dB.npy')
len_std_full_m_l10_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l10_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_mean_full_m_l10_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l10_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_std_full_m_l10_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l10_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_mean_full_m_l10_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l10_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_std_full_m_l10_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l10_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
len_mean_full_m_l10_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l10_'+cases_arr[3]+'_'+str(spl)+'dB.npy')

len_std_full_m_l12_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l12_silence_'+str(spl)+'dB.npy')
len_mean_full_m_l12_silence=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l12_silence_'+str(spl)+'dB.npy')
len_std_full_m_l12_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l12_white_'+str(spl)+'dB.npy')
len_mean_full_m_l12_white=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l12_white_'+str(spl)+'dB.npy')
len_std_full_m_l12_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l12_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_mean_full_m_l12_main=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l12_'+cases_arr[2]+'_'+str(spl)+'dB.npy')
len_std_full_m_l12_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l12_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_mean_full_m_l12_high=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l12_'+cases_arr[4]+'_'+str(spl)+'dB.npy')
len_std_full_m_l12_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_std_full_m_l12_'+cases_arr[3]+'_'+str(spl)+'dB.npy')
len_mean_full_m_l12_low=np.load(currentPath+'/'+fr+'/VSanalysis_arrs/fin_len_mean_full_m_l12_'+cases_arr[3]+'_'+str(spl)+'dB.npy')


































################
# PLOTTING CODE
################

# setup for xlabels 
freq_equally_space=np.arange(0,101,1)
freq_equally_space_skips=np.arange(0,101,10)




# plot the trends for vs full, healthy, with shaded error bars
# # silence: black, white: gray, main: red, low: blue, high: green
fig, ax = plt.subplots(figsize=(6,4.4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.21 , top=0.97)

ax.plot(freq_equally_space,vs_mean_full_h_silence,label='No noise',color='black', zorder=5, linewidth=2.5) 
ax.fill_between(freq_equally_space,vs_mean_full_h_silence-vs_std_full_h_silence,vs_mean_full_h_silence+vs_std_full_h_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vs_mean_full_h_white,label='White',color='gray')
ax.fill_between(freq_equally_space,vs_mean_full_h_white-vs_std_full_h_white,vs_mean_full_h_white+vs_std_full_h_white,alpha=0.2,facecolor='gray')
ax.plot(freq_equally_space,vs_mean_full_h_main,label='Ctr:'+cases_arr[2] +'Hz',color='red')
ax.fill_between(freq_equally_space,vs_mean_full_h_main-vs_std_full_h_main,vs_mean_full_h_main+vs_std_full_h_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,vs_mean_full_h_low,label='Ctr:'+cases_arr[3] +'Hz',color='blue')
ax.fill_between(freq_equally_space,vs_mean_full_h_low-vs_std_full_h_low,vs_mean_full_h_low+vs_std_full_h_low,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,vs_mean_full_h_high,label='Ctr:'+cases_arr[4] +'Hz',color='green')
ax.fill_between(freq_equally_space,vs_mean_full_h_high-vs_std_full_h_high,vs_mean_full_h_high+vs_std_full_h_high,alpha=0.2,facecolor='green')

# set ylims
ax.set_ylim([0,1])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('Vector Strength')
# ax.set_yticklabels([])
# add a textbox just to the left of the legend and near the top, saying "Noise case:". No border
if fr=='0.2k':
    ax.legend(borderaxespad=0, fontsize=20)
    ax.text(0.24, 0.97, 'Noise case:', transform=ax.transAxes, fontsize=20, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'), zorder=10)
elif fr=='0.6k':
    # set legend to be a little below the top
    leg=ax.legend(borderaxespad=0, fontsize=20, loc='upper center', bbox_to_anchor=(0.205, 0.9))
    leg.set_zorder(11)
    ax.text(0.02, 0.9, 'Noise case:', transform=ax.transAxes, fontsize=20, verticalalignment='bottom', bbox=dict(facecolor='white', alpha=1, edgecolor='none'), zorder=10)
elif fr=='1.0k':
    leg=ax.legend(borderaxespad=0, fontsize=20, loc='upper center', bbox_to_anchor=(0.22, 0.9))
    leg.set_zorder(11)
    ax.text(0.02, 0.9, 'Noise case:', transform=ax.transAxes, fontsize=20, verticalalignment='bottom', bbox=dict(facecolor='white', alpha=1, edgecolor='none'), zorder=10)
plt.show()
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vs_trend_full_h_'+str(spl)+'dB.png')



##
# # plot the trends for vs full, healthy, with shaded error bars. HT only, then MT, then LT. Add legend only for first plot
# # silence: black, white: gray, main: red, low: blue, high: green
fig, ax = plt.subplots(figsize=(6,4.4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.21 , top=0.97)
ax.plot(freq_equally_space,vs_mean_full_h_HT_silence,label='No noise',color='black',zorder=5, linewidth=2.5)
ax.fill_between(freq_equally_space,vs_mean_full_h_HT_silence-vs_std_full_h_HT_silence,vs_mean_full_h_HT_silence+vs_std_full_h_HT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vs_mean_full_h_HT_white,label='White',color='gray')
ax.fill_between(freq_equally_space,vs_mean_full_h_HT_white-vs_std_full_h_HT_white,vs_mean_full_h_HT_white+vs_std_full_h_HT_white,alpha=0.2,facecolor='gray')
ax.plot(freq_equally_space,vs_mean_full_h_HT_main,label='Ctr:'+cases_arr[2] +'Hz',color='red')
ax.fill_between(freq_equally_space,vs_mean_full_h_HT_main-vs_std_full_h_HT_main,vs_mean_full_h_HT_main+vs_std_full_h_HT_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,vs_mean_full_h_HT_low,label='Ctr:'+cases_arr[3] +'Hz',color='blue')
ax.fill_between(freq_equally_space,vs_mean_full_h_HT_low-vs_std_full_h_HT_low,vs_mean_full_h_HT_low+vs_std_full_h_HT_low,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,vs_mean_full_h_HT_high,label='Ctr:'+cases_arr[4] +'Hz',color='green')
ax.fill_between(freq_equally_space,vs_mean_full_h_HT_high-vs_std_full_h_HT_high,vs_mean_full_h_HT_high+vs_std_full_h_HT_high,alpha=0.2,facecolor='green')
# set ylims
ax.set_ylim([0,1])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('Vector Strength')
# ax.set_yticklabels([])
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vs_trend_full_h_HT_'+str(spl)+'dB.png')

fig, ax = plt.subplots(figsize=(6,4.4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.21 , top=0.97)
ax.plot(freq_equally_space,vs_mean_full_h_MT_silence,label='No noise',color='black', zorder=5, linewidth=2.5)
ax.fill_between(freq_equally_space,vs_mean_full_h_MT_silence-vs_std_full_h_MT_silence,vs_mean_full_h_MT_silence+vs_std_full_h_MT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vs_mean_full_h_MT_white,label='White',color='gray')
ax.fill_between(freq_equally_space,vs_mean_full_h_MT_white-vs_std_full_h_MT_white,vs_mean_full_h_MT_white+vs_std_full_h_MT_white,alpha=0.2,facecolor='gray')
ax.plot(freq_equally_space,vs_mean_full_h_MT_main,label='Ctr:'+cases_arr[2] +'Hz',color='red')
ax.fill_between(freq_equally_space,vs_mean_full_h_MT_main-vs_std_full_h_MT_main,vs_mean_full_h_MT_main+vs_std_full_h_MT_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,vs_mean_full_h_MT_low,label='Ctr:'+cases_arr[3] +'Hz',color='blue')
ax.fill_between(freq_equally_space,vs_mean_full_h_MT_low-vs_std_full_h_MT_low,vs_mean_full_h_MT_low+vs_std_full_h_MT_low,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,vs_mean_full_h_MT_high,label='Ctr:'+cases_arr[4] +'Hz',color='green')
ax.fill_between(freq_equally_space,vs_mean_full_h_MT_high-vs_std_full_h_MT_high,vs_mean_full_h_MT_high+vs_std_full_h_MT_high,alpha=0.2,facecolor='green')
# set ylims
ax.set_ylim([0,1])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('Vector Strength')
# ax.set_yticklabels([])
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vs_trend_full_h_MT_'+str(spl)+'dB.png')

fig, ax = plt.subplots(figsize=(6,4.4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.21 , top=0.97)
ax.plot(freq_equally_space,vs_mean_full_h_LT_silence,label='No noise',color='black', zorder=5, linewidth=2.5)
ax.fill_between(freq_equally_space,vs_mean_full_h_LT_silence-vs_std_full_h_LT_silence,vs_mean_full_h_LT_silence+vs_std_full_h_LT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vs_mean_full_h_LT_white,label='White',color='gray')
ax.fill_between(freq_equally_space,vs_mean_full_h_LT_white-vs_std_full_h_LT_white,vs_mean_full_h_LT_white+vs_std_full_h_LT_white,alpha=0.2,facecolor='gray')
ax.plot(freq_equally_space,vs_mean_full_h_LT_main,label='Ctr:'+cases_arr[2] +'Hz',color='red')
ax.fill_between(freq_equally_space,vs_mean_full_h_LT_main-vs_std_full_h_LT_main,vs_mean_full_h_LT_main+vs_std_full_h_LT_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,vs_mean_full_h_LT_low,label='Ctr:'+cases_arr[3] +'Hz',color='blue')
ax.fill_between(freq_equally_space,vs_mean_full_h_LT_low-vs_std_full_h_LT_low,vs_mean_full_h_LT_low+vs_std_full_h_LT_low,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,vs_mean_full_h_LT_high,label='Ctr:'+cases_arr[4] +'Hz',color='green')
ax.fill_between(freq_equally_space,vs_mean_full_h_LT_high-vs_std_full_h_LT_high,vs_mean_full_h_LT_high+vs_std_full_h_LT_high,alpha=0.2,facecolor='green')
# set ylims
ax.set_ylim([0,1])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('Vector Strength')
# ax.set_yticklabels([])
# add a textbox just to the left of the legend and near the top, saying "Noise case:"
if fr=='0.2k':
    ax.legend(borderaxespad=0, fontsize=20)
    ax.text(0.24, 0.97, 'Noise case:', transform=ax.transAxes, fontsize=20, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'), zorder=10)
elif fr=='0.6k':
    # set legend to be a little below the top
    leg=ax.legend(borderaxespad=0, fontsize=20, loc='upper center', bbox_to_anchor=(0.205, 0.9))
    leg.set_zorder(11)
    ax.text(0.02, 0.9, 'Noise case:', transform=ax.transAxes, fontsize=20, verticalalignment='bottom', bbox=dict(facecolor='white', alpha=1, edgecolor='none'), zorder=10)
elif fr=='1.0k':
    leg=ax.legend(borderaxespad=0, fontsize=20, loc='upper center', bbox_to_anchor=(0.22, 0.9))
    leg.set_zorder(11)
    ax.text(0.02, 0.9, 'Noise case:', transform=ax.transAxes, fontsize=20, verticalalignment='bottom', bbox=dict(facecolor='white', alpha=1, edgecolor='none'), zorder=10)
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vs_trend_full_h_LT_'+str(spl)+'dB.png')
##








# plot the trends for vphase full, healthy, with shaded error bars
fig, ax = plt.subplots(figsize=(6,5.5))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.21 , top=0.97)

ax.plot(freq_equally_space,vphase_mean_full_h_silence,label='No noise',color='black')
ax.fill_between(freq_equally_space,vphase_mean_full_h_silence-vphase_std_full_h_silence,vphase_mean_full_h_silence+vphase_std_full_h_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vphase_mean_full_h_white,label='White noise',color='gray')
ax.fill_between(freq_equally_space,vphase_mean_full_h_white-vphase_std_full_h_white,vphase_mean_full_h_white+vphase_std_full_h_white,alpha=0.2,facecolor='gray')
ax.plot(freq_equally_space,vphase_mean_full_h_main,label='Noise ctr:'+cases_arr[2] +'Hz',color='red')
ax.fill_between(freq_equally_space,vphase_mean_full_h_main-vphase_std_full_h_main,vphase_mean_full_h_main+vphase_std_full_h_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,vphase_mean_full_h_low,label='Noise ctr:'+cases_arr[3] +'Hz',color='blue')
ax.fill_between(freq_equally_space,vphase_mean_full_h_low-vphase_std_full_h_low,vphase_mean_full_h_low+vphase_std_full_h_low,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,vphase_mean_full_h_high,label='Noise ctr:'+cases_arr[4] +'Hz',color='green')
ax.fill_between(freq_equally_space,vphase_mean_full_h_high-vphase_std_full_h_high,vphase_mean_full_h_high+vphase_std_full_h_high,alpha=0.2,facecolor='green')

# set ylims
# ax.set_ylim([0,maxp_full+5])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('')  # ax.set_ylabel('Spike Phase wrt. Tone (degrees)') 
ax.set_yticklabels([])
ax.legend(borderaxespad=0)
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vphase_trend_full_h_'+str(spl)+'dB.png')


# plot the trends for vjittercycle full, healthy, with shaded error bars
fig, ax = plt.subplots(figsize=(6,5.5))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.21 , top=0.97)

ax.plot(freq_equally_space,vjittercycle_mean_full_h_silence,label='No noise',color='black')
ax.fill_between(freq_equally_space,vjittercycle_mean_full_h_silence-vjittercycle_std_full_h_silence,vjittercycle_mean_full_h_silence+vjittercycle_std_full_h_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vjittercycle_mean_full_h_white,label='White noise',color='gray')
ax.fill_between(freq_equally_space,vjittercycle_mean_full_h_white-vjittercycle_std_full_h_white,vjittercycle_mean_full_h_white+vjittercycle_std_full_h_white,alpha=0.2,facecolor='gray')
ax.plot(freq_equally_space,vjittercycle_mean_full_h_main,label='Noise ctr:'+cases_arr[2] +'Hz',color='red')
ax.fill_between(freq_equally_space,vjittercycle_mean_full_h_main-vjittercycle_std_full_h_main,vjittercycle_mean_full_h_main+vjittercycle_std_full_h_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,vjittercycle_mean_full_h_low,label='Noise ctr:'+cases_arr[3] +'Hz',color='blue')
ax.fill_between(freq_equally_space,vjittercycle_mean_full_h_low-vjittercycle_std_full_h_low,vjittercycle_mean_full_h_low+vjittercycle_std_full_h_low,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,vjittercycle_mean_full_h_high,label='Noise ctr:'+cases_arr[4] +'Hz',color='green')
ax.fill_between(freq_equally_space,vjittercycle_mean_full_h_high-vjittercycle_std_full_h_high,vjittercycle_mean_full_h_high+vjittercycle_std_full_h_high,alpha=0.2,facecolor='green')

# set ylims
# ax.set_ylim([0,maxjc_full+0.1])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('')  # ax.set_ylabel('Jitter across Cycles (degrees)')
ax.set_yticklabels([])
ax.legend(borderaxespad=0)
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vjittercycle_trend_full_h_'+str(spl)+'dB.png')


# plot the trends for vjitterfiber full, healthy, with shaded error bars
fig, ax = plt.subplots(figsize=(6,5.5))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.21 , top=0.97)

ax.plot(freq_equally_space,vjitterfiber_mean_full_h_silence,label='No noise',color='black')
ax.fill_between(freq_equally_space,vjitterfiber_mean_full_h_silence-vjitterfiber_std_full_h_silence,vjitterfiber_mean_full_h_silence+vjitterfiber_std_full_h_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vjitterfiber_mean_full_h_white,label='White noise',color='gray')
ax.fill_between(freq_equally_space,vjitterfiber_mean_full_h_white-vjitterfiber_std_full_h_white,vjitterfiber_mean_full_h_white+vjitterfiber_std_full_h_white,alpha=0.2,facecolor='gray')
ax.plot(freq_equally_space,vjitterfiber_mean_full_h_main,label='Noise ctr:'+cases_arr[2] +'Hz',color='red')
ax.fill_between(freq_equally_space,vjitterfiber_mean_full_h_main-vjitterfiber_std_full_h_main,vjitterfiber_mean_full_h_main+vjitterfiber_std_full_h_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,vjitterfiber_mean_full_h_low,label='Noise ctr:'+cases_arr[3] +'Hz',color='blue')
ax.fill_between(freq_equally_space,vjitterfiber_mean_full_h_low-vjitterfiber_std_full_h_low,vjitterfiber_mean_full_h_low+vjitterfiber_std_full_h_low,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,vjitterfiber_mean_full_h_high,label='Noise ctr:'+cases_arr[4] +'Hz',color='green')
ax.fill_between(freq_equally_space,vjitterfiber_mean_full_h_high-vjitterfiber_std_full_h_high,vjitterfiber_mean_full_h_high+vjitterfiber_std_full_h_high,alpha=0.2,facecolor='green')

# set ylims
# ax.set_ylim([0,maxjf_full+0.1])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('')  # ax.set_ylabel('Jitter across Fibers (degrees)')
ax.set_yticklabels([])
ax.legend(borderaxespad=0)
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vjitterfiber_trend_full_h_'+str(spl)+'dB.png')


# plot the trends for len full, healthy, with shaded error bars
fig, ax = plt.subplots(figsize=(6,3))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.35 , top=0.97)

ax.plot(freq_equally_space,len_mean_full_h_silence,label='No noise',color='black', zorder=5, linewidth=2.5)
ax.fill_between(freq_equally_space,len_mean_full_h_silence-len_std_full_h_silence,len_mean_full_h_silence+len_std_full_h_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,len_mean_full_h_white,label='White noise',color='gray')
ax.fill_between(freq_equally_space,len_mean_full_h_white-len_std_full_h_white,len_mean_full_h_white+len_std_full_h_white,alpha=0.2,facecolor='gray')
ax.plot(freq_equally_space,len_mean_full_h_main,label='Noise ctr:'+cases_arr[2] +'Hz',color='red')
ax.fill_between(freq_equally_space,len_mean_full_h_main-len_std_full_h_main,len_mean_full_h_main+len_std_full_h_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,len_mean_full_h_low,label='Noise ctr:'+cases_arr[3] +'Hz',color='blue')
ax.fill_between(freq_equally_space,len_mean_full_h_low-len_std_full_h_low,len_mean_full_h_low+len_std_full_h_low,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,len_mean_full_h_high,label='Noise ctr:'+cases_arr[4] +'Hz',color='green')
ax.fill_between(freq_equally_space,len_mean_full_h_high-len_std_full_h_high,len_mean_full_h_high+len_std_full_h_high,alpha=0.2,facecolor='green')

# set ylims
ax.set_ylim([0,190])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('Firing Rate (Hz)')
# ax.set_yticklabels([])
# ax.legend(borderaxespad=0)
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_FR_trend_full_h_'+str(spl)+'dB.png')



##
# # plot the trends for len full, healthy, with shaded error bars. HT only, then MT, then LT.
fig, ax = plt.subplots(figsize=(6,4.4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.21 , top=0.97)
ax.plot(freq_equally_space,len_mean_full_h_HT_silence,label='No noise',color='black', zorder=5, linewidth=2.5)
ax.fill_between(freq_equally_space,len_mean_full_h_HT_silence-len_std_full_h_HT_silence,len_mean_full_h_HT_silence+len_std_full_h_HT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,len_mean_full_h_HT_white,label='White noise',color='gray')
ax.fill_between(freq_equally_space,len_mean_full_h_HT_white-len_std_full_h_HT_white,len_mean_full_h_HT_white+len_std_full_h_HT_white,alpha=0.2,facecolor='gray')
ax.plot(freq_equally_space,len_mean_full_h_HT_main,label='Noise ctr:'+cases_arr[2] +'Hz',color='red')
ax.fill_between(freq_equally_space,len_mean_full_h_HT_main-len_std_full_h_HT_main,len_mean_full_h_HT_main+len_std_full_h_HT_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,len_mean_full_h_HT_low,label='Noise ctr:'+cases_arr[3] +'Hz',color='blue')
ax.fill_between(freq_equally_space,len_mean_full_h_HT_low-len_std_full_h_HT_low,len_mean_full_h_HT_low+len_std_full_h_HT_low,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,len_mean_full_h_HT_high,label='Noise ctr:'+cases_arr[4] +'Hz',color='green')
ax.fill_between(freq_equally_space,len_mean_full_h_HT_high-len_std_full_h_HT_high,len_mean_full_h_HT_high+len_std_full_h_HT_high,alpha=0.2,facecolor='green')
# set ylims
ax.set_ylim([0,300])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('Firing Rate (Hz)')
# # add a textbox just to the left of the legend and near the top, saying "Noise case:"
# if fr=='0.2k':
#     ax.legend(borderaxespad=0, fontsize=20)
#     ax.text(0.24, 0.97, 'Noise case:', transform=ax.transAxes, fontsize=20, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.5))
# elif fr=='0.6k':
#     # set legend to be a little below the top
#     ax.legend(borderaxespad=0, fontsize=20, loc='upper center', bbox_to_anchor=(0.205, 0.9))
#     ax.text(0.01, 0.9, 'Noise case:', transform=ax.transAxes, fontsize=20, verticalalignment='bottom', bbox=dict(facecolor='white', alpha=1), zorder=10)
# elif fr=='1.0k':
#     ax.legend(borderaxespad=0, fontsize=20, loc='upper center', bbox_to_anchor=(0.22, 0.9))
#     ax.text(0.01, 0.9, 'Noise case:', transform=ax.transAxes, fontsize=20, verticalalignment='bottom', bbox=dict(facecolor='white', alpha=1), zorder=10)
# ax.set_yticklabels([])
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_FR_trend_full_h_HT_'+str(spl)+'dB.png')

fig, ax = plt.subplots(figsize=(6,4.4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.21 , top=0.97)
ax.plot(freq_equally_space,len_mean_full_h_MT_silence,label='No noise',color='black', zorder=5, linewidth=2.5)
ax.fill_between(freq_equally_space,len_mean_full_h_MT_silence-len_std_full_h_MT_silence,len_mean_full_h_MT_silence+len_std_full_h_MT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,len_mean_full_h_MT_white,label='White noise',color='gray')
ax.fill_between(freq_equally_space,len_mean_full_h_MT_white-len_std_full_h_MT_white,len_mean_full_h_MT_white+len_std_full_h_MT_white,alpha=0.2,facecolor='gray')
ax.plot(freq_equally_space,len_mean_full_h_MT_main,label='Noise ctr:'+cases_arr[2] +'Hz',color='red')
ax.fill_between(freq_equally_space,len_mean_full_h_MT_main-len_std_full_h_MT_main,len_mean_full_h_MT_main+len_std_full_h_MT_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,len_mean_full_h_MT_low,label='Noise ctr:'+cases_arr[3] +'Hz',color='blue')
ax.fill_between(freq_equally_space,len_mean_full_h_MT_low-len_std_full_h_MT_low,len_mean_full_h_MT_low+len_std_full_h_MT_low,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,len_mean_full_h_MT_high,label='Noise ctr:'+cases_arr[4] +'Hz',color='green')
ax.fill_between(freq_equally_space,len_mean_full_h_MT_high-len_std_full_h_MT_high,len_mean_full_h_MT_high+len_std_full_h_MT_high,alpha=0.2,facecolor='green')
# set ylims
ax.set_ylim([0,300])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('Firing Rate (Hz)')
# ax.set_yticklabels([])
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_FR_trend_full_h_MT_'+str(spl)+'dB.png')

fig, ax = plt.subplots(figsize=(6,4.4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.21 , top=0.97)
ax.plot(freq_equally_space,len_mean_full_h_LT_silence,label='No noise',color='black', zorder=5, linewidth=2.5)
ax.fill_between(freq_equally_space,len_mean_full_h_LT_silence-len_std_full_h_LT_silence,len_mean_full_h_LT_silence+len_std_full_h_LT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,len_mean_full_h_LT_white,label='White noise',color='gray')
ax.fill_between(freq_equally_space,len_mean_full_h_LT_white-len_std_full_h_LT_white,len_mean_full_h_LT_white+len_std_full_h_LT_white,alpha=0.2,facecolor='gray')
ax.plot(freq_equally_space,len_mean_full_h_LT_main,label='Noise ctr:'+cases_arr[2] +'Hz',color='red')
ax.fill_between(freq_equally_space,len_mean_full_h_LT_main-len_std_full_h_LT_main,len_mean_full_h_LT_main+len_std_full_h_LT_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,len_mean_full_h_LT_low,label='Noise ctr:'+cases_arr[3] +'Hz',color='blue')
ax.fill_between(freq_equally_space,len_mean_full_h_LT_low-len_std_full_h_LT_low,len_mean_full_h_LT_low+len_std_full_h_LT_low,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,len_mean_full_h_LT_high,label='Noise ctr:'+cases_arr[4] +'Hz',color='green')
ax.fill_between(freq_equally_space,len_mean_full_h_LT_high-len_std_full_h_LT_high,len_mean_full_h_LT_high+len_std_full_h_LT_high,alpha=0.2,facecolor='green')
# set ylims
ax.set_ylim([0,300])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('Firing Rate (Hz)')
ax.legend(borderaxespad=0, loc='upper right')
# ax.set_yticklabels([])
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_FR_trend_full_h_LT_'+str(spl)+'dB.png')
##






# plot the trends for vs full, Unhealthy, with shaded error bars
# silence: black, white: gray, main: red, low: blue, high: green
fig, ax = plt.subplots(figsize=(6,5.5))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.21 , top=0.97)
ax.plot(freq_equally_space,vs_mean_full_m_silence,label='No noise',color='black')
ax.fill_between(freq_equally_space,vs_mean_full_m_silence-vs_std_full_m_silence,vs_mean_full_m_silence+vs_std_full_m_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vs_mean_full_m_white,label='White noise',color='gray')
ax.fill_between(freq_equally_space,vs_mean_full_m_white-vs_std_full_m_white,vs_mean_full_m_white+vs_std_full_m_white,alpha=0.2,facecolor='gray')
ax.plot(freq_equally_space,vs_mean_full_m_main,label='Noise ctr:'+cases_arr[2] +'Hz',color='red')
ax.fill_between(freq_equally_space,vs_mean_full_m_main-vs_std_full_m_main,vs_mean_full_m_main+vs_std_full_m_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,vs_mean_full_m_low,label='Noise ctr:'+cases_arr[3] +'Hz',color='blue')
ax.fill_between(freq_equally_space,vs_mean_full_m_low-vs_std_full_m_low,vs_mean_full_m_low+vs_std_full_m_low,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,vs_mean_full_m_high,label='Noise ctr:'+cases_arr[4] +'Hz',color='green')
ax.fill_between(freq_equally_space,vs_mean_full_m_high-vs_std_full_m_high,vs_mean_full_m_high+vs_std_full_m_high,alpha=0.2,facecolor='green')
# set ylims
ax.set_ylim([0,1])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('')  # ax.set_ylabel('Vector Strength')
ax.set_yticklabels([])
ax.legend(borderaxespad=0)
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vs_trend_full_m_'+str(spl)+'dB.png')

# plot the trends for len full, Unhealthy, with shaded error bars
fig, ax = plt.subplots(figsize=(6,3))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.35 , top=0.97)
ax.plot(freq_equally_space,len_mean_full_m_silence,label='No noise',color='black')
ax.fill_between(freq_equally_space,len_mean_full_m_silence-len_std_full_m_silence,len_mean_full_m_silence+len_std_full_m_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,len_mean_full_m_white,label='White noise',color='gray')
ax.fill_between(freq_equally_space,len_mean_full_m_white-len_std_full_m_white,len_mean_full_m_white+len_std_full_m_white,alpha=0.2,facecolor='gray')
ax.plot(freq_equally_space,len_mean_full_m_main,label='Noise ctr:'+cases_arr[2] +'Hz',color='red')
ax.fill_between(freq_equally_space,len_mean_full_m_main-len_std_full_m_main,len_mean_full_m_main+len_std_full_m_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,len_mean_full_m_low,label='Noise ctr:'+cases_arr[3] +'Hz',color='blue')
ax.fill_between(freq_equally_space,len_mean_full_m_low-len_std_full_m_low,len_mean_full_m_low+len_std_full_m_low,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,len_mean_full_m_high,label='Noise ctr:'+cases_arr[4] +'Hz',color='green')
ax.fill_between(freq_equally_space,len_mean_full_m_high-len_std_full_m_high,len_mean_full_m_high+len_std_full_m_high,alpha=0.2,facecolor='green')
# set ylims
ax.set_ylim([0,190])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('')  # ax.set_ylabel('Firing Rate (Hz)')
ax.set_yticklabels([])
# ax.legend(borderaxespad=0)
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_FR_trend_full_m_'+str(spl)+'dB.png')












# plot the trends for vs full, healthy vs myelinopathy, for silence and main, with shaded error bars
# healthy - solid, Unhealthy - dashed. Silence - black, main - red
fig, ax = plt.subplots(figsize=(6,4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.23, top=0.97)

ax.plot(freq_equally_space,vs_mean_full_h_silence,label='No noise, H',color='black')
ax.fill_between(freq_equally_space,vs_mean_full_h_silence-vs_std_full_h_silence,vs_mean_full_h_silence+vs_std_full_h_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vs_mean_full_h_main,label='Centered noise, H',color='red')
ax.fill_between(freq_equally_space,vs_mean_full_h_main-vs_std_full_h_main,vs_mean_full_h_main+vs_std_full_h_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,vs_mean_full_m_silence,label='No noise, MM',color='black',linestyle='--')
ax.fill_between(freq_equally_space,vs_mean_full_m_silence-vs_std_full_m_silence,vs_mean_full_m_silence+vs_std_full_m_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vs_mean_full_m_main,label='Centered noise, MM',color='red',linestyle='--')
ax.fill_between(freq_equally_space,vs_mean_full_m_main-vs_std_full_m_main,vs_mean_full_m_main+vs_std_full_m_main,alpha=0.2,facecolor='red')

# set ylims
ax.set_ylim([0,0.85])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('Vector Strength')
# ax.set_yticklabels([])
if fr=='1.0k':
    ax.legend(borderaxespad=0, loc='upper left')
else:
    ax.legend(borderaxespad=0)
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vs_trend_full_hm_'+str(spl)+'dB.png')

##
# plot the trends for vs full, healthy vs myelinopathy, for silence and main, with shaded error bars. HT only, then MT, then LT. Legends only in HT
fig, ax = plt.subplots(figsize=(6,4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.23, top=0.97)
ax.plot(freq_equally_space,vs_mean_full_h_HT_silence,label='No noise, H',color='black')
ax.fill_between(freq_equally_space,vs_mean_full_h_HT_silence-vs_std_full_h_HT_silence,vs_mean_full_h_HT_silence+vs_std_full_h_HT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vs_mean_full_h_HT_main,label='Centered noise, H',color='red')
ax.fill_between(freq_equally_space,vs_mean_full_h_HT_main-vs_std_full_h_HT_main,vs_mean_full_h_HT_main+vs_std_full_h_HT_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,vs_mean_full_m_HT_silence,label='No noise, MM',color='black',linestyle='--')
ax.fill_between(freq_equally_space,vs_mean_full_m_HT_silence-vs_std_full_m_HT_silence,vs_mean_full_m_HT_silence+vs_std_full_m_HT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vs_mean_full_m_HT_main,label='Centered noise, MM',color='red',linestyle='--')
ax.fill_between(freq_equally_space,vs_mean_full_m_HT_main-vs_std_full_m_HT_main,vs_mean_full_m_HT_main+vs_std_full_m_HT_main,alpha=0.2,facecolor='red')
# set ylims
ax.set_ylim([0,1])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('Vector Strength')
# ax.set_yticklabels([])
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vs_trend_full_hm_HT_'+str(spl)+'dB.png')

fig, ax = plt.subplots(figsize=(6,4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.23, top=0.97)
ax.plot(freq_equally_space,vs_mean_full_h_MT_silence,color='black')
ax.fill_between(freq_equally_space,vs_mean_full_h_MT_silence-vs_std_full_h_MT_silence,vs_mean_full_h_MT_silence+vs_std_full_h_MT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vs_mean_full_h_MT_main,color='red')
ax.fill_between(freq_equally_space,vs_mean_full_h_MT_main-vs_std_full_h_MT_main,vs_mean_full_h_MT_main+vs_std_full_h_MT_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,vs_mean_full_m_MT_silence,color='black',linestyle='--')
ax.fill_between(freq_equally_space,vs_mean_full_m_MT_silence-vs_std_full_m_MT_silence,vs_mean_full_m_MT_silence+vs_std_full_m_MT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vs_mean_full_m_MT_main,color='red',linestyle='--')
ax.fill_between(freq_equally_space,vs_mean_full_m_MT_main-vs_std_full_m_MT_main,vs_mean_full_m_MT_main+vs_std_full_m_MT_main,alpha=0.2,facecolor='red')
# set ylims
ax.set_ylim([0,1])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('Vector Strength')
# ax.set_yticklabels([])
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vs_trend_full_hm_MT_'+str(spl)+'dB.png')

fig, ax = plt.subplots(figsize=(6,4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.23, top=0.97)
ax.plot(freq_equally_space,vs_mean_full_h_LT_silence,color='black',label='No noise, H')
ax.fill_between(freq_equally_space,vs_mean_full_h_LT_silence-vs_std_full_h_LT_silence,vs_mean_full_h_LT_silence+vs_std_full_h_LT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vs_mean_full_h_LT_main,color='red',label='Centered noise, H')
ax.fill_between(freq_equally_space,vs_mean_full_h_LT_main-vs_std_full_h_LT_main,vs_mean_full_h_LT_main+vs_std_full_h_LT_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,vs_mean_full_m_LT_silence,color='black',linestyle='--',label='No noise, MM')
ax.fill_between(freq_equally_space,vs_mean_full_m_LT_silence-vs_std_full_m_LT_silence,vs_mean_full_m_LT_silence+vs_std_full_m_LT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vs_mean_full_m_LT_main,color='red',linestyle='--',label='Centered noise, MM')
ax.fill_between(freq_equally_space,vs_mean_full_m_LT_main-vs_std_full_m_LT_main,vs_mean_full_m_LT_main+vs_std_full_m_LT_main,alpha=0.2,facecolor='red')
# set ylims
ax.set_ylim([0,1])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('Vector Strength')
# ax.set_yticklabels([])
ax.legend(borderaxespad=0, loc='lower right')
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vs_trend_full_hm_LT_'+str(spl)+'dB.png')
##





# plot the trends for vphase full, healthy vs myelinopathy, for silence and main, with shaded error bars
# healthy - solid, Unhealthy - dashed. Silence - black, main - red
fig, ax = plt.subplots(figsize=(6,5.5))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.21 , top=0.97)

ax.plot(freq_equally_space,vphase_mean_full_h_silence,label='No noise, Healthy',color='black')
ax.fill_between(freq_equally_space,vphase_mean_full_h_silence-vphase_std_full_h_silence,vphase_mean_full_h_silence+vphase_std_full_h_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vphase_mean_full_h_main,label='Noise ctr:'+cases_arr[2] +'Hz, Healthy',color='red')
ax.fill_between(freq_equally_space,vphase_mean_full_h_main-vphase_std_full_h_main,vphase_mean_full_h_main+vphase_std_full_h_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,vphase_mean_full_m_silence,label='No noise, Unhealthy',color='black',linestyle='--')
ax.fill_between(freq_equally_space,vphase_mean_full_m_silence-vphase_std_full_m_silence,vphase_mean_full_m_silence+vphase_std_full_m_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vphase_mean_full_m_main,label='Noise ctr:'+cases_arr[2] +'Hz, Unhealthy',color='red',linestyle='--')
ax.fill_between(freq_equally_space,vphase_mean_full_m_main-vphase_std_full_m_main,vphase_mean_full_m_main+vphase_std_full_m_main,alpha=0.2,facecolor='red')

# set ylims
# ax.set_ylim([0,maxp_full+5])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('')  # ax.set_ylabel('Spike Phase wrt. Tone (degrees)')
ax.set_yticklabels([])
ax.legend(borderaxespad=0)
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vphase_trend_full_hm_'+str(spl)+'dB.png')


# plot the trends for vjittercycle full, healthy vs myelinopathy, for silence and main, with shaded error bars
# healthy - solid, Unhealthy - dashed. Silence - black, main - red
fig, ax = plt.subplots(figsize=(6,4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.24 , top=0.97)

ax.plot(freq_equally_space,vjittercycle_mean_full_h_silence,label='No noise, Healthy',color='black')
ax.fill_between(freq_equally_space,vjittercycle_mean_full_h_silence-vjittercycle_std_full_h_silence,vjittercycle_mean_full_h_silence+vjittercycle_std_full_h_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vjittercycle_mean_full_h_main,label='Noise ctr:'+cases_arr[2] +'Hz, Healthy',color='red')
ax.fill_between(freq_equally_space,vjittercycle_mean_full_h_main-vjittercycle_std_full_h_main,vjittercycle_mean_full_h_main+vjittercycle_std_full_h_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,vjittercycle_mean_full_m_silence,label='No noise, Unhealthy',color='black',linestyle='--')
ax.fill_between(freq_equally_space,vjittercycle_mean_full_m_silence-vjittercycle_std_full_m_silence,vjittercycle_mean_full_m_silence+vjittercycle_std_full_m_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vjittercycle_mean_full_m_main,label='Noise ctr:'+cases_arr[2] +'Hz, Unhealthy',color='red',linestyle='--')
ax.fill_between(freq_equally_space,vjittercycle_mean_full_m_main-vjittercycle_std_full_m_main,vjittercycle_mean_full_m_main+vjittercycle_std_full_m_main,alpha=0.2,facecolor='red')

# set ylims
ax.set_ylim([15,55])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel(r'Jitter across Cycles ($^\circ$)')
# ax.set_yticklabels([])
# ax.legend(borderaxespad=0)
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vjittercycle_trend_full_hm_'+str(spl)+'dB.png')


# plot the trends for vjitterfiber full, healthy vs myelinopathy, for silence and main, with shaded error bars
fig, ax = plt.subplots(figsize=(6,4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.24 , top=0.97)
ax.plot(freq_equally_space,vjitterfiber_mean_full_h_silence,label='No noise, Healthy',color='black')
ax.fill_between(freq_equally_space,vjitterfiber_mean_full_h_silence-vjitterfiber_std_full_h_silence,vjitterfiber_mean_full_h_silence+vjitterfiber_std_full_h_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vjitterfiber_mean_full_h_main,label='Noise ctr:'+cases_arr[2] +'Hz, Healthy',color='red')
ax.fill_between(freq_equally_space,vjitterfiber_mean_full_h_main-vjitterfiber_std_full_h_main,vjitterfiber_mean_full_h_main+vjitterfiber_std_full_h_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,vjitterfiber_mean_full_m_silence,label='No noise, Unhealthy',color='black',linestyle='--')
ax.fill_between(freq_equally_space,vjitterfiber_mean_full_m_silence-vjitterfiber_std_full_m_silence,vjitterfiber_mean_full_m_silence+vjitterfiber_std_full_m_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,vjitterfiber_mean_full_m_main,label='Noise ctr:'+cases_arr[2] +'Hz, Unhealthy',color='red',linestyle='--')
ax.fill_between(freq_equally_space,vjitterfiber_mean_full_m_main-vjitterfiber_std_full_m_main,vjitterfiber_mean_full_m_main+vjitterfiber_std_full_m_main,alpha=0.2,facecolor='red')

# set ylims
ax.set_ylim([9,130])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel(r'Jitter across Fibers ($^\circ$)')
# ax.set_yticklabels([])
# ax.legend(borderaxespad=0)
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vjitterfiber_trend_full_hm_'+str(spl)+'dB.png')




##
# plot trends for FR, healthy vs myelinopathy, for silence and main, with shaded error bars. HT only, then MT, then LT. Legends only in LT.
fig, ax = plt.subplots(figsize=(6,4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.23 , top=0.97)
ax.plot(freq_equally_space,len_mean_full_h_HT_silence,label='No noise, H',color='black')
ax.fill_between(freq_equally_space,len_mean_full_h_HT_silence-len_std_full_h_HT_silence,len_mean_full_h_HT_silence+len_std_full_h_HT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,len_mean_full_h_HT_main,label='Centered noise, H',color='red')
ax.fill_between(freq_equally_space,len_mean_full_h_HT_main-len_std_full_h_HT_main,len_mean_full_h_HT_main+len_std_full_h_HT_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,len_mean_full_m_HT_silence,label='No noise, MM',color='black',linestyle='--')
ax.fill_between(freq_equally_space,len_mean_full_m_HT_silence-len_std_full_m_HT_silence,len_mean_full_m_HT_silence+len_std_full_m_HT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,len_mean_full_m_HT_main,label='Centered noise, MM',color='red',linestyle='--')
ax.fill_between(freq_equally_space,len_mean_full_m_HT_main-len_std_full_m_HT_main,len_mean_full_m_HT_main+len_std_full_m_HT_main,alpha=0.2,facecolor='red')
# set ylims
ax.set_ylim([0,300])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('Firing Rate (Hz)')
# ax.set_yticklabels([])
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_FR_trend_full_hm_HT_'+str(spl)+'dB.png')  

fig, ax = plt.subplots(figsize=(6,4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.23 , top=0.97)
ax.plot(freq_equally_space,len_mean_full_h_MT_silence,label='No noise, H',color='black')
ax.fill_between(freq_equally_space,len_mean_full_h_MT_silence-len_std_full_h_MT_silence,len_mean_full_h_MT_silence+len_std_full_h_MT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,len_mean_full_h_MT_main,label='Centered noise, H',color='red')
ax.fill_between(freq_equally_space,len_mean_full_h_MT_main-len_std_full_h_MT_main,len_mean_full_h_MT_main+len_std_full_h_MT_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,len_mean_full_m_MT_silence,label='No noise, MM',color='black',linestyle='--')
ax.fill_between(freq_equally_space,len_mean_full_m_MT_silence-len_std_full_m_MT_silence,len_mean_full_m_MT_silence+len_std_full_m_MT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,len_mean_full_m_MT_main,label='Centered noise, MM',color='red',linestyle='--')
ax.fill_between(freq_equally_space,len_mean_full_m_MT_main-len_std_full_m_MT_main,len_mean_full_m_MT_main+len_std_full_m_MT_main,alpha=0.2,facecolor='red')
# set ylims
ax.set_ylim([0,300])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('Firing Rate (Hz)')
# ax.set_yticklabels([])
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_FR_trend_full_hm_MT_'+str(spl)+'dB.png')

fig, ax = plt.subplots(figsize=(6,4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.23 , top=0.97)
ax.plot(freq_equally_space,len_mean_full_h_LT_silence,label='No noise, H',color='black')
ax.fill_between(freq_equally_space,len_mean_full_h_LT_silence-len_std_full_h_LT_silence,len_mean_full_h_LT_silence+len_std_full_h_LT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,len_mean_full_h_LT_main,label='Centered noise, H',color='red')
ax.fill_between(freq_equally_space,len_mean_full_h_LT_main-len_std_full_h_LT_main,len_mean_full_h_LT_main+len_std_full_h_LT_main,alpha=0.2,facecolor='red')
ax.plot(freq_equally_space,len_mean_full_m_LT_silence,label='No noise, MM',color='black',linestyle='--')
ax.fill_between(freq_equally_space,len_mean_full_m_LT_silence-len_std_full_m_LT_silence,len_mean_full_m_LT_silence+len_std_full_m_LT_silence,alpha=0.2,facecolor='black')
ax.plot(freq_equally_space,len_mean_full_m_LT_main,label='Centered noise, MM',color='red',linestyle='--')
ax.fill_between(freq_equally_space,len_mean_full_m_LT_main-len_std_full_m_LT_main,len_mean_full_m_LT_main+len_std_full_m_LT_main,alpha=0.2,facecolor='red')
# set ylims
ax.set_ylim([0,300])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('Firing Rate (Hz)')
ax.legend(borderaxespad=0, loc='lower left')
# ax.set_yticklabels([])
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_FR_trend_full_hm_LT_'+str(spl)+'dB.png')
##













# compare VS across l6,l8,l10,l12, for silence only in single plot
fig, ax = plt.subplots(figsize=(6,4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.21 , top=0.97)

ax.plot(freq_equally_space,vs_mean_full_m_l6_silence,label=r'$L_u=6\mu m$',color='blue')
ax.fill_between(freq_equally_space,vs_mean_full_m_l6_silence-vs_std_full_m_l6_silence,vs_mean_full_m_l6_silence+vs_std_full_m_l6_silence,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,vs_mean_full_m_l8_silence,label=r'$L_u=8\mu m$',color='green')
ax.fill_between(freq_equally_space,vs_mean_full_m_l8_silence-vs_std_full_m_l8_silence,vs_mean_full_m_l8_silence+vs_std_full_m_l8_silence,alpha=0.2,facecolor='green')
ax.plot(freq_equally_space,vs_mean_full_m_l10_silence,label=r'$L_u=10\mu m$',color='orange')
ax.fill_between(freq_equally_space,vs_mean_full_m_l10_silence-vs_std_full_m_l10_silence,vs_mean_full_m_l10_silence+vs_std_full_m_l10_silence,alpha=0.2,facecolor='orange')
ax.plot(freq_equally_space,vs_mean_full_m_l12_silence,label=r'$L_u=12\mu m$',color='red')
ax.fill_between(freq_equally_space,vs_mean_full_m_l12_silence-vs_std_full_m_l12_silence,vs_mean_full_m_l12_silence+vs_std_full_m_l12_silence,alpha=0.2,facecolor='red')

# set ylims
ax.set_ylim([0,1])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('')  # ax.set_ylabel('Vector Strength')
ax.set_yticklabels([])
ax.legend(borderaxespad=0)
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vs_trend_full_m_l6_l8_l10_l12_silence_'+str(spl)+'dB.png')


# compare VS across l6,l8,l10,l12, for main only in single plot
fig, ax = plt.subplots(figsize=(6,4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.21 , top=0.97)

ax.plot(freq_equally_space,vs_mean_full_m_l6_main,label=r'$L_u=6\mu m$',color='blue')
ax.fill_between(freq_equally_space,vs_mean_full_m_l6_main-vs_std_full_m_l6_main,vs_mean_full_m_l6_main+vs_std_full_m_l6_main,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,vs_mean_full_m_l8_main,label=r'$L_u=8\mu m$',color='green')
ax.fill_between(freq_equally_space,vs_mean_full_m_l8_main-vs_std_full_m_l8_main,vs_mean_full_m_l8_main+vs_std_full_m_l8_main,alpha=0.2,facecolor='green')
ax.plot(freq_equally_space,vs_mean_full_m_l10_main,label=r'$L_u=10\mu m$',color='orange')
ax.fill_between(freq_equally_space,vs_mean_full_m_l10_main-vs_std_full_m_l10_main,vs_mean_full_m_l10_main+vs_std_full_m_l10_main,alpha=0.2,facecolor='orange')
ax.plot(freq_equally_space,vs_mean_full_m_l12_main,label=r'$L_u=12\mu m$',color='red')
ax.fill_between(freq_equally_space,vs_mean_full_m_l12_main-vs_std_full_m_l12_main,vs_mean_full_m_l12_main+vs_std_full_m_l12_main,alpha=0.2,facecolor='red')

# set ylims
ax.set_ylim([0,1])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('')  # ax.set_ylabel('Vector Strength')
ax.set_yticklabels([])
ax.legend(borderaxespad=0)
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vs_trend_full_m_l6_l8_l10_l12_main_'+str(spl)+'dB.png')


# compare vphase for l6,l8,l10,l12, for silence only in single plot
fig, ax = plt.subplots(figsize=(6,4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.21 , top=0.97)

ax.plot(freq_equally_space,vphase_mean_full_m_l6_silence,label=r'$L_u=6\mu m$',color='blue')
ax.fill_between(freq_equally_space,vphase_mean_full_m_l6_silence-vphase_std_full_m_l6_silence,vphase_mean_full_m_l6_silence+vphase_std_full_m_l6_silence,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,vphase_mean_full_m_l8_silence,label=r'$L_u=8\mu m$',color='green')
ax.fill_between(freq_equally_space,vphase_mean_full_m_l8_silence-vphase_std_full_m_l8_silence,vphase_mean_full_m_l8_silence+vphase_std_full_m_l8_silence,alpha=0.2,facecolor='green')
ax.plot(freq_equally_space,vphase_mean_full_m_l10_silence,label=r'$L_u=10\mu m$',color='orange')
ax.fill_between(freq_equally_space,vphase_mean_full_m_l10_silence-vphase_std_full_m_l10_silence,vphase_mean_full_m_l10_silence+vphase_std_full_m_l10_silence,alpha=0.2,facecolor='orange')
ax.plot(freq_equally_space,vphase_mean_full_m_l12_silence,label=r'$L_u=12\mu m$',color='red')
ax.fill_between(freq_equally_space,vphase_mean_full_m_l12_silence-vphase_std_full_m_l12_silence,vphase_mean_full_m_l12_silence+vphase_std_full_m_l12_silence,alpha=0.2,facecolor='red')

# set ylims
ax.set_ylim([60,300])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel(r'Spike Phase wrt. Tone ($^\circ$)')
ax.set_yticklabels([])
ax.legend(borderaxespad=0)
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vphase_trend_full_m_l6_l8_l10_l12_silence_'+str(spl)+'dB.png')


# compare vphase for l6,l8,l10,l12, for main only in single plot
fig, ax = plt.subplots(figsize=(6,4))
plt.subplots_adjust(left=0.15, right=0.96, bottom=0.21 , top=0.97)

ax.plot(freq_equally_space,vphase_mean_full_m_l6_main,label=r'$L_u=6\mu m$',color='blue')
ax.fill_between(freq_equally_space,vphase_mean_full_m_l6_main-vphase_std_full_m_l6_main,vphase_mean_full_m_l6_main+vphase_std_full_m_l6_main,alpha=0.2,facecolor='blue')
ax.plot(freq_equally_space,vphase_mean_full_m_l8_main,label=r'$L_u=8\mu m$',color='green')
ax.fill_between(freq_equally_space,vphase_mean_full_m_l8_main-vphase_std_full_m_l8_main,vphase_mean_full_m_l8_main+vphase_std_full_m_l8_main,alpha=0.2,facecolor='green')
ax.plot(freq_equally_space,vphase_mean_full_m_l10_main,label=r'$L_u=10\mu m$',color='orange')
ax.fill_between(freq_equally_space,vphase_mean_full_m_l10_main-vphase_std_full_m_l10_main,vphase_mean_full_m_l10_main+vphase_std_full_m_l10_main,alpha=0.2,facecolor='orange')
ax.plot(freq_equally_space,vphase_mean_full_m_l12_main,label=r'$L_u=12\mu m$',color='red')
ax.fill_between(freq_equally_space,vphase_mean_full_m_l12_main-vphase_std_full_m_l12_main,vphase_mean_full_m_l12_main+vphase_std_full_m_l12_main,alpha=0.2,facecolor='red')

# set ylims
ax.set_ylim([60,300])
ax.set_xlim([0,100])
# set xtick labels to BF frequencies and rotate by 45 degrees
ax.set_xticks(freq_equally_space_skips,minor=False)
ax.set_xticklabels(F[freq_equally_space_skips],rotation=45)
# add a vertical gray line at BF_index
ax.axvline(x=freq_equally_space[BF_index], color='gray', linestyle='-', linewidth=1.5)
ax.set_xlabel('Best Frequency (Hz)')
ax.set_ylabel('') # ax.set_ylabel(r'Spike Phase wrt. Tone ($^\circ$)')
ax.set_yticklabels([])
ax.legend(borderaxespad=0)
# save fig
fig.savefig(currentPath+'/'+fr+'/VSanalysis_plots/fin_vphase_trend_full_m_l6_l8_l10_l12_main_'+str(spl)+'dB.png')


















