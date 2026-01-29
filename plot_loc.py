# Horizontal lcoalization plots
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
from scipy.stats import sem
from scipy.stats import linregress
import matplotlib.font_manager

plt.rcParams.update({'font.size': 18})
plt.rcParams['legend.handlelength'] = 1.3 
plt.rcParams['lines.linewidth'] = 3.0 
plt.rcParams['legend.handletextpad'] = 0.2
plt.rcParams['legend.labelspacing'] = 0.1
plt.rcParams['axes.labelpad'] = 1         # Reduce space between axis label and axis
plt.rcParams['xtick.major.pad'] = 1       # Reduce space between x-tick labels and axis
plt.rcParams['ytick.major.pad'] = 1  



# function for fitting a line and finding x-intercept, as well as peak-to-peak amplitude
def find_xintercept_pk2pk(y):
    x = np.array([-0.35, -0.3, -0.25, -0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35])  # ITD values in ms
    x_cont=np.linspace(-0.35,0.35,1000)
    slope, intercept = linregress(x, y)[:2]  # Get regression parameters
    y_fit = slope * x_cont + intercept  # Calculate fitted y values
    # x intercept, where y_fit crosses 0, that is the value before and after the zero crossing should have opposite signs
    x_intercept = np.nan  # Initialize x_intercept as NaN
    if slope<0:
        for ind in range(len(y_fit)-1):
            if y_fit[ind]*y_fit[ind+1]<=0:
                x_intercept = (x_cont[ind] + x_cont[ind+1]) / 2
        
    # peak to peak amplitude of linear fit as first value - last value
    peak_to_peak=y_fit[0]-y_fit[-1]

    return x_intercept, peak_to_peak


fr=sys.argv[1] if len(sys.argv) > 1 else None
freq=int(float(fr[:-1])*1000)
print('freq: ', freq)

if fr=='0.2k':
    spl=72 #sound pressure level in dB
    cases_arr=np.array(['silence','silenceUp','white','200','300','400'])
elif fr=='0.6k':
    spl=66
    cases_arr=np.array(['silence','silenceUp','white','600','400','800'])
elif fr=='1.0k':
    spl=66
    # cases_arr=np.array(['silence','silenceUp','white','1000','800','1200'])
    cases_arr=np.array(['silence','1000'])


cases_colors=np.array(['black','gray','red','blue','green'])    

path = os.getcwd()  # get the current directory

length_Lu_min=6.0
length_Lh_min=1.0
length_Lh_max=1.0
length_Lu_max_arr=np.array([6.0,12.0,14.0])
length_Lu_max_labels=np.array(['Healthy','Mild M','Severe M'])  
length_Lu_max_labels_short=np.array(['H','MM','SM'])

ITD_arr=np.array(['-0.00035', '-0.0003', '-0.00025', '-0.0002', '-0.00015', '-0.0001', '-5e-05', '0', '5e-05', '0.0001', '0.00015', '0.0002', '0.00025', '0.0003', '0.00035']) # array in seconds, length 15
ITD_msec=np.array([-0.35, -0.3, -0.25, -0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35]) # ITD array in ms, length 15
ITD_labels=np.array(['','-0.3','','-0.2','','-0.1','','0','','0.1','','0.2','','0.3','']) # ITD plot labels in ms, length 15

trials_tot=10


###########################################################################################################
# load all MSO arrays for all ITDs to minimize read time in loop 

allspikes_left_dict={}
allspikes_right_dict={}
for length_Lu_max in length_Lu_max_arr:
    for casehere in cases_arr:
        for trial_no in range(trials_tot):
            for ITD in ITD_arr:
                itd_index=np.where(ITD_arr==ITD)[0][0]
                print('loading length_Lu_max: ',length_Lu_max, 'casehere: ', casehere, 'trial_no: ', trial_no, 'ITD: ', ITD)
                # load data 
                allspikes_left=np.load(path+'/'+fr+'/newerMSOspikes/spikes200_locMSOleft_'+fr+'_Lumax'+str(length_Lu_max)+'_'+casehere+'_'+str(trial_no)+'_ITD_'+ITD+'_'+str(spl)+'dB.npy', allow_pickle=True, encoding='bytes')
                allspikes_left=np.array([np.array(i) for i in allspikes_left])
                allspikes_right=np.load(path+'/'+fr+'/newerMSOspikes/nspikes200_locMSOright_'+fr+'_Lumax'+str(length_Lu_max)+'_'+casehere+'_'+str(trial_no)+'_ITD_'+ITD+'_'+str(spl)+'dB.npy', allow_pickle=True, encoding='bytes')
                allspikes_right=np.array([np.array(i) for i in allspikes_right])
                allspikes_left_dict[(length_Lu_max, casehere, trial_no, ITD)]=allspikes_left
                allspikes_right_dict[(length_Lu_max, casehere, trial_no, ITD)]=allspikes_right

print('\n\n ### ALL DATA LOADED ### \n\n')

###########################################################################################################

# here we will plot histograms of peak-to-peak amplitude in difference arrays, as well as histograms for zero crossings. First for individual trials. Then take mean across trials. 
# choose a window length. Slide a window across the temporal extend of spikes. For spikes within the window at a given position, calculate the peak-to-peak amplitude and zero crossing. 

window_length=20 # scanning window length in ms

dur_tot=110
# time_scan=np.arange(50,dur_tot+0.25-window_length-10,0.25)
# print('time_scan: ',time_scan)                      

for length_Lu_max in length_Lu_max_arr:
    # if length_Lu_max==6.0:
    #     thresh=1
    # elif length_Lu_max==12.0:
    #     thresh=0.5
    # elif length_Lu_max==14.0:
    #     thresh=0.5

    for casehere in cases_arr:

        peaktopeak_scan=[]
        zero_crossings_scan=[]
        deltaR_scan=[]

        deltaR_dur=[]
        spikerate_left_dur=[]
        spikerate_right_dur=[]

        time_scan=np.arange(60,dur_tot+0.25-window_length,0.25)
        
        for trial_no in range(trials_tot):
            print('length_Lu_max: ',length_Lu_max, 'casehere: ', casehere, 'trial_no: ', trial_no)

            
            # window scans
            peaktopeak_scan_temp=[]
            zero_crossings_scan_temp=[]

            for timehere in time_scan:

                spikerate_left= [0 for _ in range(len(ITD_arr))]
                spikerate_right= [0 for _ in range(len(ITD_arr))]

                for ITD in ITD_arr:
                    itd_index=np.where(ITD_arr==ITD)[0][0]

                    # load data 
                    allspikes_left=allspikes_left_dict[(length_Lu_max, casehere, trial_no, ITD)]
                    allspikes_right=allspikes_right_dict[(length_Lu_max, casehere, trial_no, ITD)]

                    # save only spikes in current window
                    for i in range(len(allspikes_left)):
                        spikerate_left[itd_index]+=len([j for j in allspikes_left[i] if j > timehere and j < timehere+window_length])
                        spikerate_right[itd_index]+=len([j for j in allspikes_right[i] if j > timehere and j < timehere+window_length])

                
                # normalize by number of neurons and window length to get rate in spikes/s
                spikerate_left=np.array(spikerate_left)*1000/(window_length*len(allspikes_left))
                spikerate_right=np.array(spikerate_right)*1000/(window_length*len(allspikes_right))
                # record delta rate
                spikerate_diff=spikerate_left-spikerate_right

                deltaR_scan.append(spikerate_diff)

                # normalized delta rate
                spikerate_diff_norm=2*spikerate_diff/(spikerate_left+spikerate_right)

                # record zero crossing and peak-to-peak amplitude
                zero_crossing_here, peak_to_peak_here=find_xintercept_pk2pk(spikerate_diff)
                zero_crossing_norm, peak_to_peak_norm=find_xintercept_pk2pk(spikerate_diff_norm)

                peaktopeak_scan_temp.append(peak_to_peak_here)
                # if np.max(spikerate_left)>thresh and np.max(spikerate_right)>thresh: # only record zero crossing if both rates exceed a threshold
                # if not np.isnan(zero_crossing_here):
                #     zero_crossings_scan_temp.append(zero_crossing_here)
                if not np.isnan(zero_crossing_norm):
                    zero_crossings_scan_temp.append(zero_crossing_norm)

            # append to the list of all trials
            peaktopeak_scan.append(peaktopeak_scan_temp)
            zero_crossings_scan.append(zero_crossings_scan_temp)





            # now for the entire duration of 50 to 110, record mean and std of delta rate across trials. Save mean and std for plotting later as a function of ITD. Also save the trends for left and right spikerates separately.
            spikerate_left_dur= [0 for _ in range(len(ITD_arr))]
            spikerate_right_dur= [0 for _ in range(len(ITD_arr))]

            for ITD in ITD_arr:
                itd_index=np.where(ITD_arr==ITD)[0][0]

                # load data 
                allspikes_left=allspikes_left_dict[(length_Lu_max, casehere, trial_no, ITD)]
                allspikes_right=allspikes_right_dict[(length_Lu_max, casehere, trial_no, ITD)]

                # save only spikes in current window
                for i in range(len(allspikes_left)):
                    spikerate_left_dur[itd_index]+=len([j for j in allspikes_left[i] if j > 50 and j < dur_tot])
                    spikerate_right_dur[itd_index]+=len([j for j in allspikes_right[i] if j > 50 and j < dur_tot])

            # normalize by number of neurons and window length to get rate in spikes/s
            spikerate_left_dur=np.array(spikerate_left_dur)*1000/((dur_tot-50)*len(allspikes_left))
            spikerate_right_dur=np.array(spikerate_right_dur)*1000/((dur_tot-50)*len(allspikes_right))
            # record delta rate
            spikerate_diff_dur=spikerate_left_dur-spikerate_right_dur

            # append delta rate for this trial
            deltaR_dur.append(spikerate_diff_dur)
            spikerate_left_dur.append(spikerate_left_dur)
            spikerate_right_dur.append(spikerate_right_dur)





        # save the arrays for corresponding length_Lu_max, casehere, and all trials
        peaktopeak_scan=np.array([np.array(i) for i in peaktopeak_scan])
        zero_crossings_scan=np.array([np.array(i) for i in zero_crossings_scan])
        deltaR_scan=np.array([np.array(i) for i in deltaR_scan])

        peaktopeak_scan=np.concatenate(peaktopeak_scan)
        zero_crossings_scan=np.concatenate(zero_crossings_scan)

        deltaR_scan_mean=np.mean(deltaR_scan, axis=0)
        deltaR_scan_std=sem(deltaR_scan, axis=0)

        np.save(path+'/'+fr+'/newerMSOarrs/npeaktopeak_scan_'+fr+'_'+casehere+'_Lumax'+str(length_Lu_max)+'_'+str(spl)+'dB.npy', peaktopeak_scan)
        # np.save(path+'/'+fr+'/newerMSOarrs/norm_zero_crossings_scan_'+fr+'_'+casehere+'_Lumax'+str(length_Lu_max)+'_'+str(spl)+'dB.npy', zero_crossings_scan)
        # np.save(path+'/'+fr+'/newerMSOarrs/deltaR_scan_mean_'+fr+'_'+casehere+'_Lumax'+str(length_Lu_max)+'_'+str(spl)+'dB.npy', deltaR_scan_mean)
        # np.save(path+'/'+fr+'/newerMSOarrs/deltaRsem_scan_std_'+fr+'_'+casehere+'_Lumax'+str(length_Lu_max)+'_'+str(spl)+'dB.npy', deltaR_scan_std)


        # # save mean and std of deltaR_dur
        # deltaR_dur=np.array([np.array(i) for i in deltaR_dur])
        # deltaR_dur_mean=np.mean(deltaR_dur, axis=0)
        # deltaR_dur_std=sem(deltaR_dur, axis=0)

        # np.save(path+'/'+fr+'/newerMSOarrs/deltaR_dur_mean_'+fr+'_'+casehere+'_Lumax'+str(length_Lu_max)+'_'+str(spl)+'dB.npy', deltaR_dur_mean)
        # np.save(path+'/'+fr+'/newerMSOarrs/deltaRsem_dur_std_'+fr+'_'+casehere+'_Lumax'+str(length_Lu_max)+'_'+str(spl)+'dB.npy', deltaR_dur_std)

        spikerate_left_dur=np.array([np.array(i) for i in spikerate_left_dur])
        spikerate_right_dur=np.array([np.array(i) for i in spikerate_right_dur])
        spikerate_left_dur_mean=np.mean(spikerate_left_dur, axis=0)
        


print('\n\n ### ALL DATA PROCESSED AND SAVED ### \n\n')







#########################################################################################################################
##### MAKE PLOTS #####


# # First plot deltaR as a function of ITD for length_Lu_max = 6.0, 12.0, and 14.0, for only silence and main (str(freq)) cases. Separate plots for each case.
# # load
# deltaR_dur_mean_dict={}
# deltaR_dur_std_dict={}
# for length_Lu_max in length_Lu_max_arr:
#     for casehere in ['silence','silenceUp', str(freq)]:
#         # load data
#         deltaR_dur_mean=np.load(path+'/'+fr+'/newerMSOarrs/deltaR_dur_mean_'+fr+'_'+casehere+'_Lumax'+str(length_Lu_max)+'_'+str(spl)+'dB.npy', allow_pickle=True, encoding='bytes')
#         deltaR_dur_std=np.load(path+'/'+fr+'/newerMSOarrs/deltaRsem_dur_std_'+fr+'_'+casehere+'_Lumax'+str(length_Lu_max)+'_'+str(spl)+'dB.npy', allow_pickle=True, encoding='bytes')
#         deltaR_dur_mean_dict[(length_Lu_max, casehere)]=deltaR_dur_mean
#         deltaR_dur_std_dict[(length_Lu_max, casehere)]=deltaR_dur_std

# # plot
# for casehere in ['silence','silenceUp', str(freq)]:
#     plt.clf()
#     fig, ax = plt.subplots(figsize=(6.5, 4))
#     plt.subplots_adjust(left=0.2, right=0.99, bottom=0.2 , top=0.9)

#     ax.plot(ITD_msec, deltaR_dur_mean_dict[(6.0, casehere)], color='black', label='Healthy')
#     ax.fill_between(ITD_msec, deltaR_dur_mean_dict[(6.0, casehere)]-deltaR_dur_std_dict[(6.0, casehere)], deltaR_dur_mean_dict[(6.0, casehere)]+deltaR_dur_std_dict[(6.0, casehere)], color='black', alpha=0.2)
#     ax.plot(ITD_msec, deltaR_dur_mean_dict[(12.0, casehere)], color='gray', label='Mild M')
#     ax.fill_between(ITD_msec, deltaR_dur_mean_dict[(12.0, casehere)]-deltaR_dur_std_dict[(12.0, casehere)], deltaR_dur_mean_dict[(12.0, casehere)]+deltaR_dur_std_dict[(12.0, casehere)], color='gray', alpha=0.2)
#     ax.plot(ITD_msec, deltaR_dur_mean_dict[(14.0, casehere)], color='gray', linestyle='dashed', label='Severe M')
#     ax.fill_between(ITD_msec, deltaR_dur_mean_dict[(14.0, casehere)]-deltaR_dur_std_dict[(14.0, casehere)], deltaR_dur_mean_dict[(14.0, casehere)]+deltaR_dur_std_dict[(14.0, casehere)], color='gray', alpha=0.2)

#     ax.set_xlabel('ITD (ms)',labelpad=0)
#     ax.set_ylabel(r'$\Delta$ Spike-rate (Hz)',labelpad=0)
#     ax.set_xticks(ITD_msec)
#     ax.set_xticklabels(ITD_labels)
#     ax.set_xlim(-0.35, 0.35)
#     ax.axhline(0, color='black', linestyle='dashed', linewidth=1)
#     ax.axvline(0, color='black', linestyle='dashed', linewidth=1)
#     # add text box on bottom left with case label 
#     if casehere=='silence' or casehere=='silenceUp':
#         ax.text(0.1, 0.2, 'No noise', transform=ax.transAxes, fontsize=18, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
#     else:
#         ax.text(0.1, 0.2, 'Noise ctr: '+str(freq)+'Hz', transform=ax.transAxes, fontsize=18, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
#     ax.legend()
#     fig.savefig(path+'/'+fr+'/newerMSOplots/deltaRsem_dur_'+fr+'_'+casehere+'_'+str(spl)+'dB.png', dpi=300, bbox_inches='tight')




# # repeat, for deltaR_scan. 
# # load
# deltaR_scan_mean_dict={}
# deltaR_scan_std_dict={}
# for length_Lu_max in length_Lu_max_arr:
#     for casehere in ['silence', 'silenceUp', str(freq)]:
#         # load data
#         deltaR_scan_mean=np.load(path+'/'+fr+'/newerMSOarrs/deltaR_scan_mean_'+fr+'_'+casehere+'_Lumax'+str(length_Lu_max)+'_'+str(spl)+'dB.npy', allow_pickle=True, encoding='bytes')
#         deltaR_scan_std=np.load(path+'/'+fr+'/newerMSOarrs/deltaR_scan_std_'+fr+'_'+casehere+'_Lumax'+str(length_Lu_max)+'_'+str(spl)+'dB.npy', allow_pickle=True, encoding='bytes')
#         deltaR_scan_mean_dict[(length_Lu_max, casehere)]=deltaR_scan_mean
#         deltaR_scan_std_dict[(length_Lu_max, casehere)]=deltaR_scan_std

# # plot
# for casehere in ['silence', 'silenceUp', str(freq)]:
#     plt.clf()
#     fig, ax = plt.subplots(figsize=(6.5, 4))
#     plt.subplots_adjust(left=0.2, right=0.99, bottom=0.2 , top=0.9)

#     ax.plot(ITD_msec, deltaR_scan_mean_dict[(6.0, casehere)], color='black', label='Healthy')
#     ax.fill_between(ITD_msec, deltaR_scan_mean_dict[(6.0, casehere)]-deltaR_scan_std_dict[(6.0, casehere)], deltaR_scan_mean_dict[(6.0, casehere)]+deltaR_scan_std_dict[(6.0, casehere)], color='black', alpha=0.2)
#     ax.plot(ITD_msec, deltaR_scan_mean_dict[(12.0, casehere)], color='gray', label='Mild M')
#     ax.fill_between(ITD_msec, deltaR_scan_mean_dict[(12.0, casehere)]-deltaR_scan_std_dict[(12.0, casehere)], deltaR_scan_mean_dict[(12.0, casehere)]+deltaR_scan_std_dict[(12.0, casehere)], color='gray', alpha=0.2)
#     ax.plot(ITD_msec, deltaR_scan_mean_dict[(14.0, casehere)], color='gray', linestyle='dashed', label='Severe M')
#     ax.fill_between(ITD_msec, deltaR_scan_mean_dict[(14.0, casehere)]-deltaR_scan_std_dict[(14.0, casehere)], deltaR_scan_mean_dict[(14.0, casehere)]+deltaR_scan_std_dict[(14.0, casehere)], color='gray', alpha=0.2)

#     ax.set_xlabel('ITD (ms)',labelpad=0)
#     ax.set_ylabel(r'$\Delta$ Spike-rate (Hz)',labelpad=0)
#     ax.set_xticks(ITD_msec)
#     ax.set_xticklabels(ITD_labels)
#     ax.set_xlim(-0.35,0.35)
#     ax.set_ylim(-35,35) # arbitrary, change for each frequency
#     ax.axhline(0, color='black', linestyle='dashed', linewidth=1)
#     ax.axvline(0, color='black', linestyle='dashed', linewidth=1)
#     # add text box on bottom left with case label
#     if casehere=='silence' or casehere=='silenceUp':
#         ax.text(0.1, 0.2, 'No noise', transform=ax.transAxes, fontsize=18, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
#     else:
#         ax.text(0.05, 0.2, 'Centered Noise', transform=ax.transAxes, fontsize=18, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
#     ax.legend()
#     fig.savefig(path+'/'+fr+'/newerMSOplots/deltaR_scan_'+fr+'_'+casehere+'_'+str(spl)+'dB.png', dpi=300, bbox_inches='tight')

















# #####

# now plot histograms of peak-to-peak amplitude and zero crossings for individual trials. For each, 3 subplots in a column, for each length_Lu_max. Each subplot has 2 histograms superimposed, for silence and main (str(freq)) cases. Colors are black and red, respectively.

# peaktopeak 
# load
peaktopeak_scan_dict={}
for length_Lu_max in length_Lu_max_arr:
    for casehere in ['silence', str(freq)]:
        # load data
        peaktopeak_scan=np.load(path+'/'+fr+'/newerMSOarrs/npeaktopeak_scan_'+fr+'_'+casehere+'_Lumax'+str(length_Lu_max)+'_'+str(spl)+'dB.npy', allow_pickle=True, encoding='bytes')
        peaktopeak_scan_dict[(length_Lu_max, casehere)]=peaktopeak_scan

# determine bin edges for histogram, based on max value across all histograms
max_peaktopeak=np.max([np.max(peaktopeak_scan_dict[(length_Lu_max, casehere)]) for length_Lu_max in 
length_Lu_max_arr for casehere in ['silence', str(freq)]])
min_peaktopeak=np.min([np.min(peaktopeak_scan_dict[(length_Lu_max, casehere)]) for length_Lu_max in length_Lu_max_arr for casehere in ['silence', str(freq)]])
bins_res=max_peaktopeak/30
bins_peaktopeak=np.arange(min_peaktopeak-bins_res/2, max_peaktopeak+bins_res, bins_res)

# plot
# plt.clf()
fig, ax = plt.subplots(3, 1, figsize=(6.5, 6), sharex=True)
plt.subplots_adjust(left=0.2, right=0.99, bottom=0.05 , top=0.99, hspace=0.1)    

for length_index in range(3):
    length_Lu_max=length_Lu_max_arr[length_index]
    ax[length_index].hist(peaktopeak_scan_dict[(length_Lu_max, 'silence')], bins=bins_peaktopeak, color='black', alpha=0.4, label='No noise')
    ax[length_index].hist(peaktopeak_scan_dict[(length_Lu_max, str(freq))], bins=bins_peaktopeak, color='red', alpha=0.5, label='Centered noise')
    # add title inside subplot
    ax[length_index].text(0.32, 0.92, length_Lu_max_labels_short[length_index], transform=ax[length_index].transAxes, fontsize=18, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
    ax[length_index].set_ylabel('Counts',labelpad=0)
    ax[length_index].axvline(0, color='black', linestyle='dashed', linewidth=1)
    if length_index<2:
        ax[length_index].set_xlabel('')
        ax[length_index].set_xticklabels([])
    ax[length_index].legend(borderaxespad=0)
ax[0].set_ylim(0, 500)
ax[1].set_ylim(0, 550)
ax[2].set_ylim(0, 800)
ax[2].set_xlabel('Peak-to-Peak Amplitude (Hz)',labelpad=0)
ax[2].set_xticks(bins_peaktopeak)
# set default xtick labels, to 1 decimal place
ax[2].set_xticklabels([f'{bins_peaktopeak[i]:.1f}' if (i%4==0 and int(bins_peaktopeak[i]/100)==0) else '' for i in range(len(bins_peaktopeak))], rotation=45, ha='center')
plt.show()
fig.savefig(path+'/'+fr+'/newerMSOplots/nhist_peaktopeak_'+fr+'_'+str(spl)+'dB.png', dpi=300, bbox_inches='tight')




# # repeat, for silenceUp instead of silence
# maxUp_peaktopeak=np.max([np.max(peaktopeak_scan_dict[(length_Lu_max, casehere)]) for length_Lu_max in length_Lu_max_arr for casehere in ['silenceUp', str(freq)]])
# minUp_peaktopeak=np.min([np.min(peaktopeak_scan_dict[(length_Lu_max, casehere)]) for length_Lu_max in length_Lu_max_arr for casehere in ['silenceUp', str(freq)]])
# bins_resUp=maxUp_peaktopeak/30
# bins_peaktopeakUp=np.arange(minUp_peaktopeak-bins_resUp/2, maxUp_peaktopeak+bins_resUp, bins_resUp)

# # plot
# plt.clf()
# fig, ax = plt.subplots(3, 1, figsize=(6.5, 6), sharex=True)
# plt.subplots_adjust(left=0.2, right=0.99, bottom=0.05 , top=0.99, hspace=0.1)
# for length_index in range(3):
#     length_Lu_max=length_Lu_max_arr[length_index]
#     ax[length_index].hist(peaktopeak_scan_dict[(length_Lu_max, 'silenceUp')], bins=bins_peaktopeakUp, color='black', alpha=0.4, label='No noise')
#     ax[length_index].hist(peaktopeak_scan_dict[(length_Lu_max, str(freq))], bins=bins_peaktopeakUp, color='red', alpha=0.5, label='Centered noise')
#     # add title inside subplot
#     ax[length_index].text(0.32, 0.92, length_Lu_max_labels_short[length_index], transform=ax[length_index].transAxes, fontsize=18, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
#     ax[length_index].set_ylabel('Counts',labelpad=0)
#     ax[length_index].axvline(0, color='black', linestyle='dashed', linewidth=1)
#     if length_index<2:
#         ax[length_index].set_xlabel('')
#         ax[length_index].set_xticklabels([])
#     ax[length_index].legend(borderaxespad=0)
# ax[2].set_xlabel('Peak-to-Peak Amplitude (Hz)',labelpad=0)
# ax[2].set_xticks(bins_peaktopeakUp)
# # set default xtick labels
# ax[2].set_xticklabels([str(int(bins_peaktopeakUp[i])) if i%2==0 else '' for i in range(len(bins_peaktopeakUp))], rotation=45, ha='center')
# fig.savefig(path+'/'+fr+'/newerMSOplots/Up_hist_peaktopeak_'+fr+'_'+str(spl)+'dB.png', dpi=300, bbox_inches='tight')












# # zero crossings
# # load
# zero_crossings_scan_dict={}
# for length_Lu_max in length_Lu_max_arr:
#     for casehere in ['silence','silenceUp', str(freq)]:
#         # load data
#         zero_crossings_scan=np.load(path+'/'+fr+'/newerMSOarrs/norm_zero_crossings_scan_'+fr+'_'+casehere+'_Lumax'+str(length_Lu_max)+'_'+str(spl)+'dB.npy', allow_pickle=True, encoding='bytes')
#         zero_crossings_scan_dict[(length_Lu_max, casehere)]=zero_crossings_scan

# # determine bin edges for histogram, based on max value across all histograms
# max_zero_crossings=np.max([np.max(np.abs(zero_crossings_scan_dict[(length_Lu_max, casehere)])) for length_Lu_max in length_Lu_max_arr for casehere in ['silence', str(freq)]])
# bins_res=max_zero_crossings/10
# bins_zero_crossings=np.arange(-max_zero_crossings-bins_res/2, max_zero_crossings+bins_res, bins_res)

# # plot
# plt.clf()
# fig, ax = plt.subplots(3, 1, figsize=(6.5, 6), sharex=True, sharey=True)
# plt.subplots_adjust(left=0.2, right=0.99, bottom=0.05 , top=0.99, hspace=0.1)
# for length_index in range(3):
#     length_Lu_max=length_Lu_max_arr[length_index]
#     ax[length_index].hist(zero_crossings_scan_dict[(length_Lu_max, 'silence')], bins=bins_zero_crossings, color='black', alpha=0.4, label='No noise')
#     ax[length_index].hist(zero_crossings_scan_dict[(length_Lu_max, str(freq))], bins=bins_zero_crossings, color='red', alpha=0.5, label='Central noise')
#     # add title inside subplot
#     ax[length_index].text(0.2, 0.92, length_Lu_max_labels[length_index], transform=ax[length_index].transAxes, fontsize=18, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
#     ax[length_index].set_ylabel('Counts',labelpad=0)
#     if length_index<2:
#         ax[length_index].set_xlabel('')
#         ax[length_index].set_xticklabels([])
#     ax[length_index].axvline(0, color='black', linestyle='dashed', linewidth=1)
#     # add a vertical line at the median of each distribution with the respective color 
#     ax[length_index].axvline(np.median(zero_crossings_scan_dict[(length_Lu_max, 'silence')]), color='black', linewidth=1.5, alpha=0.7)
#     ax[length_index].axvline(np.median(zero_crossings_scan_dict[(length_Lu_max, str(freq))]), color='red', linewidth=1.5, alpha=0.7)
#     # ax[length_index].set_xlim(-0.3,0.3)
#     ax[length_index].legend(borderaxespad=0)
# ax[2].set_xlabel('Zero Crossing (ms)',labelpad=0)
# ax[2].set_xticks(ITD_msec)
# ax[2].set_xticklabels(ITD_labels, rotation=45)
# fig.savefig(path+'/'+fr+'/newerMSOplots/hist_norm_zerocrossings_'+fr+'_'+str(spl)+'dB.png', dpi=300, bbox_inches='tight')



# # repeat, for silenceUp instead of silence
# maxUp_zero_crossings=np.max([np.max(np.abs(zero_crossings_scan_dict[(length_Lu_max, casehere)])) for length_Lu_max in length_Lu_max_arr for casehere in ['silenceUp', str(freq)]])
# bins_resUp=maxUp_zero_crossings/10
# bins_zero_crossingsUp=np.arange(-maxUp_zero_crossings-bins_resUp/2, maxUp_zero_crossings+bins_resUp, bins_resUp)

# # plot
# plt.clf()
# fig, ax = plt.subplots(3, 1, figsize=(6.5, 6), sharex=True, sharey=True)
# plt.subplots_adjust(left=0.2, right=0.99, bottom=0.05 , top=0.99, hspace=0.1)
# for length_index in range(3):
#     length_Lu_max=length_Lu_max_arr[length_index]
#     ax[length_index].hist(zero_crossings_scan_dict[(length_Lu_max, 'silenceUp')], bins=bins_zero_crossingsUp, color='black', alpha=0.4, label='No noise')
#     ax[length_index].hist(zero_crossings_scan_dict[(length_Lu_max, str(freq))], bins=bins_zero_crossingsUp, color='red', alpha=0.5, label='Central noise')
#     # add title inside subplot
#     ax[length_index].text(0.2, 0.92, length_Lu_max_labels[length_index], transform=ax[length_index].transAxes, fontsize=18, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
#     ax[length_index].set_ylabel('Counts',labelpad=0)
#     if length_index<2:
#         ax[length_index].set_xlabel('')
#         ax[length_index].set_xticklabels([])
#     ax[length_index].axvline(0, color='black', linestyle='dashed', linewidth=1)
#     # add a vertical line at the median of each distribution with the respective color 
#     ax[length_index].axvline(np.median(zero_crossings_scan_dict[(length_Lu_max, 'silenceUp')]), color='black', linewidth=1.5, alpha=0.7)
#     ax[length_index].axvline(np.median(zero_crossings_scan_dict[(length_Lu_max, str(freq))]), color='red', linewidth=1.5, alpha=0.7)
#     # ax[length_index].set_xlim(-0.3,0.3)
#     ax[length_index].legend(borderaxespad=0)
# ax[2].set_xlabel('Zero Crossing (ms)',labelpad=0)
# ax[2].set_xticks(ITD_msec)
# ax[2].set_xticklabels(ITD_labels, rotation=45)
# fig.savefig(path+'/'+fr+'/newerMSOplots/Up_hist_norm_zerocrossings_'+fr+'_'+str(spl)+'dB.png', dpi=300, bbox_inches='tight')




    






































#################################################################################################################################







# # 12 subplots in a 3X4 grid. Each row corresponds to a trial in trials_to_test. First column for silence, second for main, third for low, fourth for high.
# cases_plot_arr=[0,2,3,4]
# # Healthy
# length_Lu_max=6.0
# plt.clf()
# fig_peaktopeak,axs_peaktopeak=plt.subplots(3,4,figsize=(18,12),tight_layout=True, sharex=True, sharey=True)
# fig_zerocrossing,axs_zerocrossing=plt.subplots(3,4,figsize=(18,12),tight_layout=True, sharex=True, sharey=True)
# fig_zerocrossing_inrange,axs_zerocrossing_inrange=plt.subplots(3,4,figsize=(18,12),tight_layout=True, sharex=True, sharey=True)
# max_peaktopeak=0
# for trial_index in range(3):
#     for case_plot_index in range(4):
#         case_index=cases_plot_arr[case_plot_index]
#         # load data
#         peaktopeak_datapoints_temp=np.load(path+'/'+fr+'/MSOplots/peaktopeak_datapoints_'+fr+'_'+cases_arr[case_index]+'_'+str(trials_to_test[trial_index])+'_lengthLuMax'+str(length_Lu_max)+'.npy', allow_pickle=True, encoding='bytes')
#         zero_crossings_datapoints_temp=np.load(path+'/'+fr+'/MSOplots/zero_crossings_datapoints_'+fr+'_'+cases_arr[case_index]+'_'+str(trials_to_test[trial_index])+'_lengthLuMax'+str(length_Lu_max)+'.npy', allow_pickle=True, encoding='bytes')
#         zero_crossings_inrange_datapoints_temp=np.load(path+'/'+fr+'/MSOplots/zero_crossings_inrange_datapoints_'+fr+'_'+cases_arr[case_index]+'_'+str(trials_to_test[trial_index])+'_lengthLuMax'+str(length_Lu_max)+'.npy', allow_pickle=True, encoding='bytes')
#         peaktopeak_datapoints_temp=np.array([np.array(i) for i in peaktopeak_datapoints_temp])
#         zero_crossings_datapoints_temp=np.array([np.array(i) for i in zero_crossings_datapoints_temp])
#         zero_crossings_inrange_datapoints_temp=np.array([np.array(i) for i in zero_crossings_inrange_datapoints_temp])
#         # plot histogram
#         axs_peaktopeak[trial_index,case_plot_index].hist(peaktopeak_datapoints_temp, bins=np.arange(0, np.max(peaktopeak_datapoints_temp)+0.5, 0.5), color=cases_colors[case_index], alpha=0.5, label=cases_arr[case_index]+', trial '+str(trials_to_test[trial_index]))
#         axs_zerocrossing[trial_index,case_plot_index].hist(zero_crossings_datapoints_temp, bins=np.arange(-1.05, 1.15, 0.1), color=cases_colors[case_index], alpha=0.5, label=cases_arr[case_index]+', trial '+str(trials_to_test[trial_index]))
#         axs_zerocrossing_inrange[trial_index,case_plot_index].hist(zero_crossings_inrange_datapoints_temp, bins=np.arange(-0.325, 0.375, 0.05), color=cases_colors[case_index], alpha=0.5, label=cases_arr[case_index]+', trial '+str(trials_to_test[trial_index]))
#         axs_peaktopeak[trial_index,case_plot_index].set_title(cases_arr[case_index] + ', trial '+str(trials_to_test[trial_index]))
#         axs_zerocrossing[trial_index,case_plot_index].set_title(cases_arr[case_index] + ', trial '+str(trials_to_test[trial_index]))
#         axs_zerocrossing_inrange[trial_index,case_plot_index].set_title(cases_arr[case_index] + ', trial '+str(trials_to_test[trial_index]))
#         if np.max(peaktopeak_datapoints_temp)>max_peaktopeak:
#             max_peaktopeak=np.max(peaktopeak_datapoints_temp)

# for ax in axs_peaktopeak.flat:
#     ax.set(xlabel='Peak-to-Peak Amplitude', ylabel='Counts')
#     # set xticks to be middle of the bins
#     # ax.set_xticks(np.arange(0.25, max_peaktopeak+0.55, 2))
#     # ax.set_xticklabels(np.arange(0, max_peaktopeak+0.5, 2).astype(int))
#     ax.set_xticks(np.arange(0.25, max_peaktopeak+75, 0.5))
#     ax.set_xticklabels(np.arange(0, max_peaktopeak+0.5, 0.5).astype(int))
# for ax in axs_zerocrossing.flat:
#     ax.set(xlabel='Zero Crossing', ylabel='Counts')
#     # set xticks to be middle of the bins
#     ax.set_xticks(np.arange(-1.0, 1.1, 0.2))
#     # rotate xticks
#     ax.set_xticklabels(np.round(np.arange(-1.0, 1.1, 0.2),1), rotation=45)
# for ax in axs_zerocrossing_inrange.flat:
#     ax.set(xlabel='Zero Crossing', ylabel='Counts')
#     # set xticks to be middle of the bins
#     ax.set_xticks(np.arange(-0.3, 0.35, 0.05))
#     ax.set_xticklabels(np.round(np.arange(-0.3, 0.35, 0.05),2), rotation=45)
# fig_peaktopeak.suptitle('Peak-to-Peak Amplitude, Healthy', fontsize=20)
# fig_zerocrossing.suptitle('Zero Crossing, Healthy', fontsize=20)
# fig_zerocrossing_inrange.suptitle('Zero Crossing (in range), Healthy', fontsize=20)
# fig_peaktopeak.savefig(path+'/'+fr+'/MSOplots/n20peaktopeak_histograms_healthy.png',dpi=300)
# fig_zerocrossing.savefig(path+'/'+fr+'/MSOplots/n20zerocrossing_histograms_healthy.png',dpi=300)
# fig_zerocrossing_inrange.savefig(path+'/'+fr+'/MSOplots/n20zerocrossing_inrange_histograms_healthy.png',dpi=300)




# # 12 subplots in a 3X4 grid. Each row corresponds to a length_Lu_max: healthy, mild, and severe. First column for silence, second for main, third for low, fourth for high. Plot alltirals arrays 
# # load data 
# fig_peaktopeak,axs_peaktopeak=plt.subplots(3,4,figsize=(18,12),tight_layout=True, sharex=True, sharey=True)
# fig_zerocrossing,axs_zerocrossing=plt.subplots(3,4,figsize=(18,12),tight_layout=True, sharex=True, sharey=True)
# fig_zerocrossing_inrange,axs_zerocrossing_inrange=plt.subplots(3,4,figsize=(18,12),tight_layout=True, sharex=True, sharey=True)
# max_peaktopeak=0
# for len_index in range(3):
#     length_Lu_max=length_Lu_max_arr[len_index]
#     for case_plot_index in range(4):
#         case_index=cases_plot_arr[case_plot_index]
#         # load data
#         peaktopeak_datapoints=np.load(path+'/'+fr+'/MSOplots/peaktopeak_datapoints_'+fr+'_'+cases_arr[case_index]+'_alltrials_lengthLuMax'+str(length_Lu_max)+'.npy', allow_pickle=True, encoding='bytes')
#         zero_crossings_datapoints=np.load(path+'/'+fr+'/MSOplots/zero_crossings_datapoints_'+fr+'_'+cases_arr[case_index]+'_alltrials_lengthLuMax'+str(length_Lu_max)+'.npy', allow_pickle=True, encoding='bytes')
#         zero_crossings_inrange_datapoints=np.load(path+'/'+fr+'/MSOplots/zero_crossings_inrange_datapoints_'+fr+'_'+cases_arr[case_index]+'_alltrials_lengthLuMax'+str(length_Lu_max)+'.npy', allow_pickle=True, encoding='bytes')
#         peaktopeak_datapoints=np.array([np.array(i) for i in peaktopeak_datapoints])
#         zero_crossings_datapoints=np.array([np.array(i) for i in zero_crossings_datapoints])
#         zero_crossings_inrange_datapoints=np.array([np.array(i) for i in zero_crossings_inrange_datapoints])
#         # plot histogram
#         axs_peaktopeak[len_index,case_plot_index].hist(peaktopeak_datapoints, bins=np.arange(0, np.max(peaktopeak_datapoints)+0.5, 0.5), color=cases_colors[case_index], alpha=0.5, label=cases_arr[case_index]+', all trials')
#         axs_zerocrossing[len_index,case_plot_index].hist(zero_crossings_datapoints, bins=np.arange(-1.05, 1.15, 0.1), color=cases_colors[case_index], alpha=0.5, label=cases_arr[case_index]+', all trials')
#         axs_zerocrossing_inrange[len_index,case_plot_index].hist(zero_crossings_inrange_datapoints, bins=np.arange(-0.325, 0.375, 0.05), color=cases_colors[case_index], alpha=0.5, label=cases_arr[case_index]+', all trials')
#         axs_peaktopeak[len_index,case_plot_index].set_title(cases_arr[case_index] + ', '+length_Lu_max_labels[len_index])
#         axs_zerocrossing[len_index,case_plot_index].set_title(cases_arr[case_index] + ', '+length_Lu_max_labels[len_index])
#         axs_zerocrossing_inrange[len_index,case_plot_index].set_title(cases_arr[case_index] + ', '+length_Lu_max_labels[len_index])
#         if np.max(peaktopeak_datapoints)>max_peaktopeak:
#             max_peaktopeak=np.max(peaktopeak_datapoints)
# for ax in axs_peaktopeak.flat:
#     ax.set(xlabel='Peak-to-Peak Amplitude', ylabel='Counts')
#     # set xticks to be middle of the bins
#     # ax.set_xticks(np.arange(0.25, max_peaktopeak+0.55, 2))
#     # ax.set_xticklabels(np.arange(0, max_peaktopeak+0.5, 2).astype(int))
#     ax.set_xticks(np.arange(0.25, max_peaktopeak+0.55, 0.5))
#     ax.set_xticklabels(np.arange(0, max_peaktopeak+0.5, 0.5).astype(int))
# for ax in axs_zerocrossing.flat:
#     ax.set(xlabel='Zero Crossing', ylabel='Counts')
#     # set xticks to be middle of the bins
#     ax.set_xticks(np.arange(-1.0, 1.1, 0.2))
#     # rotate xticks
#     ax.set_xticklabels(np.round(np.arange(-1.0, 1.1, 0.2),1), rotation=45)
# for ax in axs_zerocrossing_inrange.flat:
#     ax.set(xlabel='Zero Crossing', ylabel='Counts')
#     # set xticks to be middle of the bins
#     ax.set_xticks(np.arange(-0.3, 0.35, 0.05))
#     ax.set_xticklabels(np.round(np.arange(-0.3, 0.35, 0.05),2), rotation=45)
# fig_peaktopeak.suptitle('Peak-to-Peak Amplitude, All Trials', fontsize=20)
# fig_zerocrossing.suptitle('Zero Crossing, All Trials', fontsize=20)
# fig_zerocrossing_inrange.suptitle('Zero Crossing (in range), All Trials', fontsize=20)
# fig_peaktopeak.savefig(path+'/'+fr+'/MSOplots/n20peaktopeak_histograms_alltrials.png',dpi=300)
# fig_zerocrossing.savefig(path+'/'+fr+'/MSOplots/n20zerocrossing_histograms_alltrials.png',dpi=300)
# fig_zerocrossing_inrange.savefig(path+'/'+fr+'/MSOplots/n20zerocrossing_inrange_histograms_alltrials.png',dpi=300)
# plt.show()
        
                
                    



