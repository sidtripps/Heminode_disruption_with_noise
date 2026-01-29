# This script calculates the voltage changes in MSO cells based on the signal coming from SBC and GBC and saves spike times

from __future__ import division
import sys
import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
from mso_sbc_anf_connect import connect_all
import os

# Equations for gating variables
def gate(v,c1,c2):
    return pow(1+np.exp((v+c1)/c2),-1)

def T(v,d1,d2,d3,d4,d5,d6,d7):
    return d1*pow(d7+d3*np.exp((v+d2)/d5)+d4*np.exp((v+d2)/d6),-1)
    
def T_a(v):
    return 79+417*np.exp(-pow(v+61.5,2)/800)
    
# General function for current through ion channels
def I(g,x,y,x_p,y_p,v,e):
    return g*pow(x,x_p)*pow(y,y_p)*(v-e)

# Conductance for excitatory synaptic current from SBCs
def g_e(t,t_on,tau,t_delay,strength):
    g_all=np.zeros(len(t))
    for t_all in t:
        for t_sp in t_on[(t_on>=t_all-2-t_delay) & (t_on<=t_all)]:
            if t_all>t_sp+t_delay:
                g_all[t==t_all]+=strength*((t_all-t_sp-t_delay)/tau)*np.exp(-(t_all-t_sp-t_delay)/tau)
    return g_all

# Synaptic excitatory current from SBCs    
def I_syn_e(g, v, E_e):
    return g*(v-E_e)

# Conductance for inhibitory synaptic current from GBCs
def g_i(t,t_on,tau1,tau2,t_delay,strength):
	g_all=np.zeros(len(t))
	for t_all in t:
		for t_sp in t_on[(t_on>=t_all-9.5-t_delay) & (t_on<=t_all)]:
			if t_all>t_sp+t_delay:
				g_all[t==t_all]-=strength*(tau2/(tau2-tau1))*(np.exp(-(t_all-t_sp-t_delay)/tau1)-np.exp(-(t_all-t_sp-t_delay)/tau2))
	return g_all

# Synaptic inhibitory current from GBCs
def I_syn_i(g,v,E_i):
	return g*(v-E_i)

# path to load the SBC and GBC spikes from, and save MSO spikes to. 
path=os.getcwd()

# INPUT VARIABLES

# get slurm task id 
task_id = os.getenv('SLURM_ARRAY_TASK_ID')
task_id = int(task_id) if task_id is not None else None

# MSO IDs to simulate. If you have 300 MSOs and want to simulate all, then start_no=0, stop_no=300
start_no=0
stop_no=300

# interaural time difference - time added to SBC and GBC spike times coming from the right ear
# itd=float(sys.argv[5])
# itd=float(itd)
itdd=0

# phase
phase=float(sys.argv[4])
if phase==0:
	phase=int(phase)
# itd=float(sys.argv[5])
# if itd==0:
# 	itd=int(itd)

# sound properties (freq: frequency; spl:sound pressure level (dB))
fr=sys.argv[1]
# freq=int(float(fr[:-1])*1000)
spl=int(sys.argv[2])

# sound category
cases_arr_200=['silence','white','200','300','400']
cases_arr_600=['silence','white','600','400','800']
cases_arr_1000=['silence','white','1000','800','1200']
# catA=sys.argv[3]
case_id=int(task_id/10)
if fr=='0.2k':
	catA=cases_arr_200[case_id]
elif fr=='0.6k':
	catA=cases_arr_600[case_id]
elif fr=='1.0k':
	catA=cases_arr_1000[case_id]

# The highest value of Lu. For no myelinopathy, length = 10. For myelinopathy 10<Lu<20, length = 20
high=sys.argv[3]

# The lowest value of Lu. For no myelinopathy, low = 10. For myelinopathy 10<Lu<20, length = 10
low=6.0

# Synaptic curent amplitude for SBC and GBC
amp_sbc=54.37
amp_gbc=5.5

# We were doing 5 experiments. trial_no is used to define which experiment to load
trial_no=int(task_id%10)

# print Running case: fr, length, catA, phase
print('GRINDING MSO: ',fr, ', Lu_max: ', high, ', Case: ', catA, ', Phase: ', phase, ', Trial: ', trial_no)

# # frequency of random excitatory current
# rdm_freq=int(sys.argv[13]) # what is this for?

#Electrical parameters                            
c_m=70         #pF
E_rest=-55.8   #mV
g_leak=13      #nS
E_na=56.2      
g_na=3900
E_k=-90
g_k=650
E_h=-35
g_h=520
z_ss=0.4

#Time parameters
t_step=0.01
t_start=10
t_end=110+t_start
t=np.arange(t_start, t_end, t_step)
t_ref=0.2
# rdm_prob=float(rdm_freq*(t_end-t_start)/1000)
# decimal=np.modf(rdm_prob)

#synapse parameters-excitatory
tau_ex=0.17
E_ex=0
t_delay_ex_ipsi=1.5
t_delay_ex_contra=1.6
strength_ex=amp_sbc

#syanpse parameters-inhibitory
tau1=0.14
tau2=1.6
E_in=-70
t_delay_in_ipsi=1.5
t_delay_in_contra=1.0
strength_in=amp_gbc

#Connections
no_anf=200
no_sbc=300 
no_mso=300
no_gbc=300

anf_to_sbc=8 #used to be 4
sbc_to_mso=6
anf_to_gbc=80 #used to be 40
gbc_to_mso=3

connections=connect_all(no_anf,no_sbc, no_mso, anf_to_sbc, sbc_to_mso,trial_no)
connections_in=connect_all(no_anf,no_gbc,no_mso,anf_to_gbc,gbc_to_mso,trial_no)

txt_sbc='amp'+str(amp_sbc)
txt_gbc='amp'+str(amp_gbc)

# load SBC and GBC spike times
# if high!=low:
# 	txt='Lu'+str(low)+'to'+str(high)+'_1channels_'+str(freq)+'Hz_'+str(spl)+'dB'
# else:
# 	txt='Lu'+str(low)+'_1channels_'+str(freq)+'Hz_'+str(spl)+'dB'

# sbc_left_spikes=np.load(path+'sbc'+str(trial_no)+'_'+txt+'_'+txt_sbc+'_100ms_left.npy',allow_pickle=True,encoding='bytes')
# sbc_left_spikes=np.array([np.array(i) for i in sbc_left_spikes])
# sbc_right_spikes=np.load(path+'sbc'+str(trial_no)+'_'+txt+'_'+txt_sbc+'_100ms_right.npy',allow_pickle=True,encoding='bytes')
# sbc_right_spikes=np.array([np.array(i) for i in sbc_right_spikes])+itd

# gbc_left_spikes=np.load(path+'gbc'+str(trial_no)+'_'+txt+'_'+txt_gbc+'_100ms_left.npy',allow_pickle=True,encoding='bytes')
# gbc_left_spikes=np.array([np.array(i) for i in gbc_left_spikes])
# gbc_right_spikes=np.load(path+'gbc'+str(trial_no)+'_'+txt+'_'+txt_gbc+'_100ms_right.npy',allow_pickle=True,encoding='bytes')
# gbc_right_spikes=np.array([np.array(i) for i in gbc_right_spikes])+itd

length_Lu_max=high
length_Lu_min=low
length_Lh_max=1.0
length_Lh_min=1.0

sbc_left_spikes=np.load(path+'/'+fr+'/spikespcc_sbc_left_'+fr+'_'+catA+'_'+str(trial_no)+'_'+str(phase)+'_'+str(spl)+'dB_Lumax'+str(length_Lu_max)+'_Lumin'+str(length_Lu_min)+'_Lhmax'+str(length_Lh_max)+'_Lhmin'+str(length_Lh_min)+'_trial'+str(trial_no)+'_start'+str(start_no)+'_stop'+str(stop_no)+'.npy',allow_pickle=True,encoding='bytes')
sbc_left_spikes=np.array([np.array(i) for i in sbc_left_spikes])
sbc_right_spikes=np.load(path+'/'+fr+'/spikespcc_sbc_right_'+fr+'_'+catA+'_'+str(trial_no)+'_'+str(phase)+'_'+str(spl)+'dB_Lumax'+str(length_Lu_max)+'_Lumin'+str(length_Lu_min)+'_Lhmax'+str(length_Lh_max)+'_Lhmin'+str(length_Lh_min)+'_trial'+str(trial_no)+'_start'+str(start_no)+'_stop'+str(stop_no)+'.npy',allow_pickle=True,encoding='bytes')
sbc_right_spikes=np.array([np.array(i) for i in sbc_right_spikes])+itdd

gbc_left_spikes=np.load(path+'/'+fr+'/spikespcc_gbc_left_'+fr+'_'+catA+'_'+str(trial_no)+'_'+str(phase)+'_'+str(spl)+'dB_Lumax'+str(length_Lu_max)+'_Lumin'+str(length_Lu_min)+'_Lhmax'+str(length_Lh_max)+'_Lhmin'+str(length_Lh_min)+'_start'+str(start_no)+'_stop'+str(stop_no)+'_trial'+str(trial_no)+'.npy',allow_pickle=True,encoding='bytes')
gbc_left_spikes=np.array([np.array(i) for i in gbc_left_spikes])
gbc_right_spikes=np.load(path+'/'+fr+'/spikespcc_gbc_right_'+fr+'_'+catA+'_'+str(trial_no)+'_'+str(phase)+'_'+str(spl)+'dB_Lumax'+str(length_Lu_max)+'_Lumin'+str(length_Lu_min)+'_Lhmax'+str(length_Lh_max)+'_Lhmin'+str(length_Lh_min)+'_start'+str(start_no)+'_stop'+str(stop_no)+'_trial'+str(trial_no)+'.npy',allow_pickle=True,encoding='bytes')
gbc_right_spikes=np.array([np.array(i) for i in gbc_right_spikes])+itdd

spikes_mso_left=[]
spikes_mso_right=[]

for mso_order in range(start_no,stop_no,1):

        # Determine random current times
	# rdm_times_left=decimal[1]
	# rdm_times_right=decimal[1]
	# if np.random.random()<decimal[0]:
	# 	rdm_times_left+=1
	# if np.random.random()<decimal[0]:
	# 	rdm_times_right+=1
	# t_rdm_left=np.random.choice(t,int(rdm_times_left),replace=False)
	# t_rdm_right=np.random.choice(t,int(rdm_times_right),replace=False)

        # connections from SBC and GBC cells to MSO cells
	sbc_to_mso_left_ipsi=np.array(connections[2][mso_order]).astype(int)
	sbc_to_mso_left_contra=np.array(connections[3][mso_order]).astype(int)
	sbc_to_mso_right_ipsi=np.array(connections[4][mso_order]).astype(int)
	sbc_to_mso_right_contra=np.array(connections[5][mso_order]).astype(int)

	gbc_to_mso_left_ipsi=np.array(connections_in[2][mso_order]).astype(int)
	gbc_to_mso_left_contra=np.array(connections_in[3][mso_order]).astype(int)
	gbc_to_mso_right_ipsi=np.array(connections_in[4][mso_order]).astype(int)
	gbc_to_mso_right_contra=np.array(connections_in[5][mso_order]).astype(int)

	# '''#rectangular current
	# amp_stim=-10000
	# t_stim=0.5
	# t_delay=15
	# t_end=20
	# t=np.arange(0, t_delay+t_stim+t_end, t_step)
	# I_stim=np.hstack(( np.zeros((t_delay/t_step)),amp_stim*np.ones(t_stim/t_step),np.zeros((t_end/t_step)) )).ravel()'''

	#Initial conditions
	Vm_left=np.ones(len(t))*-56.8
	m_left=np.ones(len(t))*0.064
	h_left=np.ones(len(t))*0.2
	w_left=np.ones(len(t))*0.51
	z_left=np.ones(len(t))*0.695
	a_left=np.ones(len(t))*0.0864

	Vm_right=np.ones(len(t))*-56.8
	m_right=np.ones(len(t))*0.064
	h_right=np.ones(len(t))*0.2
	w_right=np.ones(len(t))*0.51
	z_right=np.ones(len(t))*0.695
	a_right=np.ones(len(t))*0.0864

	spikes_mso_left.append([])
	spikes_mso_right.append([])

        # Determine excitatory and inhibitory spikes from both sides to MSO cells
	ex_toleft_ipsi=np.concatenate(np.concatenate([sbc_left_spikes[sbc_to_mso_left_ipsi]]))
	ex_toleft_contra=np.concatenate(np.concatenate([sbc_right_spikes[sbc_to_mso_left_contra]]))

	ex_toright_ipsi=np.concatenate(np.concatenate([sbc_right_spikes[sbc_to_mso_right_ipsi]]))
	ex_toright_contra=np.concatenate(np.concatenate([sbc_left_spikes[sbc_to_mso_right_contra]]))

	g_ext_left=g_e(t,ex_toleft_ipsi,tau_ex,t_delay_ex_ipsi,strength_ex)+g_e(t,ex_toleft_contra,tau_ex,t_delay_ex_contra,strength_ex)
	g_ext_right=g_e(t,ex_toright_ipsi,tau_ex,t_delay_ex_ipsi,strength_ex)+g_e(t,ex_toright_contra,tau_ex,t_delay_ex_contra,strength_ex)

	# g_ext_left=g_e(t,t_rdm_left,tau_ex,0,strength_ex*5)+g_e(t,ex_toleft_ipsi,tau_ex,t_delay_ex_ipsi,strength_ex)+g_e(t,ex_toleft_contra,tau_ex,t_delay_ex_contra,strength_ex)
	# g_ext_right=g_e(t,t_rdm_right,tau_ex,0,strength_ex*5)+g_e(t,ex_toright_ipsi,tau_ex,t_delay_ex_ipsi,strength_ex)+g_e(t,ex_toright_contra,tau_ex,t_delay_ex_contra,strength_ex)

	in_toleft_ipsi=np.concatenate(np.concatenate([gbc_left_spikes[gbc_to_mso_left_ipsi]]))
	in_toleft_contra=np.concatenate(np.concatenate([gbc_right_spikes[gbc_to_mso_left_contra]]))

	in_toright_ipsi=np.concatenate(np.concatenate([gbc_right_spikes[gbc_to_mso_right_ipsi]]))
	in_toright_contra=np.concatenate(np.concatenate([gbc_left_spikes[gbc_to_mso_right_contra]]))

	g_inh_left=g_i(t,in_toleft_ipsi,tau1,tau2,t_delay_in_ipsi,strength_in)+g_i(t,in_toleft_contra,tau1,tau2,t_delay_in_contra,strength_in)
	g_inh_right=g_i(t,in_toright_ipsi,tau1,tau2,t_delay_in_ipsi,strength_in)+g_i(t,in_toright_contra,tau1,tau2,t_delay_in_contra,strength_in)

	# g_inh_left=g_i(t,in_toleft_ipsi,tau1,tau2,t_delay_in_ipsi,strength_in)+g_i(t,in_toleft_contra,tau1,tau2,t_delay_in_contra,strength_in)
	# g_inh_right=g_i(t,in_toright_ipsi,tau1,tau2,t_delay_in_ipsi,strength_in)+g_i(t,in_toright_contra,tau1,tau2,t_delay_in_contra,strength_in)

	for i in range(len(t)-1):
			# compute the voltage of left MSO
		m_inf_left=gate(Vm_left[i],38,-7)
		h_inf_left=gate(Vm_left[i],65,6)
		w_inf_left=gate(Vm_left[i],57.3,-11.7)
		z_inf_left=gate(Vm_left[i],57,5.44)*(1-z_ss)+z_ss
		a_inf_left=gate(Vm_left[i],80.4,10)

		T_m_left=T(Vm_left[i],0.48,60,5,36,18,-25,0)  
		T_h_left=T(Vm_left[i],19.23,60,7,10,11,-25,0.12)               
		T_w_left=T(Vm_left[i],46,75,6,24,12.15,-25,0.55)        
		T_z_left=T(Vm_left[i],240,60,1,1,20,-8,0)+12  
		T_ag_left=T_a(Vm_left[i])

		m_left[i+1]=m_left[i]+((t_step*(m_inf_left-m_left[i]))/T_m_left)  
		h_left[i+1]=h_left[i]+((t_step*(h_inf_left-h_left[i]))/T_h_left)                    
		w_left[i+1]=w_left[i]+((t_step*(w_inf_left-w_left[i]))/T_w_left)                    
		z_left[i+1]=z_left[i]+((t_step*(z_inf_left-z_left[i]))/T_z_left)                    
		a_left[i+1]=a_left[i]+((t_step*(a_inf_left-a_left[i]))/T_ag_left)

		I_leak_left=I(g_leak,1,1,1,1,Vm_left[i],E_rest)  
		I_na_left=I(g_na,m_left[i+1],h_left[i+1],3,1,Vm_left[i],E_na)
		I_k_left=I(g_k,w_left[i+1],z_left[i+1],4,1,Vm_left[i],E_k)
		I_h_left=I(g_h,a_left[i+1],1,1,1,Vm_left[i],E_h)
		I_ex_left=I_syn_e(g_ext_left[i],Vm_left[i], E_ex)
		I_in_left=I_syn_i(g_inh_left[i],Vm_left[i], E_in)
		#             '''# if rectangular current is used
		# #        Vm[i+1]=Vm[i]-(t_step/c_m)*(I_leak+I_na+I_k+I_h+I_stim[i])'''
		Vm_left[i+1]=Vm_left[i]-(t_step/c_m)*(I_leak_left+I_na_left+I_k_left+I_h_left+I_ex_left+I_in_left)
				# Determine whether the voltage of MSO should result in spike
		if Vm_left[i+1]>=-30 and (spikes_mso_left[mso_order]==[] or t[i]-spikes_mso_left[mso_order][-1]>t_ref):
			spikes_mso_left[mso_order].append(t[i])
		# compute the voltage of right MSO
		m_inf_right=gate(Vm_right[i],38,-7)
		h_inf_right=gate(Vm_right[i],65,6)
		w_inf_right=gate(Vm_right[i],57.3,-11.7)
		z_inf_right=gate(Vm_right[i],57,5.44)*(1-z_ss)+z_ss
		a_inf_right=gate(Vm_right[i],80.4,10)

		T_m_right=T(Vm_right[i],0.48,60,5,36,18,-25,0)  
		T_h_right=T(Vm_right[i],19.23,60,7,10,11,-25,0.12)               
		T_w_right=T(Vm_right[i],46,75,6,24,12.15,-25,0.55)        
		T_z_right=T(Vm_right[i],240,60,1,1,20,-8,0)+12  
		T_ag_right=T_a(Vm_right[i])

		m_right[i+1]=m_right[i]+((t_step*(m_inf_right-m_right[i]))/T_m_right)  
		h_right[i+1]=h_right[i]+((t_step*(h_inf_right-h_right[i]))/T_h_right)                    
		w_right[i+1]=w_right[i]+((t_step*(w_inf_right-w_right[i]))/T_w_right)                    
		z_right[i+1]=z_right[i]+((t_step*(z_inf_right-z_right[i]))/T_z_right)                    
		a_right[i+1]=a_right[i]+((t_step*(a_inf_right-a_right[i]))/T_ag_right)

		I_leak_right=I(g_leak,1,1,1,1,Vm_right[i],E_rest)  
		I_na_right=I(g_na,m_right[i+1],h_right[i+1],3,1,Vm_right[i],E_na)
		I_k_right=I(g_k,w_right[i+1],z_right[i+1],4,1,Vm_right[i],E_k)
		I_h_right=I(g_h,a_right[i+1],1,1,1,Vm_right[i],E_h)        
		I_ex_right=I_syn_e(g_ext_right[i],Vm_right[i], E_ex)
		I_in_right=I_syn_i(g_inh_right[i],Vm_right[i], E_in)
		#             '''# if rectangular current is used
		# #        Vm[i+1]=Vm[i]-(t_step/c_m)*(I_leak+I_na+I_k+I_h+I_stim[i])'''
		Vm_right[i+1]=Vm_right[i]-(t_step/c_m)*(I_leak_right+I_na_right+I_k_right+I_h_right+I_ex_right+I_in_right)
				# Determine whether the voltage of MSO should result in spike
		if Vm_right[i+1]>=-30 and (spikes_mso_right[mso_order]==[] or t[i]-spikes_mso_right[mso_order][-1]>t_ref):
			spikes_mso_right[mso_order].append(t[i])
		#np.save(path+'/spikes_mso_right'+str(mso_order)+'.npy',spikes_mso_right)
		#np.save(path+'/spikes_mso_left'+str(mso_order)+'.npy',spikes_mso_left)

#use if vary ex and in
#	np.save(path+'/in_'+str(strength_in)+'/ex_'+str(int(sys.argv[4]))+'/spikes_mso_right'+str(mso_order)+'.npy',spikes_mso_right)
#	np.save(path+'/in_'+str(strength_in)+'/ex_'+str(int(sys.argv[4]))+'/spikes_mso_left'+str(mso_order)+'.npy',spikes_mso_left)

# Save MSO spike times
np.save(path+'/'+fr+'/spikespcc_mso_right_'+fr+'_'+catA+'_'+str(trial_no)+'_'+str(phase)+'_'+str(spl)+'dB_Lumax'+str(length_Lu_max)+'_Lumin'+str(length_Lu_min)+'_Lhmax'+str(length_Lh_max)+'_Lhmin'+str(length_Lh_min)+'_trial'+str(trial_no)+'_start'+str(start_no)+'_stop'+str(stop_no)+'.npy',spikes_mso_right)
np.save(path+'/'+fr+'/spikespcc_mso_left_'+fr+'_'+catA+'_'+str(trial_no)+'_'+str(phase)+'_'+str(spl)+'dB_Lumax'+str(length_Lu_max)+'_Lumin'+str(length_Lu_min)+'_Lhmax'+str(length_Lh_max)+'_Lhmin'+str(length_Lh_min)+'_trial'+str(trial_no)+'_start'+str(start_no)+'_stop'+str(stop_no)+'.npy',spikes_mso_left)

# # find mean spike rate for both left and right
# spike_rate_left=np.zeros(stop_no-start_no)
# spike_rate_right=np.zeros(stop_no-start_no)
# for i in range(stop_no-start_no):
# 	spike_rate_left[i]=len(spikes_mso_left[i])
# 	spike_rate_right[i]=len(spikes_mso_right[i])
# spike_rate_left=spike_rate_left*10
# spike_rate_right=spike_rate_right*10
# print(str(np.mean(spike_rate_left))+','+str(np.mean(spike_rate_right)))

# find mean spike rate for both left and right for time<50 and time>50
spike_rate_left_pre50=np.zeros(stop_no-start_no)
spike_rate_right_pre50=np.zeros(stop_no-start_no)
spike_rate_left_post50=np.zeros(stop_no-start_no)
spike_rate_right_post50=np.zeros(stop_no-start_no)
for i in range(stop_no-start_no):
	spike_rate_left_pre50[i]=len([j for j in spikes_mso_left[i] if j<50])
	spike_rate_right_pre50[i]=len([j for j in spikes_mso_right[i] if j<50])
	spike_rate_left_post50[i]=len([j for j in spikes_mso_left[i] if j>50])
	spike_rate_right_post50[i]=len([j for j in spikes_mso_right[i] if j>50])
spike_rate_left_pre50=spike_rate_left_pre50*(1000/40)
spike_rate_right_pre50=spike_rate_right_pre50*(1000/40)
spike_rate_left_post50=spike_rate_left_post50*(1000/60)
spike_rate_right_post50=spike_rate_right_post50*(1000/60)
print(str(np.mean(spike_rate_left_pre50))+','+str(np.mean(spike_rate_right_pre50)))
print(str(np.mean(spike_rate_left_post50))+','+str(np.mean(spike_rate_right_post50)))

# # write thes into a file
# logfilepath=path+'/'+fr+'/arr_mso_phase_400p600_75_'+fr+'_'+catA+'_'+'Lumax'+str(length_Lu_max)+'.csv'
# def logfileprint(text, log_file_path=logfilepath):
# 	log=open(log_file_path,'a')
# 	log.write(text+'\n')
# 	log.close()
# 	return 1

# logfileprint(str(np.mean(spike_rate_left))+','+str(np.mean(spike_rate_right)))

# write the pre and post values into different files
logfilepath_pre=path+'/'+fr+'/pccarr_mso_phase_'+str(length_Lu_max)+'_'+fr+'_'+catA+'_'+str(trial_no)+'_pre50.csv'
logfilepath_post=path+'/'+fr+'/pccarr_mso_phase_'+str(length_Lu_max)+'_'+fr+'_'+catA+'_'+str(trial_no)+'_post50.csv'
def logfileprint_pre(text, log_file_path=logfilepath_pre):
	log=open(log_file_path,'a') # 
	log.write(text+'\n')
	log.close()
	return 1

def logfileprint_post(text, log_file_path=logfilepath_post):
	log=open(log_file_path,'a')
	log.write(text+'\n')
	log.close()
	return 1

logfileprint_pre(str(np.mean(spike_rate_left_pre50))+','+str(np.mean(spike_rate_right_pre50)))
logfileprint_post(str(np.mean(spike_rate_left_post50))+','+str(np.mean(spike_rate_right_post50)))
				  

# '''np.save(path+'Vm_right'+str(mso_order)+'.npy',Vm_right)
# 	np.save(path+'Vm_left'+str(mso_order)+'.npy',Vm_left)
# 	np.save(path+'I_in_right'+str(mso_order)+'.npy',I_in_right)
# 	np.save(path+'I_in_left'+str(mso_order)+'.npy',I_in_left)
# 	np.save(path+'I_ex_right'+str(mso_order)+'.npy',I_ex_right)
# 	np.save(path+'I_ex_left'+str(mso_order)+'.npy',I_ex_left)

# 	plt.plot(t[:len(Vm_left)],Vm_left)
# 	plt.savefig(path+'/v_vs_t_mso'+str(mso_order)+'_left.png')
# 	plt.close('all')

# 	plt.plot(t[:len(Vm_right)],Vm_right)
# 	plt.savefig(path+'/v_vs_t_mso'+str(mso_order)+'_right.png')
# 	plt.close('all')                    
				
# 	plt.figure(1)           
# 	plt.plot(t,m[0],linewidth=2)
# 	plt.plot(t,h[0],linewidth=2)
# 	plt.plot(t,w[0],linewidth=2)
# 	plt.plot(t,z[0],linewidth=2)
# 	plt.plot(t,a[0],linewidth=2)

# 	plt.figure(2)
# 	plt.plot(t,Vm_right,linewidth=2)
# 	plt.ylim(-80,10)
# 	plt.show()'''
