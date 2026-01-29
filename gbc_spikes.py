# This script calculates the voltage changes in GBC cells based on the signal coming from ANF and saves spike times

from __future__ import division
import matplotlib
matplotlib.use('Agg')
import sys
import numpy as np
import matplotlib.pyplot as plt
from mso_sbc_anf_connect import connect_all
import os

# Equations for gating variables
def alpha_beta_m(v,q10,a,b,c):
    return (a*q10*(v+b))/(1-np.exp((v+b)/c))
    
def gate_inf(v,a,b,c):
    return pow(1+np.exp((v+a)/b),c)

def T(v,a,c,d,e,f,g):
    return (a/(c*np.exp((v+60)/d)+e*np.exp((v+60)/f)))+g

# General function for current through ion channels
def I(g,x,y,x_p,y_p,v,e):
    return g*pow(x,x_p)*pow(y,y_p)*(v-e)

# Conductance for synaptic current from ANFs
def g_ex(t,t_on,tau_ex):
    g_all=np.zeros(len(t))
    for t_all in t:
        for t_sp in t_on[(t_on>=t_all-1.4) & (t_on<=t_all)]:
            if t_all>t_sp:
                g_all[t==t_all]+=np.exp(-(t_all-t_sp)/tau_ex)
    return g_all

# Synaptic excitatory current from ANFs    
def I_ex(g,v,e,amp):
    return amp*g*(v-e)

# INPUT VARIABLES

# get slurm task id 
task_id = os.getenv('SLURM_ARRAY_TASK_ID')
task_id = int(task_id) if task_id is not None else None

# GBC IDs to simulate. If you have 300 SBCs and want to simulate all, then start_no=0, stop_no=300
start_no=0
stop_no=300

# We were doing 5 experiments. trial_no is used to define which experiment to load
trial_no=int(task_id%10)

# The highest value of Lu. For no myelinopathy, length = 10. For myelinopathy 10<Lu<20, length = 20
length=sys.argv[3]

# The lowest value of Lu. For no myelinopathy, low = 10. For myelinopathy 10<Lu<20, length = 10
low=6.0

# sound properties (freq: frequency; spl:sound pressure level (dB))
fr=sys.argv[1]
# freq=int(float(fr[:-1])*1000)
spl=sys.argv[2]
spl=int(spl)

#itd
# itd=sys.argv[5]
# itd=float(itd)

# phase
phase=sys.argv[4]
phase=float(phase)
if phase==0:
	phase=int(phase)
# itd=sys.argv[5]
# itd=float(itd)
# if itd==0:
#      itd=int(itd)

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
      
# print Running case: fr, length, catA, phase
print('GRINDING GBC: ',fr, ', Lu_max: ', length, ', Case: ', catA, ', Phase: ', phase, ', Trial: ', trial_no)

# amplitude of excitatory current from ANF
amp=4.76

# path to load the file with ANF spike times 
path=os.getcwd()

# # path to save GBC spike times
# path2='/scratch/michalz_root/michalz/mbudak/soundloc_mso_051220_expsyn/'
# # END INPUT VARIABLES

# load ANF spike times for left and right ear
length_Lu_max=length
length_Lu_min=low
length_Lh_max=1.0
length_Lh_min=1.0
# anf_left_spikes=np.load(path+'/'+fr+'/spikes_trunc_left_'+fr+'_'+catA+'_'+str(spl)+'dB_Lumax'+str(length_Lu_max)+'_Lumin'+str(length_Lu_min)+'_Lhmax'+str(length_Lh_max)+'_Lhmin'+str(length_Lh_min)+'.npy',allow_pickle=True)
# anf_left_spikes=np.array([np.array(i) for i in anf_left_spikes])
# anf_right_spikes=np.load(path+'/'+fr+'/spikes_trunc_right_'+fr+'_'+catA+'_'+str(spl)+'dB_Lumax'+str(length_Lu_max)+'_Lumin'+str(length_Lu_min)+'_Lhmax'+str(length_Lh_max)+'_Lhmin'+str(length_Lh_min)+'.npy',allow_pickle=True)
# anf_right_spikes=np.array([np.array(i) for i in anf_right_spikes]) + itd
# anf_left_spikes=np.load(path+'/'+fr+'/spikes_trunc_left_rand_'+fr+'_'+catA+'_'+str(0)+'_'+str(spl)+'dB_Lumax'+str(length_Lu_max)+'_Lumin'+str(length_Lu_min)+'_Lhmax'+str(length_Lh_max)+'_Lhmin'+str(length_Lh_min)+'.npy',allow_pickle=True)
# anf_left_spikes=np.array([np.array(i) for i in anf_left_spikes])
# anf_right_spikes=np.load(path+'/'+fr+'/spikes_trunc_right_rand_'+fr+'_'+catA+'_'+str(phase)+'_'+str(spl)+'dB_Lumax'+str(length_Lu_max)+'_Lumin'+str(length_Lu_min)+'_Lhmax'+str(length_Lh_max)+'_Lhmin'+str(length_Lh_min)+'.npy',allow_pickle=True)
# anf_right_spikes=np.array([np.array(i) for i in anf_right_spikes]) 
anf_left_spikes=np.load(path+'/'+fr+'/spikespcc_trunc_phase_noise_'+fr+'_'+catA+'_'+str(trial_no)+'_'+str(0)+'_'+str(spl)+'dB_Lumax'+str(length_Lu_max)+'_Lumin'+str(length_Lu_min)+'_Lhmax'+str(length_Lh_max)+'_Lhmin'+str(length_Lh_min)+'.npy',allow_pickle=True)[0]
anf_left_spikes=np.array([np.array(i) for i in anf_left_spikes])
anf_right_spikes=np.load(path+'/'+fr+'/spikespcc_trunc_phase_noise_'+fr+'_'+catA+'_'+str(trial_no)+'_'+str(phase)+'_'+str(spl)+'dB_Lumax'+str(length_Lu_max)+'_Lumin'+str(length_Lu_min)+'_Lhmax'+str(length_Lh_max)+'_Lhmin'+str(length_Lh_min)+'.npy',allow_pickle=True)[0]
anf_right_spikes=np.array([np.array(i) for i in anf_right_spikes])

#Electrical arameters               
c_m=12 
E_h=-43
E_k=-77
E_rest=-65
E_na=50
n_f=0.85
z_ss=0.5
q_10=5.2
T_10=31.62
g_na=4592.8
g_kht=275.6
g_klt=367.4
g_h=36.7
g_leak=3.7

E_ex=0
tau_ex=0.2

#Connections
no_anf=200
no_gbc=300
no_mso=300
    
anf_to_gbc=80 #used to be 40
gbc_to_mso=3

connections=connect_all(no_anf,no_gbc, no_mso, anf_to_gbc, gbc_to_mso, trial_no)

all_spikes=np.concatenate([np.concatenate(anf_left_spikes),np.concatenate(anf_right_spikes)])

#Time parameters
t_step=0.005
tstart=0
tdur=max(all_spikes) 
t_end=tdur+tstart
t=np.arange(tstart, t_end, t_step)
t_ref=0.5

spikes_gbc_left=[]
spikes_gbc_right=[]
for gbc_order in range(start_no,stop_no,1):

	anf_to_gbc_left=connections[0][gbc_order].astype(int)
	anf_to_gbc_right=connections[1][gbc_order].astype(int)

	# '''#rectangular current
	# amp_stim=-600
	# t_stim=0.5
	# t_delay=15
	# t_ref=1.8
	# t_end=10
	# t=np.arange(0, t_delay+2*t_stim+t_end+t_ref, t_step)
	# I_stim=np.hstack(( np.zeros((t_delay/t_step)),amp_stim*np.ones(t_stim/t_step),np.zeros((t_ref/t_step)),amp_stim*np.ones(t_stim/t_step),np.zeros((t_end/t_step)) )).ravel()'''

	#Initial conditions
	Vm_left=np.ones(len(t))*-66.2
	m_left=np.ones(len(t))*0.0057
	h_left=np.ones(len(t))*0.9874
	w_left=np.ones(len(t))*0.5304
	z_left=np.ones(len(t))*0.46
	r_left=np.ones(len(t))*0.1305
	n_left=np.ones(len(t))*0.0085
	p_left=np.ones(len(t))*0.0013

	Vm_right=np.ones(len(t))*-66.2
	m_right=np.ones(len(t))*0.0057
	h_right=np.ones(len(t))*0.9874
	w_right=np.ones(len(t))*0.5304
	z_right=np.ones(len(t))*0.46
	r_right=np.ones(len(t))*0.1305
	n_right=np.ones(len(t))*0.0085
	p_right=np.ones(len(t))*0.0013

	spikes_gbc_left.append([])
	spikes_gbc_right.append([])

	g_ext_left=g_ex(t,np.concatenate(anf_left_spikes[anf_to_gbc_left]),tau_ex)
	g_ext_right=g_ex(t,np.concatenate(anf_right_spikes[anf_to_gbc_right]),tau_ex)

	for i in range(len(t)-1):
		#compute voltage of left GBCs        
		alpha_m_left=alpha_beta_m(Vm_left[i],q_10,0.36,49,-3)
		beta_m_left=alpha_beta_m(Vm_left[i],q_10,-0.4,58,20)
		alpha_h_left=gate_inf(Vm_left[i],68,3,-1)*2.4*q_10+gate_inf(Vm_left[i],61.3,1,-1)*0.8*T_10
		beta_h_left=gate_inf(Vm_left[i],21,-10,-1)*3.6*q_10

		w_inf_left=gate_inf(Vm_left[i],48,-6,-0.25)
		z_inf_left=gate_inf(Vm_left[i],71,10,-1)*(1-z_ss)+z_ss
		r_inf_left=gate_inf(Vm_left[i],76,7,-1)
		n_inf_left=gate_inf(Vm_left[i],15,-5,-0.5)
		p_inf_left=gate_inf(Vm_left[i],23,-6,-1)
					
		T_w_left=T(Vm_left[i],100,6,6,16,-45,1.5)        
		T_z_left=T(Vm_left[i],1000,1,20,1,-8,50)
		T_r_left=T(Vm_left[i],100000,237,12,17,-14,25)
		T_n_left=T(Vm_left[i],100,11,24,21,-23,0.7)
		T_p_left=T(Vm_left[i],100,4,32,5,-22,5)
			
		m_left[i+1]=m_left[i]+(t_step*(alpha_m_left*(1-m_left[i])-beta_m_left*m_left[i]))  
		h_left[i+1]=h_left[i]+(t_step*(alpha_h_left*(1-h_left[i])-beta_h_left*h_left[i]))                    
		w_left[i+1]=w_left[i]+((t_step*(q_10*(w_inf_left-w_left[i])))/T_w_left)                    
		z_left[i+1]=z_left[i]+((t_step*(q_10*(z_inf_left-z_left[i])))/T_z_left)                    
		r_left[i+1]=r_left[i]+((t_step*(q_10*(r_inf_left-r_left[i])))/T_r_left)                    
		n_left[i+1]=n_left[i]+((t_step*(q_10*(n_inf_left-n_left[i])))/T_n_left)                    
		p_left[i+1]=p_left[i]+((t_step*(q_10*(p_inf_left-p_left[i])))/T_p_left)                    

		I_leak_left=I(g_leak,1,1,1,1,Vm_left[i],E_rest)  
		I_na_left=I(g_na,m_left[i+1],h_left[i+1],3,1,Vm_left[i],E_na)
		I_klt_left=I(g_klt,w_left[i+1],z_left[i+1],4,1,Vm_left[i],E_k)
		I_h_left=I(g_h,r_left[i+1],1,1,1,Vm_left[i],E_h)
		I_kht_left=n_f*I(g_kht,n_left[i+1],1,2,1,Vm_left[i],E_k)+(1-n_f)*I(g_kht,p_left[i+1],1,1,1,Vm_left[i],E_k)
		I_ext_left=I_ex(g_ext_left[i],Vm_left[i], E_ex,amp)
		#         '''# if rectangular current is used
		# #        Vm_left[i+1]=Vm[i]-(t_step/c_m)*(I_leak+I_na+I_kht+I_klt+I_h+I_stim[i])'''
		Vm_left[i+1]=Vm_left[i]-(t_step/c_m)*(I_leak_left+I_na_left+I_kht_left+I_klt_left+I_h_left+I_ext_left)
		# Determine whether the voltage of SBC should result in spike
		if Vm_left[i+1]>=-20 and (spikes_gbc_left[gbc_order]==[] or t[i]-spikes_gbc_left[gbc_order][-1]>t_ref):
			spikes_gbc_left[gbc_order].append(t[i])

		#compute voltage of right GBCs        
		alpha_m_right=alpha_beta_m(Vm_right[i],q_10,0.36,49,-3)
		beta_m_right=alpha_beta_m(Vm_right[i],q_10,-0.4,58,20)
		alpha_h_right=gate_inf(Vm_right[i],68,3,-1)*2.4*q_10+gate_inf(Vm_right[i],61.3,1,-1)*0.8*T_10
		beta_h_right=gate_inf(Vm_right[i],21,-10,-1)*3.6*q_10

		w_inf_right=gate_inf(Vm_right[i],48,-6,-0.25)
		z_inf_right=gate_inf(Vm_right[i],71,10,-1)*(1-z_ss)+z_ss
		r_inf_right=gate_inf(Vm_right[i],76,7,-1)
		n_inf_right=gate_inf(Vm_right[i],15,-5,-0.5)
		p_inf_right=gate_inf(Vm_right[i],23,-6,-1)
					
		T_w_right=T(Vm_right[i],100,6,6,16,-45,1.5)        
		T_z_right=T(Vm_right[i],1000,1,20,1,-8,50)
		T_r_right=T(Vm_right[i],100000,237,12,17,-14,25)
		T_n_right=T(Vm_right[i],100,11,24,21,-23,0.7)
		T_p_right=T(Vm_right[i],100,4,32,5,-22,5)
			
		m_right[i+1]=m_right[i]+(t_step*(alpha_m_right*(1-m_right[i])-beta_m_right*m_right[i]))  
		h_right[i+1]=h_right[i]+(t_step*(alpha_h_right*(1-h_right[i])-beta_h_right*h_right[i]))                    
		w_right[i+1]=w_right[i]+((t_step*(q_10*(w_inf_right-w_right[i])))/T_w_right)                    
		z_right[i+1]=z_right[i]+((t_step*(q_10*(z_inf_right-z_right[i])))/T_z_right)                    
		r_right[i+1]=r_right[i]+((t_step*(q_10*(r_inf_right-r_right[i])))/T_r_right)                    
		n_right[i+1]=n_right[i]+((t_step*(q_10*(n_inf_right-n_right[i])))/T_n_right)                    
		p_right[i+1]=p_right[i]+((t_step*(q_10*(p_inf_right-p_right[i])))/T_p_right)                    

		I_leak_right=I(g_leak,1,1,1,1,Vm_right[i],E_rest)  
		I_na_right=I(g_na,m_right[i+1],h_right[i+1],3,1,Vm_right[i],E_na)
		I_klt_right=I(g_klt,w_right[i+1],z_right[i+1],4,1,Vm_right[i],E_k)
		I_h_right=I(g_h,r_right[i+1],1,1,1,Vm_right[i],E_h)
		I_kht_right=n_f*I(g_kht,n_right[i+1],1,2,1,Vm_right[i],E_k)+(1-n_f)*I(g_kht,p_right[i+1],1,1,1,Vm_right[i],E_k)
		I_ext_right=I_ex(g_ext_right[i],Vm_right[i], E_ex,amp)
		#         '''# if rectangular current is used
		# #        Vm_right[i+1]=Vm[i]-(t_step/c_m)*(I_leak+I_na+I_kht+I_klt+I_h+I_stim[i])'''
		Vm_right[i+1]=Vm_right[i]-(t_step/c_m)*(I_leak_right+I_na_right+I_kht_right+I_klt_right+I_h_right+I_ext_right)
				# Determine whether the voltage of GBC should result in spike
		if Vm_right[i+1]>=-20 and (spikes_gbc_right[gbc_order]==[] or t[i]-spikes_gbc_right[gbc_order][-1]>t_ref):
			spikes_gbc_right[gbc_order].append(t[i])
# Save spike times of SBC
# np.save(path+'/'+fr+'/spikes_gbc_left_'+fr+'_'+catA+'_'+str(spl)+'dB_Lumax'+str(length_Lu_max)+'_Lumin'+str(length_Lu_min)+'_Lhmax'+str(length_Lh_max)+'_Lhmin'+str(length_Lh_min)+'_start'+str(start_no)+'_stop'+str(stop_no)+'_trial'+str(trial_no)+'_itd'+str(itd),spikes_gbc_left)
# np.save(path+'/'+fr+'/spikes_gbc_right_'+fr+'_'+catA+'_'+str(spl)+'dB_Lumax'+str(length_Lu_max)+'_Lumin'+str(length_Lu_min)+'_Lhmax'+str(length_Lh_max)+'_Lhmin'+str(length_Lh_min)+'_start'+str(start_no)+'_stop'+str(stop_no)+'_trial'+str(trial_no)+'_itd'+str(itd),spikes_gbc_right)
np.save(path+'/'+fr+'/spikespcc_gbc_left_'+fr+'_'+catA+'_'+str(trial_no)+'_'+str(phase)+'_'+str(spl)+'dB_Lumax'+str(length_Lu_max)+'_Lumin'+str(length_Lu_min)+'_Lhmax'+str(length_Lh_max)+'_Lhmin'+str(length_Lh_min)+'_start'+str(start_no)+'_stop'+str(stop_no)+'_trial'+str(trial_no),spikes_gbc_left)
np.save(path+'/'+fr+'/spikespcc_gbc_right_'+fr+'_'+catA+'_'+str(trial_no)+'_'+str(phase)+'_'+str(spl)+'dB_Lumax'+str(length_Lu_max)+'_Lumin'+str(length_Lu_min)+'_Lhmax'+str(length_Lh_max)+'_Lhmin'+str(length_Lh_min)+'_start'+str(start_no)+'_stop'+str(stop_no)+'_trial'+str(trial_no),spikes_gbc_right)


	# '''plt.figure(1)           
	# plt.plot(t,m[0],linewidth=2,label='m')
	# plt.plot(t,h[0],linewidth=2,label='h')
	# plt.plot(t,w[0],linewidth=2,label='w')
	# plt.plot(t,z[0],linewidth=2,label='z')
	# plt.plot(t,r[0],linewidth=2,label='r')
	# plt.plot(t,n[0],linewidth=2,label='n')
	# plt.plot(t,p[0],linewidth=2,label='p')
	# plt.legend()

	# plt.figure(2)
	# plt.plot(t,Vm[0],linewidth=2)
	# plt.ylim(-80,50)
	# plt.show()'''
