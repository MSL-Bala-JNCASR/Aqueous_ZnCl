import json
from deepmd.infer.deep_dipole import DeepDipole
import numpy as np
import deepmd.env
import tensorflow as tf
import glob
import sys
import os

data_atomic_dipole_predicted=[]
data_atomic_dipole_gt=[]

paths_to_npy_files = sorted(
    [f for f in glob.glob(sys.argv[1] + "/*") if os.path.isdir(f)]
)
#paths_to_npy_files=['../1-data/training_data/Act-9/6/']
#paths_to_npy_files=['../1-data/130water-dw-wonnp10-1-04jul2024/train/npy/']

def redefine_atomtype(x_list):
	y=[]
	for i in range(len(x_list)):
		if x_list[i]=='H':
			y.append(0)
		if x_list[i]=='O':
			y.append(1)
		if x_list[i]=='Zn':
			y.append(2)			
		if x_list[i]=='Cl':
			y.append(3)	
	return y
	
dp = DeepDipole("model1/model.pb")
#print(paths_to_npy_files)


path_no=0
for i in paths_to_npy_files:
    path_no+=1
    print(path_no)
    type_map=np.loadtxt(i+"/type_map.raw", dtype=str)
    type_atoms=np.loadtxt(i+"/type.raw",dtype=int)
    coords=np.load(i+"/set.000/coord.npy")
    cells=np.load(i+"/set.000/box.npy")
    atom_types_assign=[]
    for j in range(len(type_atoms)):
    	atom_types_assign.append(type_map[type_atoms[j]])
    atype=redefine_atomtype(atom_types_assign)
    data_dip_predicted_all_frame=[]
    no_frames=0
    for l,n in zip(coords,cells):
    	no_frames+=1
    	print(no_frames)
    	with tf.device('/CPU:0'):
    		outputs = dp.eval(l, n, atype)
    	data_dip_predicted=[]
    	for j,k in zip(outputs[0],atype):
    		if k==1:
    			for m in j:
    				data_dip_predicted.append(m)
    	data_dip_predicted_all_frame.append(np.array(data_dip_predicted))	
    data_dip_gt=np.load(i+"/set.000/atomic_dipole.npy")
    data_atomic_dipole_predicted.append(np.array(data_dip_predicted_all_frame))
    data_atomic_dipole_gt.append(np.array(data_dip_gt))
    print(i)


data_atomic_dipole_predicted=np.array(data_atomic_dipole_predicted,dtype=object) 
data_atomic_dipole_gt=np.array(data_atomic_dipole_gt,dtype=object)
	
for i in range(len(data_atomic_dipole_gt)):
	for j in range(len(data_atomic_dipole_predicted[i])):
		diff=data_atomic_dipole_predicted[i][j]-data_atomic_dipole_gt[i][j]
		sum=0
		for k in diff:
			sum+=k
		print(sum/len(diff))
		
np.save(sys.argv[1]+"data_atomic_dipole_predicted.npy", np.array(data_atomic_dipole_predicted))
np.save(sys.argv[1]+"data_atomic_dipole_gt.npy", np.array(data_atomic_dipole_gt))

