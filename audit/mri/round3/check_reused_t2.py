from helpers import *
R=guard('A');matches=[]
for arm,base in [('original_crop_all',BASE),('full_frame_body',BASE/'round2')]:
 for k in [8,16]:
  for seed in [0,1,2]:
   for method in ['hard','soft_f1']:
    old=base/'T2SPIR'/f'transductive_k{k}_s{seed}'/f'{method}_packed.npy';new=OUT/'T2SPIR'/arm/f'k{k}_s{seed}'/f'N3_{method}_packed.npy';assert np.array_equal(np.load(old,mmap_mode='r'),np.load(new,mmap_mode='r'));matches.append(dict(old=str(old),new=str(new),exact=True))
dump(OUT/'reused_T2_check.json',dict(timestamp=stamp(),labels_read=False,matches=matches,reads=sorted(R)));print('24 T2 reused N3 prediction arrays match bit-for-bit')
