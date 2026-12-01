import numpy as np, scipy.ndimage as ndi, time, json, sys
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
F='/mydata/sdate/shared/tomohub/imports/hourglass_bottom_500us/full/'
name=sys.argv[1]; PX=2.75; N=672; R=0.40*N
t0=time.time()
m=np.load(F+f'mask_{name}.npy',mmap_mode='r')
c0,c1=int(N/2-R)-2,int(N/2+R)+2
m=np.asarray(m[:,c0:c1,c0:c1])>0
for z in range(m.shape[0]): m[z]=ndi.binary_fill_holes(m[z])
m=ndi.binary_opening(m,structure=np.ones((3,3,3)))
print(name,'mask',m.shape,'fg',m.mean(),'%.0fs'%(time.time()-t0),flush=True)
d=ndi.distance_transform_edt(m).astype(np.float32); ds=ndi.gaussian_filter(d,2.0); del d
print('edt done %.0fs'%(time.time()-t0),flush=True)
pk=peak_local_max(ds,min_distance=6,threshold_abs=3,exclude_border=False)
print('peaks',len(pk),'%.0fs'%(time.time()-t0),flush=True)
mk=np.zeros(m.shape,np.int32); mk[tuple(pk.T)]=np.arange(1,len(pk)+1)
lab=watershed(-ds,mk,mask=m); del ds,mk
print('watershed done %.0fs'%(time.time()-t0),flush=True)
n=lab.max(); ids=np.arange(1,n+1)
vol=ndi.sum(np.ones_like(lab,dtype=np.uint8),lab,ids)
com=np.array(ndi.center_of_mass(np.ones_like(lab,dtype=np.uint8),lab,ids))
H,W=m.shape[1:]; yy,xx=np.mgrid[:H,:W]; r2=((yy-H/2)**2+(xx-W/2)**2)
# grains touching the disc edge or the top/bottom of the stack are partial
edge2d=(r2>=(R-3)**2); touch=np.zeros(n+1,bool)
zmin=ndi.minimum(np.broadcast_to(np.arange(m.shape[0])[:,None,None],m.shape),lab,ids); zmax=ndi.maximum(np.broadcast_to(np.arange(m.shape[0])[:,None,None],m.shape),lab,ids)
rmax=np.zeros(n)
for z in range(m.shape[0]):
    l=lab[z]; e=np.unique(l[edge2d&(l>0)]); touch[e]=True
touch=touch[1:]|(zmin<=0)|(zmax>=m.shape[0]-1)
big=vol>=300      # >= ~ 5 px radius equivalent sphere volume
D=2*(3*vol/(4*np.pi))**(1/3)*PX
res={'name':name,'n_labels':int(n),'n_ge300vox':int(big.sum()),'n_complete':int((big&~touch).sum()),'n_touching_edge_or_ends':int((big&touch).sum()),
 'median_diam_um_complete':float(np.median(D[big&~touch])),'mean':float(D[big&~touch].mean()),'p10':float(np.percentile(D[big&~touch],10)),'p90':float(np.percentile(D[big&~touch],90)),'seconds':time.time()-t0}
print(json.dumps(res),flush=True)
np.savez(F+f'diam3d_{name}.npz',d=D[big&~touch].astype(np.float32),d_all=D[big].astype(np.float32))
json.dump(res,open(F+f'summary3d_{name}.json','w'),indent=1)
