import numpy as np, scipy.ndimage as ndi, sys, time, json
from multiprocessing import Pool
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from skimage.measure import regionprops
V='/mydata/sdate/shared/recode/volumes/hourglass_bottom_500us/'
O='/mydata/sdate/shared/tomohub/imports/hourglass_bottom_500us/full/'
PX=2.75; N=672; R=0.40*N
yy,xx=np.mgrid[:N,:N]; r2=(yy-N/2)**2+(xx-N/2)**2; disc=r2<R*R
edges=np.arange(16,167,6)
def otsu_from_hist(h,c):
    w=np.cumsum(h); w2=w[-1]-w; m=np.cumsum(h*c); mu=m[-1]
    with np.errstate(all='ignore'): s=(m/w-(mu-m)/w2)**2*w*w2
    return c[np.nanargmax(s)]
def grains(m):
    m=ndi.binary_fill_holes(m); m=ndi.binary_opening(m,structure=np.ones((3,3)))
    d=ndi.distance_transform_edt(m); ds=ndi.gaussian_filter(d,2.0)
    pk=peak_local_max(ds,min_distance=6,threshold_abs=3,labels=ndi.label(m)[0],exclude_border=False)
    mk=np.zeros(m.shape,np.int32); mk[tuple(pk.T)]=np.arange(1,len(pk)+1)
    return watershed(-ds,mk,mask=m)
def work(args):
    name,z,thr=args
    v=np.load(V+name+'.npy',mmap_mode='r'); sl=np.asarray(v[z])
    m=(sl>thr)&disc
    lab=grains(m); size=np.zeros(m.shape,np.float32); D=[]
    for p in regionprops(lab):
        cy,cx=p.centroid
        if p.area<20 or (cy-N/2)**2+(cx-N/2)**2>(R-30)**2: continue
        if (r2[lab==p.label]>=R*R).any(): continue
        d=p.equivalent_diameter_area*PX; D.append(d)
        k=np.clip(np.searchsorted(edges,d,side='right')-1,0,len(edges)-2)
        size[lab==p.label]=(edges[k]+edges[k+1])/2
    return z,m,size,np.array(D,np.float32)
if __name__=='__main__':
    import os; os.makedirs(O,exist_ok=True)
    names=sys.argv[1:]; info={}
    with Pool(24) as pool:
        for name in names:
            t0=time.time(); v=np.load(V+name+'.npy',mmap_mode='r')
            h=np.zeros(512); lo,hi=-0.01,0.02; edg=np.linspace(lo,hi,513)
            for z in range(v.shape[0]): h+=np.histogram(np.asarray(v[z])[disc],bins=edg)[0]
            c=(edg[:-1]+edg[1:])/2; thr=float(otsu_from_hist(h,c))
            mask=np.lib.format.open_memmap(O+f'mask_{name}.npy','w+',np.float32,v.shape)
            size=np.lib.format.open_memmap(O+f'grainsize_{name}.npy','w+',np.float32,v.shape)
            Ds=[None]*v.shape[0]
            for z,m,s,D in pool.imap_unordered(work,[(name,z,thr) for z in range(v.shape[0])],chunksize=2):
                mask[z]=m; size[z]=s; Ds[z]=D
            mask.flush(); size.flush(); D=np.concatenate(Ds)
            np.savez(O+f'diam_{name}.npz',d=D,per_slice=np.array([len(x) for x in Ds]))
            info[name]={'otsu':thr,'n_grains_2d':int(len(D)),'median_um':float(np.median(D)),'mean_um':float(D.mean()),'p10':float(np.percentile(D,10)),'p90':float(np.percentile(D,90)),'fg_fraction_disc':float(np.mean([mask[z][disc].mean() for z in range(0,256,16)]))}
            print(name,info[name],'%.0fs'%(time.time()-t0),flush=True)
    json.dump(info,open(O+'summary.json','w'),indent=1)
