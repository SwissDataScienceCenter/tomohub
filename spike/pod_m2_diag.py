"""Which transform maps the astra_torch FBP of a phantom onto the numpy reference? (dihedral group x angle sign, lamino-at-0 path and parallel2D path)"""
import itertools, numpy as np, torch
from tomohub import recon
from tomohub.synthetic import phantom_sinogram
w, true = 256, 130.3
ang = np.arange(0, 180, 0.5)
sino = phantom_sinogram(ang, w, true, rows=2)
ref = recon.fbp_rows(sino, ang, true, "ram-lak", 2.0, backend="numpy")
inside = recon.disk_mask(w, 0.8)
def tr(a, k, f, t):
    a = np.rot90(a, k)
    if f: a = a[::-1]
    return a.T if t else a
def best(img, name):
    res = []
    for k, f, t in itertools.product(range(4), (0, 1), (0, 1)):
        x = tr(img, k, f, t)
        res.append((np.corrcoef(ref[0][inside], x[inside])[0, 1], k, f, t))
    res.sort(reverse=True); print(name, "best (corr, rot90 k, flip, transpose):", [tuple(round(float(v), 3) for v in r) for r in res[:2]], flush=True)
for sign in (1, -1):
    g = recon.fbp_rows_astra(sino, sign * ang, true, "ram-lak", 2.0)
    best(g[0], f"lamino0 sign {sign}")
# parallel2D path
from astra_torch.parallel2D import fbp_reconstruction_masked as f2
dev = torch.device("cuda")
a = recon.pad_sinogram(recon.shift_columns(sino, true - (w - 1) / 2), 128)
for sign in (1, -1):
    v = f2(torch.from_numpy(np.ascontiguousarray(a[:, 0, :])).to(dev), sign * ang, vol_shape=(w + 256, w + 256), det_spacing_mm=1.0, filter_type="ram-lak", device=dev)
    v = v.float().cpu().numpy()[128:128 + w, 128:128 + w]
    best(v, f"parallel2D sign {sign}")
    print("   amplitude ratio", float(v[recon.disk_mask(w, 0.5)].mean() / ref[0][recon.disk_mask(w, 0.5)].mean()))
