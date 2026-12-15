"""Create manuscript figures from saved FISTA results and compute common metrics."""
from pathlib import Path
import csv
from PIL import Image
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'Figures'
DATA = ROOT/'Fluence Fitting'/'results'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})


def load(name):
    with np.load(DATA/name/'FISTA'/'fluence_fitting_arrays.npz') as f:
        return {k:f[k] for k in ('initial_dose_zyx','optimized_dose_zyx','target_mask_zyx',
                                  'initial_fluence_vu','optimized_fluence_vu','x_mm','y_mm','z_mm')}


def sections(axs, dose, target, title, vmax):
    coords = np.argwhere(target).mean(axis=0)
    z,y,x = np.rint(coords).astype(int)
    slices=[(dose[z],target[z]),(dose[:,y,:],target[:,y,:]),(dose[:,:,x],target[:,:,x])]
    for ax,(d,t),label in zip(axs,slices,('Axial','Coronal','Sagittal')):
        im=ax.imshow(d,origin='lower',extent=(-128,128,-128,128),cmap='inferno',vmin=0,vmax=vmax)
        ax.contour(np.arange(256)-127.5,np.arange(256)-127.5,t,levels=[.5],colors=['cyan'],linewidths=1)
        labels={'Axial':('x / LR (mm)','y / AP (mm)'),
                'Coronal':('x / LR (mm)','z / SI (mm)'),
                'Sagittal':('y / AP (mm)','z / SI (mm)')}
        xlabel,ylabel=labels[label]
        ax.set(xlim=(-40,40),ylim=(-40,40),title=label,xlabel=xlabel,ylabel=ylabel)
        ax.spines[['top','right']].set_visible(True)
    return im


def main():
    four,eight=load('4 Beams'),load('8 Beams')
    assert np.array_equal(four['target_mask_zyx'],eight['target_mask_zyx'])
    t=four['target_mask_zyx']
    vmax=max(float(d[k].max()) for d in (four,eight) for k in ('initial_dose_zyx','optimized_dose_zyx'))
    fig,axs=plt.subplots(1,3,figsize=(11,3.5),layout='constrained')
    im=sections(axs,four['optimized_dose_zyx'],t,'4 Beams',vmax)
    fig.colorbar(im,ax=axs,label='Relative dose surrogate',shrink=.8)
    fig.savefig(OUT/'Figure 7.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(2,4,figsize=(11,5.7),layout='constrained')
    vmaxf=float(four['optimized_fluence_vu'].max())
    for row,key in enumerate(('initial_fluence_vu','optimized_fluence_vu')):
        for col,label in enumerate(('AP','PA','LR','RL')):
            ax=axs[row,col]; im=ax.imshow(four[key][col],origin='lower',cmap='inferno',vmin=0,vmax=vmaxf)
            ax.set_title(label if row==0 else label+' optimized')
            ax.set_xlim(45,83);ax.set_ylim(45,83);ax.set_xticks([]);ax.set_yticks([])
    fig.colorbar(im,ax=axs.ravel().tolist(),label='Relative fluence',shrink=.8)
    fig.savefig(OUT/'Figure 8.png',dpi=180);plt.close(fig)
    # Eight directions, with two rows per state and a shared fluence scale.
    fig,axs=plt.subplots(4,4,figsize=(10,10),layout='constrained')
    vmax8=max(float(eight[k].max()) for k in ('initial_fluence_vu','optimized_fluence_vu'))
    for state,key in enumerate(('initial_fluence_vu','optimized_fluence_vu')):
        for beam,angle in enumerate(range(0,360,45)):
            row,col=state*2+beam//4,beam%4
            ax=axs[row,col]
            im=ax.imshow(eight[key][beam],origin='lower',extent=(-40,40,-40,40),
                         cmap='inferno',vmin=0,vmax=vmax8,interpolation='nearest')
            ax.set(xlim=(-20,20),ylim=(-5,35),
                   title=f'{angle}° · '+('initial' if state==0 else 'optimized'),
                   xlabel='u / BEV (mm)',ylabel='v / BEV (mm)')
    fig.colorbar(im,ax=axs.ravel().tolist(),label='Relative fluence',shrink=.8)
    fig.savefig(OUT/'Figure 11.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(11,6.7),layout='constrained')
    for row,data in enumerate((four,eight)):
        im=sections(axs[row],data['optimized_dose_zyx'],t,'',vmax)
        axs[row,0].text(-0.32,0.5,'4 Beams' if row==0 else '8 Beams',
            transform=axs[row,0].transAxes,rotation=90,ha='center',va='center',fontweight='bold')
    fig.colorbar(im,ax=axs.ravel().tolist(),label='Relative dose surrogate',shrink=.8)
    fig.savefig(OUT/'Figure 9.png',dpi=180);plt.close(fig)
    # Reuse the saved comparison figure. Remove only the title above the axes.
    source=DATA/'8 Beams'/'FISTA'/'dvh_comparison.png'
    with Image.open(source) as image:
        image.crop((0,65,image.width,image.height)).save(OUT/'Figure 10.png')
    rows=[]
    for label,data in [('4 Beams',four),('8 Beams',eight)]:
        d=data['optimized_dose_zyx']; v=d[t]; p=d>=10; tp=int((p&t).sum())
        rows.append(dict(beam=label,target_mean=float(v.mean()),d95=float(np.percentile(v,5)),
            v100=tp/int(t.sum()),paddick_ci=tp**2/(int(t.sum())*int(p.sum())),
            non_target_mean=float(d[~t].mean())))
    with (OUT/'optimization_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(rows)

if __name__=='__main__': main()
