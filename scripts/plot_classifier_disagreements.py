"""Figures of the images on which the two evaluation classifiers disagree (classifier robustness check).

Usage (from the repository root, after scripts/check_classifier_robustness.py):
    python3 scripts/plot_classifier_disagreements.py

For seed 0 and three cases (Trouser at generation 20 with 25% injection, Sandal at generation 0 and Bag at generation
20 without prevention), shows images that both classifiers, only B, or only A assign to the class, chosen at random
(fixed seed), each with both labels and confidences. Writes
results/fmnist/classifier_check/disagreements_<class>_seed0_large.png.
"""

import json
import sys
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
import numpy as np, torch, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from check_classifier_robustness import WideCNN, OUT
from src.classifier import load_classifier, predict
from src.fmnist_data import CLASS_NAMES, to_float
from src.image_metrics import label_images
torch.set_num_threads(8)
A,ia=load_classifier(); B=WideCNN(); B.load_state_dict(torch.load(OUT/'classifier_b.pt')); B.eval()
ta=ia['threshold']; tb=json.loads((OUT/'classifier_b.json').read_text())['threshold']
SHORT={'T-shirt/top':'T-shirt','Ankle boot':'Ankle boot'}
def lab(l,p): return f"off ({p:.2f})" if l<0 else f"{SHORT.get(CLASS_NAMES[l],CLASS_NAMES[l])} {p:.2f}"
cases=[('real_data_injection/x25',20,'Trouser','25% injection, generation 20'),
       ('no_prevention',0,'Sandal','no prevention, generation 0'),
       ('no_prevention',20,'Bag','no prevention, generation 20')]
rng=np.random.default_rng(0)
for c,g,name,desc in cases:
    x=np.load(f'results/fmnist/{c}/seed0/samples.npz')[f'eval_gen{g}']
    pa,_=predict(A,to_float(x)); pb,_=predict(B,to_float(x))
    la,lb=label_images(pa,ta),label_images(pb,tb); k=CLASS_NAMES.index(name)
    groups=[('both classifiers say '+name,np.flatnonzero((la==k)&(lb==k)),8),
            ('only B says '+name,np.flatnonzero((lb==k)&(la!=k)),16),
            ('only A says '+name,np.flatnonzero((la==k)&(lb!=k)),8)]
    groups=[(t,np.sort(rng.choice(i,min(n,len(i)),replace=False)),len(i)) for t,i,n in groups if len(i)]
    nrows=sum(int(np.ceil(len(s)/8)) for _,s,_ in groups)
    fig=plt.figure(figsize=(8*1.5,nrows*1.95+0.3*len(groups)+0.6))
    gs=fig.add_gridspec(nrows+len(groups),8,height_ratios=sum([[0.18]+[1]*int(np.ceil(len(s)/8)) for _,s,_ in groups],[]))
    r=0
    for t,sel,total in groups:
        ax=fig.add_subplot(gs[r,:]); ax.axis('off'); ax.text(0,0.2,f"{t}  ({len(sel)} shown at random of {total})",fontsize=11,weight='bold'); r+=1
        for j,i in enumerate(sel):
            ax=fig.add_subplot(gs[r+j//8,j%8]); ax.imshow(x[i],cmap='gray_r',vmin=0,vmax=255); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"A: {lab(la[i],pa[i].max())}\nB: {lab(lb[i],pb[i].max())}",fontsize=8.5)
        r+=int(np.ceil(len(sel)/8))
    fig.suptitle(f"Seed 0, {desc}: {name}. Labels with confidence (highest class probability); off = below threshold (A {ta:.3f}, B {tb:.3f})",fontsize=11)
    fig.tight_layout(); out=OUT/f'disagreements_{name.lower()}_seed0_large.png'; fig.savefig(out,dpi=110); plt.close(fig); print(out)
