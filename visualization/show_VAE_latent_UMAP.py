import os
import umap
import tifffile
import torch
import numpy as np
import matplotlib.pyplot as plt
from myClasses import myNets

imgloss=myNets.DiffImageLoss(scaling=1.0,norm=True,lossfunc=torch.nn.functional.l1_loss)
model=myNets.VAE(inputshape=(64,64),latent_dim=245,convchannels=[64,128,256],fc_layers=[2048,1024],beta=1.0)

model.load_state_dict(torch.load("../state_dicts/comp_VAE_sd_2.pth"))


#compute the index vectors
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model=model.to(device)
classes=["anaphase","binuclear","condensed","death","elongated","grape","map","metaphase","normal","prometaphase"]
class_cell_dir="../data/classified_cells"

entries=[]

for i,c in enumerate( classes):
    entries.append([])
    path=os.path.join(class_cell_dir,c)
    for f in os.listdir(path):
        if f.lower().endswith((".tif", ".tiff")):
            entries[i].append(
                torch.from_numpy(tifffile.imread(os.path.join(path,f))).unsqueeze(0).unsqueeze(0)
            )

vectors=[]

for i in range(len(entries)):
    vectors.append([])
    for j in range(len(entries[i])):
        mu=model.encode(entries[i][j].to(device))[0].detach().cpu().squeeze()
        vectors[i].append(
            mu
        )

flat_vectors=[]
for i in range(len(entries)):
    for j in range(len(entries[i])):
        flat_vectors.append(vectors[i][j])

flat_vectors=torch.stack(flat_vectors)
# Convert to NumPy
flat_vectors_np = flat_vectors.numpy()
dashape=flat_vectors_np.shape
print(dashape)
#flat_vectors_np=flat_vectors_np.reshape(dashape[0],dashape[1]*dashape[2])


# UMAP with custom metric
reducer = umap.UMAP(metric="euclidean", n_components=2)
embedding = reducer.fit_transform(flat_vectors_np)

# Create labels: one label per vector based on class index
labels = []
for class_id, samples in enumerate(entries):
    labels.extend([class_id] * len(samples))
labels = np.array(labels)

# Plot with color by class
plt.figure(figsize=(8, 6))
scatter = plt.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap='tab10', s=30, alpha=0.8)
plt.title("VAE latent vectors projection")
plt.xlabel("UMAP dimension 1")
plt.ylabel("UMAP dimension 2")

# Optional: legend with class names
from matplotlib.patches import Patch
legend_handles = [Patch(color=plt.cm.tab10(i), label=cls) for i, cls in enumerate(classes)]
plt.legend(handles=legend_handles, title="Classes", bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()