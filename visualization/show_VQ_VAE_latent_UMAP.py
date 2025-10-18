import os
import umap
import tifffile
import torch
import numpy as np
import matplotlib.pyplot as plt
from myClasses import myNets

imgloss = myNets.DiffImageLoss(scaling=1.0, norm=True, lossfunc=torch.nn.functional.mse_loss)
enc = myNets.ConvDown(1, 64, [32, 64, 64], doubleconv=True, batchnorm=True)
dec = myNets.ConvUp(64, 1, [64, 64, 32], doubleconv=True, last_act_sig=False)
model = myNets.VQ_VAE(enc, dec, (1, 64, 64), imageloss=imgloss, num_embeddings=700, codebook_refresh_period=100,codebook_usage_threshold=1)

model.load_state_dict(torch.load("../state_dicts/VQ_VAE_small_sd2.pth"))

#the codebook
codebook=model.vq.embedding.weight.detach()

n_codes = codebook.shape[0]
embedding_dim = codebook.shape[1]
sequence_length = 64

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
        vectors[i].append(
            model.get_indices(entries[i][j].to(device)).detach().cpu().squeeze()
        )

flat_vectors=[]
for i in range(len(entries)):
    for j in range(len(entries[i])):
        flat_vectors.append(vectors[i][j])

flat_vectors=torch.stack(flat_vectors)
# Convert to NumPy
flat_vectors_np = flat_vectors.numpy()
dashape=flat_vectors_np.shape
flat_vectors_np=flat_vectors_np.reshape(dashape[0],dashape[1]*dashape[2])
codebook_np = codebook.cpu().numpy()


def codebook_distance(a, b):
    a_embeds = codebook_np[a.astype(int)]  # shape: (64, embedding_dim)
    b_embeds = codebook_np[b.astype(int)]
    return np.linalg.norm(a_embeds - b_embeds, axis=1).mean()  # returns a float

def make_metric(codebook_np):
    def dist(a, b):
        return codebook_distance(a, b)
    return dist

# UMAP with custom metric
reducer = umap.UMAP(metric=make_metric(codebook_np), n_components=2)
embedding = reducer.fit_transform(flat_vectors_np)

# Create labels: one label per vector based on class index
labels = []
for class_id, samples in enumerate(entries):
    labels.extend([class_id] * len(samples))
labels = np.array(labels)

# Plot with color by class
plt.figure(figsize=(8, 6))
scatter = plt.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap='tab10', s=30, alpha=0.8)
plt.title("VQ VAE latent indices projection")
plt.xlabel("UMAP dimension 1")
plt.ylabel("UMAP dimension 2")

# Optional: legend with class names
from matplotlib.patches import Patch
legend_handles = [Patch(color=plt.cm.tab10(i), label=cls) for i, cls in enumerate(classes)]
plt.legend(handles=legend_handles, title="Classes", bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()