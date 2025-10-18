This is a demo of a project from the advanced neural networks course. 
The project consisted of:

* A localizer network to detect individual cells in the http://data.celltrackingchallenge.net/training-datasets/Fluo-N2DL-HeLa.zip Dataset.
* A VQ VAE autoencoder to encode and reconstruct cells from a latent representation.
* A VAE autoencoder for comparison.

The localizer was used to create a dataset of single isolated cell images to train the autoencoders on

This demo inlcudes
* A small excerpt of the dataset of single cell images. 
* Code for training the VQ VAE and VAE.
* Code for visualizing the reconstructions and latent spaces of the VQ VAE and VAE.

The state dict of the VAE was too large to be uploaded to github, it may instead be downloaded via this link: https://drive.google.com/file/d/1IGUk6EF7tiha64_MDEpR8tL_AE75axSs/view?usp=drive_link