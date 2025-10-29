# TODO 

- try different corruption approach (add config param); this should sample a subset of genes, add noise to only those genes (leaving some untouched). Number of genes corrupted and the noise level should vary. The bernoulli diffusion approx. should still work well, just select a subset of genes to corrupt. [high priority]. Done. 

- could try multistep diffusion during training, would need to use multistep at inference, which would slow it down a bit. [low priority]. Done. 

- implement EMA (see EMAManager.py)

- implement velocity 