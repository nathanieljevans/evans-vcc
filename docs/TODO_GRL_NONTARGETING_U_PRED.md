

latent space ~ u 

prob(non-targeting) ~ GRL( f(u) ) 

Goal: remove any signal in u based on the perturbation (approximation: non-targeting vs pert). u is only intended to capture cell state (like cycle). 



TODOs: 
- in @perceiverVAE.py write a gradient reversal layer and add a prediction head (binary classification)
- in @trainvae.py, add functionality to predict non-targeting. a) identify the non-targeting index 2) for each batch, make a y vector based on if is the non-targeting idx. c) add a loss term for BCE. Add logging for AUROC to print to console. 
- include GRL_weight into @config.py (vae workflow). This should be the lambda value for the GRL layer. 