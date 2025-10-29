import numpy as np
from sklearn.metrics import r2_score
import scanpy as sc
from scipy.stats import ttest_ind


def compute_de_genes_vcc(x_pert, x_ctrl, alpha=0.05):
    """
    Compute differentially expressed genes using VCC DES approach with t-test.
    Uses Welch's t-test (vectorized, fast) with Benjamini-Hochberg FDR correction.
    
    Note: VCC officially uses Wilcoxon rank-sum test, but t-test is a good
    approximation and ~100x faster for large gene sets.
    
    Args:
        x_pert: (n_cells_pert, n_genes) array
        x_ctrl: (n_cells_ctrl, n_genes) array  
        alpha: Significance threshold (default 0.05)
    
    Returns:
        sig_genes: boolean array of significant genes
        fold_changes: log fold changes for each gene
    """
    n_genes = x_pert.shape[1]
    
    # Check for low variance genes to avoid numerical issues
    # If both groups have very low variance, the gene is not differentially expressed
    var_pert = np.var(x_pert, axis=0)
    var_ctrl = np.var(x_ctrl, axis=0)
    low_var_threshold = 1e-10
    low_var_mask = (var_pert < low_var_threshold) & (var_ctrl < low_var_threshold)
    
    # Initialize arrays
    t_stats = np.zeros(n_genes)
    p_values = np.ones(n_genes)  # Default to non-significant
    
    # Only run t-test on genes with sufficient variance
    if (~low_var_mask).any():
        t_stats[~low_var_mask], p_values[~low_var_mask] = ttest_ind(
            x_pert[:, ~low_var_mask], 
            x_ctrl[:, ~low_var_mask], 
            axis=0, 
            equal_var=False, 
            nan_policy='omit'
        )
    
    # Apply Benjamini-Hochberg FDR correction
    sorted_indices = np.argsort(p_values)
    sorted_pvals = p_values[sorted_indices]
    
    # BH correction: compare p[i] to alpha * (i+1) / n
    bh_critical = alpha * np.arange(1, n_genes + 1) / n_genes
    
    # Find significant genes
    sig_mask = np.zeros(n_genes, dtype=bool)
    for i in range(n_genes):
        if sorted_pvals[i] <= bh_critical[i]:
            sig_mask[sorted_indices[i]] = True
        else:
            break
    
    # Compute fold changes (for ranking when needed)
    mean_pert = x_pert.mean(axis=0)
    mean_ctrl = x_ctrl.mean(axis=0)
    
    # Log fold change: log2(mean_pert / mean_ctrl)
    # Add small epsilon to avoid division by zero
    epsilon = 1e-10
    fold_changes = np.log2((mean_pert + epsilon) / (mean_ctrl + epsilon))
    
    return sig_mask, fold_changes


def eval(adata_pred, adata_true, log1p=True, normalize_counts=True, count_target=1e5, verbose=False): 

    if normalize_counts:
        sc.pp.normalize_total(adata=adata_true, inplace=True)  # normalize to median ; WE CANT TOUCH THIS, assume normalized to median
        sc.pp.normalize_total(adata=adata_pred, target_sum=count_target, inplace=True)
    
    if log1p:
        sc.pp.log1p(adata_true)  # log-transform (log1p)
        sc.pp.log1p(adata_pred)  # log-transform (log1p)

    conditions = set(adata_true.obs['target_gene'].unique().tolist())
    conditions2 = set(adata_pred.obs['target_gene'].unique().tolist())
    assert conditions == conditions2, f'there are different conditions in the true and predicted data: {conditions} != {conditions2}'

    if hasattr(adata_true.X, 'toarray'):
        xc = adata_true[adata_true.obs['target_gene'] == 'non-targeting'].X.toarray()  
        xhatc = adata_pred[adata_pred.obs['target_gene'] == 'non-targeting'].X.toarray()
    else:
        xc = adata_true[adata_true.obs['target_gene'] == 'non-targeting'].X
        xhatc = adata_pred[adata_pred.obs['target_gene'] == 'non-targeting'].X

    true_mean_vectors = {'non-targeting': xc.mean(0)}
    pred_mean_vectors = {'non-targeting': xhatc.mean(0)}

    maes = []; r2s = []; rs = []; norm_deltas = []; norm_delta_hats = []
    des_scores = []
    
    for targ in conditions:

        if targ == 'non-targeting':
            continue

        if hasattr(adata_true.X, 'toarray'):
            x = adata_true[adata_true.obs['target_gene'] == targ].X.toarray() 
        else:
            x = adata_true[adata_true.obs['target_gene'] == targ].X

        delta = (x.mean(0) - xc.mean(0)).ravel()
        norm_delta = np.linalg.norm(delta, 2)

        if hasattr(adata_pred.X, 'toarray'):
            xhat = adata_pred[adata_pred.obs['target_gene'] == targ].X.toarray()
        else:
            xhat = adata_pred[adata_pred.obs['target_gene'] == targ].X

        delta_hat = (xhat.mean(0) - xhatc.mean(0)).ravel()
        norm_delta_hat = np.linalg.norm(delta_hat, 2)

        true_mean_vectors[targ] = delta
        pred_mean_vectors[targ] = delta_hat

        if (np.std(delta_hat) > 0) or (np.std(delta) > 0):
            r = np.corrcoef(delta, delta_hat)[0, 1]
        else: 
            r = 0
        
        r2 = r2_score(delta, delta_hat) 
        mae = np.mean(np.abs(x.mean(0) - xhat.mean(0)))

        maes.append(mae)
        r2s.append(r2)
        rs.append(r)
        norm_deltas.append(norm_delta)
        norm_delta_hats.append(norm_delta_hat)


        # Compute VCC Differential Expression Score (DES)
        # Uses Wilcoxon rank-sum test with BH FDR correction
        sig_true, fc_true = compute_de_genes_vcc(x, xc, alpha=0.05)
        sig_pred, fc_pred = compute_de_genes_vcc(xhat, xhatc, alpha=0.05)
        
        n_true = sig_true.sum()
        n_pred = sig_pred.sum()
        
        # Get indices of significant genes
        true_genes = np.where(sig_true)[0]
        pred_genes = np.where(sig_pred)[0]
        
        if n_true == 0:
            # If no true DE genes, perfect score if no predicted genes, else 0
            des_k = 1.0 if n_pred == 0 else 0.0
        elif n_pred <= n_true:
            # Case 1: n_pred <= n_true
            # DES = |G_pred ∩ G_true| / n_true
            intersection = np.intersect1d(pred_genes, true_genes)
            des_k = len(intersection) / n_true
        else:
            # Case 2: n_pred > n_true
            # Select top n_true genes from G_pred by absolute fold change
            abs_fc_pred = np.abs(fc_pred[sig_pred])
            top_indices = np.argsort(abs_fc_pred)[-n_true:]  # Get top n_true indices
            top_genes = pred_genes[top_indices]
            
            # DES = |G_tilde_pred ∩ G_true| / n_true
            intersection = np.intersect1d(top_genes, true_genes)
            des_k = len(intersection) / n_true
        
        des_scores.append(des_k)

        if verbose:
            print(f'{targ} --> r = {r:.3f}, r2 = {r2:.3f}, mae = {mae:.3f}, norm_delta = {norm_delta:.3f}, norm_delta_hat = {norm_delta_hat:.3f}')
            print(f'         DES: n_true = {n_true}, n_pred = {n_pred}, DES_k = {des_k:.3f}')

    norm_corr = np.corrcoef(norm_deltas, norm_delta_hats)[0, 1]
    mae = np.mean(maes)
    r2 = np.mean(r2s)
    r = np.mean(rs)
    des = np.mean(des_scores)

    if verbose:
        print()
        print(f'norm_corr = {norm_corr:.2f}, mae = {mae:.2f}, r2 = {r2:.2f}, r = {r:.2f}')
        print(f'DES (VCC metric) = {des:.3f}')
        print()

    ####3
    pdss = []; ranks = []
    for targ in pred_mean_vectors.keys():
        if targ == 'non-targeting':
            continue

        # get l1 distances from predicted target to all true mean vectors 
        xhat_mu = pred_mean_vectors[targ] 

        # Use two lists to maintain deterministic ordering
        targets = []
        distances = []

        for targ2 in true_mean_vectors.keys(): 
            x_mu = true_mean_vectors[targ2] 
            dist = np.mean(np.abs(xhat_mu - x_mu))
            targets.append(targ2)
            distances.append(dist)

        # sort by distance (small to large) and get rank of true target
        # Use target name as secondary sort key to ensure deterministic ordering when distances are equal
        sorted_indices = sorted(range(len(targets)), key=lambda i: (distances[i], targets[i]))
        sorted_targets = [targets[i] for i in sorted_indices]
        rank = sorted_targets.index(targ) + 1  # +1 for 1-based ranking
        ranks.append(rank)
        N = len(targets) 

        pds = 1 - (rank - 1) / (N) 
        pdss.append(pds)

        if verbose:
            print(f'{targ} --> rank: {rank}, pds: {pds:.3f}')

    pds = np.mean(pdss)
    mrr = np.mean(1/np.array(ranks))

    if verbose:
        print()
        print(f'mean PDS: {pds:.3f}, mrr: {mrr:.3f}')

    return {
        'norm_corr': norm_corr, 
        'mae': mae, 
        'r2': r2, 
        'r': r, 
        'pds': pds, 
        'mrr': mrr,
        'des': des  # VCC Differential Expression Score
    }
