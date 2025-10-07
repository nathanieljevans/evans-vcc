from vcc.datasets.AdataCollection import AdataCollection


def load_annc(root, nvars=1024, log1p=True, get_style='cf_mlm'): 
    
    rp_ess_k562_req_map = {
    'gene': 'gene_name',
    'pert': 'gene',
    'batch': None
    }

    rp_ess_rpe1_req_map = {
        'gene': 'gene_name',
        'pert': 'gene',
        'batch': None
    }

    vcc_train_req_map = {
        'gene': 'index',
        'pert': 'target_gene',
        'batch': None
    }

    hepg2_req_map = {
        'gene': 'gene_name',
        'pert': 'gene',
        'batch': None
    }

    jurkat_req_map = {
        'gene': 'gene_name',
        'pert': 'gene',
        'batch': None
    }

    k562_gwps_req_map = {
        'gene': 'gene_name',
        'pert': 'gene',
        'batch': None
    }


    annc = AdataCollection(return_n_vars=nvars, log1p=log1p, get_style=get_style)

    annc.register(adata_path    = f'{root}/K562_essential_raw_singlecell_01.h5ad', 
                req_map       = rp_ess_k562_req_map, 
                name          = 'rp_ess_k562')

    annc.register(adata_path    = f'{root}/rpe1_raw_singlecell_01.h5ad', 
                req_map       = rp_ess_rpe1_req_map, 
                name          = 'rp_ess_rpe1')

    annc.register(adata_path    = f'{root}/adata_Training.h5ad', 
                req_map       = vcc_train_req_map, 
                name          = 'vcc_train')

    annc.register(adata_path    = f'{root}/GSE264667_hepg2_raw_singlecell_01.h5ad', 
                req_map       = hepg2_req_map, 
                name          = 'hepg2')

    annc.register(adata_path    = f'{root}/GSE264667_jurkat_raw_singlecell_01.h5ad', 
                req_map       = jurkat_req_map, 
                name          = 'jurkat')

    annc.register(adata_path    = f'{root}/K562_gwps_raw_singlecell_01.h5ad', 
                req_map       = k562_gwps_req_map, 
                name          = 'k562_gwps') 

    return annc
