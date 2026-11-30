from torch import dist
from .TransCLIP_utils import *
import time
import numpy as np
import sys
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.metrics import auc
from sklearn.metrics import precision_recall_curve, average_precision_score
from ood_utils.metrics import compute_open_set_metrics

def translate_indices(labels_tensor, index_mapping):

    device = labels_tensor.device

    max_index = max(index_mapping.keys()) + 1
    lookup = torch.full((max_index,), -1,
                        dtype=torch.long,
                        device=device)

    for old_idx, new_idx in index_mapping.items():
        lookup[old_idx] = new_idx

    return lookup[labels_tensor]


def compute_predictions_ood(ood_scores, query_labels):
    results = {}
    for ood_score_name, ood_score in ood_scores.items():
        #print(ood_score_name)
        if ood_score == None: continue
        metrics = compute_open_set_metrics(
            ood_score,
            query_labels
        )
        results.update({ood_score_name:metrics})
    return results

def TransCLIP_solver(support_features, support_labels, val_features, val_labels, query_features, query_labels,
                     clip_prototypes,acc=0.0,cfg=None, initial_prototypes=None, initial_predictions=None, verbose=True):

    cfg['gpt_path'] = None
    cfg['gpt_path_location'] = None

    cfg['gta'] = False
    start_time = time.time()
    

    original_query_features = query_features.clone()
    original_query_labels = query_labels.clone()
        

    d = query_features.size(1)
    num_samples = query_features.size(0)

    y_hat, query_features, query_labels, val_features, val_labels, support_features, support_labels, neighbor_index, clip_acc = \
        prepare_objects(query_features, query_labels,
                     val_features, val_labels,
                     support_features, support_labels,
                     clip_prototypes, initial_prototypes,
                     initial_predictions, verbose=verbose)
    
    """ K = len(torch.unique(query_labels)) - 3
    if cfg['closed_set']: 
        K += 3
    elif cfg['ood_datasets'] != None: 
        K += 2 """
    K = len(torch.unique(query_labels[query_labels>=0]))
    print(K)
    
    
    if cfg['gta']:
        print("GTA-CLIP")
        CLIP_cos_sim, CLIP_softmaxT1, CLIP_softmaxT100 = None, None, None
    else:
        print("CLIP and TransCLIP")
        clip_prototypes = clip_prototypes.cuda()
        
        CLIP_cos_sim = original_query_features.cuda() @ clip_prototypes
        CLIP_cos_sim = CLIP_cos_sim.squeeze(0)
        CLIP_softmaxT1 = F.softmax(CLIP_cos_sim, dim=1) 
        CLIP_softmaxT100 = F.softmax(CLIP_cos_sim*100, dim=1)
   
    

    max_iter = 10  # number of iterations
    std_init = 1 / d
    n_neighbors = 3
    best_val = -1  # to keep track in few-shot
    test_acc_at_best_val = -1  # to keep track in few-shot

    # Get hyperparameter ranges and prepare shots if any

    lambda_value, gamma_list, support_features, support_labels = get_parameters(support_labels, support_features)

    ##########
    # Z init #
    ##########

    y_hat, z = init_z(y_hat, softmax=False if initial_predictions is not None else True)

    ###########
    # MU init #
    ###########

    mu = init_mu(K, d, z, query_features, support_features, support_labels)

    ##############
    # SIGMA init #
    ##############

    std = init_sigma(d, std_init)

    adapter = Gaussian(mu=mu, std=std).cuda()

    ###################
    # Affinity matrix #
    ###################

    W = build_affinity_matrix(query_features, support_features, num_samples, n_neighbors)

    # Iterate over gamma (gamma = [0] in zero-shot):

    for idx, gamma_value in enumerate(gamma_list):

        for k in range(max_iter + 1):
            gmm_likelihood = adapter(query_features, no_exp=True)
            ############
            # Z update #
            ############

            new_z = update_z(gmm_likelihood, y_hat, z, W, lambda_value, n_neighbors, support_labels)[0:num_samples]
            z = new_z

            if k == max_iter:  # STOP
                acc = cls_acc(z, query_labels)
                if support_features is not None:  # Few-shot : validate gamma
                    acc_val = cls_acc(z[neighbor_index, :], val_labels)
                    if acc_val > best_val:
                        best_val = acc_val
                        test_acc_at_best_val = acc

                else:
                    acc = cls_acc(z, query_labels)
                break

            #############
            # MU update #
            #############

            adapter = update_mu(adapter, gamma_value, query_features, z, support_features, support_labels)

            ################
            # SIGMA update #
            ################

            adapter = update_sigma(adapter, gamma_value, query_features, z, support_features, support_labels)

    Z_score = z if z.shape[0] == len(original_query_features) else None
    gmm_likelihood_full = adapter(original_query_features.cuda().float(), no_exp=True) 
    mu = adapter.mu.squeeze(1)
    cos_sim = original_query_features.cuda().float() @ mu.T
    softmaxT1 = F.softmax(cos_sim, dim=1)
    softmaxT100 = F.softmax(cos_sim*100, dim=1)
    
    if CLIP_cos_sim == None:
        scores = {
            "GTA z" : Z_score,
            "GTA gmm" : gmm_likelihood_full,
            "GTA cos_sim" : cos_sim,
            "GTA softmaxT1" : softmaxT1,
            "GTA softmaxT100" : softmaxT100
        }
    else:
        scores = {
            "CLIP cos_sim" : CLIP_cos_sim,
            "CLIP softmaxT1" : CLIP_softmaxT1,
            "CLIP softmaxT100" : CLIP_softmaxT100,
            "TransCLIP z" : Z_score,
            "TransCLIP gmm" : gmm_likelihood_full,
            "TransCLIP cos_sim" : cos_sim,
            "TransCLIP softmaxT1" : softmaxT1,
            "TransCLIP softmaxT100" : softmaxT100
        }

    all_metrics = compute_predictions_ood(scores, original_query_labels)

    return z, all_metrics