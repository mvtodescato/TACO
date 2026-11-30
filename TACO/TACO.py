from torch import dist
from .TransCLIP_utils import *
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import faiss


def generate_pseudo_shots(logits, num_shots=4):
    # Generates anchors and pseudo support set indices for each class based on the provided logits.
    K = logits.size(1)

    support_idxes = []
    top1_idxes = []

    for c in range(K):
        class_probs = logits[:, c]
        top_indices = torch.topk(class_probs.cuda(), k=num_shots, largest=True).indices.cpu()

        support_idx = top_indices[:num_shots]
        top1_idx = top_indices[0]
        support_idxes.extend(support_idx.cpu().tolist())
        top1_idxes.append(top1_idx.item())


    return support_idxes, top1_idxes


def get_support_data(z, k=10):
    # Identifies low-confidence samples to create a support set for OOD scoring.
    confidences, _ = torch.max(z, dim=1)

    bottom_conf_values, bottom_conf_indices = torch.topk(confidences.cuda(), k, largest=False)
    bottom_conf_values, bottom_conf_indices = bottom_conf_values.cpu(), bottom_conf_indices.cpu()

    return bottom_conf_indices


def fps_with_global_neighbors(
    ood_probs: torch.Tensor, 
    full_probs: torch.Tensor, 
    num_anchors: int, 
    n_closest: int, 
    fps: str = 'conventional',
    start_idx: int = 0,
) -> torch.Tensor:

    # This function performs Farthest Point Sampling (FPS) on the OOD features and finds the closest points in the full dataset for each anchor.
    N_ood = ood_probs.shape[0]
    device = ood_probs.device
    
    if num_anchors >= N_ood:
        raise ValueError(f"Requested {num_anchors} anchors, but there is only {N_ood} OOD candidates.")
        

    anchors_ood_idx = torch.zeros(num_anchors, dtype=torch.long, device=device)

    if fps == 'random':
        anchors_ood_idx = torch.randperm(N_ood, device=device)[:num_anchors]
    elif fps == 'conventional':
        anchors_ood_idx[0] = start_idx
        distances = torch.full((N_ood,), float('inf'), device=device)
        distances[start_idx] = 0.0

        for i in range(1, num_anchors):
            current_point = ood_probs[anchors_ood_idx[i - 1]]
            dist_to_current = torch.sum((ood_probs - current_point) ** 2, dim=-1)
            distances = torch.minimum(distances, dist_to_current)
            farthest_idx = torch.argmax(distances)
            anchors_ood_idx[i] = farthest_idx      

    # After selecting anchors from the OOD dataset, find the closest points in the full dataset for each anchor.
    anchor_features = ood_probs[anchors_ood_idx] 
    
    dist_matrix = torch.cdist(anchor_features.unsqueeze(0).to(device), full_probs.unsqueeze(0).to(device)).squeeze(0)
    
    anchors_full_idx = torch.argmin(dist_matrix, dim=1)
    
    dist_matrix.scatter_(1, anchors_full_idx.unsqueeze(1), float('inf'))
    
    _, closest_indices = torch.topk(dist_matrix.to(device), k=n_closest, largest=False, dim=1)

    combined = torch.cat([anchors_full_idx.unsqueeze(1), closest_indices], dim=1)
    
    final_selection = combined.flatten()
    
    return anchors_ood_idx, final_selection


def TACO_main(score, test_features, test_labels,cfg=None):
    print("Starting TACO module...")
    if cfg['already_softmaxed']:
        P = score.clone()
    else:
        # Transform the score to probabilities using softmax
        P = F.softmax(score, dim=1)
    
    original_P = P.clone()

    k_samples = cfg['k']

    probs = P.clone()

    print("Defining anchors and support set...")
    # Select anchors and support set indices for ID samples
    G_support_id, A_id = generate_pseudo_shots(
        logits=probs.cpu(),
        num_shots=k_samples
    )

    # Select anchors and support set indices for OOD samples
    if cfg['lambda_ratio'] > 1:
        n_samples = int(cfg['lambda_ratio'])
    else:
        n_samples = int(cfg['lambda_ratio'] * test_features.shape[0])
    

    ood_candidates = get_support_data(P, n_samples)

    print("OOD candidates: ", len(ood_candidates))
    true_labels = test_labels[ood_candidates]
    print("Number of true OOD samples in the candidates: ", len(true_labels[true_labels < 0]))

    ood_P = P[ood_candidates]

    A_ood, G_support_ood = fps_with_global_neighbors(ood_P, P, num_anchors=cfg['omega'], n_closest=k_samples-1, fps = cfg['fps'])
    A_ood = A_ood.cpu()
    print(len(A_ood), " anchors selected from OOD samples.")
    true_labels = test_labels[ood_candidates[A_ood]]
    
    print("Number of true OOD samples after FPS: ", len(true_labels[true_labels < 0]))

    A_ood = ood_candidates[A_ood].tolist()
    G_support_ood = G_support_ood.tolist()
    
    support_features = torch.cat((test_features[G_support_id], test_features[G_support_ood]), dim=0)

    predicted_list = []
    for i in range(len(A_id) + len(A_ood)):
        predicted_list.extend([i] * k_samples)
    predicted = torch.tensor(predicted_list)
    support_labels = torch.nn.functional.one_hot(predicted.long(), num_classes=len(A_id) + len(A_ood)).float()


    d = test_features.size(1)
    num_samples = test_features.size(0)
    test_features = test_features.cuda().float()
    support_features = support_features.squeeze().float()

    print("Calculating Z0...")
    # Recompute the probabilities using the anchors
    clip_logits_id = test_features @ test_features[A_id].T
    clip_logits_ood = test_features @ test_features[A_ood].T
    z = torch.cat((clip_logits_id, clip_logits_ood), dim=1)
    z = F.softmax(z, dim=1)
    z0 = z.clone()
    

    print("Refining Z")
    # Probability refinement using Gaussian Mixture Model (GMM) based on the support set and anchors.
    K = z.shape[1]

    max_iter = 10 
    std_init = 1 / d

    gamma_value, support_features, support_labels = get_parameters(support_labels, support_features)

    mu = init_mu(K, d, support_features, support_labels)

    std = init_sigma(d, std_init)

    adapter = Gaussian(mu=mu, std=std).cuda()

    for k in range(max_iter + 1):
        gmm_likelihood = adapter(test_features, no_exp=True)
        
        new_z = update_z(gmm_likelihood, z0, z, support_labels)[0:num_samples]
        z = new_z

        if k == max_iter:
            break

        adapter = update_mu(adapter, gamma_value, test_features, z, support_features, support_labels)

        adapter = update_sigma(adapter, gamma_value, test_features, z, support_features, support_labels)
    
    # OOD scoring based on the final probabilities
    ood_score = z[:, len(A_id):].sum(dim=1)  # Sum over OOD class probabilities
    
    # ID prediction
    id_preds = torch.argmax(original_P, dim=1)
    
    
    return -ood_score, id_preds