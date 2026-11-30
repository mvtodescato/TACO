from argparse import ArgumentParser
from zlap.utils_zlap import *
import cupy as cp
import numpy as np


def combine_separate_knns(
    knn_im2im,
    sim_im2im,
    knn_im2text,
    sim_im2text,
    num_classes,
):
    knn_im = knn_im2im + num_classes
    sim_im = sim_im2im

    knn = np.concatenate((knn_im, knn_im2text), axis=1)
    sim = np.concatenate((sim_im, sim_im2text), axis=1)

    return knn, sim


def create_separate_graph(features, clf, k):
    num_classes = clf.shape[0]
    assert k > 0
    k_im2im = min(k, features.shape[0])
    knn_im2im, sim_im2im = search_faiss(
        features, features, k=k_im2im
    )  # image2image search

    k_im2text = min(k, num_classes)
    knn_im2text, sim_im2text = search_faiss(
        clf, features, k=k_im2text
    )  # image2text search

    knn, sim = combine_separate_knns(
        knn_im2im,
        sim_im2im,
        knn_im2text,
        sim_im2text,
        num_classes,
    )

    knn_text = -1 * np.ones((num_classes, knn.shape[1]), dtype=knn.dtype)
    sim_text = np.zeros((num_classes, sim.shape[1]), dtype=sim.dtype)
    knn = np.concatenate((knn_text, knn), axis=0)
    sim = np.concatenate((sim_text, sim), axis=0)

    return knn, sim


def do_transductive_lp(features, clf, k, gamma, alpha, scale_sim=False):
    num_classes = clf.shape[0]
    knn, sim = create_separate_graph(features, clf, k)

    if scale_sim:
        xmin = np.min(sim[knn != -1])
        xmax = np.max(sim[knn != -1])
        sim = (sim - xmin) / (xmax - xmin)
    sim[sim < 0] = 0

    mask_knn = knn < num_classes
    sim[mask_knn] = sim[mask_knn] ** gamma
    L = knn2laplacian(knn, sim, alpha)

    scores = cp.zeros((features.shape[0], num_classes))
    for idx in range(num_classes):
        Y = cp.zeros((L.shape[0],))
        Y[idx] = 1
        out = dfs_search(L, Y, cast_to_numpy=False)
        scores[:, idx] = out[num_classes:]

    return scores.get()

def inmap_only(
    image_features: torch.Tensor, 
    text_features: torch.Tensor, 
    use_inmap: bool = True,
    k: int = 5,
    gamma: float = 5.0,
    alpha: float = 0.3,
    inmap_kwargs: dict = None
) -> torch.Tensor:
    
    if inmap_kwargs is None:
        inmap_kwargs = {
            'lr': 10.0, 
            'iter_proxy': 2000, 
            'iter_sinkhorn': 20, 
            'tau_t': 0.01, 
            'tau_i': 0.04, 
            'alpha': 0.6, 
            'gamma': 0.0
        }
        

    img_feats = image_features.float()
    txt_feats = text_features.float()

    img_feats_c = img_feats.cuda()
    txt_feats_c = txt_feats.cuda()



    logits_t = img_feats_c @ txt_feats_c

    plabel = sinkhorn(
        logits_t, 
        tau_t=inmap_kwargs['tau_t'], 
        gamma=inmap_kwargs['gamma'], 
        iter=inmap_kwargs['iter_sinkhorn']
    )
    
    # Step B: Vision Proxy Optimization
    clf_tensor = image_opt(
        img_feats_c, 
        txt_feats_c, 
        plabel, 
        lr=inmap_kwargs['lr'], 
        iter=inmap_kwargs['iter_proxy'], 
        tau_i=inmap_kwargs['tau_i'], 
        alpha=inmap_kwargs['alpha']
    )
    
    # Transpose back to [C, d] for do_transductive_lp
    #clf_np = clf_tensor.T.cpu().numpy()

    scores_np = img_feats_c @ clf_tensor

    return scores_np


def zlap_transductive_inference(
    image_features: torch.Tensor, 
    text_features: torch.Tensor, 
    use_inmap: bool = True,
    k: int = 5,
    gamma: float = 5.0,
    alpha: float = 0.3,
    inmap_kwargs: dict = None
) -> torch.Tensor:
    
    if inmap_kwargs is None:
        inmap_kwargs = {
            'lr': 10.0, 
            'iter_proxy': 2000, 
            'iter_sinkhorn': 20, 
            'tau_t': 0.01, 
            'tau_i': 0.04, 
            'alpha': 0.6, 
            'gamma': 0.0
        }
        

    img_feats = image_features.float()
    txt_feats = text_features.float()
    # Move to GPU for InMaP operations if needed
    if use_inmap and not img_feats.is_cuda:
        img_feats_c = img_feats.cuda()
        txt_feats_c = txt_feats.cuda()
    else:
        img_feats_c = img_feats
        txt_feats_c = txt_feats

    # 2. Extract the Target Classifier Matrix
    if use_inmap:
        # Step A: Sinkhorn pseudo-label generation
        logits_t = img_feats_c @ txt_feats_c
        print(logits_t.shape)
        plabel = sinkhorn(
            logits_t, 
            tau_t=inmap_kwargs['tau_t'], 
            gamma=inmap_kwargs['gamma'], 
            iter=inmap_kwargs['iter_sinkhorn']
        )
        
        # Step B: Vision Proxy Optimization
        clf_tensor = image_opt(
            img_feats_c, 
            txt_feats_c, 
            plabel, 
            lr=inmap_kwargs['lr'], 
            iter=inmap_kwargs['iter_proxy'], 
            tau_i=inmap_kwargs['tau_i'], 
            alpha=inmap_kwargs['alpha']
        )
        
        # Transpose back to [C, d] for do_transductive_lp
        clf_np = clf_tensor.T.cpu().numpy()
        scale_sim = True  
    else:
        # Transpose back to [C, d]
        clf_np = txt_feats_c.T.cpu().numpy()
        scale_sim = False

    img_feats_np = img_feats.cpu().numpy()
    
    # 3. Graph Construction & Transductive Label Propagation
    scores_np = do_transductive_lp(
        features=img_feats_np, 
        clf=clf_np, 
        k=k, 
        gamma=gamma, 
        alpha=alpha, 
        scale_sim=scale_sim
    )
    
    return torch.tensor(scores_np)
