from tqdm import tqdm
import cupy as cp
import faiss
import numpy as np
import torch
import torch.nn.functional as F
from cupyx.scipy.sparse import csr_matrix, diags, eye
from cupyx.scipy.sparse import linalg as s_linalg
import clip

def zeroshot_classifier(clip, model, classnames, templates):
    with torch.no_grad():
        zeroshot_weights = []
        for classname in classnames:
            texts = [template.format(classname) for template in templates]
            texts = clip.tokenize(texts).cuda()
            class_embeddings = model.encode_text(texts)
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            zeroshot_weights.append(class_embedding)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).cuda()
    return zeroshot_weights


def image_opt(feat, init_classifier, plabel, lr=10, iter=2000, tau_i=0.04, alpha=0.6):
    ins, dim = feat.shape
    val, idx = torch.max(plabel, dim=1)
    mask = val > alpha
    plabel[mask, :] = 0
    plabel[mask, idx[mask]] = 1
    base = feat.T @ plabel
    classifier = init_classifier.clone()
    pre_norm = float('inf')
    for i in range(0, iter):
        prob = F.softmax(feat @ classifier / tau_i, dim=1)
        grad = feat.T @ prob - base
        temp = torch.norm(grad)
        if temp > pre_norm:
            lr /= 2.
        pre_norm = temp
        classifier -= (lr / (ins * tau_i)) * grad
        classifier = F.normalize(classifier, dim=0)
    return classifier


def sinkhorn(M, tau_t=0.01, gamma=0, iter=20):
    row, col = M.shape
    P = F.softmax(M / tau_t, dim=1)
    P /= row
    if gamma > 0:
        q = torch.sum(P, dim=0, keepdim=True)
        q = q**gamma
        q /= torch.sum(q)
    for it in range(0, iter):
        # total weight per column must be 1/col or q_j
        P /= torch.sum(P, dim=0, keepdim=True)
        if gamma > 0:
            P *= q
        else:
            P /= col
        # total weight per row must be 1/row
        P /= torch.sum(P, dim=1, keepdim=True)
        P /= row
    P *= row  # keep each row sum to 1 as the pseudo label
    return P



def search_faiss(X, Q, k):
    res = faiss.StandardGpuResources()
    res.setDefaultNullStreamAllDevices()
    res.setTempMemory(0)
    s, knn = faiss.knn_gpu(res, Q, X, k, metric=faiss.METRIC_INNER_PRODUCT)

    return knn, s


def normalize_connection_graph(G):
    W = csr_matrix(G)
    W = W - diags(W.diagonal(), 0)
    S = W.sum(axis=1)
    S[S == 0] = 1
    D = cp.array(1.0 / cp.sqrt(S))
    D[cp.isnan(D)] = 0
    D[cp.isinf(D)] = 0
    D_mh = diags(D.reshape(-1), 0)
    Wn = D_mh * W * D_mh
    return Wn


def knn2laplacian(knn, s, alpha=0.99):
    N = knn.shape[0]
    k = knn.shape[1]
    row_idx = np.arange(N)
    row_idx_rep = np.tile(row_idx, (k, 1)).T
    knn_flat = knn.flatten("F")
    row_idx_rep_flat = row_idx_rep.flatten("F")
    sim_flat = s.flatten("F")
    valid_knn = np.where(knn_flat != -1)[0]
    knn_flat = cp.array(knn_flat[valid_knn])
    row_idx_rep_flat = cp.array(row_idx_rep_flat[valid_knn])
    sim_flat = cp.array(sim_flat[valid_knn])
    W = csr_matrix(
        (sim_flat, (row_idx_rep_flat, knn_flat)),
        shape=(N, N),
    )
    W = W + W.T
    Wn = normalize_connection_graph(W)
    L = eye(Wn.shape[0]) - alpha * Wn
    return L


def dfs_search(L, Y, tol=1e-6, maxiter=50, cast_to_numpy=True):
    out = s_linalg.cg(L, Y, tol=tol, maxiter=maxiter)[0]
    if cast_to_numpy:
        return cp.asnumpy(out)
    else:
        return out


def normalize(x):
    return F.normalize(torch.tensor(x), p=2, dim=1).cpu().numpy()


def accuracy(scores, labels):
    preds = np.argmax(scores, axis=1)
    acc = np.mean(100.0 * (preds == labels))
    return acc

def get_inmap_classifier(test_loader, model, dataset_classnames, imagenet_single_template, args):
    with torch.no_grad():
        image_feat = []
        image_label = []
        for i, (images, target) in enumerate(test_loader):
            images = images.cuda()
            target = target.cuda()
            image_features = model.encode_image(images)
            image_feat.append(F.normalize(image_features, dim=1))
            image_label.append(target)
    image_feat = torch.cat(image_feat, dim=0)
    image_label = torch.cat(image_label, dim=0)
    n = len(image_label)
    image_feat = image_feat.float() # can keep fp16 for efficiency on GPU

    #print('obtain text proxy')
    text_classifier = zeroshot_classifier(clip, model, dataset_classnames, imagenet_single_template)
    text_classifier = text_classifier.float()
    print(f"InMaP - Extracted text classifier shape: {text_classifier.shape}")
    logits_t = image_feat @ text_classifier
    #acc1 = cls_acc(logits_t, image_label, topk=(1, 5))
    #top1 = (acc1 / n) * 100
    #print(f"accuracy with text proxy: {acc1:.2f}")

    plabel = sinkhorn(logits_t, args.inmap_tau_t, args.inmap_gamma, args.inmap_iters_sinkhorn)

    image_classifier = image_opt(image_feat, text_classifier, plabel, args.inmap_lr, args.inmap_iters_proxy, args.inmap_tau_i, args.inmap_alpha)
    #logits_i = image_feat @ image_classifier
    #acc1 = cls_acc(logits_i, image_label, topk=(1, 5))
    print(f"InMaP - Extracted image classifier shape: {image_classifier.shape}")
    return image_classifier.cpu().numpy()


def voc_ap(rec, prec, true_num):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    return ap


def voc_mAP(imagessetfilelist, num, return_each=False):
    seg = imagessetfilelist
    gt_label = seg[:, num:].astype(np.int32)

    sample_num = len(gt_label)
    class_num = num
    tp = np.zeros(sample_num)
    fp = np.zeros(sample_num)
    aps = []

    for class_id in range(class_num):
        confidence = seg[:, class_id]
        sorted_ind = np.argsort(-confidence)
        sorted_label = [gt_label[x][class_id] for x in sorted_ind]

        for i in range(sample_num):
            tp[i] = sorted_label[i] > 0
            fp[i] = sorted_label[i] <= 0
        true_num = 0
        true_num = sum(tp)
        fp = np.cumsum(fp)
        tp = np.cumsum(tp)
        rec = tp / float(true_num)
        prec = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
        ap = voc_ap(rec, prec, true_num)
        aps += [ap]

    np.set_printoptions(precision=6, suppress=True)
    aps = np.array(aps) * 100
    mAP = np.mean(aps)
    if return_each:
        return mAP, aps
    return mAP