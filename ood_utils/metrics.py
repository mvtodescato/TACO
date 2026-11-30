import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score



def compute_open_set_metrics(
    logits=None,
    query_labels=None,
    preds=None,
    confs=None,
):
    """
    Compute open-set recognition metrics for varying difficulty levels.
    """
    
    assert query_labels is not None, "query_labels cannot be None"
    assert (logits is not None) or (preds is not None and confs is not None), "Either logits or (preds and confs) must be provided"

    # --------------------------------------------------
    # Convert tensors → numpy
    # --------------------------------------------------
    if isinstance(query_labels, np.ndarray):
        labels_np = query_labels
    else:
        labels_np = query_labels.detach().cpu().numpy()
        
    if preds is not None and confs is not None:
        if isinstance(preds, np.ndarray):
            confidence = confs
        else:
            confidence = confs.detach().cpu().numpy()
            
        if isinstance(preds, np.ndarray):
            preds = preds
        else:
            preds = preds.detach().cpu().numpy()
        
        ood_scores = -confidence
        
    else:
        # convert to numpy only if they are not numpy arrays already (i.e. if logits is a tensor)
        if isinstance(logits, np.ndarray):
            logits_np = logits
        else:
            logits_np = logits.detach().cpu().numpy()

        confidence = np.max(logits_np, axis=1)   # higher → ID
        ood_scores = -confidence                 # higher → OOD
        preds = np.argmax(logits_np, axis=1)

    # --------------------------------------------------
    # Closed-set Accuracy (ID samples only: labels >= 0)
    # --------------------------------------------------
    id_mask = labels_np >= 0

    if np.sum(id_mask) > 0:
        accuracy = np.mean(preds[id_mask] == labels_np[id_mask])
    else:
        accuracy = 0.0

    results = {
        "Accuracy": accuracy
    }

    # --------------------------------------------------
    # Define OOD subsets
    # --------------------------------------------------
    ood_splits = {
        "All": labels_np < 0
    }

    # --------------------------------------------------
    # Compute metrics per split
    # --------------------------------------------------
    for split_name, ood_mask in ood_splits.items():
        
        # SAFETY CHECK: ROC/PR curves require at least 1 ID and 1 OOD sample.
        # We use float('nan') instead of None so downstream aggregations don't break.
        if np.sum(id_mask) == 0:
            results[f"{split_name}_AUROC"] = float('nan')
            results[f"{split_name}_FPR95"] = float('nan')
            print(f"Skipping OOD metrics for split '{split_name}' because there are no ID samples.")
            continue
        elif np.sum(ood_mask) == 0:
            skip_ood_metrics = True
        else:
            skip_ood_metrics = False

        # Filter to only include ID samples AND this specific split's OOD samples
        subset_mask = id_mask | ood_mask

        sub_conf = confidence[subset_mask]
        sub_ood = ood_scores[subset_mask]
        sub_preds = preds[subset_mask]
        
        # Copy labels to avoid modifying the original array
        sub_labels = labels_np[subset_mask].copy()

        # Normalize the OOD labels in this subset to -1. 
        sub_labels[sub_labels < 0] = -1 

        # Binary labels for standard sklearn metrics (ID = 1, OOD = 0)
        sub_true_y = (sub_labels != -1).astype(int)

        # -- FPR95 --
        fpr, tpr, thresholds = roc_curve(sub_true_y, sub_conf)
        idx = np.searchsorted(tpr, 0.95)
        
        if not skip_ood_metrics:
            # -- AUROC --
            auroc = roc_auc_score(sub_true_y, sub_conf)
            fpr95 = fpr[idx] if idx < len(fpr) else fpr[-1]
            print(f"FPR95 threshold: {thresholds[idx]}")
        
        # calculate accuracy for all samples predicted as ID at the FPR95 threshold
        id_mask_at_threshold = (sub_conf >= thresholds[idx])
        id_accuracy_at_threshold = np.mean(sub_preds[id_mask_at_threshold] == sub_labels[id_mask_at_threshold])
        acc_95_open = id_accuracy_at_threshold
        
        results[f"{split_name}_ACC95_open"] = acc_95_open

        if not skip_ood_metrics:
            # Append to results dict with the split prefix
            results[f"{split_name}_AUROC"] = auroc
            results[f"{split_name}_FPR95"] = fpr95
        else:
            results[f"{split_name}_AUROC"] = float('nan')
            results[f"{split_name}_FPR95"] = float('nan')
    return results




if __name__ == "__main__":
    # Example usage
    logits = np.random.rand(10, 5)  # 10 samples, 5 classes
    preds = np.argmax(logits, axis=1)
    confs = np.max(logits, axis=1)
    query_labels = np.array([0, 1, 2, 3, 4, -1, -1, -1, -1, -1])  # Last 5 are OOD samples
    results = compute_open_set_metrics(logits=logits, query_labels=query_labels)
    print(results)
    results = compute_open_set_metrics(preds=preds, confs=confs, query_labels=query_labels)
    print(results)