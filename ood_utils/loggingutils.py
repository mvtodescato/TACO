
import numpy as np
import os
import csv

def _dataset_name_for_csv(name):
    DATASET_ALIASES = {
        "ooddb_patternnet_0": "patternnet",
        "ooddb_dtd_0": "dtd",
        "ssb_cub": "cub",
        "ssb_fgvc_aircraft": "fgvc_aircraft",
        "ssb_stanford_cars": "stanford_cars",
        "ssb_cub_all": "cub",
        "ssb_fgvc_aircraft_all": "fgvc_aircraft",
        "ssb_stanford_cars_all": "stanford_cars",
    }
    return DATASET_ALIASES.get(name, name)

def _format_metric(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return 'NaN'
    return f"{float(v):.5f}"

def append_results_csv(csv_path, backbone, id_dataset, ood_dataset, results_dict):
    columns = {
        "backbone": backbone,
        "ID_dataset": _dataset_name_for_csv(id_dataset),
        "OOD_dataset": _dataset_name_for_csv(ood_dataset) if ood_dataset else "",
        "ID_acc": _format_metric(results_dict.get("Accuracy")),
        "ID_ACC95_open": _format_metric(results_dict.get("All_ACC95_open")),
        "OOD_AUROC": _format_metric(results_dict.get("All_AUROC")),
        "OOD_FPR95": _format_metric(results_dict.get("All_FPR95")),
    }
    out_dir = os.path.dirname(csv_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    write_header = (not os.path.exists(csv_path)) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(list(columns.keys()))
        writer.writerow(
            list(columns.values())
        )