import os
import random
import argparse
import numpy as np
from datasets import get_all_dataloaders
from utils import *
import random
from TACO.TACO import TACO_main
import open_clip
from zlap.zlap import zlap_transductive_inference, inmap_only
from ood_utils.metrics import *
from TransCLIP.TransCLIP import TransCLIP_solver
from ood_utils.datautils_ood import DATA_INFO, DATA_INFO_RATIOTEST



id_dataset_names = set(list(DATA_INFO.keys()) + list(DATA_INFO_RATIOTEST.keys()))
ood_dataset_names = []
for id_name in id_dataset_names:
    if id_name in DATA_INFO and DATA_INFO[id_name].get('ood') is not None:
        ood_dataset_names.extend(DATA_INFO[id_name]['ood']['test'].keys())
    if id_name in DATA_INFO_RATIOTEST and DATA_INFO_RATIOTEST[id_name].get('ood') is not None:
        ood_dataset_names.extend(DATA_INFO_RATIOTEST[id_name]['ood']['test'].keys())
ood_dataset_names = set(ood_dataset_names)

def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',
                        default='ooddb_dtd_0',
                        help='ID Dataset name',
                        type=str,
                        choices=list(id_dataset_names)
                        )
    parser.add_argument('--ood_dataset',
                        default='ooddb_dtd_0',
                        help='OOD Dataset name',
                        type=str,
                        choices=list(ood_dataset_names)
                        )
    parser.add_argument('--clip', default='openai', type=str, choices=['openai', 'openclip'])
    parser.add_argument('--root_path', default='./datasets', type=str)
    parser.add_argument('--root_path_imglist', default='./datasets', type=str)
    parser.add_argument('--seed', default=1, type=int)
    parser.add_argument('--backbone', default='ViT-B/16', type=str)
    parser.add_argument('--cupl_folder', default=None, type=str)
    parser.add_argument('--results_path', default='./results/', type=str)
    parser.add_argument('--cache', default=False, action='store_true', help='Load cached features')
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--output_dir', default='./logits/', type=str, help='Directory to save the logits')
    args = parser.parse_args()

    return args


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



def main():

    cache_dir = './caches'
    os.makedirs(cache_dir, exist_ok=True)
    
    args = get_arguments()
    
    cfg = {'dataset': args.dataset}

    os.makedirs(cache_dir, exist_ok=True)
    cfg['cache_dir'] = cache_dir
    cfg['load_cache'] = args.cache
    cfg['batch_size'] = args.batch_size
    cfg['seed'] = args.seed
    cfg['root_path'] = args.root_path
    cfg['root_path_imglist'] = args.root_path_imglist
    cfg['clip'] = args.clip
    cfg['cupl_folder'] = args.cupl_folder
    cfg['ood_datasets'] = args.ood_dataset

    if cfg['clip'] == 'openai':
        cfg['backbone'] = args.backbone
        clip_model, preprocess = clip.load(cfg['backbone'])
        clip_model.cuda()
        clip_tokenizer = None
    elif cfg['clip'] == 'openclip':
        cfg['backbone'] = args.backbone
        pretrained = backbones_openclip[args.backbone]
        if "quickgelu" in cfg['backbone'] or (cfg['backbone'] in clip_architecture_to_quickgelu and clip_architecture_to_quickgelu[cfg['backbone']]):
            quickgelu=True
        else:
            quickgelu=False
        clip_model, _, preprocess = open_clip.create_model_and_transforms(cfg['backbone'], pretrained=pretrained, require_pretrained=True, force_quick_gelu=quickgelu, cache_dir="./cache/")
        clip_model.cuda()
        clip_tokenizer = open_clip.get_tokenizer(cfg['backbone'])
    else:
        raise Exception

    print("\nRunning configs.")
    
    print(cfg, "\n")

    set_random_seed(cfg['seed'])

    if cfg['ood_datasets'] is None:
        set_name = "Closed_set"
    else:
        set_name = "Open_set"


    # Load data and features
    print("Loading data and extracting features...")
    test_loader, dataset, ood_loader = get_all_dataloaders(cfg, preprocessor=preprocess)
    clip_model.eval()
    test_features, test_labels, clip_prototypes = get_all_features_static(
        cfg, test_loader, dataset, clip_model, clip_tokenizer, ood_loader, dataset_name=cfg['dataset'])
    del clip_model

    # Compute scores and metrics original CLIP

    scores_clip = test_features.cuda() @ clip_prototypes.cuda()
    scores_clip = scores_clip.squeeze(0)
    mcm_score = F.softmax(scores_clip, dim=1)
    metrics_clip = compute_open_set_metrics(mcm_score, test_labels)

    #Compute scores and metrics Zlap and Inmap+Zlap

    scores_zlap = zlap_transductive_inference(test_features.cuda(),clip_prototypes.cuda().squeeze(0),use_inmap = False)
    metrics_zlap = compute_open_set_metrics(scores_zlap, test_labels)
    save_dir = os.path.join(args.output_dir, "logits_zlap")
    os.makedirs(save_dir, exist_ok=True)
    torch.save(scores_zlap, os.path.join(save_dir, f"logits_zlap_{cfg['dataset']}_{cfg['ood_datasets']}_{args.clip}_{cfg['backbone'].replace('/', '_')}_seed_{cfg['seed']}.pt"))


    scores_inmap_zlap = zlap_transductive_inference(test_features.cuda(),clip_prototypes.cuda().squeeze(0),use_inmap = True)
    metrics_inmap_zlap = compute_open_set_metrics(scores_inmap_zlap, test_labels)
    save_dir = os.path.join(args.output_dir, "logits_inmap_zlap")
    os.makedirs(save_dir, exist_ok=True)
    torch.save(scores_inmap_zlap, os.path.join(save_dir, f"logits_inmap_zlap_{cfg['dataset']}_{cfg['ood_datasets']}_{args.clip}_{cfg['backbone'].replace('/', '_')}_seed_{cfg['seed']}.pt"))

    scores_inmap_only = inmap_only(test_features.cuda(),clip_prototypes.cuda().squeeze(0),use_inmap = True)
    metrics_inmap_only = compute_open_set_metrics(scores_inmap_only, test_labels)
    save_dir = os.path.join(args.output_dir, "logits_inmap_only")
    os.makedirs(save_dir, exist_ok=True)
    torch.save(scores_inmap_only, os.path.join(save_dir, f"logits_inmap_only_{cfg['dataset']}_{cfg['ood_datasets']}_{args.clip}_{cfg['backbone'].replace('/', '_')}_seed_{cfg['seed']}.pt"))

    scores_transclip, _ = TransCLIP_solver(None, None, None, None, test_features, test_labels,
                                clip_prototypes,0, cfg)
    metrics_transclip = compute_open_set_metrics(scores_transclip, test_labels)
    save_dir = os.path.join(args.output_dir, "logits_transclip")
    os.makedirs(save_dir, exist_ok=True)
    torch.save(scores_transclip, os.path.join(save_dir, f"logits_transclip_{cfg['dataset']}_{cfg['ood_datasets']}_{args.clip}_{cfg['backbone'].replace('/', '_')}_seed_{cfg['seed']}.pt"))

    all_metrics = {"Original CLIP (MCM T1)":metrics_clip,"Zlap": metrics_zlap, "Inmap+Zlap":metrics_inmap_zlap, "Inmap only": metrics_inmap_only, "TransCLIP": metrics_transclip}

    # Create results directory if it doesn't exist
    os.makedirs(args.results_path, exist_ok=True)
    if cfg['cupl_folder'] is not None:
        cupl_text = '_CuPL'
    else:
        cupl_text = ''

    csv_file = f"{args.results_path}/base_results_ID_" + str(cfg['dataset']) + "_OOD_" + str(cfg['ood_datasets']) + '_' + str(args.clip) + '_' + str(cfg['backbone']).replace("/","_") + '_' + '_' + str(set_name) + '_' + cupl_text + "_seed" + str(cfg['seed']) + ".csv"
    print(f"Saving results to {csv_file}")

    flattened_rows = []
    final_results = {
        "Base classifiers": all_metrics,
    }

    for experiment_group, methods_dict in final_results.items():
        
        for method_name, metrics in methods_dict.items():
            row = {
                "Experiment_Group": experiment_group,
                "Method": method_name,
                "CLIP_library": args.clip,
                "Backbone": cfg['backbone'],
                "ID_dataset": cfg['dataset'],
                "OOD_dataset": cfg['ood_datasets'],
                "Set": set_name
            }

            row.update(metrics)
            flattened_rows.append(row)

    df_final = pd.DataFrame(flattened_rows)
    df_print = pd.DataFrame(df_final, columns=['Method','ID_dataset','OOD_dataset','Accuracy','All_AUROC', 'All_FPR95', 'All_ACC95_open'])
    df_final.to_csv(csv_file, index=False)

    print(df_print)
    

if __name__ == '__main__':
    main()
