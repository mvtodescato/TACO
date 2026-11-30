import os
import random
import argparse
import numpy as np
from datasets import get_all_dataloaders
from utils import *
import random
from TACO.TACO import TACO_main
import open_clip
from zlap.zlap import zlap_transductive_inference
from ood_utils.metrics import *
from ood_utils.datautils_ood import DATA_INFO, DATA_INFO_RATIOTEST

clip_architecture_to_quickgelu = {
        'ViT-B-32': True,
        'ViT-B-16': True,
        'ViT-H-14': False,
        'ViT-L-14': True,
    }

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
    parser.add_argument('--lambda_ratio', default=0, type=float)
    parser.add_argument('--omega', default=0, type=int)
    parser.add_argument('--k', default=10, type=int)
    parser.add_argument('--results_path', default='./results/', type=str)
    parser.add_argument('--cache', default=False, action='store_true', help='Load cached features')
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--fps', default='conventional', type=str, choices=['random','conventional'])
    parser.add_argument('--logits_dir', default="./logits/", type=str, help='Directory containing the logits to load')
    parser.add_argument('--classifier', default='Frolic', type=str, help='Name of the classifier')
    parser.add_argument('--already_softmaxed', default=False, action='store_true', help='Indicates if the loaded logits are already softmaxed')
    args = parser.parse_args()

    return args


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



def main():
    # Setting configs and models

    cache_dir = './caches'
    os.makedirs(cache_dir, exist_ok=True)
    
    args = get_arguments()
    
    cfg = {'dataset': args.dataset}
    
    # Set lambda_ratio based on user input or defaults
    if args.lambda_ratio > 0:
        cfg['lambda_ratio'] = args.lambda_ratio
    elif args.dataset == 'imagenet1k':
        cfg['lambda_ratio'] = 0.1
    else:
        cfg['lambda_ratio'] = 0.2
    
    # Set omega based on user input or defaults
    if args.omega > 0:
        cfg['omega'] = args.omega
    elif args.dataset == 'imagenet1k':
        cfg['omega'] = 1000
    else:
        cfg['omega'] = 200

    os.makedirs(cache_dir, exist_ok=True)
    cfg['cache_dir'] = cache_dir
    cfg['load_cache'] = args.cache
    cfg['batch_size'] = args.batch_size
    cfg['k'] = args.k
    cfg['ood_datasets'] = args.ood_dataset
    cfg['fps'] = args.fps
    cfg['seed'] = args.seed
    cfg['root_path'] = args.root_path
    cfg['root_path_imglist'] = args.root_path_imglist
    cfg['clip'] = args.clip
    cfg['cupl_folder'] = args.cupl_folder
    cfg['classifier'] = args.classifier
    cfg['already_softmaxed'] = args.already_softmaxed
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


    all_metrics = {"Original CLIP (MCM T1)":metrics_clip}

    #load logits
    file_path = os.path.join(args.logits_dir, f"logits_{args.classifier}", f"logits_{args.classifier}_{cfg['dataset']}_{cfg['ood_datasets']}_{args.clip}_{cfg['backbone'].replace('/', '_')}_seed_{cfg['seed']}.pt")
    loaded_logits = torch.load(file_path, map_location="cpu")
    print(f"Loaded logits from {file_path} with shape {loaded_logits.shape}, type={loaded_logits.dtype}, device={loaded_logits.device}")
    if loaded_logits.dim() == 3 and loaded_logits.shape[0] == 1:
        loaded_logits = loaded_logits.squeeze(0)

    loaded_logits_metrics = compute_open_set_metrics(loaded_logits, test_labels)

    all_metrics.update({f"{cfg['classifier']} (loaded logits)": loaded_logits_metrics})

    conf, preds = TACO_main(loaded_logits, test_features, test_labels,
                            cfg)

    metrics1 = compute_open_set_metrics(preds = preds, confs = conf,query_labels = test_labels)

    all_metrics.update({f"{cfg['classifier']} + TACO": metrics1})

    # Create results directory if it doesn't exist
    os.makedirs(args.results_path, exist_ok=True)
    if cfg['cupl_folder'] is not None:
        cupl_text = '_CuPL'
    else:
        cupl_text = ''

    csv_file = f"{args.results_path}/taco_results_ID_" + str(cfg['dataset']) + "_OOD_" + str(cfg['ood_datasets']) + '_' + str(args.clip) + '_' + str(cfg['backbone']).replace("/","_") + '_' + '_' + str(set_name) + '_' + cupl_text + "_seed" + str(cfg['seed']) + ".csv"
    print(f"Saving results to {csv_file}")

    flattened_rows = []
    final_results = {
        f"{cfg['classifier']} classifier": all_metrics,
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
