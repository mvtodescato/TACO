import json
from tqdm import tqdm
import torch
import torch.nn.functional as F
import clip
import sys
import os 
import pandas as pd

backbones_openclip = {
    'RN50':'openai',
    'RN101':'openai',
    'ViT-B-16':'openai',
    'ViT-B-32':'openai',
    'ViT-L-14':'openai',
    'EVA02-B-16':'merged2b_s8b_b131k',
    'EVA02-E-14':'laion2b_s4b_b115k',
    'ViT-H-14-378-quickgelu':'dfn5b',
    'coca_ViT-B-32':'laion2b_s13b_b90k',
    'coca_ViT-L-14':'laion2b_s13b_b90k',
    'convnext_xxlarge':'laion2b_s34b_b82k_augreg_soup'
}

clip_architecture_to_quickgelu = {
        'ViT-B-32': True,
        'ViT-B-16': True,
        'ViT-H-14': False,
        'ViT-L-14': True,
    }

def get_prompt_file_path(cfg):
    # Get the path to the prompt file based on the dataset and configuration
    prompts_folder = f"{cfg['cupl_folder']}/mistral_prompts"
    if "imagenet" in cfg['dataset']:
        prompt_file = f"{prompts_folder}/imagenet1k_descriptions.json"
    elif "patternnet" in cfg['dataset']:
        prompt_file = f"{prompts_folder}/patternnet_descriptions.json"
    elif "dtd" in cfg['dataset']:
        prompt_file = f"{prompts_folder}/dtd_descriptions.json"
    elif "ssb_" in cfg['dataset']:
        dataset_name = cfg['dataset'].split("ssb_")[1]
        prompt_file = f"{prompts_folder}/{dataset_name}_descriptions.json"
    else:
        prompt_file = f"{prompts_folder}/{cfg['dataset']}_descriptions.json"
    return prompt_file


def clip_classifier(classnames, template, clip_model, clip_tokenizer=None, texts_in=None, cfg=None):
    # Get the path to the prompt file based on the dataset and configuration
    if cfg['cupl_folder'] is not None:
        prompt_file = get_prompt_file_path(cfg)
        with open(prompt_file, "r") as f:
            prompts_dict = json.load(f)

    # Generate class embeddings using CLIP        
    with torch.no_grad():
        clip_weights = []
        for ci, classname in enumerate(classnames):
            if isinstance(texts_in, list):
                texts = texts_in[ci]
            # Tokenize the prompts
            else:
                classname = classname.replace('_', ' ')

                if cfg['cupl_folder'] is not None:
                    templates = prompts_dict[classname]
                    texts = [t for t in templates]
                    # Sanity check for texts not being empty
                    if len(texts) == 0:
                        print(f"Warning: No prompts found for class '{classname}' in the prompt file. Using default template.")
                        texts = [t.format(classname)  for t in template]

                else:
                    texts = [t.format(classname)  for t in template]

            if clip_tokenizer is not None:
                texts = clip_tokenizer(texts).cuda()
            else:
                texts = clip.tokenize(texts, truncate=True).cuda()
        
            class_embeddings = clip_model.encode_text(texts)
            
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            if cfg['cupl_folder'] is not None:
                class_embeddings = class_embeddings.transpose(0,1)
                class_embedding = class_embeddings.mean(dim=1)
                class_embedding /= class_embedding.norm()
                class_embedding = class_embedding.unsqueeze(0)
                clip_weights.append(class_embedding)
            else:
                class_embeddings /= class_embeddings.norm(dim=1, keepdim=True)
                clip_weights.append(class_embeddings)
        clip_weights = torch.stack(clip_weights, dim=-1).cuda()
    return clip_weights



def get_all_features_static(cfg, test_loader, dataset, clip_model, clip_tokenizer=None, ood_loader=None, texts_in=None, dataset_name=None):
    # Get class embeddings using CLIP
    clip_prototypes = clip_classifier(dataset.classnames, dataset.template, clip_model, clip_tokenizer, texts_in=texts_in, cfg=cfg)
    
    # Load pre-extracted features if available, otherwise extract features using the CLIP model
    path_to_features_id = cfg['cache_dir'] + "/ID_" + str(cfg['dataset']) + "_" + str(cfg['clip']) + '_' + str(cfg['backbone']).replace("/", "_") + "_" + str(cfg['seed']) + "_f.pt"
    path_to_labels_id = cfg['cache_dir'] + "/ID_" + str(cfg['dataset']) + "_" + str(cfg['clip']) + '_' + str(cfg['backbone']).replace("/", "_") + "_" + str(cfg['seed']) + "_l.pt"
    path_to_features_ood = cfg['cache_dir'] + "/OOD_" + str(cfg['ood_datasets']) + "_" + str(cfg['clip']) + '_' + str(cfg['backbone']).replace("/", "_") + "_" + str(cfg['seed']) + "_f.pt"
    path_to_labels_ood = cfg['cache_dir'] + "/OOD_" + str(cfg['ood_datasets']) + "_" + str(cfg['clip']) + '_' + str(cfg['backbone']).replace("/", "_") + "_" + str(cfg['seed']) + "_l.pt"
    if cfg['load_cache'] and os.path.exists(path_to_features_id):
        test_features = torch.load(path_to_features_id)
        test_labels = torch.load(path_to_labels_id)
    else:
        test_features, test_labels = extract_features(cfg, clip_model, test_loader)
        torch.save(test_features, path_to_features_id)
        torch.save(test_labels, path_to_labels_id)
    
    if cfg['ood_datasets'] != None:
        if cfg['load_cache'] and os.path.exists(path_to_features_ood):
            ood_features = torch.load(path_to_features_ood)
            ood_labels = torch.load(path_to_labels_ood)
        else:
            ood_features, ood_labels = extract_features(cfg, clip_model, ood_loader)
            torch.save(ood_features, path_to_features_ood)
            torch.save(ood_labels, path_to_labels_ood)
        mask = test_labels >= 0
        filtered_features = test_features[mask]
        filtered_labels = test_labels[mask]
        print("Filtered known features shape:", filtered_features.shape)
        test_features = torch.cat((filtered_features, ood_features), dim=0)
        print("Combined test features shape:", test_features.shape)
        test_labels = torch.cat((filtered_labels, ood_labels), dim=0)

    return test_features, test_labels, clip_prototypes


def extract_features(cfg, clip_model, loader, n_views=1):
    # Extract features from the dataset using the CLIP model
    features, labels = [], []
    
    with torch.no_grad():
        
        for view in range(n_views):
            length = 0
            for i, (images, target, image_name) in enumerate(tqdm(loader)):
                if n_views == 1:
                    
                    images, target = images.cuda(), target.cuda()
                    
                    
                    image_features = clip_model.encode_image(images)
                    
                    image_features /= image_features.norm(dim=-1, keepdim=True)
                    
                    
                    features.append(image_features.cpu())
                    labels.append(target.cpu())
                else:
                    images, target = images.cuda(), target.cuda()
                    image_features = clip_model.encode_image(images)
                    image_features /= image_features.norm(dim=-1, keepdim=True)
                    if view == 0:
                        labels.append(target.cpu())
                        if i ==0:
                            mean_features = image_features
                        else:
                            mean_features = torch.cat((mean_features, image_features))
                    else:
                        mean_features[length:length+image_features.size(0)] += image_features
                        length += image_features.size(0)
                            
        if n_views > 1:
            mean_features = mean_features / n_views
            features = mean_features / mean_features.norm(dim=-1, keepdim=True)
            labels = torch.cat(labels)
        
        elif n_views==1:
            features, labels = torch.cat(features), torch.cat(labels)


    
    
    return features, labels

