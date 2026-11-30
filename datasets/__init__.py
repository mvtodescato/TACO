import torchvision.transforms as tvs_trans

from ood_utils.datautils_ood import get_classnames, get_id_dataset, get_ood_dataset, get_dataloader

template = ['a photo of a {}.']

class Generic():

    def __init__(self, classnames):
        
        self.template = template
        self.classnames = classnames


interpolation_modes = {
    'nearest': tvs_trans.InterpolationMode.NEAREST,
    'bilinear': tvs_trans.InterpolationMode.BILINEAR,
}
class Convert:
    def __init__(self, mode='RGB'):
        self.mode = mode

    def __call__(self, image):
        return image.convert(self.mode)
    
def get_preprocessor(crop_mode="centercrop", image_size=224, norm_params=None):
    if crop_mode == "resize":
        tf_list = [
            Convert('RGB'),
            tvs_trans.Resize((image_size,image_size),
                                interpolation=interpolation_modes["bilinear"]),
            tvs_trans.ToTensor()
        ]
        
    elif crop_mode == "centercrop":
        tf_list = [
            Convert('RGB'),
            tvs_trans.Resize(image_size,
                                interpolation=interpolation_modes["bilinear"]),
            #tvs_trans.RandomCrop(image_size, padding=4),
            tvs_trans.CenterCrop(image_size),
            tvs_trans.ToTensor()
        ]
    if norm_params is not None:
        tf_list.append(tvs_trans.Normalize(mean=norm_params[0], std=norm_params[1]))
    else:
        tf_list.append(tvs_trans.Normalize(mean= [0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]))
    return tvs_trans.Compose(tf_list)


def get_all_dataloaders(cfg, crop_mode=None, preprocessor=None):
    dataset_name = cfg['dataset']
    assert preprocessor is not None
    preprocessor_eval = preprocessor if preprocessor is not None else get_preprocessor(crop_mode=crop_mode, image_size = 224, norm_params=None)
    if cfg['ood_datasets'] != None:
        eval_loader_kwargs = {
            'batch_size': cfg['batch_size'],
            'shuffle': False,
            'num_workers': 4,
            'drop_last': False,
            'pin_memory': True
        }
        
        print(f"Loading OOD dataset {cfg['ood_datasets']} txt files from: ", cfg['root_path_imglist'])
        ood_data = get_ood_dataset(cfg['dataset'], cfg['ood_datasets'], preprocessor_eval,data_root=cfg['root_path'], data_root_imglist=cfg['root_path_imglist'])
        ood_loader = get_dataloader(ood_data, eval_loader_kwargs)
    else:
        ood_loader = None
    dataset = None
    eval_loader_kwargs = {
        'batch_size': cfg['batch_size'],
        'shuffle': False,
        'num_workers': 4,
        'drop_last': False,
        'pin_memory': True
    }
    print(f"Loading ID dataset {cfg['dataset']} txt files from: ", cfg['root_path_imglist'])
    id_data = get_id_dataset(cfg['dataset'], preprocessor_eval,data_root=cfg['root_path'], data_root_imglist=cfg['root_path_imglist'])
    test_loader = get_dataloader(id_data, eval_loader_kwargs)
    
    classnames = get_classnames(cfg['dataset'], data_root=cfg['root_path_imglist'])
    
    dataset = Generic(classnames)


    return test_loader, dataset, ood_loader


