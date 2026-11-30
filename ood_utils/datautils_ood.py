from PIL import Image
import torch

import torchvision.transforms as tvs_trans
from torch.utils.data import Dataset
import logging
import ast
import io
import traceback

import os
import random

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC

DATA_INFO_RATIOTEST = {
    'imagenet_p1': {
        'num_classes': 116,
        'id': {
            'test': {
                'data_dir': 'imagenet_1k/val',
                'imglist_path': 'benchmark_imglist/imagenet_protocols/imagenet_p1_test_id_samples.txt'
            }
        },
        'ood': {
            'test': {},
        }
    },
    'imagenet200': {
        'num_classes': 200,
        'id': {
            'test': {
                'data_dir': 'imagenet_1k/val/',
                'imglist_path': 'benchmark_imglist/imagenet200/test_imagenet200.txt'
            }
        },
        'ood': {
            'test': {},
        }
    }
}
for RATIOS in [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    for SEED in [1, 2, 3]:
        DATA_INFO_RATIOTEST['imagenet_p1']['ood']['test'][f'imagenet_p1_oodratio-{RATIOS}_seed-{SEED}'] = {
            'data_dir': 'imagenet_1k/val',
            'imglist_path': f'benchmark_imglist/oodratios/imagenet_p1_test_ood_samples_oodratio-{RATIOS}_seed-{SEED}.txt'
        }
        DATA_INFO_RATIOTEST['imagenet200']['ood']['test'][f'oodmix_oodratio-{RATIOS}_seed-{SEED}'] = {
            'data_dir': './',
            'imglist_path': f'benchmark_imglist/oodratios/oodmix_test_ood_samples_oodratio-{RATIOS}_seed-{SEED}.txt'
        }
    
DATA_INFO = {
    'imagenet_p1': {
        'num_classes': 116,
        'id': {
            'test': {
                'data_dir': 'imagenet_1k/val',
                'imglist_path': 'benchmark_imglist/imagenet_protocols/imagenet_p1_test_id_samples.txt'
            }
        },
        'ood': {
            'test': {
                'imagenet_p1_all': {
                    'data_dir': 'imagenet_1k/val',
                    'imglist_path': 'benchmark_imglist/imagenet_protocols/imagenet_p1_test_ood_samples.txt'
                },
            },
        }
    },
    'ssb_stanford_cars': {
        'num_classes': 98,
        'id': {
            'test': {
                'data_dir': 'StanfordCars/cars_test/',
                'imglist_path': 'benchmark_imglist/ssb/stanford_cars_test_id_samples.txt'
            }
        },
        'ood': {
            'test': {
                'ssb_stanford_cars_all': {
                    'data_dir': 'StanfordCars/cars_test/',
                    'imglist_path': 'benchmark_imglist/ssb/stanford_cars_test_ood_samples.txt'
                },
            },
        }
    },
    'ssb_cub': {
        'num_classes': 100,
        'id': {
            'test': {
                'data_dir': 'CUB_200_2011/CUB_200_2011/images_extracted/',
                'imglist_path': 'benchmark_imglist/ssb/cub_test_id_samples.txt'
            }
        },
        'ood': {
            'test': {
                'ssb_cub_all': {
                    'data_dir': 'CUB_200_2011/CUB_200_2011/images_extracted/',
                    'imglist_path': 'benchmark_imglist/ssb/cub_test_ood_samples.txt'
                },
            },
        }
    },
    'ssb_fgvc_aircraft': {
        'num_classes': 50,
        'id': {
            'test': {
                'data_dir': 'fgvc_aircraft/images/',
                'imglist_path': 'benchmark_imglist/ssb/fgvc_aircraft_test_id_samples.txt'
            }
        },
        'ood': {
            'test': {
                'ssb_fgvc_aircraft_all': {
                    'data_dir': 'fgvc_aircraft/images/',
                    'imglist_path': 'benchmark_imglist/ssb/fgvc_aircraft_test_ood_samples.txt'
                },
            },
        }
    },
    'imagenet200': {
        'num_classes': 200,
        'id': {
            'test': {
                'data_dir': 'imagenet_1k/val/',
                'imglist_path': 'benchmark_imglist/imagenet200/test_imagenet200.txt'
            }
        },
        'ood': {
            'test': {
                'ninco': {
                    'data_dir': 'ninco/',
                    'imglist_path': 'benchmark_imglist/ninco/test_ninco.txt'
                },
                'textures': {
                    'data_dir': 'textures/',
                    'imglist_path': 'benchmark_imglist/textures/test_textures.txt'
                },
                'openimage_o': {
                    'data_dir': 'openimage_o/',
                    'imglist_path': 'benchmark_imglist/openimage_o/test_openimage_o.txt'
                },
                'inaturalist': {
                    'data_dir': 'inaturalist/',
                    'imglist_path': 'benchmark_imglist/inaturalist/test_inaturalist.txt'
                },
                'ssb_hard': {
                    'data_dir': 'ssb_hard/',
                    'imglist_path': 'benchmark_imglist/ssb_hard/test_ssb_hard.txt'
                },
                'oodmix': {
                    'data_dir': './',
                    'imglist_path': 'benchmark_imglist/oodmix/imagenet1k_oodmix.txt'
                },
            },
        }
    },
    'ooddb_patternnet_0': {
        'num_classes': 19,
        'id': {
            'test': {
                'data_dir': 'PatternNet/',
                'imglist_path': 'benchmark_imglist/patternnet/ooddb_patternnet_id_0_test.txt'
            }
        },
    
        'ood': {
                'test': {
                    'datasets': ['ooddb_patternnet_0'],
                    'ooddb_patternnet_0': {
                        'data_dir': 'PatternNet/',
                        'imglist_path': 'benchmark_imglist/patternnet/ooddb_patternnet_ood_0_test.txt'
                    },
                },
            },
    },
    'ooddb_dtd_0': {
        'num_classes': 23,
        'id': {
            'test': {
                'data_dir': 'dtd/images/',
                'imglist_path': 'benchmark_imglist/dtd_fix/ooddb_dtd_id_0_test.txt'
            }
        },
    
        'ood': {
                'test': {
                    'datasets': ['ooddb_dtd_0'],
                    'ooddb_dtd_0': {
                        'data_dir': 'dtd/images/',
                        'imglist_path': 'benchmark_imglist/dtd_fix/ooddb_dtd_ood_0_test.txt'
                    },
                },
            },
    },
    'imagenet1k': {
        'num_classes': 1000,
        'id': {
            'test': {
                'data_dir': 'imagenet_1k/',
                'imglist_path': 'benchmark_imglist/imagenet1k/test_imagenet.txt'
            }
        },
    
        'ood': {
            'test': {
                'ninco': {
                    'data_dir': 'ninco/',
                    'imglist_path': 'benchmark_imglist/ninco/test_ninco.txt'
                },
                'textures': {
                    'data_dir': 'textures/',
                    'imglist_path': 'benchmark_imglist/textures/test_textures.txt'
                },
                'openimage_o': {
                    'data_dir': 'openimage_o/',
                    'imglist_path': 'benchmark_imglist/openimage_o/test_openimage_o.txt'
                },
                'inaturalist': {
                    'data_dir': 'inaturalist/',
                    'imglist_path': 'benchmark_imglist/inaturalist/test_inaturalist.txt'
                },
                'ssb_hard': {
                    'data_dir': 'ssb_hard/',
                    'imglist_path': 'benchmark_imglist/ssb_hard/test_ssb_hard.txt'
                },
                'oodmix': {
                    'data_dir': './',
                    'imglist_path': 'benchmark_imglist/oodmix/imagenet1k_oodmix.txt'
                }
            },
        }
    },
}

class BaseDataset(Dataset):
    def __init__(self, pseudo_index=-1, skip_broken=False, new_index='next'):
        super(BaseDataset, self).__init__()
        self.pseudo_index = pseudo_index
        self.skip_broken = skip_broken
        self.new_index = new_index
        if new_index not in ('next', 'rand'):
            raise ValueError('new_index not one of ("next", "rand")')

    def __getitem__(self, index):
        # in some pytorch versions, input index will be torch.Tensor
        index = int(index)

        # if sampler produce pseudo_index,
        # randomly sample an index, and mark it as pseudo
        if index == self.pseudo_index:
            index = random.randrange(len(self))
            pseudo = 1
        else:
            pseudo = 0

        while True:
            try:
                sample = self.getitem(index)
                break
            except Exception as e:
                if self.skip_broken and not isinstance(e, NotImplementedError):
                    if self.new_index == 'next':
                        new_index = (index + 1) % len(self)
                    else:
                        new_index = random.randrange(len(self))
                    logging.warn(
                        'skip broken index [{}], use next index [{}]'.format(
                            index, new_index))
                    index = new_index
                else:
                    logging.error('index [{}] broken'.format(index))
                    traceback.print_exc()
                    logging.error(e)
                    raise e

        #sample['index'] = index
        #sample['pseudo'] = pseudo
        return sample

    def getitem(self, index):
        raise NotImplementedError

class ImglistDataset(BaseDataset):
    def __init__(self,
                 name,
                 imglist_pth,
                 data_dir,
                 num_classes,
                 preprocessor,
                 data_aux_preprocessor,
                 maxlen=None,
                 dummy_read=False,
                 dummy_size=None,
                 **kwargs):
        super(ImglistDataset, self).__init__(**kwargs)

        self.name = name
        with open(imglist_pth) as imgfile:
            self.imglist = imgfile.readlines()
        self.data_dir = data_dir
        self.num_classes = num_classes
        self.preprocessor = preprocessor
        self.transform_image = preprocessor
        self.transform_aux_image = data_aux_preprocessor
        self.maxlen = maxlen

    def __len__(self):
        if self.maxlen is None:
            return len(self.imglist)
        else:
            return min(len(self.imglist), self.maxlen)

    def getitem(self, index):
        line = self.imglist[index].strip('\n')
        tokens = line.split(' ', 1)
        image_name, extra_str = tokens[0], tokens[1]
        if self.data_dir != '' and image_name.startswith('/'):
            raise RuntimeError('image_name starts with "/"')
        path = os.path.join(self.data_dir, image_name)
        sample = dict()
        sample['image_name'] = image_name
        kwargs = {'name': self.name, 'path': path, 'tokens': tokens}

        try:
            with open(path, 'rb') as f:
                content = f.read()
            filebytes = content
            buff = io.BytesIO(filebytes)
            
            image = Image.open(buff).convert('RGB')
            image_data = self.transform_image(image)
            
            # Extract label logic
            extras = ast.literal_eval(extra_str)
            try:
                # If extras is a dict
                label = extras.get('label', 0) 
            except AttributeError:
                # If extra_str was just a plain integer string
                label = int(extra_str)

            # Match the order: (images, target, image_name)
            return image_data, label, image_name

        except Exception as e:
            logging.error('[{}] broken'.format(path))
            raise e


def get_ood_dataset(id_name, ood_name, preprocessor, split="test", data_root='./datasets', data_root_imglist='./datasets', args=None):
    
    if ood_name in DATA_INFO[id_name]['ood'][split]:
        data_info = DATA_INFO[id_name]
    else:
        data_info = DATA_INFO_RATIOTEST[id_name]
    totensor_tf = tvs_trans.ToTensor()

    return ImglistDataset(
        name='_'.join((id_name, ood_name)),
        imglist_pth=os.path.join(data_root_imglist,
                                    data_info['ood'][split][ood_name]['imglist_path']),
        data_dir=os.path.join(data_root,
                                data_info['ood'][split][ood_name]['data_dir']),
        num_classes=data_info['num_classes'],
        preprocessor=preprocessor,
        data_aux_preprocessor=totensor_tf)
    
def get_id_dataset(id_name, preprocessor,split = "test", data_root='./datasets', data_root_imglist='./datasets', args=None):
    data_info = DATA_INFO[id_name]
    totensor_tf = tvs_trans.ToTensor()

    if args is None or args.data_mode == "standard":
        return ImglistDataset(
        name='_'.join((id_name, split)),
        imglist_pth=os.path.join(data_root_imglist,
                                    data_info['id'][split]['imglist_path']),
        data_dir=os.path.join(data_root,
                                data_info['id'][split]['data_dir']),
        num_classes=data_info['num_classes'],
        preprocessor=preprocessor,
        data_aux_preprocessor=totensor_tf)


def get_dataloader(dataset, loader_kwargs):
    return torch.utils.data.DataLoader(dataset, **loader_kwargs)

def build_test_loader(set_id, transform, data_root, batch_size, corruption=None, level=None, args=None):
    if set_id in ['imagenet_a', 'imagenet_sketch', 'imagenet_r', 'imagenetv2']:
        raise NotImplementedError
    elif set_id =='imagenet':
        raise NotImplementedError
    elif set_id =='imagenet_c':
        raise NotImplementedError 
    else:
        testset = get_id_dataset(set_id, transform, data_root=data_root)
        if args.include_ood:
            print(f"Including OOD data for dataset {set_id}")
            oodset = get_ood_dataset(set_id, args.ood_dataset, transform, data_root=data_root, split=args.ood_split)
            # combine id and ood dataset
            testset = torch.utils.data.ConcatDataset([testset, oodset])
    val_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)

    return val_loader

def get_classnames(id_name, ooddb_split="train",sanity_check=True, data_root="./datasets"):
        
    if id_name in ["imagenet200","imagenet1k"]:
        txt_path = f"{data_root}/benchmark_imglist/{id_name}/{id_name}_known_classnames.txt"
        with open(txt_path) as f:
            classes = f.readlines()
        classes = [c.strip() for c in classes]
        mapping = dict(zip(range(len(classes)), classes))
    elif id_name == "ooddb_patternnet_0":
        txt_path = f"{data_root}/benchmark_imglist/patternnet/{id_name}_known_classnames.txt"
        with open(txt_path) as f:
            classes = f.readlines()
        classes = [c.strip() for c in classes]
        mapping = dict(zip(range(len(classes)), classes))
    elif id_name == "ooddb_dtd_0":
        txt_path = f"{data_root}/benchmark_imglist/dtd_fix/{id_name}_known_classnames.txt"
        with open(txt_path) as f:
            classes = f.readlines()
        classes = [c.strip() for c in classes]
        mapping = dict(zip(range(len(classes)), classes))
    elif "ssb_" in id_name:
        id_name_truncated = id_name.split("ssb_")[1]
        txt_path = f"{data_root}/benchmark_imglist/ssb/{id_name_truncated}_known_classnames.txt"
        with open(txt_path) as f:
            classes = f.readlines()
        classes = [c.strip() for c in classes]
        mapping = dict(zip(range(len(classes)), classes))
    elif id_name in ["imagenet_p1"]:
        txt_path = f"{data_root}/benchmark_imglist/imagenet_protocols/{id_name}_known_classnames.txt"
        with open(txt_path) as f:
            classes = f.readlines()
        classes = [c.strip() for c in classes]
        mapping = dict(zip(range(len(classes)), classes))
    else:
        raise NotImplementedError(f"Dataset {id_name} not supported yet.")

    mapping ={k:v.replace("_"," ") for k,v in mapping.items()}

    if sanity_check:
        assert len(mapping) == DATA_INFO[id_name]["num_classes"], \
        f"Number of classes in mapping ({len(mapping)}) does not match number of classes in dataset ({DATA_INFO[id_name]['num_classes']})"
    return [mapping[i] for i in range(len(mapping))]

if __name__ == "__main__":
    # Example usage
    id_name = "ssb_stanford_cars"
    classnames = get_classnames(id_name, data_root="../datasets")
    print(classnames)
