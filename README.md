# TACO - Transductive Anchor-based CLIP for OOD detection
This is the official code-base for the paper "A transductive framework for boosting zero-shot out-of-distribution detection" ([arXiv](https://arxiv.org/abs/2612.02323)).

### Overview of TACO

![plot](TACO.png)

We propose TACO (**Transductive Anchor-based CLIP for OOD detection**), a versatile framework that can be integrated with existing zero-shot transductive classifiers (e.g. [ZLaP](https://github.com/vladan-stojnic/ZLaP)). TACO consistently boosts OOD detection performance by a large margin, especially when committing to a specific detection threshold. We validate TACO across a wide range of benchmarks (OpenOOD and more challenging open-set recognition datasets), showing the strong potential of transductive OOD detection.

### Preparation

Set-up a Conda environment following one of the two options.

**Option 1** (Python 3.10, older packages)
```bash
conda env create -f environment.yml
conda activate taco_env
```

**Option 2** (Python 3.12, more recent packages)
```bash
conda create -n taco_env -c pytorch -c nvidia -c rapidsai -c conda-forge python=3.12 pip libnvjitlink faiss-gpu-cuvs=1.15.1 -y
conda activate taco_env
pip install cupy-cuda13x

python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
micromamba install -c conda-forge mkl mkl-include -y
pip install -r requirements.txt
```

#### Datasets

All ID and OOD datasets used in our experiments are publicly available. To download the ID and OOD datasets, follow the instructions from the OpenOOD benchmark ([link](https://zjysteven.github.io/OpenOOD/)), the Semantic Shift Benchmark ([link](https://www.robots.ox.ac.uk/~vgg/research/osr/)) and the OODDB benchmark ([link](https://ooddb.github.io/)). All the file lists are included in this repo in the [benchmark_imglist](datasets/benchmark_imglist) folder, with the ID/OOD pairs defined in the [DATA_INFO dict from ood_utils](ood_utils/datautils_ood.py). Datasets should be downloaded into the dataset folder (or another single folder of your choice) with the following structure:

```bash
datasets
├── CUB_200_2011
│   ├── CUB_200_2011
│   │   └── images_extracted
├── fgvc_aircraft
│   └── images
├── imagenet_1k
│   └── val
├── inaturalist
│   └── inaturalist
│       └── images
├── ninco
│   └── ninco
│       ├── amphiuma_means
│       ├── aphanizomenon_flosaquae
│       └── ...
├── openimage_o
│   └── openimage_o
│       └── images
├── PatternNet
│   └── images
│       ├── airplane
│       ├── baseball_field
│       ├── basketball_court
│       └── ...
├── ssb_hard
│   └── ssb_hard
│       ├── n00470682
│       ├── n00474568
│       └── ...
├── StanfordCars
│   ├── cars_test
└── textures
    └── texture
        ├── banded
        ├── blotchy
        ├── braided
        └── ...
```

### Running TACO
 
We implement TACO in two steps: first we run the base classifiers to extract and save transductive classification logits, then we run TACO on top of a specfic base classifier. We include 4 already implemented base classifiers in this repo: TransCLIP, InMaP, ZLaP, InMaP+ZLaP (all 4 are included in the `save_logits.py` script). 
 
```bash
# Step 1: extract and save logits for an ID/OOD dataset pair
python save_logits.py --root_path <datasets_folder> --dataset imagenet1k --ood_dataset ninco   # basic prompt template
python save_logits.py --root_path <datasets_folder> --dataset imagenet1k --ood_dataset ninco --cupl_folder ./cupl_descriptions   # with LLM descriptions
 
# Step 2: run a classifier on the cached logits
python run_from_logits.py --logits_path <path_to_saved_logits.pt> --classifier zlap --root_path <datasets_folder> --dataset imagenet1k --ood_dataset ninco
python run_from_logits.py --logits_path <path_to_saved_logits.pt> --classifier transclip --root_path <datasets_folder> --dataset imagenet1k --ood_dataset ninco
```
 
`save_logits.py` writes the logits file under `./logits/` (configurable via
`--output_dir`), named after the dataset pair, backbone and seed, e.g.:
 
```
logits/logits_zlap/logits_zlap_imagenet200_textures_openai_ViT-B_16_seed_1.pt
```
 
`run_from_logits.py` automatically infers the logit path from the provided classifier, backbone, datasets and seed. Logits are loaded from `./logits/` by default (configurable via `--logits_dir`). Note that **TACO is classifier agnostic, its implementation is identical across base classifiers.** The `--classifier` option is only used for naming purposes (input logits path and results ouput path).

Both scripts print the open-set performance
and save results as a CSV in the `results` folder. For example:
 
```bash
python save_logits --root_path <datasets_folder> --dataset imagenet200 --ood_dataset textures

# outputs the following
Saving results to ./results//base_results_ID_imagenet200_OOD_textures_openai_ViT-B_16__Open_set__seed1.csv
                   Method   ID_dataset OOD_dataset  Accuracy  All_AUROC  All_FPR95  All_ACC95_open
0  Original CLIP (MCM T1)  imagenet200    textures  0.914111   0.958588   0.208915        0.825780
1                    Zlap  imagenet200    textures  0.912222   0.956678   0.231008        0.812154
2              Inmap+Zlap  imagenet200    textures  0.918667   0.983538   0.070155        0.903512
3              Inmap only  imagenet200    textures  0.915778   0.975270   0.094767        0.885717
4               TransCLIP  imagenet200    textures  0.914444   0.873736   0.620155        0.684851

python run_from_logits.py --classifier zlap --root_path <datasets_folder> --dataset imagenet200 --ood_dataset textures

# outputs the following
Saving results to ./results//taco_results_ID_imagenet200_OOD_textures_openai_ViT-B_16__Open_set__seed1.csv
                   Method   ID_dataset OOD_dataset  Accuracy  All_AUROC  All_FPR95  All_ACC95_open
0  Original CLIP (MCM T1)  imagenet200    textures  0.914111   0.958588   0.208915        0.825780
1    zlap (loaded logits)  imagenet200    textures  0.912222   0.956678   0.231008        0.812154
2             zlap + TACO  imagenet200    textures  0.912222   0.989690   0.037791        0.903086

```
 
#### Quick start with `run_experiment.sh`
 
For convenience, [`run_experiment.sh`](./run_experiment.sh) runs both steps
back-to-back with a working default configuration
(`imagenet200` vs. `textures`, `zlap` classifier):
 
```bash
./run_experiment.sh
```
 
All parameters (dataset, OOD dataset, backbone, classifier, seed, etc.) are
listed as editable variables at the top of the script's `CONFIG` section —
open it and change the values there to run a different experiment, no need
to touch the rest of the file. A few common variations (switching to
`TransCLIP`, using a different dataset pair) are
included as commented-out examples right below the defaults. The repository already comes with the following transductive classifiers implemented out of the box: ZLaP, InMaP, InMaP+ZLaP and TransCLIP. [pre-computed logits for other classifiers comming soon]

Dataset names for each benchmark:
```python
-- OpenOOD --
ID: imagenet1k         OOD: ssb_hard, ninco, inaturalist, textures, openimage_o, oodmix
ID: imagenet200        OOD: ssb_hard, ninco, inaturalist, textures, openimage_o, oodmix

-- Semantic Shift Benchmark (SSB) --
ID: ssb_cub                         OOD: ssb_cub_all
ID: ssb_stanford_cars               OOD: ssb_stanford_cars_all
ID: ssb_fgvc_aircraft               OOD: ssb_fgvc_aircraft_all

-- OODDB --
ID: ooddb_patternnet_0              OOD: ooddb_patternnet_0
ID: ooddb_dtd_0                     OOD: ooddb_dtd_0

-- ImageNet Protocols --
ID: imagenet_p1                     OOD: imagenet_p1_all
```

### Running on your own datasets
 
You can run TACO on your own ID/OOD dataset pair by providing two plain-text
image list files instead of (or in addition to) the benchmarks above: one
for the ID set and one for the OOD set.
 
Each file should contain one line per image, in the format:
 
```
{filename} {label}
```
 
- `filename` is the path to the image, relative to `--root_path`.
- `label` is the ground-truth class index for ID images, and **`-1` for
  every OOD image**, regardless of the OOD dataset's actual classes.
For reference, you can look at the image lists already shipped with the
repo for the included benchmarks in
[benchmark_imglist](datasets/benchmark_imglist) — they follow this exact
format.
 
To use your own lists:
 
1. Place your two `.txt` files somewhere under the folder you pass as
   `--root_path_imglist`.
2. Register the dataset name and its corresponding ID/OOD image list paths
   in the `DATA_INFO` dict in
   [`ood_utils/datautils_ood.py`](ood_utils/datautils_ood.py), following the
   same pattern used for the existing benchmarks.
3. Run `save_logits.py` and `run_from_logits.py` as usual, passing your new
   dataset name to `--dataset`/`--ood_dataset`.

### Running using other classifiers

To use a base classifier that isn't one of the three implemented here, run that method on
the ID/OOD dataset pair you're testing and save its output logits to disk,
following the same format `save_logits.py` produces. Specifically, save classifications logits or probabilities with dimensions [N,K] (N the number of ID and OOD test samples, K the number of ID classes) following the naming convention:

```bash
logits/logits_myclassifier/logits_myclassifier_iddataset_ooddataset_cliplibrary_clipbackbone_seed_1.pt
# e.g. logits/logits_zlap/logits_zlap_imagenet200_textures_openai_ViT-B_16_seed_1.pt
# e.g. logits/logits_zlap/logits_transclip_ooddb_dtd_0_ooddb_dtd_0_openclip_coca_ViT-L-14_seed_2.pt
```

Once you have that logits file, you can run `run_from_logits.py` on it exactly the same way
you would for `ZLaP`, `InMaP` or `TransCLIP` — just point `--logits_path` to
your saved logits file and pass your classifier's name to `--classifier` (only used to infer the logit path). If your classifier produces probabilities rather than logits, then add the argument `--already-softmaxed` to `run_from_logits.py`  (as the script applies a softmax to the input logits by default).

NOTE: make sure that the order of the samples in the saved logit files matches the order of the ID and OOD dataloaders! 

### Additional scripts for reference

```bash
.
└── cupl_descriptions
│   ├── create_mistral_json_batch.py # script to create the jsonl batch jobs for Mistral API
│   └── parse_mistral_json_outputs.py  # script to parse the jsonl outputs from Mistral API 
├── datasets
    └── benchmark_imglist
        ├── generate_oodmix.py # script to generate the oodmix dataset (for ImageNet ID datasets)
        └── generate_oodsubsets.py # script to generate ood subsets with different ratios & seeds
```

## 📚 Citation

If you use our work, please cite:

```bibtex
@misc{todescato2026transductiveframeworkboostingzeroshot,
      title={A transductive framework for boosting zero-shot out-of-distribution detection},
      author={Matheus V. Todescato and Galadrielle Humblot-Renaux and Thomas B. Moeslund and Joel L. Carbonera},
      year={2026},
      eprint={2612.02323},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.02323},
}
```

## ✉️ Contact

If you have have any issues or doubts about the code, please create a Github issue. Otherwise, you can contact us at matheus.todescato@ufrgs.br or gegeh@create.aau.dk
