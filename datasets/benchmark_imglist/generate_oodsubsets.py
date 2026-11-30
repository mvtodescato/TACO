
txt_files_list_per_ood = {
    "imagenet_p1": "imagenet_protocols/imagenet_p1_test_ood_samples.txt",
    "oodmix": "oodmix/imagenet200_oodmix.txt"
}


import pandas as pd
import numpy as np

# create folder oodratios if it doesn't exist
import os
oodratios_folder = "oodratios"
if not os.path.exists(oodratios_folder):
    os.makedirs(oodratios_folder)
else:
    # empty folder oodratios
    for f in os.listdir(oodratios_folder):
        os.remove(os.path.join(oodratios_folder, f))
    
RATIOS = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# load each txt file and randomly sample 5000 lines from each, then combine them into a single txt file
for ood_dataset in txt_files_list_per_ood.keys():
    txt_file = txt_files_list_per_ood[ood_dataset]
    with open(txt_file, "r") as f:
        lines = f.readlines()
        num_lines = len(lines)
        print(f"Loaded {num_lines} lines from {txt_file}")
        
        for ratio in RATIOS:
            for seed in [1,2,3]:
                output_txt = f"{ood_dataset}_test_ood_samples_oodratio-{ratio}_seed-{seed}.txt"
                # skip if the output file already exists
                if os.path.exists(os.path.join(oodratios_folder, output_txt)):
                    print(f"Skipping {output_txt} because it already exists")
                    continue
                num_samples = int(np.round(num_lines * ratio))
                line_list = pd.Series(lines).sample(n=num_samples, random_state=seed).tolist()
                
                # check that there are no duplicate lines in the line_list
                assert len(line_list) == len(set(line_list)), f"Duplicate lines found in {ood_dataset} for ratio {ratio} and seed {seed}"
            
                # save output as a txt file
                with open(os.path.join(oodratios_folder, output_txt), "w") as f:
                    f.writelines(line_list)
        