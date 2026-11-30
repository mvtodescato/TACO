
txt_files_list_per_id = {"imagenet1k": [
    "ninco/ood_test.txt",
    "ssb_hard/test_ssb_hard.txt",
    "textures/test_textures.txt",
    "inaturalist/test_inaturalist.txt",
    "openimage_o/test_openimage_o.txt"
]}

prepend_ood_folder = {
    "texture": "textures",
}

import pandas as pd

# create folder oodmix if it doesn't exist
import os
oodmix_folder = "oodmix"
if not os.path.exists(oodmix_folder):
    os.makedirs(oodmix_folder)

# load each txt file and randomly sample 5000 lines from each, then combine them into a single txt file
for id_dataset in txt_files_list_per_id.keys():
    sampled_lines = []
    for txt_file in txt_files_list_per_id["imagenet1k"]:
        with open(txt_file, "r") as f:
            lines = f.readlines()
            line_list = pd.Series(lines).sample(n=5000, random_state=42).tolist()
            # get the first line of the txt file to get the folder name, e.g. "textures/test_textures.txt" -> "textures"
            folder_name = lines[0].split("/")[0]
            line_list = [prepend_ood_folder.get(folder_name, folder_name) + "/" + line for line in line_list]
            sampled_lines.extend(line_list)

    # save output as a txt file
    with open(os.path.join(oodmix_folder, f"{id_dataset}_oodmix.txt"), "w") as f:
        f.writelines(sampled_lines)
        
    # if id_dataset is imagenet1k, also save output as f"imagenet200_oodmix.txt"
    if id_dataset == "imagenet1k":
        with open(os.path.join(oodmix_folder, f"imagenet200_oodmix.txt"), "w") as f:
            f.writelines(sampled_lines)