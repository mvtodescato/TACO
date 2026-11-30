import os
from unittest import result

import jsonl
from tqdm import tqdm
import json
from ftfy import fix_text

from ood_utils import get_classnames

id_datasets = {
    "ssb_cub",
    "ssb_fgvc_aircraft",
    "ssb_stanford_cars",
    "ooddb_patternnet_0",
    "ooddb_dtd_0",
    "imagenet1k"
}
# load all classnames from the text files into a dictionary
all_classnames = {}
for dataset in id_datasets:
    all_classnames[dataset] = get_classnames(dataset)
        
# create the mistral_prompts folder if it doesn't exist
if not os.path.exists("mistral_prompts"):
    os.makedirs("mistral_prompts")
else:
    # remove all files in the mistral_prompts folder
    for file in os.listdir("mistral_prompts"):
        file_path = os.path.join("mistral_prompts", file)
        if os.path.isfile(file_path):
            os.remove(file_path)

total_consumption_input_tokens = 0
total_consumption_output_tokens = 0

for output_file in os.listdir("mistral_outputs"):

    output_path = os.path.join("mistral_outputs", output_file)
    run_id = output_file.split("_")[-2]

    descriptions_per_dataset = {dataset: {} for dataset in id_datasets}

    # open the jsonl file and read the contents
    jsonl_contents = jsonl.load(output_path)
    for entry in tqdm(jsonl_contents):
        custom_id = entry["custom_id"]
        dataset = custom_id.split("-")[0]
        if not dataset in descriptions_per_dataset:
            #print(f"Dataset {dataset} not found in descriptions_per_dataset, skipping entry with custom_id {custom_id}")
            continue
        classname = custom_id.split("-prompt")[0].split(dataset)[1][1:]  # Extract the classname from the custom_id

        # add the response to the corresponding category in all_classnames
        try:
            assert classname in  all_classnames[dataset], f"Classname {classname} not found in dataset {dataset}"
        except AssertionError as e:
            #print(f"Error: {e}")
            continue
        
        descriptions_per_dataset[dataset][classname] = descriptions_per_dataset[dataset][classname] if classname in descriptions_per_dataset[dataset] else []
        result = entry["response"]["body"]["choices"][0]["message"]["content"]
        result = result.replace("\n\n", "")
        # fix unicode characters in the result
        result = fix_text(result)
        

        descriptions_per_dataset[dataset][classname].append(result)
        
        consumption_input_tokens = entry["response"]["body"]["usage"]["prompt_tokens"]
        consumption_output_tokens = entry["response"]["body"]["usage"]["completion_tokens"]
        total_consumption_input_tokens += consumption_input_tokens
        total_consumption_output_tokens += consumption_output_tokens

    print("Descriptions per dataset:")
    for dataset, descriptions in descriptions_per_dataset.items():
        # sort the categories in alphabetical order
        descriptions = dict(sorted(descriptions.items()))
        
        # sort the descriptions for each category
        for category in descriptions.keys():
            descriptions[category] = sorted(descriptions[category])
        #print(f"{dataset}: {len(descriptions)} classes with descriptions")
        if len(descriptions) == 0:
            #print(f"--> No descriptions found for {dataset}, skipping saving to json file.")
            continue
        #print(descriptions)  # Print sample descriptions for the first two classes
        
        # save the descriptions to a json file
        with open(f"mistral_prompts/{dataset}_descriptions.json", 'w') as f:
            json.dump(descriptions, f, indent=4)
            
        # count the average number of unique descriptions per class
        avg_descriptions_per_class = sum(len(set(descriptions[category])) for category in descriptions.keys()) / len(descriptions)
        print(f"Average number of unique descriptions per class for {dataset} run {run_id}: {avg_descriptions_per_class:.2f}")
        
print(f"Total consumption input tokens: {total_consumption_input_tokens}")
print(f"Total consumption output tokens: {total_consumption_output_tokens}")
print(f"Total consumption tokens: {total_consumption_input_tokens + total_consumption_output_tokens}")

cost_input = total_consumption_input_tokens * 0.43 / 1000000
cost_output = total_consumption_output_tokens * 1.28 / 1000000
print(f"Total cost for input tokens: {cost_input:.4f} euro")
print(f"Total cost for output tokens: {cost_output:.4f} euro")
print(f"Total cost: {cost_input + cost_output:.4f} euro")

# open the prompt files and check that there is the same number of descriptions for each class in the corresponding dataset
for dataset in id_datasets:
    prompt_file = f"mistral_prompts/{dataset}_descriptions.json"
    if not os.path.exists(prompt_file):
        #print(f"Prompt file {prompt_file} does not exist, skipping check for dataset {dataset}")
        continue
    with open(prompt_file, 'r') as f:
        descriptions = json.load(f)
        
    num_descriptions_per_class = {classname: len(descriptions[classname]) for classname in descriptions.keys()}
 
    if not len(set(num_descriptions_per_class.values())) == 1:
        print(f"Not all classes in dataset {dataset} have the same number of descriptions: {set(num_descriptions_per_class.values())}")
        # find the problematic classes
        for classname, num_descriptions in num_descriptions_per_class.items():
            if num_descriptions != list(num_descriptions_per_class.values())[0]:
                print(f"Class {classname} has {num_descriptions} descriptions, expected {list(num_descriptions_per_class.values())[0]}")
        