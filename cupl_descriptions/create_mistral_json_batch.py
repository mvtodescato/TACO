

"""
{
    "custom_id": "2", # An ID as metadata that will be returned in the output file to identify the request
    "body": { # The body of the request
        "max_tokens": 256, # Max tokens corresponding to the max generated tokens for chat completions
        "temperature": 0.8, # The temperature to use for sampling
        "messages": [ # The messages to generate chat completions for
            {
                "role": "user", # The role of the messages author
                "content": "What is the best French pastry?" # The content of the message
            }
        ]
    }
}
"""

import os

import jsonl
import random
from tqdm import tqdm

from ood_utils import get_classnames

id_datasets = {
    "ssb_cub",
    "ssb_fgvc_aircraft",
    "ssb_stanford_cars",
    "ooddb_patternnet_0",
    "ooddb_dtd_0",
    "imagenet1k"
}

prompts_per_dataset = {
    "imagenet1k": [
        "Describe what [article] [category] looks like",
        "How can you identify [article] [category]?",
        "What does [article] [category] look like?",
        "Describe an image from the internet of [article] [category]",
        "A caption of an image of [article] [category]:"
    ],
    "ssb_stanford_cars": [
        "How can you identify [article] [category]?",
        "Description of [article] [category], a type of car.",
        "A caption of a photo of [article] [category]:",
        "What are the primary characteristics of [article] [category]? ",
        "Description of the exterior of [article] [category]",
        "What are the identifying characteristics of [article] [category], a type of car?",
        "Describe an image from the internet of [article] [category]",
        "What does [article] [category] look like?",
        "Describe what [article] [category], a type of car, looks like"
    ],
    "ssb_fgvc_aircraft": [
        "Describe [article] [category] aircraft",
        "Describe the [category] aircraft"
    ],
    "ooddb_dtd_0": 
        [f"What does “[category]”  material look like?"] +
        [f"What does a “[category]” {thing} look like?" for thing in ["texture", "pattern", "surface", "object", "thing"]],
    "ssb_cub": [
        "Describe what the bird [category] looks like:",
        "Describe the bird [category]:",
        "What are the identifying characteristics of the bird [category]?"
    ],
    "ooddb_patternnet_0": [
        "Describe what [article] [category] looks like from the sky",
        "How can you identify [article] [category] in a satellite image?",
        "What does [article] [category] look like viewed from above?",
        "Describe a satellite image of [article] [category]",
        "A caption of a satellite image of [article] [category]:"
    ],
}
total_output_tokens = 0
vowel_list = ['A', 'E', 'I', 'O', 'U']

temp = 1.5
top_p = 1.0

# create mistral_requests folder if it doesn't exist
if not os.path.exists("mistral_requests"):
    os.makedirs("mistral_requests")

for dataset in id_datasets:
    json_name = f"mistral_requests/{dataset}_requests.json"
    category_list = get_classnames(dataset)
    all_requests = []
    for category in tqdm(category_list, desc=f"{dataset}"):

        if category[0].upper() in vowel_list:
            article = "an"
        else:
            article = "a"
    

        for prompt_i, curr_prompt in enumerate(prompts_per_dataset[dataset]):
            # create a dictionary for the request body
            
            curr_prompt_filled = curr_prompt.replace("[category]", category).replace("[article]", article)
            
            for n_iter in range(10):
                request_body = {
                    "custom_id": f"{dataset}-{category}-prompt{prompt_i}_n{n_iter}",  # An ID as metadata that will be returned in the output file to identify the request
                    "body": {
                        "max_tokens": 50,  # Max tokens corresponding to the max generated tokens for chat completions
                        "temperature": temp,  # The temperature to use for sampling
                        "top_p": top_p,  # The cumulative probability threshold for nucleus sampling
                        #"stop": ".",  # Stop generating when a period is encountered
                        "messages": [
                            {
                                "role": "system",  # The role of the messages author
                                "content": "Be concise in your response (max 50 words). Only include a single sentence containing what you are describing and the most important details, with no special formatting."  # The content of the message
                            },
                            {
                                "role": "user",  # The role of the messages author
                                "content": curr_prompt_filled  # The content of the message
                            }
                        ]
                    }
                }
                all_requests.append(request_body)
                total_output_tokens += request_body["body"]["max_tokens"]

    # create jsonl file with all requests
    jsonl.dump(all_requests, json_name)

print(f"Total output tokens: {total_output_tokens}")