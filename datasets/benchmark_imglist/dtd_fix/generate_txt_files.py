from OODDB.utils import get_dataset_split_info
import pandas as pd

file_names_id_train, labels_id_train, class_idx_to_name_train = get_dataset_split_info(
    dataset="dtd",
    split="train",
    data_order=0
)

file_names_test, labels_test, class_idx_to_name_test = get_dataset_split_info(
    dataset="dtd",
    split="test",
    data_order=0
)

# check number of samples per class in test set
from collections import Counter
class_counts_test = Counter([file_name.split("/")[1] for file_name in file_names_test])
print("Number of samples per class in test set:", class_counts_test)

# print number of samples in train and test
print("Number of samples in train:", len(file_names_id_train))
print("Number of samples in test:", len(file_names_test))

# get classnames from class_idx_to_name_train
classnames_train = [class_idx_to_name_train[i] for i in range(len(class_idx_to_name_train))]
# get classnames from class_idx_to_name_test
classnames_test = [class_idx_to_name_test[i] for i in range(len(class_idx_to_name_test))]

print("classnames_train:", classnames_train)
print("classnames_test:", classnames_test)

classnames_ood = list(set(classnames_test) - set(classnames_train))
classnames_id = list(set(classnames_test) & set(classnames_train))

assert len(classnames_ood) + len(classnames_id) == len(classnames_test)
assert len(classnames_ood) == 24
assert len(classnames_id) == 23

file_names_ood = []
file_names_id = []
for file_name in file_names_test:
    class_name = file_name.split("/")[1]
    if class_name in classnames_ood:
        file_names_ood.append(file_name)
    else:
        file_names_id.append(file_name)
        
class_name_to_label = {name: i for i, name in enumerate(classnames_train)}     
# get inverse mapping from label to class name
label_to_class_name = {i: name for name, i in class_name_to_label.items()}
# iterate over label_to_class_name and print the class name and label
ordered_classnames = [label_to_class_name[i] for i in range(len(label_to_class_name))]

# save to txt file in my-text-classifier/ADAPT/data/benchmark_imglist/dtd_fix/ooddb_dtd_0_known_classnames.txt
with open("./ooddb_dtd_0_known_classnames.txt", "w") as f:
    for class_name in ordered_classnames:
        f.write(f"{class_name}\n")
        assert class_name in classnames_train
        assert class_name not in classnames_ood

# create a dataframe with the file names and labels
df_ood = pd.DataFrame({
    "file_name": [f.replace("images/","") for f in file_names_ood],
    "label": [-1] * len(file_names_ood)
})
# make sure that there are 24 unique class names in the ood dataframe
assert len(set([file_name.split("/")[1] for file_name in file_names_ood])) == 24
df_ood.to_csv("./ooddb_dtd_ood_0_test.txt", sep=" ", index=False, header=False)
df_id = pd.DataFrame({
    "file_name": [f.replace("images/","") for f in file_names_id],
    "label": [class_name_to_label[name] for name in [file_name.split("/")[1] for file_name in file_names_id]]
})
assert len(set([file_name.split("/")[1] for file_name in file_names_id])) == 23
df_id.to_csv("./ooddb_dtd_id_0_test.txt", sep=" ", index=False, header=False)

# load my-text-classifier/ADAPT/data/benchmark_imglist/patternnet/ooddb_patternnet_id_0_test.txt and my-text-classifier/ADAPT/data/benchmark_imglist/patternnet/ooddb_patternnet_ood_0_test.txt
df_patternnet_id = pd.read_csv("./ooddb_patternnet_id_0_test.txt", sep=" ", header=None, names=["file_name", "label"])
df_patternnet_ood = pd.read_csv("./ooddb_patternnet_ood_0_test.txt", sep=" ", header=None, names=["file_name", "label"])
# check that there is no overlap in file names between the two dataframes
overlap = set(df_patternnet_id["file_name"]).intersection(set(df_patternnet_ood["file_name"]))
assert len(overlap) == 0, f"Overlap in file names between ID and OOD dataframes: {overlap}"
# check that there is no overlap in class names between the two dataframes
overlap_classes = set([file_name.split("/")[1] for file_name in df_patternnet_id["file_name"]]).intersection(set([file_name.split("/")[1] for file_name in df_patternnet_ood["file_name"]]))
assert len(overlap_classes) == 0, f"Overlap in class names between ID and OOD dataframes: {overlap_classes}"