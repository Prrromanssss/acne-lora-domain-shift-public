import pandas as pd

manifest = pd.read_csv("private/data/manifest_norm.csv")
skin = pd.read_csv("private/results/skin_features.csv")[["path", "ITA"]]
boxes = pd.read_csv("data/norm/acne04_boxes.csv")

# one camera, severity grades 0-2, lesion boxes available
d = manifest[(manifest.domain == "acne04_clinic") & (manifest.below_1024 == 0) & manifest.label.isin(["0", "1", "2"])]
d = d[d.path.isin(boxes.path)].merge(skin, on="path")

# all dark skin goes to the test set: the adapter has to generalise to it without seeing it
dark = d[d.ITA < 10].assign(part="dark")
light = d[d.ITA >= 10].sample(frac=1, random_state=0)
train = light.iloc[:400].assign(part="train")
test = light.iloc[400:550].assign(part="test")

# PASSION (no acne) gives negative examples; split by patient so that testing is done on unseen patients
passion = manifest[manifest.domain == "passion_africa"]
subjects = passion.subject.drop_duplicates().sample(frac=1, random_state=0)
neg_train = passion[passion.subject.isin(subjects[:len(subjects) // 2])].assign(part="neg_train")
neg_test = passion[passion.subject.isin(subjects[len(subjects) // 2:])].assign(part="neg_test")

parts = pd.concat([train, test, dark, neg_train, neg_test])
parts[["path", "part", "ITA", "label"]].to_csv("private/results/lora_split.csv", index=False)
print(parts.part.value_counts().to_dict())
