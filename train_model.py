# train_model.py
import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import classification_report, f1_score
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import joblib

# CONFIG
EXCEL_PATH = "كيميا-العزم.xlsx"
SHEET_TRAIN = "Training_Texts"
MODEL_NAME = "asafaya/bert-base-arabic"   # ممكن تغييره لموديل آخر
OUTPUT_DIR = "model"

# 1. Load Excel
df = pd.read_excel(EXCEL_PATH, sheet_name=SHEET_TRAIN)

# Expected columns: text + attribute
text_col = None
attr_col = None
for c in df.columns:
    if c.lower().strip() in ("text", "نص", "content"):
        text_col = c
    if c.lower().strip() in ("attribute", "attribute_label", "الصفة", "label"):
        attr_col = c
if text_col is None or attr_col is None:
    raise ValueError("❌ لم أجد أعمدة النص/الصفة في شيت Training_Texts. تأكد من أسماء الأعمدة.")

# 2. Handle multi-label attributes
def parse_attrs(x):
    if isinstance(x, str):
        for sep in [",", ";", "|", "،"]:
            if sep in x:
                return [a.strip() for a in x.split(sep) if a.strip()]
        return [x.strip()]
    elif isinstance(x, list):
        return x
    else:
        return [str(x)]

df = df[[text_col, attr_col]].dropna()
df['labels_list'] = df[attr_col].apply(parse_attrs)

# 3. Binarize labels
mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(df['labels_list'])
label_map = {i: label for i, label in enumerate(mlb.classes_)}

# Save label map + mlb
os.makedirs(OUTPUT_DIR, exist_ok=True)
with open(os.path.join(OUTPUT_DIR, "label_map.json"), "w", encoding="utf-8") as f:
    json.dump(label_map, f, ensure_ascii=False, indent=2)
joblib.dump(mlb, os.path.join(OUTPUT_DIR, "mlb.pkl"))

# 4. Train/validation split
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df[text_col].tolist(), Y, test_size=0.15, random_state=42
)

# 5. Tokenizer & model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(mlb.classes_), problem_type="multi_label_classification"
)

# 6. Encode texts
def tokenize_fn(texts):
    return tokenizer(texts, truncation=True, padding="max_length", max_length=256)

train_enc = tokenize_fn(train_texts)
val_enc = tokenize_fn(val_texts)

class Dataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k,v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx]).float()
        return item

train_dataset = Dataset(train_enc, train_labels)
val_dataset = Dataset(val_enc, val_labels)

# 7. Training arguments
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_steps=50
)

# 8. Metrics
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.sigmoid(torch.tensor(logits)).numpy()
    preds = (probs >= 0.5).astype(int)
    f1_micro = f1_score(labels, preds, average="micro", zero_division=0)
    return {"f1_micro": f1_micro}

# 9. Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

# 10. Train
trainer.train()

# 11. Save model + tokenizer
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("✅ Model and tokenizer saved to", OUTPUT_DIR)

# 12. Evaluation report
preds = trainer.predict(val_dataset)
y_true = val_labels
y_pred = (torch.sigmoid(torch.tensor(preds.predictions)).numpy() >= 0.5).astype(int)

print("📊 Classification Report:\n")
print(classification_report(y_true, y_pred, target_names=mlb.classes_))
