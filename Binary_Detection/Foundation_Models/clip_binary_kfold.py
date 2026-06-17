import os
import glob
import torch
import random
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle
from sklearn.metrics import classification_report, accuracy_score
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.model_selection import StratifiedKFold
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.ndimage import gaussian_filter
import torch.nn as nn
import torch.optim as optim
import clip

# ensure reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# load clip model
device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model, preprocess_clip = clip.load("ViT-L/14", device=device)
clip_model.eval()
print(f"CLIP model loaded on {device}.\n")

# set dataset directories and metrics
classes = ["Normal", "Cataract"]
train_dir = 'M:/research/segmented_dataset/Train'
test_int_dir = 'M:/research/segmented_dataset/Test_int'
test_ext_dir = 'M:/research/segmented_dataset/Test_ext'
pdf_path = "CLIP_Results_Binary.pdf"
n_splits = 5

# retrieve files and relevant labels
def get_files_and_labels(base_dir):
    files = []
    labels = []
    for cls_idx, cls_name in enumerate(classes):
        cls_dir = os.path.join(base_dir, cls_name.lower())
        for ext in ['*.png', '*.jpg', '*.jpeg']:
            found = glob.glob(os.path.join(cls_dir, ext))
            files.extend(found)
            labels.extend([cls_idx] * len(found))
    return files, np.array(labels)

# preprocess image to convert color channels
def preprocess_image(img_path):
    img = Image.open(img_path).convert('RGB')
    return preprocess_clip(img).unsqueeze(0).to(device)

# feature extraction from training images
@torch.no_grad()
def extract_embeddings(file_list, dataset_name, batch_size=16):
    print(f"Extracting features ")
    embeddings = []
    for start_idx in range(0, len(file_list), batch_size):
        end_idx = min(start_idx + batch_size, len(file_list))
        batch_files = file_list[start_idx:end_idx]
        batch_tensors = []
        # load images
        for fpath in batch_files:
            try:
                img = Image.open(fpath).convert("RGB")
                img_tensor = preprocess_clip(img)
                batch_tensors.append(img_tensor)
            except Exception as e:
                print(f"Error loading {fpath}: {e}")
        if len(batch_tensors) == 0:
            continue
        batch_tensor = torch.stack(batch_tensors).to(device)
        batch_embeddings = clip_model.encode_image(batch_tensor).float()
        batch_embeddings = batch_embeddings.cpu().numpy()
        embeddings.extend(batch_embeddings)
        print(f"Processed {end_idx}/{len(file_list)} images")
    return np.array(embeddings)

# define linear classifier
class LinearClassifier(nn.Module):
    def __init__(self, input_dim, n_classes):
        super().__init__()
        self.fc = nn.Linear(input_dim, n_classes)
    def forward(self, x):
        return self.fc(x)


# generate prediction and compute metrics
def compute_predictions_and_metrics(classifier, X, y_true):
    classifier.eval()
    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    ).to(device)
    logits = classifier(X_tensor)
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    y_pred = np.argmax(probs, axis=1)
    return y_pred, probs[:, 1]

# function for confusion matrix and ROC plotting
def plot_confusion_and_roc(y_true, y_pred, probs, dataset_name, pdf):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', xticklabels=classes, yticklabels=classes, cmap="Blues"
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{dataset_name} Confusion Matrix")
    pdf.savefig()
    plt.close()

    plt.figure(figsize=(6, 5))
    fpr, tpr, _ = roc_curve(y_true, probs)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f"AUC={roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], '--', color='gray')
    plt.title(f"{dataset_name} ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    pdf.savefig()
    plt.close()

# info page for summarizing metrics
def plot_metrics_text(y_true_list, y_pred_list, dataset_names, pdf):
    plt.figure(figsize=(8, 11))
    plt.axis('off')
    text_all = ""
    for y_true, y_pred, name in zip(y_true_list, y_pred_list, dataset_names):
        acc = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=classes, zero_division=0)
        text_all += (
            f"{name} Accuracy: {acc:.4f}\n"
            f"{report}\n\n"
        )
    plt.text(0, 1, text_all, fontsize=12, va='top', family='monospace')
    pdf.savefig()
    plt.close()



train_files, y_train = get_files_and_labels(train_dir)
test_int_files, y_test_int = get_files_and_labels(test_int_dir)
test_ext_files, y_test_ext = get_files_and_labels(test_ext_dir)

# extract embeddings
X_train = extract_embeddings(train_files, "TRAIN")
X_test_int = extract_embeddings(test_int_files, "INTERNAL TEST")
X_test_ext = extract_embeddings(test_ext_files, "EXTERNAL TEST")
X_train, y_train = shuffle(X_train, y_train)

# cross validation settings
skf = StratifiedKFold(n_splits=n_splits, shuffle=True)

cv_scores = []

for train_idx, val_idx in skf.split(X_train, y_train):
    # generate training and validation splits
    X_tr, X_val = X_train[train_idx], X_train[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]

    # apply  standard scaling
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_val_scaled = scaler.transform(X_val)

    # define model and optimiser
    model_cv = LinearClassifier(X_train.shape[1], len(classes)).to(device)
    optimizer = optim.Adam(model_cv.parameters(),lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # apply tensor flow settings
    X_tr_tensor = torch.tensor(X_tr_scaled, dtype=torch.float32).to(device)
    y_tr_tensor = torch.tensor( y_tr,dtype=torch.long).to(device)

    # training parameters
    model_cv.train()
    for epoch in range(50):
        optimizer.zero_grad()
        outputs = model_cv(X_tr_tensor)
        loss = criterion(outputs, y_tr_tensor)
        loss.backward()
        optimizer.step()

    # validation parameters
    preds, _ = compute_predictions_and_metrics(model_cv, X_val_scaled, y_val )
    acc = accuracy_score(y_val, preds)
    cv_scores.append(acc)

print(f"\nMean CV Accuracy: {np.mean(cv_scores):.4f}")

# final training on entire dataset to generate predictions
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_int_scaled = scaler.transform(X_test_int)
X_test_ext_scaled = scaler.transform(X_test_ext)

classifier = LinearClassifier(X_train.shape[1], len(classes)).to(device)
optimizer = optim.Adam(classifier.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)
y_train_tensor = torch.tensor(y_train, dtype=torch.long).to(device)

classifier.train()
epochs = 50
for epoch in range(epochs):
    optimizer.zero_grad()
    outputs = classifier(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)
    loss.backward()
    optimizer.step()

# generate PDF report
with PdfPages(pdf_path) as pdf:
    y_pred_train, probs_train = compute_predictions_and_metrics(classifier, X_train_scaled, y_train)
    y_pred_int, probs_int = compute_predictions_and_metrics(classifier, X_test_int_scaled, y_test_int)
    y_pred_ext, probs_ext = compute_predictions_and_metrics(classifier, X_test_ext_scaled, y_test_ext)

    # output summary for metrics
    plot_metrics_text([y_train, y_test_int, y_test_ext], [y_pred_train, y_pred_int, y_pred_ext], ["Train", "Internal Test", "External Test"], pdf)

    # confusion matrices and ROC
    plot_confusion_and_roc(y_train, y_pred_train, probs_train, "TRAIN", pdf)
    plot_confusion_and_roc(y_test_int, y_pred_int, probs_int, "INTERNAL TEST", pdf)
    plot_confusion_and_roc(y_test_ext, y_pred_ext, probs_ext, "EXTERNAL TEST", pdf)

print(f"\nAll results saved to: {pdf_path}")