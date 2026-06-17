import os
import glob
import torch
import random
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_curve, auc
from sklearn.model_selection import StratifiedKFold
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.ndimage import gaussian_filter
import torch.nn as nn
import torch.optim as optim

# ensure reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# load dinov2 base model
dino_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
dino_model.eval()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
dino_model.to(device)
print(f"Model loaded successfully on {device}.\n")

# set dataset directories and metrics
classes = ["Normal", "Cataract"]
train_dir = 'M:/research/segmented_dataset/Train'
test_int_dir = 'M:/research/segmented_dataset/Test_int'
test_ext_dir = 'M:/research/segmented_dataset/Test_ext'
pca_components = 128
pdf_path = "DINOv2_Results_Final.pdf"
n_splits = 5

# retrieve files and relevant labels
def get_files_and_labels(base_dir):
    files, labels = [], []
    for cls_idx, cls_name in enumerate(classes):
        cls_dir = os.path.join(base_dir, cls_name.lower())
        for ext in ['*.png','*.jpg','*.jpeg']:
            files_found = glob.glob(os.path.join(cls_dir, ext))
            files.extend(files_found)
            labels.extend([cls_idx]*len(files_found))
    return files, np.array(labels)

# preprocessing with image augmentation and normalization
def preprocess_image(img_path):
    img = Image.open(img_path).convert('RGB')
    preprocess = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    return preprocess(img).unsqueeze(0).to(device)

# feature extraction for training images
def extract_embeddings(file_list, dataset_name):
    print(f"Extracting features")
    embeddings = []
    with torch.no_grad():
        for i, fpath in enumerate(file_list):
            if i % 100 == 0 and i > 0:
                print(f"  Processed {i}/{len(file_list)} images...")
            img_tensor = preprocess_image(fpath)
            emb = dino_model.forward_features(img_tensor)["x_norm_clstoken"]
            embeddings.append(emb.cpu().numpy().flatten())
    return np.array(embeddings)

# generate prediction and compute metrics
def compute_predictions_and_metrics(classifier, X, y_true):
    classifier.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
        logits = classifier(X_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        y_pred = np.argmax(probs, axis=1)
    return y_pred, probs[:, 1]

# generate confusion matrices and roc curve graphs
def plot_confusion_and_roc(y_true, y_pred, probs, dataset_name, pdf):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=classes, yticklabels=classes, cmap="Blues")
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title(f"{dataset_name} Confusion Matrix")
    pdf.savefig(); plt.close()

    plt.figure(figsize=(6,5))
    fpr, tpr, _ = roc_curve(y_true, probs)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f"AUC={roc_auc:.4f}")
    plt.plot([0,1],[0,1],'--', color='gray')
    plt.title(f"{dataset_name} ROC Curve"); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.legend(); pdf.savefig(); plt.close()

# info page for displaying metrics
def plot_metrics_text(y_true_list, y_pred_list, dataset_names, pdf):
    plt.figure(figsize=(8,11))
    plt.axis('off')
    text_all = ""
    for y_true, y_pred, name in zip(y_true_list, y_pred_list, dataset_names):
        acc = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=classes, zero_division=0)
        text_all += f"{name} Accuracy: {acc:.4f}\n{report}\n\n"
    plt.text(0,1,text_all, fontsize=12, va='top', family='monospace')
    pdf.savefig(); plt.close()

# load data 
train_files, y_train = get_files_and_labels(train_dir)
test_int_files, y_test_int = get_files_and_labels(test_int_dir)
test_ext_files, y_test_ext = get_files_and_labels(test_ext_dir)

# extract embeddings
X_train = extract_embeddings(train_files, "TRAIN")
X_test_int = extract_embeddings(test_int_files, "INTERNAL TEST")
X_test_ext = extract_embeddings(test_ext_files, "EXTERNAL TEST")
X_train, y_train = shuffle(X_train, y_train, random_state=42)

# convert embeddings to torch tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)

# function for simple linear classifier
class LinearClassifier(nn.Module):
    def __init__(self, input_dim, n_classes):
        super().__init__()
        self.fc = nn.Linear(input_dim, n_classes)
    
    def forward(self, x):
        return self.fc(x)

input_dim = X_train.shape[1]
n_classes = len(classes)
classifier = LinearClassifier(input_dim, n_classes).to(device)

# define optimizer & loss
optimizer = optim.Adam(classifier.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

# training loop
epochs = 50
for epoch in range(epochs):
    classifier.train()
    optimizer.zero_grad()
    outputs = classifier(X_train_tensor.to(device))
    loss = criterion(outputs, y_train_tensor.to(device))
    loss.backward()
    optimizer.step()

# cross validation setup
all_fold_probs_train, all_fold_probs_int, all_fold_probs_ext = [], [], []
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

for train_idx, val_idx in skf.split(X_train, y_train):
    # generate training and validation splits
    X_tr, X_val = X_train[train_idx], X_train[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]

    # apply standard scaling
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_val_scaled = scaler.transform(X_val)
    X_test_int_scaled = scaler.transform(X_test_int)
    X_test_ext_scaled = scaler.transform(X_test_ext)

    # apply K-neighbour classifier function
    clf = KNeighborsClassifier(n_neighbors=7, weights='distance')
    clf.fit(X_tr_scaled, y_tr)

    all_fold_probs_train.append(clf.predict_proba(X_tr_scaled)[:, 1] if hasattr(clf, "predict_proba") else clf.predict(X_tr_scaled))
    all_fold_probs_int.append(clf.predict_proba(X_test_int_scaled)[:, 1] if hasattr(clf, "predict_proba") else clf.predict(X_test_int_scaled))
    all_fold_probs_ext.append(clf.predict_proba(X_test_ext_scaled)[:, 1] if hasattr(clf, "predict_proba") else clf.predict(X_test_ext_scaled))

# average out probabilities from all folds
avg_probs_train = np.mean(np.array(all_fold_probs_train), axis=0)
avg_probs_int = np.mean(np.array(all_fold_probs_int), axis=0)
avg_probs_ext = np.mean(np.array(all_fold_probs_ext), axis=0)

y_pred_train_knn = (avg_probs_train >= 0.5).astype(int)
y_pred_int_knn = (avg_probs_int >= 0.5).astype(int)
y_pred_ext_knn = (avg_probs_ext >= 0.5).astype(int)

# pdf creation
with PdfPages(pdf_path) as pdf:
    y_pred_train, probs_train = compute_predictions_and_metrics(classifier, X_train, y_train)
    y_pred_int, probs_int = compute_predictions_and_metrics(classifier, X_test_int, y_test_int)
    y_pred_ext, probs_ext = compute_predictions_and_metrics(classifier, X_test_ext, y_test_ext)

    plot_metrics_text([y_train, y_test_int, y_test_ext],
                      [y_pred_train, y_pred_int, y_pred_ext],
                      ["Train","Internal Test","External Test"], pdf)

    plot_confusion_and_roc(y_train, y_pred_train, probs_train, "TRAIN", pdf)
    plot_confusion_and_roc(y_test_int, y_pred_int, probs_int, "INTERNAL TEST", pdf)
    plot_confusion_and_roc(y_test_ext, y_pred_ext, probs_ext, "EXTERNAL TEST", pdf)

print(f"\nAll averaged results with Grad-CAM saved to: {pdf_path}")