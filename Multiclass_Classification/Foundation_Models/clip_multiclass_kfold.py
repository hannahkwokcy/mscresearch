import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from sklearn.utils import shuffle
from sklearn.preprocessing import normalize
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_curve, auc
import seaborn as sns
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.model_selection import StratifiedKFold
import random
import clip
from scipy.ndimage import gaussian_filter

# ensure reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
classes = ["Normal","Mild","Severe"]

# load clip base model
clip_model, clip_preprocess = clip.load("ViT-L/14", device=device, jit=False)
clip_model.eval()
print(f"CLIP loaded on {device}\n")

# retrieve files and relevant labels
def get_files_and_labels(base_dir):
    def grab(folder):
        return sum([glob.glob(os.path.join(base_dir, folder, ext)) for ext in ['*.png','*.jpg','*.jpeg']], [])
    normal = grab("0_normal")
    mild   = grab("1_mild")
    severe = grab("2_severe")
    files = normal + mild + severe
    labels = [0]*len(normal) + [1]*len(mild) + [2]*len(severe)
    return files, np.array(labels)

# set dataset directories
train_dir = "M:/research/recents/multiclass_dataset/original_train/Train"
test_int_dir = "M:/research/recents/multiclass_dataset/original_train/Test"
test_ext_dir = "M:/research/recents/multiclass_dataset/Test(external)/cropped_test"

train_files, y_train = get_files_and_labels(train_dir)
test_int_files, y_test_int = get_files_and_labels(test_int_dir)
test_ext_files, y_test_ext = get_files_and_labels(test_ext_dir)

# preprocessing with image augmentations
augment_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
    transforms.RandomResizedCrop(224, scale=(0.8,1.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                         std=[0.26862954, 0.26130258, 0.27577711])
])

# feature extraction from training images
def extract_clip_features(files, batch_size=32, augment=True):
    features = []
    transform = augment_transform if augment else clip_preprocess
    with torch.no_grad():
        for i in range(0, len(files), batch_size):
            batch_paths = files[i:i+batch_size]
            # loads images from disk and apply preprocessing
            imgs = [transform(Image.open(p).convert("RGB")) for p in batch_paths]
            imgs_tensor = torch.stack(imgs).to(device)
            feats = clip_model.encode_image(imgs_tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            features.append(feats.cpu().numpy())
    return np.vstack(features)

print("Extracting features for train and internal test")
X_train = extract_clip_features(train_files, augment=True)
X_test_int = extract_clip_features(test_int_files, augment=False)

# image normalization 
def normalize_image(img):
    img_np = np.array(img).astype(np.float32) / 255.0
    mask_black = (img_np.sum(axis=-1) < 1e-3)
    mean_val = img_np[~mask_black].mean()
    img_np[mask_black] = mean_val
    mean, std = img_np.mean(), img_np.std()
    img_np = (img_np - mean) / (std + 1e-8)
    img_np = np.clip((img_np - img_np.min())/(img_np.max()-img_np.min()+1e-8), 0, 1)
    img_np = (img_np * 255).astype(np.uint8)
    return Image.fromarray(img_np)

# feature extraction from testing images
def extract_clip_features_external(files, batch_size=32, tta_times=5):
    all_feats = []
    with torch.no_grad():
        for tta in range(tta_times):
            features = []
            for i in range(0, len(files), batch_size):
                batch_paths = files[i:i+batch_size]
                imgs = []
                for p in batch_paths:
                    img = Image.open(p).convert("RGB")
                    img = normalize_image(img)
                imgs_tensor = torch.stack(imgs).to(device)
                feats = clip_model.encode_image(imgs_tensor)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                features.append(feats.cpu().numpy())
            all_feats.append(np.vstack(features))
    return normalize(np.mean(np.array(all_feats), axis=0))

print("Extracting external features ")
X_test_ext = extract_clip_features_external(test_ext_files, tta_times=5)

# normalise and shuffle training data
X_train = normalize(X_train)
X_test_int = normalize(X_test_int)
X_train, y_train = shuffle(X_train, y_train, random_state=SEED)

# define custom dataset class
class FeaturesDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
    def __len__(self):
        return len(self.features)
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

# define MLP classifier
class DenseClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dims=[512,256], num_classes=3):
        super().__init__()
        layers = []
        last_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(last_dim,h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.5))
            last_dim = h
        layers.append(nn.Linear(last_dim,num_classes))
        self.model = nn.Sequential(*layers)
    def forward(self,x):
        return self.model(x)

# implement focal loss
class FocalLoss(nn.Module):
    def __init__(self,gamma=2, weight=None):
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(weight=weight)
    def forward(self,input,target):
        logp = -self.ce(input,target)
        p = torch.exp(logp)
        loss = -(1-p)**self.gamma * logp
        return loss.mean()

# apply focal loss with weighting
weights_tensor = torch.tensor(compute_class_weight('balanced', classes=np.unique(y_train), y=y_train),
                              dtype=torch.float32).to(device)
criterion = FocalLoss(gamma=2, weight=weights_tensor)

# model for training
def train_model(optimizer, epochs, classifier, train_loader):
    classifier.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for feats, labels in train_loader:
            feats, labels = feats.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = classifier(feats)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * feats.size(0)
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {running_loss/len(train_loader.dataset):.4f}")

# start k-fold training loop
N_SPLITS = 5
EPOCHS = 20
BATCH_SIZE = 32

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
all_fold_probs_train, all_fold_probs_int, all_fold_probs_ext = [], [], []

for train_index, val_index in skf.split(X_train, y_train):
    # generate training and validation splits
    X_tr, X_val = X_train[train_index], X_train[val_index]
    y_tr, y_val = y_train[train_index], y_train[val_index]

    # weighted sampler to improve model performance
    class_weights = [1.0,2.0,2.0]
    sample_weights = [class_weights[label] for label in y_tr]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    
    # creates fold training dataset
    train_dataset = FeaturesDataset(X_tr, y_tr)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)

    # creates MLP classifier
    classifier = DenseClassifier(input_dim=X_train.shape[1]).to(device)
    optimizer = optim.Adam(classifier.parameters(), lr=1e-3)
    train_model(optimizer, EPOCHS, classifier, train_loader)

    # define prediction helper function
    def get_probs(X):
        classifier.eval()
        feats = torch.tensor(X, dtype=torch.float32).to(device)
        with torch.no_grad():
            outputs = classifier(feats)
            probs = nn.Softmax(dim=1)(outputs).cpu().numpy()
        return probs

    # store fold predictions
    all_fold_probs_train.append(get_probs(X_train))
    all_fold_probs_int.append(get_probs(X_test_int))
    all_fold_probs_ext.append(get_probs(X_test_ext))

# average out probabilities from all folds
avg_probs_train = np.mean(np.array(all_fold_probs_train), axis=0)
avg_probs_int   = np.mean(np.array(all_fold_probs_int), axis=0)
avg_probs_ext   = np.mean(np.array(all_fold_probs_ext), axis=0)

y_pred_train = avg_probs_train.argmax(axis=1)
y_pred_int   = avg_probs_int.argmax(axis=1)
y_pred_ext   = avg_probs_ext.argmax(axis=1)

# function for confusion matrix and ROC plotting
def plot_confusion_roc(y_true, y_pred, probs, dataset_name, pdf):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=classes, yticklabels=classes, cmap="Blues")
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title(f"{dataset_name} Confusion Matrix")
    pdf.savefig(); plt.close()

    plt.figure(figsize=(6,5))
    y_true_bin = np.eye(len(classes))[y_true]
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:,i], probs[:,i])
        roc_auc = auc(fpr,tpr)
        plt.plot(fpr, tpr, label=f"{cls} (AUC={roc_auc:.2f})")
    plt.plot([0,1],[0,1],'k--')
    plt.title(f"{dataset_name} ROC Curves"); plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.legend(); pdf.savefig(); plt.close()

# function for displaying summary metrics
def print_all_metrics_pdf(y_true_list, y_pred_list, dataset_names, pdf):
    plt.figure(figsize=(8,11))
    plt.axis('off')
    text_all = ""
    for y_true, y_pred, name in zip(y_true_list, y_pred_list, dataset_names):
        acc = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=classes, zero_division=0)
        text_all += f"{name} Accuracy: {acc:.4f}\n{report}\n\n"
    plt.text(0,1,text_all, fontsize=12, va='top', family='monospace')
    pdf.savefig(); plt.close()

# pdf creation
pdf_path = "CLIP_Multiclass_Results.pdf"
with PdfPages(pdf_path) as pdf:
    print_all_metrics_pdf([y_train, y_test_int, y_test_ext],
                          [y_pred_train, y_pred_int, y_pred_ext],
                          ["Train","Internal Test","EXTERNAL TEST"], pdf)

    plot_confusion_roc(y_train, y_pred_train, avg_probs_train, "TRAIN", pdf)
    plot_confusion_roc(y_test_int, y_pred_int, avg_probs_int, "INTERNAL TEST", pdf)
    plot_confusion_roc(y_test_ext, y_pred_ext, avg_probs_ext, "EXTERNAL TEST", pdf)

print(f"\nPDF saved to: {pdf_path}")