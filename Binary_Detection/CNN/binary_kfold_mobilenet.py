import sys
import os
import random
import glob
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
import cv2
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.metrics import BinaryAccuracy

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    roc_auc_score
)

print("Running from", sys.executable)

# ensure reproducibility
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# basic configurations
start_time_raw = datetime.now()
start_time_str = start_time_raw.strftime("%Y-%m-%d %H:%M:%S")

cnn_model_name = "MobileNetV2_Binary"

patience_val = 5
lr_p1 = 0.01
lr_p2 = 1e-06

class_weights = {
    0: 1.0,
    1: 1.0
}

epochs_p1_limit = 30
epochs_p2_limit = 50
batch_size = 32
n_splits = 5

class_mapping = ["Normal", "Cataract"]
class_to_idx = {c: i for i, c in enumerate(class_mapping)}

train_dir = "/home/hlckwok2/research/dataset_0412/Train"
test_int_dir = "/home/hlckwok2/research/Test_int_segmented/Segmented_Results"
test_ext_dir = "/home/hlckwok2/research/Test_ext_segmented/Segmented_Results"

# basic dataframe creation function for data loading
def create_dataframe(directory):
    filepaths = []
    labels = []

    for cls in class_mapping:
        cls_dir = os.path.join(directory, cls)
        # It's safer to specify extensions to avoid picking up hidden system files
        for ext in ('*.jpg', '*.jpeg', '*.png', '*.bmp'):
            files = glob.glob(os.path.join(cls_dir, ext))
            files.extend(glob.glob(os.path.join(cls_dir, ext.upper())))
            filepaths.extend(files)
            labels.extend([cls] * len(files))

    return pd.DataFrame({
        "filename": filepaths,
        "class": labels
    })

# create dataframes for each directory
train_df = create_dataframe(train_dir)
test_int_df = create_dataframe(test_int_dir)
test_ext_df = create_dataframe(test_ext_dir)

y_true_int = test_int_df['class'].map(class_to_idx).values
y_true_ext = test_ext_df['class'].map(class_to_idx).values

# create function for tensorflow dataset dynamic loading
def create_tf_dataset(df, is_training=False):
    filepaths = df['filename'].values
    labels = df['class'].map(class_to_idx).values
    
    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))

    # reads the raw image files and applies preprocessing function
    def process_path(fp, lbl):
        img = tf.io.read_file(fp)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, (224, 224))
        img = preprocess_input(img)
        return img, tf.cast(lbl, tf.float32)

    ds = ds.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    
    #shuffle dataset if the model is under training
    if is_training:
        ds = ds.shuffle(buffer_size=2000, reshuffle_each_iteration=True)
        
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

test_int_ds = create_tf_dataset(test_int_df, is_training=False)
test_ext_ds = create_tf_dataset(test_ext_df, is_training=False)

# build transfer-learning model using MobileNetV2
def build_model():
    input_shape = (224, 224, 3)
    inputs = Input(shape=input_shape)

    # load MobileNetV2 base model architecture
    base_model = MobileNetV2(weights="imagenet", include_top=False, input_tensor=inputs)
    base_model.trainable = False

    # specify properties for each layer
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(1, activation="sigmoid")(x)

    return Model(inputs, outputs), base_model

# calculate metrics for Grad-CAM++
def gradcam_plus_plus(img_array, model, last_conv_layer_name="out_relu"):
    last_conv_layer = model.get_layer(last_conv_layer_name)
    grad_model = Model(inputs=model.inputs, outputs=[last_conv_layer.output, model.output])

    # use TensorFlow's auto-differentiation engine to track operations
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        return np.zeros((conv_outputs.shape[1], conv_outputs.shape[2]))

    # calculates the sum of derivatives
    conv_outputs, grads = conv_outputs[0], grads[0]
    grads_squared = tf.square(grads)
    grads_cubed = grads_squared * grads
    global_sum = tf.reduce_sum(conv_outputs, axis=(0, 1))

    # calculates pixel-wise coefficients
    alpha_num = grads_squared
    alpha_denom = 2 * grads_squared + grads_cubed * global_sum
    alpha_denom = tf.where(alpha_denom != 0.0, alpha_denom, tf.ones_like(alpha_denom))

    alphas = alpha_num / alpha_denom
    weights = tf.reduce_sum(alphas * tf.nn.relu(grads), axis=(0, 1))
    heatmap = tf.reduce_sum(weights * conv_outputs, axis=-1)

    heatmap = tf.nn.relu(heatmap)
    heatmap /= tf.reduce_max(heatmap) + 1e-10

    return heatmap.numpy()

# generate visual overlay of heatmap onto image
def save_gradcam_plots(pdf, indices, title_prefix, images, labels, preds, model):
    for i in indices:
        # extract images for plotting
        img = images[i]
        vis_img = (img - img.min()) / (img.max() - img.min())
        vis_img = vis_img[..., ::-1]

        img_tensor = np.expand_dims(img, axis=0).astype(np.float32)
        heatmap = gradcam_plus_plus(img_tensor, model)
        heatmap = cv2.resize(heatmap, (224, 224), interpolation=cv2.INTER_CUBIC)

        # create heatmap using matplotlib
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(vis_img)
        im = ax.imshow(heatmap, cmap="jet", alpha=0.4, interpolation="bilinear")

        ax.set_title(f"{title_prefix}\nTrue: {class_mapping[labels[i]]}, Pred: {class_mapping[preds[i]]}")
        plt.colorbar(im, ax=ax)
        pdf.savefig(dpi=300)
        plt.close()

# cross validation setup
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

metrics_history = {
    "loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []
}

# track validation scores and training lengths
best_val_auc = 0.0
best_model_path = f"best_fold_{cnn_model_name}.keras"
phase_1_lengths = []

fold_int_accs, fold_int_sens, fold_int_specs, fold_int_aucs = [], [], [], []
fold_ext_accs, fold_ext_sens, fold_ext_specs, fold_ext_aucs = [], [], [], []

mean_fpr = np.linspace(0, 1, 100)
tprs_int = []
aucs_int = []
tprs_ext = []
aucs_ext = []

ensemble_int_probs = np.zeros(len(test_int_df))
ensemble_ext_probs = np.zeros(len(test_ext_df))

# training and evaluation loop
for fold, (train_idx, val_idx) in enumerate(skf.split(train_df["filename"], train_df["class"])):
    print(f"\n{'='*40}\nStarting Fold {fold + 1}/{n_splits}\n{'='*40}")

    train_ds = create_tf_dataset(train_df.iloc[train_idx], is_training=True)
    val_ds = create_tf_dataset(train_df.iloc[val_idx], is_training=False)

    model, base_model = build_model()

    # phase 1: feature extraction
    model.compile(optimizer=Adam(learning_rate=lr_p1), loss="binary_crossentropy", metrics=[BinaryAccuracy(name="accuracy")])
    h1 = model.fit(train_ds, epochs=epochs_p1_limit, validation_data=val_ds, class_weight=class_weights,
                   callbacks=[EarlyStopping(monitor="val_loss", patience=patience_val, restore_best_weights=True)])
    phase_1_lengths.append(len(h1.history["loss"]))

    # phase 2: fine-tuning
    base_model.trainable = True
    # unfreeze top layers for fine-tuning
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        elif not any(layer.name.startswith(prefix) for prefix in ['block_13', 'block_14', 'block_15', 'block_16', 'Conv_1']):
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(optimizer=Adam(learning_rate=lr_p2), loss="binary_crossentropy", metrics=[BinaryAccuracy(name="accuracy")])
    h2 = model.fit(train_ds, epochs=epochs_p2_limit, validation_data=val_ds, class_weight=class_weights,
                   callbacks=[EarlyStopping(monitor="val_loss", patience=patience_val, restore_best_weights=True)])

    # combine epoch logs from phase 1 and 2
    for metric in metrics_history.keys():
        metrics_history[metric].append(h1.history[metric] + h2.history[metric])

    # evaluation using internal dataset
    int_probs = model.predict(test_int_ds).flatten()
    int_preds = (int_probs >= 0.5).astype(int)
    
    tn_i, fp_i, fn_i, tp_i = confusion_matrix(y_true_int, int_preds).ravel()
    fold_int_accs.append((tp_i + tn_i) / len(y_true_int))
    fold_int_sens.append(tp_i / (tp_i + fn_i) if (tp_i + fn_i) > 0 else 0)
    fold_int_specs.append(tn_i / (tn_i + fp_i) if (tn_i + fp_i) > 0 else 0)
    
    int_auc = roc_auc_score(y_true_int, int_probs)
    fold_int_aucs.append(int_auc)

    ensemble_int_probs += (int_probs / n_splits)

    # ROC tracking for internal evaluation
    fpr_i, tpr_i, _ = roc_curve(y_true_int, int_probs)
    aucs_int.append(int_auc)
    interp_tpr_i = np.interp(mean_fpr, fpr_i, tpr_i)
    interp_tpr_i[0] = 0.0
    tprs_int.append(interp_tpr_i)

    # evaluation using external dataset
    ext_probs = model.predict(test_ext_ds).flatten()
    ext_preds = (ext_probs >= 0.5).astype(int)
    
    tn_e, fp_e, fn_e, tp_e = confusion_matrix(y_true_ext, ext_preds).ravel()
    fold_ext_accs.append((tp_e + tn_e) / len(y_true_ext))
    fold_ext_sens.append(tp_e / (tp_e + fn_e) if (tp_e + fn_e) > 0 else 0)
    fold_ext_specs.append(tn_e / (tn_e + fp_e) if (tn_e + fp_e) > 0 else 0)
    
    ext_auc = roc_auc_score(y_true_ext, ext_probs)
    fold_ext_aucs.append(ext_auc)

    ensemble_ext_probs += (ext_probs / n_splits)

    # ROC tracking for external evaluation
    fpr_e, tpr_e, _ = roc_curve(y_true_ext, ext_probs)
    aucs_ext.append(ext_auc)
    interp_tpr_e = np.interp(mean_fpr, fpr_e, tpr_e)
    interp_tpr_e[0] = 0.0
    tprs_ext.append(interp_tpr_e)

    # save the best model
    val_probs = model.predict(val_ds).flatten()
    val_auc = roc_auc_score(train_df.iloc[val_idx]['class'].map(class_to_idx).values, val_probs)
    if val_auc > best_val_auc:
        best_val_auc = val_auc
        model.save(best_model_path)
        print(f"*** New best fold (Val AUC: {best_val_auc:.4f}) saved. ***")

# PDF report generation
print("\nGenerating PDF Report")

with PdfPages(f"{cnn_model_name}_CV5_Report_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.pdf") as pdf:
    plt.rc("font", size=12)

    # 1. information page of all metrics
    fig = plt.figure(figsize=(11.69, 8.27))

    txt = f"""5-Fold Cross Validation Evaluation Report

Started: {start_time_str}
Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Model: {cnn_model_name}

AGGREGATE INTERNAL PERFORMANCE ({n_splits} FOLDS):
Accuracy:    {np.mean(fold_int_accs):.4f} ± {np.std(fold_int_accs):.4f}
Sensitivity: {np.mean(fold_int_sens):.4f} ± {np.std(fold_int_sens):.4f}
Specificity: {np.mean(fold_int_specs):.4f} ± {np.std(fold_int_specs):.4f}
AUC:         {np.mean(fold_int_aucs):.4f} ± {np.std(fold_int_aucs):.4f}

AGGREGATE EXTERNAL PERFORMANCE ({n_splits} FOLDS):
Accuracy:    {np.mean(fold_ext_accs):.4f} ± {np.std(fold_ext_accs):.4f}
Sensitivity: {np.mean(fold_ext_sens):.4f} ± {np.std(fold_ext_sens):.4f}
Specificity: {np.mean(fold_ext_specs):.4f} ± {np.std(fold_ext_specs):.4f}
AUC:         {np.mean(fold_ext_aucs):.4f} ± {np.std(fold_ext_aucs):.4f}

ENSEMBLE EXTERNAL CLASSIFICATION REPORT (Threshold = 0.5):
{classification_report(y_true_ext, (ensemble_ext_probs >= 0.5).astype(int), target_names=class_mapping)}
"""
    fig.text(0.05, 0.98, txt, size=11, ha="left", va="top", family="monospace")
    plt.axis("off")
    pdf.savefig()
    plt.close()

    # 2. plot graphs for loss and accuracy over epochs
    for metric in ['loss', 'accuracy']:
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        
        max_len = max([len(h) for h in metrics_history[metric]])
        pad_t = np.array([h + [h[-1]]*(max_len - len(h)) for h in metrics_history[metric]])
        pad_v = np.array([h + [h[-1]]*(max_len - len(h)) for h in metrics_history[f'val_{metric}']])
        
        # solid blue line for average value across all folds
        plt.plot(np.mean(pad_t, axis=0), label=f'Mean Train {metric.capitalize()}', color='blue', lw=2)
        plt.plot(np.mean(pad_v, axis=0), label=f'Mean Val {metric.capitalize()}', color='orange', linestyle='--', lw=2)
        
        # faint lines for individual folds
        for i in range(n_splits):
            plt.plot(pad_t[i], color='blue', alpha=0.15)
            plt.plot(pad_v[i], color='orange', alpha=0.15, linestyle='--')

        plt.axvline(x=int(np.mean(phase_1_lengths)) - 1, color='red', linestyle=':', label='Avg Fine-Tuning Start')
        plt.title(f'Cross-Validated {metric.capitalize()} Over Epochs')
        plt.xlabel('Total Epochs')
        plt.ylabel(metric.capitalize())
        plt.legend()
        plt.grid(True, alpha=0.3)
        pdf.savefig()
        plt.close()

   # 3. graph for confusion matrices using ensemblle metrics
    cm_int = confusion_matrix(y_true_int, (ensemble_int_probs >= 0.5).astype(int))
    cm_ext = confusion_matrix(y_true_ext, (ensemble_ext_probs >= 0.5).astype(int))
    
    for cm, name in zip([cm_int, cm_ext], ["Internal Test Set", "External Test Set"]):
        plt.figure(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_mapping, yticklabels=class_mapping, cmap="Blues")
        plt.title(f"{name} Confusion Matrix (Ensemble)")
        plt.ylabel('True Class')
        plt.xlabel('Predicted Class')
        pdf.savefig()
        plt.close()

    # 4. graph for ROC curvers for both internal and external validation
    plt.figure(figsize=(10, 8))
    
    # ROC line and shaded standard deviation region for external validation
    mean_tpr_ext = np.mean(tprs_ext, axis=0)
    mean_tpr_ext[-1] = 1.0
    std_tpr_ext = np.std(tprs_ext, axis=0)
    plt.plot(mean_fpr, mean_tpr_ext, color="blue", label=f"Mean External ROC (AUC = {np.mean(aucs_ext):.4f} ± {np.std(aucs_ext):.4f})", lw=2)
    plt.fill_between(mean_fpr, np.maximum(mean_tpr_ext - std_tpr_ext, 0), np.minimum(mean_tpr_ext + std_tpr_ext, 1), color="blue", alpha=0.1)

    # ROC line and shaded standard deviation region for internal validation
    mean_tpr_int = np.mean(tprs_int, axis=0)
    mean_tpr_int[-1] = 1.0
    std_tpr_int = np.std(tprs_int, axis=0)
    plt.plot(mean_fpr, mean_tpr_int, color="green", label=f"Mean Internal ROC (AUC = {np.mean(aucs_int):.4f} ± {np.std(aucs_int):.4f})", lw=2)
    plt.fill_between(mean_fpr, np.maximum(mean_tpr_int - std_tpr_int, 0), np.minimum(mean_tpr_int + std_tpr_int, 1), color="green", alpha=0.1)

    # diagonal reference line
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Cross-Validated ROC Curves (Internal vs External)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    pdf.savefig()
    plt.close()

    # 5. ensemble probability histogram
    plt.figure(figsize=(11.69, 8.27))
    colors = ['blue', 'red']
    for i, color in enumerate(colors):
        probs = ensemble_ext_probs[y_true_ext == i]
        plt.hist(probs, bins=40, alpha=0.5, color=color, label=f'True {class_mapping[i]}')
        
    plt.axvline(x=0.5, color='black', linestyle='--', label='Classification Threshold (0.5)')
    plt.title('Ensemble Predicted Probabilities Distribution (External Set)')
    plt.xlabel('Predicted Probability of Cataract (Class 1)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(alpha=0.3)
    pdf.savefig()
    plt.close()

    # 6. Grad-CAM++ images using the best model from 5 folds
    print("Generating Grad-CAM pages...")
    best_model = tf.keras.models.load_model(best_model_path)

    for images_batch, labels_batch in test_ext_ds.take(1):
        images = images_batch.numpy()
        labels = labels_batch.numpy().astype(int)

    preds_batch_probs = best_model.predict(images).flatten()
    preds_batch = (preds_batch_probs >= 0.5).astype(int)

    correct_idx = np.where(preds_batch == labels)[0]
    incorrect_idx = np.where(preds_batch != labels)[0]

    if len(correct_idx) > 0:
        save_gradcam_plots(pdf, correct_idx[:10], "Correctly Classified", images, labels, preds_batch, best_model)
    if len(incorrect_idx) > 0:
        save_gradcam_plots(pdf, incorrect_idx[:10], "Incorrectly Classified", images, labels, preds_batch, best_model)

print("Summary PDF created successfully.")