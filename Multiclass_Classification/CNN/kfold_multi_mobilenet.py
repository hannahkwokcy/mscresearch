import sys
import os
import random
import re
import numpy as np
import pandas as pd
from datetime import datetime
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input 
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2
from sklearn.model_selection import KFold
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, accuracy_score
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import seaborn as sns
import cv2

print("Running from:", sys.executable)

# ensure reproducibility
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# record start times for recording
start_time_raw = datetime.now()
start_time_str = start_time_raw.strftime("%Y-%m-%d %H:%M:%S")

# model parameters
cnn_model_name = "MobileNetV2"
IMG_SIZE = (224, 224)
batch_size = 32
n_splits = 5
patience_val = 3
lr_p1 = 1e-3
lr_p2 = 1e-5
epochs_p1_limit = 30
epochs_p2_limit = 50
T = 1.25 

# dataset directories
train_aug_dir = "/home/hlckwok2/research/multiclass_dataset/Train"  
clean_train_dir = "/home/hlckwok2/research/Train" 
test_int_dir = "/home/hlckwok2/research/Test"
test_ext_dir = "/home/hlckwok2/research/multiclass_dataset/cropped_test"

# class names
classes = ["0_normal", "1_mild", "2_severe"]
class_mapping = ["normal", "mild", "severe"]
class_to_idx = {c: i for i, c in enumerate(classes)}

# build dataframe for image loading
def create_df(directory):
    filepaths, labels, photo_ids = [], [], []
    for class_dir in sorted(os.listdir(directory)):
        class_path = os.path.join(directory, class_dir)
        if not os.path.isdir(class_path): 
            continue
        # only process valid image files
        for f in sorted(os.listdir(class_path)):
            if not f.lower().endswith(('.png', '.jpg', '.jpeg')): 
                continue
            filepaths.append(os.path.join(class_dir, f)) 
            labels.append(class_dir)
            numbers_in_name = re.findall(r'\d+', f)
            # create unique photo identifier for grouped cross-validation
            if len(numbers_in_name) >= 1:
                photo_ids.append(f"{class_dir}_{numbers_in_name[0]}")
            else:
                photo_ids.append(f"{class_dir}_{f}")
    return pd.DataFrame({'filename': filepaths, 'label': labels, 'photo_id': photo_ids})

# build dataframes for datasets
aug_df = create_df(train_aug_dir)
clean_df = create_df(clean_train_dir)
test_int_df = create_df(test_int_dir)
test_ext_df = create_df(test_ext_dir)

# retrieve image IDs
unique_photo_ids = clean_df['photo_id'].unique()

# create tensorflow dataset
def create_tf_dataset(df, directory, is_training=False):
    filepaths = df['filename'].apply(lambda x: os.path.join(directory, x)).values
    labels = df['label'].map(class_to_idx).values
    
    # assign class weights to give more importance for cases with increasing severity
    weights = np.array([1.6 if l == 2 else 1.2 if l == 1 else 0.7 for l in labels], dtype=np.float32)

    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels, weights))

    def process_path(fp, lbl, weight):
        # reads image from disk
        img = tf.io.read_file(fp)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMG_SIZE)
        img = preprocess_input(img)
        
        # convert multiclass labels into ordinal labels
        coral_lbl = tf.cast(tf.stack([lbl > 0, lbl > 1]), tf.float32)
        return img, coral_lbl, weight

    # applies preprocessing
    ds = ds.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    
    # augmentation for training images
    if is_training:
        def rand_brightness(img, lbl, w):
            return tf.image.random_brightness(img, max_delta=0.2), lbl, w
        ds = ds.map(rand_brightness, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.shuffle(2000, reshuffle_each_iteration=True)
        
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

# build testing datasets
test_int_ds = create_tf_dataset(test_int_df, test_int_dir, is_training=False)
test_ext_ds = create_tf_dataset(test_ext_df, test_ext_dir, is_training=False)

# extract true labels for evaluation
y_true_int = test_int_df['label'].map(class_to_idx).values
y_true_ext = test_ext_df['label'].map(class_to_idx).values

# define coral loss function
def coral_loss(y_true, logits):
    # per-sample loss to apply class weights
    loss_per_sample = tf.reduce_mean(
        tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.cast(y_true, tf.float32), logits=logits), 
        axis=1
    )
    return loss_per_sample

# custom accuracy metrics for CORAL
def ordinal_accuracy(y_true, logits):
    preds = tf.cast(tf.sigmoid(logits) > 0.5, tf.float32)
    match = tf.reduce_all(tf.equal(preds, tf.cast(y_true, tf.float32)), axis=1)
    return tf.reduce_mean(tf.cast(match, tf.float32))

# convert CORAL logits into probabilities
def coral_decode(logits, threshold=0.5):
    probs = tf.sigmoid(logits / T).numpy()
    return np.sum(probs > threshold, axis=1)

# extract probabilties for multiclass analysis
def get_multiclass_probs(pred_logits):
    p = tf.sigmoid(pred_logits / T).numpy()
    prob_normal = 1 - p[:, 0]
    prob_mild = p[:, 0] - p[:, 1]
    prob_severe = p[:, 1]
    return np.vstack([prob_normal, prob_mild, prob_severe]).T

# construct model using MobileNetV2
def build_model():
    inp = Input(shape=(224, 224, 3))
    
    # apply augmentations during training
    x = tf.keras.layers.RandomFlip("horizontal")(inp)
    x = tf.keras.layers.RandomRotation(0.05)(x)
    x = tf.keras.layers.RandomTranslation(0.1, 0.1)(x)
    x = tf.keras.layers.RandomZoom(0.2)(x)
    
    # retrieve base model
    base = MobileNetV2(weights="imagenet", include_top=False, input_tensor=x)
    base.trainable = False
    
    
    x = GlobalAveragePooling2D()(base.output)
    x = Dense(128, activation="relu", kernel_regularizer=l2(3e-4))(x)
    x = Dropout(0.3)(x)
    x = Dense(64, activation="relu", kernel_regularizer=l2(3e-4))(x)
    x = Dropout(0.2)(x)
    out = Dense(2)(x) 
    
    return Model(inp, out), base

# evaluation for testing datasets
def calculate_metrics(y_true, y_pred, logits, dataset_name, verbose=True):
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    probs = get_multiclass_probs(logits)
    
    # compute per-class sensitivity and specificity 
    specs, sens = [], []
    for i in range(len(cm)):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - (tp + fp + fn)
        specs.append(tn / (tn + fp) if (tn + fp) > 0 else 0)
        sens.append(tp / (tp + fn) if (tp + fn) > 0 else 0)

    # convert multiclass labels into one-vs-rest     
    y_true_bin = label_binarize(y_true, classes=[0, 1, 2])
    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(3):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        
    macro_auc = np.mean(list(roc_auc.values()))
    
    # reporting for pdf output
    if verbose:
        print("\n" + "=" * 50)
        print(dataset_name)
        print("=" * 50)
        print(f"\nAccuracy: {acc:.4f}\n")
        print("Classification Report:\n")
        print(classification_report(y_true, y_pred, target_names=class_mapping))
        print("Confusion Matrix:\n")
        print(cm)
            
    return {"name": dataset_name, "y_true": y_true, "y_pred": y_pred, "cm": cm, "acc": acc, "specs": specs, "sens": sens, "fpr": fpr, "tpr": tpr, "roc_auc": roc_auc, "macro_auc": macro_auc, "probs": probs}

# generate Grad-CAM++ heatmaps
def gradcam_plus_plus_coral(img_array, model, class_idx, last_conv_layer_name='conv5_block16_concat'):
    # create model for gradient extraction
    grad_model = Model(inputs=model.inputs, outputs=[model.get_layer(last_conv_layer_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_outputs, logits = grad_model(img_array)
        p = tf.sigmoid(logits / T)
        if class_idx == 0: 
            target = 1 - p[:, 0]
        elif class_idx == 1: 
            target = p[:, 0] - p[:, 1]
        else: 
            target = p[:, 1]

    grads = tape.gradient(target, conv_outputs)
    if grads is None: 
        return np.zeros((conv_outputs.shape[1], conv_outputs.shape[2]))
    # extract feature maps and gradients
    conv_outputs, grads = conv_outputs[0], grads[0]
    grads_squared, grads_cubed = tf.square(grads), tf.square(grads) * grads
    # sum activations and calculate coefficients
    global_sum = tf.reduce_sum(conv_outputs, axis=(0, 1))
    alpha_num = grads_squared
    alpha_denom = 2 * grads_squared + grads_cubed * global_sum
    alpha_denom = tf.where(alpha_denom != 0.0, alpha_denom, tf.ones_like(alpha_denom))
    alphas = alpha_num / alpha_denom
    weights = tf.reduce_sum(alphas * tf.nn.relu(grads), axis=(0, 1))
    heatmap = tf.reduce_sum(weights * conv_outputs, axis=-1)
    heatmap = tf.nn.relu(heatmap)
    heatmap /= tf.reduce_max(heatmap) + 1e-10
    return heatmap.numpy()

# cross validation loop
kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)

ensemble_int_logits = np.zeros((len(test_int_df), 2))
ensemble_ext_logits = np.zeros((len(test_ext_df), 2))

# create dictionaries to track metrics
metrics_history = {'loss': [], 'ordinal_accuracy': [], 'val_loss': [], 'val_ordinal_accuracy': []}
phase_1_lengths = []

fold_int_accs, fold_int_sens, fold_int_specs, fold_int_aucs = [], [], [], []
fold_ext_accs, fold_ext_sens, fold_ext_specs, fold_ext_aucs = [], [], [], []

best_val_acc = 0.0
best_model_path = f"best_fold_{cnn_model_name}.keras" 

mean_fpr = np.linspace(0, 1, 100)
tprs_dict_ext = {0: [], 1: [], 2: []}
aucs_dict_ext = {0: [], 1: [], 2: []}
tprs_dict_int = {0: [], 1: [], 2: []}
aucs_dict_int = {0: [], 1: [], 2: []}

# 5-fold cross-validation loop 
for fold, (train_idx, val_idx) in enumerate(kf.split(unique_photo_ids)):
    print(f"\n{'='*40}\nStarting Fold {fold + 1}/{n_splits}\n{'='*40}")
    
    train_df = aug_df[aug_df['photo_id'].isin(unique_photo_ids[train_idx])]
    val_df = clean_df[clean_df['photo_id'].isin(unique_photo_ids[val_idx])]
    
    train_ds = create_tf_dataset(train_df, train_aug_dir, is_training=True)
    val_ds = create_tf_dataset(val_df, clean_train_dir, is_training=False)

    model, base = build_model()
    
    # phase 1: feature extraction
    model.compile(optimizer=Adam(lr_p1), loss=coral_loss, metrics=[ordinal_accuracy])
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs_p1_limit, callbacks=[EarlyStopping(patience=patience_val, restore_best_weights=True)], verbose=1)
    phase_1_lengths.append(len(h1.history['loss']))

    # phase 2: fine-tuning
    base.trainable = True
    # unfreeze top layers
    for layer in base.layers:
        if not any(layer.name.startswith(prefix) for prefix in ['block_13', 'block_14', 'block_15', 'block_16', 'Conv_1']):
                layer.trainable = False

    model.compile(optimizer=Adam(lr_p2), loss=coral_loss, metrics=[ordinal_accuracy])
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=epochs_p2_limit, callbacks=[EarlyStopping(patience=patience_val, restore_best_weights=True)], verbose=1)

    for metric in metrics_history.keys():
        metrics_history[metric].append(h1.history[metric] + h2.history[metric])

    # calculate metrics for internal validation
    int_logits = model.predict(test_int_ds)
    int_preds = coral_decode(int_logits)
    res_int_fold = calculate_metrics(y_true_int, int_preds, int_logits, f"Fold {fold+1} Internal", verbose=False)
    
    fold_int_accs.append(res_int_fold['acc'])
    fold_int_sens.append(np.mean(res_int_fold['sens']))
    fold_int_specs.append(np.mean(res_int_fold['specs']))
    fold_int_aucs.append(res_int_fold['macro_auc'])

    # calculate metrics for external validation
    ext_logits = model.predict(test_ext_ds)
    ext_preds = coral_decode(ext_logits)
    res_ext_fold = calculate_metrics(y_true_ext, ext_preds, ext_logits, f"Fold {fold+1} External", verbose=False)
    
    fold_ext_accs.append(res_ext_fold['acc'])
    fold_ext_sens.append(np.mean(res_ext_fold['sens']))
    fold_ext_specs.append(np.mean(res_ext_fold['specs']))
    fold_ext_aucs.append(res_ext_fold['macro_auc'])

    ensemble_int_logits += int_logits / n_splits
    ensemble_ext_logits += ext_logits / n_splits
    
    #compute ROC metrics
    fold_probs = get_multiclass_probs(ext_logits)
    y_true_ext_bin = label_binarize(y_true_ext, classes=[0, 1, 2])
    for i in range(3):
        fpr_f, tpr_f, _ = roc_curve(y_true_ext_bin[:, i], fold_probs[:, i])
        aucs_dict_ext[i].append(auc(fpr_f, tpr_f))
        interp_tpr = np.interp(mean_fpr, fpr_f, tpr_f)
        interp_tpr[0] = 0.0
        tprs_dict_ext[i].append(interp_tpr)
    
    
    fold_probs_int = get_multiclass_probs(int_logits)
    y_true_int_bin = label_binarize(y_true_int, classes=[0, 1, 2])
    for i in range(3):
        fpr_f, tpr_f, _ = roc_curve(y_true_int_bin[:, i], fold_probs_int[:, i])
        aucs_dict_int[i].append(auc(fpr_f, tpr_f))
        interp_tpr = np.interp(mean_fpr, fpr_f, tpr_f)
        interp_tpr[0] = 0.0
        tprs_dict_int[i].append(interp_tpr)

    fold_val_acc = max(h2.history['val_ordinal_accuracy'])
    if fold_val_acc > best_val_acc:
        best_val_acc = fold_val_acc
        model.save(best_model_path)
        print(f"*** New best fold (Val Acc: {best_val_acc:.4f}), saving full model. ***")

# ensemble evaluation
y_pred_int = coral_decode(ensemble_int_logits)
y_pred_ext = coral_decode(ensemble_ext_logits)

res_int = calculate_metrics(y_true_int, y_pred_int, ensemble_int_logits, "INTERNAL TEST SET (Ensemble)", verbose=True)
res_ext = calculate_metrics(y_true_ext, y_pred_ext, ensemble_ext_logits, "EXTERNAL TEST SET (Ensemble)", verbose=True)

# pdf report generation
print("\nGenerating PDF Report")
report_name = f'{cnn_model_name}_CV5_Full_Report_{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}.pdf'
with PdfPages(report_name) as pdf:
    plt.rc('font', size=12)

    # 1. info page with all metrics
    plt.figure(figsize=(11.69, 8.27))
    txt = f'''5-Fold CORAL Multi-Class Evaluation Report
Started: {start_time_str}
Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Model Architecture: {cnn_model_name}

AGGREGATE INTERNAL PERFORMANCE ACROSS {n_splits} FOLDS:
Average Accuracy:    {np.mean(fold_int_accs):.4f} ± {np.std(fold_int_accs):.4f}
Average Sensitivity: {np.mean(fold_int_sens):.4f} ± {np.std(fold_int_sens):.4f}
Average Specificity: {np.mean(fold_int_specs):.4f} ± {np.std(fold_int_specs):.4f}
Average Macro-AUC:   {np.mean(fold_int_aucs):.4f} ± {np.std(fold_int_aucs):.4f}

AGGREGATE EXTERNAL PERFORMANCE ACROSS {n_splits} FOLDS:
Average Accuracy:    {np.mean(fold_ext_accs):.4f} ± {np.std(fold_ext_accs):.4f}
Average Sensitivity: {np.mean(fold_ext_sens):.4f} ± {np.std(fold_ext_sens):.4f}
Average Specificity: {np.mean(fold_ext_specs):.4f} ± {np.std(fold_ext_specs):.4f}
Average Macro-AUC:   {np.mean(fold_ext_aucs):.4f} ± {np.std(fold_ext_aucs):.4f}

ENSEMBLE EXTERNAL METRICS (Combined Logits):
Accuracy: {res_ext['acc']:.4f}
Macro Specificity: {np.mean(res_ext['specs']):.4f}
Macro Sensitivity: {np.mean(res_ext['sens']):.4f}

External Classification Report:
{classification_report(res_ext['y_true'], res_ext['y_pred'], target_names=class_mapping)}
'''
    plt.text(0.05, 0.98, txt, size=11, ha='left', va='top', family='monospace')
    plt.axis("off")
    pdf.savefig()
    plt.close()

    # 2. graph for loss and accuracy over epochs
    for metric in ['loss', 'ordinal_accuracy']:
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        max_len = max([len(h) for h in metrics_history[metric]])
        pad_t = np.array([h + [h[-1]]*(max_len - len(h)) for h in metrics_history[metric]])
        pad_v = np.array([h + [h[-1]]*(max_len - len(h)) for h in metrics_history[f'val_{metric}']])
        plt.plot(np.mean(pad_t, axis=0), label=f'Mean Train {metric}', color='blue', lw=2)
        plt.plot(np.mean(pad_v, axis=0), label=f'Mean Val {metric}', color='orange', linestyle='--', lw=2)
        for i in range(n_splits):
            plt.plot(pad_t[i], color='blue', alpha=0.15)
            plt.plot(pad_v[i], color='orange', alpha=0.15, linestyle='--')

        plt.axvline(x=int(np.mean(phase_1_lengths)) - 1, color='red', linestyle=':', label='Avg Fine-Tuning Start')
        plt.title(f'Cross-Validated {metric} Over Epochs')
        plt.xlabel('Total Epochs')
        plt.ylabel(metric)
        plt.legend()
        plt.grid(True, alpha=0.3)
        pdf.savefig()
        plt.close()

    # 3. confusion matrix graph
    for result_dict in [res_int, res_ext]:
        plt.figure(figsize=(7, 6))
        sns.heatmap(result_dict["cm"], annot=True, fmt="d", xticklabels=class_mapping, yticklabels=class_mapping, cmap="Blues")
        plt.title(f"{result_dict['name']} Confusion Matrix")
        plt.ylabel('True Class')
        plt.xlabel('Predicted Class')
        pdf.savefig()
        plt.close()
    
    # 4. graph for roc in internal validation
    plt.figure(figsize=(11.69, 8.27))
    colors = ['blue', 'green', 'red']
    for i in range(3):
        mean_tpr = np.mean(tprs_dict_int[i], axis=0)
        mean_tpr[-1] = 1.0
        std_tpr = np.std(tprs_dict_int[i], axis=0)
        tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
        tprs_lower = np.maximum(mean_tpr - std_tpr, 0)

        # solid line for mean roc 
        plt.plot(mean_fpr, mean_tpr, color=colors[i], lw=2,
                label=f'{class_mapping[i]} Mean ROC (AUC={np.mean(aucs_dict_int[i]):.3f}, n_folds={n_splits})')
        # shading for standard deviation
        plt.fill_between(mean_fpr, tprs_lower, tprs_upper, color=colors[i], alpha=0.1)

        # faded line for each fold
        plt.plot(res_int["fpr"][i], res_int["tpr"][i], color=colors[i], linestyle=':', lw=2,
                label=f'{class_mapping[i]} Ensemble ROC (AUC={res_int["roc_auc"][i]:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=1)  # diagonal reference line
    plt.title('Cross-Validated One-vs-Rest ROC (Internal Set)')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(alpha=0.3)
    pdf.savefig()
    plt.close()

    # 5. graph for roc in external validation
    plt.figure(figsize=(11.69, 8.27))
    colors = ['blue', 'green', 'red']
    for i in range(3):
        mean_tpr = np.mean(tprs_dict_ext[i], axis=0)
        mean_tpr[-1] = 1.0
        std_tpr = np.std(tprs_dict_ext[i], axis=0)
        tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
        tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
        plt.plot(mean_fpr, mean_tpr, color=colors[i], label=f'{class_mapping[i]} Mean ROC (AUC={np.mean(aucs_dict_ext[i]):.3f})', lw=2)
        plt.fill_between(mean_fpr, tprs_lower, tprs_upper, color=colors[i], alpha=0.1)
        plt.plot(res_ext["fpr"][i], res_ext["tpr"][i], color=colors[i], linestyle=':', lw=2, label=f'{class_mapping[i]} Ensemble (AUC={res_ext["roc_auc"][i]:.3f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.title('Cross-Validated One-vs-Rest ROC (External Set)')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    pdf.savefig()
    plt.close()

    # 6. graph for predicted probabilities per class
    plt.figure(figsize=(11.69, 8.27))
    for i, color in enumerate(colors):
        probs = res_ext['probs'][res_ext['y_true'] == i][:, i]
        plt.hist(probs, bins=40, alpha=0.5, color=color, label=f'True {class_mapping[i]}')
    plt.title('Ensemble Predicted Probabilities per Class')
    plt.xlabel('Predicted Probability of True Class')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(alpha=0.3)
    pdf.savefig()
    plt.close()

    # 7. Grad-CAM++ image generation
    print("Generating Grad-CAM++ images")
    best_model = tf.keras.models.load_model(best_model_path, custom_objects={'coral_loss': coral_loss, 'ordinal_accuracy': ordinal_accuracy})
    
    # retrieve images and labels
    images_list, labels_list = [], []
    for x, y, _ in test_ext_ds.take(1):
        images_list.append(x)
        labels_list.append(y)
    
    images = np.concatenate(images_list, axis=0)
    labels_coral = np.concatenate(labels_list, axis=0)
    labels = np.sum(labels_coral > 0.5, axis=1).astype(int)
    
    preds_logits = best_model.predict(images)
    preds = coral_decode(preds_logits)
    
    # choose at least 10 images for Grad-CAM++ generation
    selected_idx = np.random.choice(len(images), min(10, len(images)), replace=False)
    for i in selected_idx:
        img = images[i]
        vis_img = (img - img.min()) / (img.max() - img.min())
        img_tensor = np.expand_dims(img, axis=0).astype(np.float32)

        # generate and overlay the heatmap
        heatmap = gradcam_plus_plus_coral(img_tensor, best_model, preds[i])
        heatmap = cv2.resize(heatmap, (224, 224), interpolation=cv2.INTER_CUBIC)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(vis_img)
        im = ax.imshow(heatmap, cmap='jet', alpha=0.4, interpolation='bilinear')
        
        status = "CORRECT" if preds[i] == labels[i] else "WRONG"
        ax.set_title(f"{status} | True: {class_mapping[labels[i]]} | Pred: {class_mapping[preds[i]]}")
        plt.colorbar(im, ax=ax)
        pdf.savefig(dpi=300)
        plt.close()

print(f"PDF saved as: {report_name}")