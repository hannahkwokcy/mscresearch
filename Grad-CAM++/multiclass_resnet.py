import os
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.applications.resnet import preprocess_input

# parameter configuration
MODEL_PATH = r"C:\Users\hk\OneDrive - The University of Liverpool\research\gradcam\best_fold_ResNet50_CORAL_Native.keras"
IMAGE_PATH = 'severe.jpg'   
LAST_CONV_LAYER_NAME = 'conv5_block3_out'     
TARGET_SIZE = (224, 224)                  

# load model
print("Loading model")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# load and preprocess the image
img = cv2.imread(IMAGE_PATH)
img_resized_bgr = cv2.resize(img, TARGET_SIZE)

# apply preprocessing
img_array = np.expand_dims(img_resized_bgr, axis=0) 
img_array = preprocess_input(img_array)

# create rgb copy for base image
img_resized_rgb = cv2.cvtColor(img_resized_bgr, cv2.COLOR_BGR2RGB)

# Grad-CAM++ heatmap generation
def make_gradcam_heatmap(img_array, model, last_conv_layer_name):

    # create model to return feature maps and prediction
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[
            model.get_layer(last_conv_layer_name).output,
            model.output
        ])

    # forward pass
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array, training=False)
        
        logits = predictions[0]
        print(f"Raw CORAL Logits: {logits.numpy()}")
        
        probs = tf.sigmoid(logits)
        
        if probs[0] < 0.5:
            print("Diagnosis: Model is predicting NORMAL.")
            class_channel = -1.0 * tf.reduce_sum(logits)
            
        elif probs[1] < 0.5:
            print("Diagnosis: Model is predicting MILD.")
            class_channel = logits[0] - logits[1]
            
        else:
            print("Diagnosis: Model is predicting SEVERE.")
            class_channel = tf.reduce_sum(logits)

    # first, second, and third-order gradients
    first_grads = tape.gradient(class_channel, conv_outputs)
    second_grads = first_grads ** 2
    third_grads = first_grads ** 3

    conv_outputs = conv_outputs[0]
    first_grads = first_grads[0]
    second_grads = second_grads[0]
    third_grads = third_grads[0]

    # compute Grad-CAM++ alpha coefficients
    global_sum = tf.reduce_sum(conv_outputs, axis=(0, 1))

    alpha_num = second_grads
    alpha_denom = 2.0 * second_grads + third_grads * global_sum

    alpha_denom = tf.where(
        alpha_denom != 0.0,
        alpha_denom,
        tf.ones_like(alpha_denom)
    )

    alphas = alpha_num / alpha_denom

    # normalize alpha values
    alpha_normalization = tf.reduce_sum(
        alphas,
        axis=(0, 1),
        keepdims=True
    )

    alphas = alphas / (alpha_normalization + 1e-8)

    # compute channel importance weights
    weights = tf.reduce_sum(
        tf.nn.relu(first_grads) * alphas,
        axis=(0, 1)
    )

    # generate weighted activation map
    heatmap = tf.reduce_sum(
        weights * conv_outputs,
        axis=-1
    )

    # apply ReLU and normalize
    heatmap = tf.nn.relu(heatmap)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()

print("Generating heatmap")
heatmap = make_gradcam_heatmap(img_array, model, LAST_CONV_LAYER_NAME)

# retrieve original image
heatmap_resized = cv2.resize(heatmap, (img_resized_bgr.shape[1], img_resized_bgr.shape[0]))

# apply heatmap
heatmap_uint8 = np.uint8(255 * heatmap_resized)
jet_colormap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
jet_colormap_rgb = cv2.cvtColor(jet_colormap_bgr, cv2.COLOR_BGR2RGB)
superimposed_img_rgb = cv2.addWeighted(img_resized_rgb, 0.6, jet_colormap_rgb, 0.4, 0)

# visualize the results
fig, ax = plt.subplots(1, 3, figsize=(15, 5))

ax[0].imshow(img_resized_rgb)
ax[0].set_title("Original Segmented Image")
ax[0].axis('off')

ax[1].imshow(heatmap_resized, cmap='jet')
ax[1].set_title("Raw Saliency Map")
ax[1].axis('off')

ax[2].imshow(superimposed_img_rgb)
ax[2].set_title("Grad-CAM Overlay")
ax[2].axis('off')

plt.tight_layout()
plt.show()

final_bgr = cv2.cvtColor(superimposed_img_rgb, cv2.COLOR_RGB2BGR)
cv2.imwrite('gradcam_output.jpg', final_bgr)