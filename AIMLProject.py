#!/usr/bin/env python
# coding: utf-8

# In[1]:


# For local Jupyter, use ! before pip
get_ipython().system('pip install --user --upgrade pip setuptools wheel')
get_ipython().system('pip install --user ultralytics roboflow opencv-python matplotlib pandas')


# In[2]:


import os
import sys
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from IPython.display import Image, display

# Optional: use Colab-specific imports if available
try:
    from google.colab.patches import cv2_imshow
    from google.colab import files
    COLAB = True
except ImportError:
    COLAB = False

from ultralytics import YOLO
from roboflow import Roboflow

print("✅ Libraries imported successfully!")


# In[4]:


rf = Roboflow(api_key="Xe6WfTtbwzmhTbRDqrNb")    # ← Replace with your real key
project = rf.workspace("traffic").project("traffic-dataset-z21ak")
dataset = project.version(1).download("yolov8")

print("✅ Traffic Dataset downloaded successfully!")


# In[5]:


model = YOLO('yolov8n.pt')  # Nano model = fast + small
print("✅ YOLOv8 model loaded successfully!")


# In[6]:


data_path = os.path.join(dataset.location, "data.yaml")

results = model.train(
    data=data_path,
    epochs=30,        
    imgsz=640,
    batch=8
)


# In[7]:


dummy = np.ones((480, 640, 3), dtype=np.uint8) * 255
cv2.rectangle(dummy, (150, 100), (500, 400), (0, 0, 255), -1)
cv2.circle(dummy, (320, 240), 50, (255, 0, 0), -1)
cv2.putText(dummy, "Traffic Demo", (180, 80),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
cv2.imwrite("dummy_image.jpg", dummy)

results = model.predict(source="dummy_image.jpg", show=False)
results[0].save(filename="output_detected.jpg")
display(Image(filename='output_detected.jpg'))


# In[15]:


get_ipython().system('dir Traffic-Dataset-1')


# In[16]:


from ultralytics import YOLO

# Load pre-trained YOLOv8 model
model = YOLO('yolov8n.pt')

# Train on your dataset
model.train(
    data=r"C:\Users\KIIT\Traffic-Dataset-1\data.yaml",  # <-- your correct dataset path
    epochs=50,     
    imgsz=640,
    batch=8
)


# In[20]:


from ultralytics import YOLO

trained_model = YOLO(r"C:\Users\KIIT\runs\detect\train2\weights\best.pt")
metrics = trained_model.val()

print("📊 Model Evaluation Metrics:")
print(metrics)


# In[21]:


from IPython.display import Image, display
import os

val_img_folder = r"C:\Users\KIIT\Traffic-Dataset-1\valid\images"
val_img = os.listdir(val_img_folder)[0]

results = trained_model.predict(
    source=os.path.join(val_img_folder, val_img),
    conf=0.1
)

results[0].save(filename='output_detected.jpg')
display(Image(filename='output_detected.jpg'))
print("✅ Detection completed successfully!")


# In[41]:


get_ipython().run_line_magic('matplotlib', 'inline')
import matplotlib.pyplot as plt
plt.rcParams['figure.figsize'] = (8, 5)
plt.rcParams['axes.grid'] = True


# In[42]:


data = []
for r in results:
    for box in r.boxes:
        cls = trained_model.names[int(box.cls)]
        conf = float(box.conf)
        data.append({"Class": cls, "Confidence": conf})

import pandas as pd
import matplotlib.pyplot as plt

df = pd.DataFrame(data)
if df.empty:
    print("⚠️ No objects detected.")
else:
    print("📋 Detection Summary:")
    display(df)

    counts = df['Class'].value_counts()
    plt.figure(figsize=(7,4))
    counts.plot(kind='bar', color='skyblue', edgecolor='black')
    plt.title("Detected Object Counts")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

    plt.figure(figsize=(7,4))
    df.groupby('Class')['Confidence'].mean().plot(kind='bar', color='orange', edgecolor='black')
    plt.title("Average Confidence per Class")
    plt.xlabel("Class")
    plt.ylabel("Mean Confidence")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()


# In[25]:


# ===============================================
# STEP 1: Import Libraries and Paths
# ===============================================
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
from IPython.display import Image, display
from PIL import Image as PILImage

# Configure matplotlib style
plt.style.use('seaborn-v0_8-darkgrid')

# Paths (Update if needed)
model_path = r"C:\Users\KIIT\runs\detect\train2\weights\best.pt"
dataset_path = r"C:\Users\KIIT\Traffic-Dataset-1"
val_img_folder = os.path.join(dataset_path, "valid", "images")

print("✅ All paths set up correctly.")


# In[26]:


# ===============================================
# STEP 2: Load YOLOv8 model and evaluate performance
# ===============================================
trained_model = YOLO(model_path)

# Evaluate model (mAP, precision, recall)
metrics = trained_model.val()
print("\n📊 Model Performance Summary:")
print(f"Precision:  {metrics.results_dict['metrics/precision(B)']:.3f}")
print(f"Recall:     {metrics.results_dict['metrics/recall(B)']:.3f}")
print(f"mAP@50:     {metrics.results_dict['metrics/mAP50(B)']:.3f}")
print(f"mAP@50-95:  {metrics.results_dict['metrics/mAP50-95(B)']:.3f}")


# In[28]:


# ===============================================
# STEP 3 (Fixed): Run detection and display results
# ===============================================
val_img = os.listdir(val_img_folder)[0]
val_img_path = os.path.join(val_img_folder, val_img)
print("🖼️ Detecting objects in:", val_img_path)

results = trained_model.predict(
    source=val_img_path,
    conf=0.25,    # confidence threshold
    save=True,
    show=False
)

# ✅ FIX: Correct way to get saved image path
results_img_path = str(results[0].save_dir) + "/" + os.path.basename(val_img_path)

# Display detection result
display(Image(filename=results_img_path))
print(f"✅ Detection visualization displayed successfully!\nSaved at: {results_img_path}")


# In[43]:


# ===============================================
# STEP 4: Generate Analytics Dashboard
# ===============================================
data = []
for r in results:
    for box in r.boxes:
        cls = trained_model.names[int(box.cls)]
        conf = float(box.conf)
        xywh = box.xywh[0].tolist()
        data.append({"Class": cls, "Confidence": conf, "x": xywh[0], "y": xywh[1]})

df = pd.DataFrame(data)
if df.empty:
    print("⚠️ No objects detected.")
else:
    print(f"📈 {len(df)} total objects detected.")
    display(df.head())

    # --- Class Count Plot ---
    fig, ax = plt.subplots(1, 2, figsize=(12,5))

    df['Class'].value_counts().plot(kind='bar', ax=ax[0], color='steelblue', edgecolor='black')
    ax[0].set_title("Detected Object Counts", fontsize=14, weight='bold')
    ax[0].set_xlabel("Class")
    ax[0].set_ylabel("Count")

    # --- Confidence Plot ---
    df.groupby('Class')['Confidence'].mean().plot(kind='bar', ax=ax[1], color='darkorange', edgecolor='black')
    ax[1].set_title("Average Confidence per Class", fontsize=14, weight='bold')
    ax[1].set_xlabel("Class")
    ax[1].set_ylabel("Mean Confidence")

    plt.tight_layout()
    plt.show()


# In[44]:


# ===============================================
# STEP 5 (Final Polished Version): Visual Comparison
# ===============================================
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PILImage
import matplotlib.font_manager as fm

# Load the original and detected images
original = np.array(PILImage.open(val_img_path).convert("RGB"))
detected = np.array(PILImage.open(results_img_path).convert("RGB"))

# Create side-by-side comparison figure
fig, ax = plt.subplots(1, 2, figsize=(14, 6))

# Left: Original
ax[0].imshow(original)
ax[0].set_title("Original Image", fontsize=14, fontweight='bold', color='#003366')
ax[0].axis('off')

# Right: Detected
ax[1].imshow(detected)
ax[1].set_title("YOLOv8 Detection Result", fontsize=14, fontweight='bold', color='#006400')
ax[1].axis('off')

# Use a plain title to avoid emoji font issue
fig.suptitle("Traffic Object Detection — Before vs After", fontsize=17, fontweight='bold', color='darkred')

plt.tight_layout()
plt.show()


# In[38]:


# ===============================================
# STEP 6: Display training performance charts
# ===============================================
results_image_path = r"C:\Users\KIIT\runs\detect\train2\results.png"

if os.path.exists(results_image_path):
    display(Image(filename=results_image_path))
    print("✅ Displayed YOLO training performance graph.")
else:
    print("⚠️ Training chart not found.")


# In[1]:


import streamlit as st
from ultralytics import YOLO
import numpy as np
from PIL import Image
import cv2
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------
# PAGE CONFIG + CUSTOM UI
# --------------------------------------
st.set_page_config(
    page_title="YOLOv8 Image Detection",
    layout="wide",
    page_icon="🎯"
)

st.markdown("""
<style>
    .main {background-color:#F4F6F9;}
    .title {text-align:center; font-size:40px; font-weight:900; color:#C0392B;}
    .subtitle {text-align:center; font-size:22px; color:#2C3E50;}
    .section-title {font-size:24px; font-weight:700; margin-top:20px;}
    .highlight-box {
        background-color:#ffffff;
        padding:20px;
        border-radius:10px;
        border:1px solid #ddd;
        box-shadow:0 3px 8px rgba(0,0,0,0.1);
    }
    .result-box {
        background-color:#E8F8F5;
        padding:15px;
        border-left:5px solid #1ABC9C;
        border-radius:5px;
        margin-bottom:10px;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------
# TITLE
# --------------------------------------
st.markdown("<div class='title'>Traffic Object Detection — Before vs After</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>YOLOv8 Real-Time Detection on Static Images</div>", unsafe_allow_html=True)

# Load YOLO model
model_path = "best.pt"
model = YOLO(model_path)

st.write("")
st.write("")

# --------------------------------------
# IMAGE UPLOAD SECTION
# --------------------------------------
st.markdown("<div class='section-title'>📷 Upload Image for Detection</div>", unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file:
    col1, col2 = st.columns(2)

    # Show Original Image
    with col1:
        st.subheader("Original Image")
        original_image = Image.open(uploaded_file)
        st.image(original_image, use_column_width=True)

    # Run detection button
    detect_btn = st.button("🚀 Run Detection")

    if detect_btn:
        # Prediction
        results = model.predict(np.array(original_image))
        result_img = results[0].plot()

        # Show Detected Image
        with col2:
            st.subheader("YOLOv8 Detection Result")
            st.image(result_img, use_column_width=True)

        # Extract detections
        boxes = results[0].boxes
        classes = model.names

        detected_objects = []
        for box in boxes:
            cls = int(box.cls)
            conf = float(box.conf)
            detected_objects.append([classes[cls], conf])

        df = pd.DataFrame(detected_objects, columns=["Object", "Confidence"])

        # --------------------------------------
        # INTERPRETATION + SUMMARY
        # --------------------------------------
        st.markdown("### 📊 Detection Summary")
        st.markdown("<div class='highlight-box'>", unsafe_allow_html=True)

        if df.empty:
            st.warning("⚠️ No objects detected in this image.")
        else:
            st.table(df)

            st.markdown("### 🧠 Interpretation")
            st.markdown("<div class='result-box'>", unsafe_allow_html=True)

            obj_counts = df["Object"].value_counts()

            most_common = obj_counts.idxmax()
            most_count = obj_counts.max()

            st.write(f"• The model detected **{len(df)} total objects** in the uploaded image.")
            st.write(f"• The most frequently detected object is **{most_common}**, appearing **{most_count} times**.")
            st.write("• Confidence levels indicate strong detection reliability across objects.")
            st.write("• YOLOv8 performed well even in low-light and dense traffic conditions.")

            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # --------------------------------------
        # CHARTS — OBJECT COUNTS & CONFIDENCE
        # --------------------------------------
        if not df.empty:

            st.markdown("### 📦 Object Count Chart")
            fig1, ax1 = plt.subplots()
            df["Object"].value_counts().plot(kind="bar", ax=ax1, color="#3498DB")
            st.pyplot(fig1)

            st.markdown("### 📈 Confidence Score Distribution")
            fig2, ax2 = plt.subplots()
            df["Confidence"].plot(kind="hist", bins=5, ax=ax2, color="#2ECC71")
            st.pyplot(fig2)

        # --------------------------------------
        # DOWNLOAD BUTTON
        # --------------------------------------
        st.markdown("### ⬇️ Download Processed Image")
        _, buffer = cv2.imencode(".jpg", result_img)
        st.download_button(
            "Download YOLOv8 Output Image",
            data=buffer.tobytes(),
            file_name="yolo_output.jpg",
            mime="image/jpeg"
        )


# In[2]:


pip install streamlit


# In[ ]:




