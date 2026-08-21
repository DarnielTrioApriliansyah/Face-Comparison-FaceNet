# Face-Comparison-FaceNet

A deep learning-based face comparison application using **FaceNet,
TensorFlow/Keras, OpenCV, Python, and Tkinter** to measure the
similarity between two face images.

The application allows users to upload two images, preprocess the
images, extract facial embeddings using a pretrained FaceNet model, and
calculate their similarity using **cosine similarity**.

------------------------------------------------------------------------

## List of Content

-   [Introduction](#Introduction)
-   [Literature](#Literature)
    -   [Face Recognition](#Face-Recognition)
    -   [FaceNet](#FaceNet)
    -   [TensorFlow and Keras](#TensorFlow-and-Keras)
    -   [Face Embedding](#Face-Embedding)
    -   [Cosine Similarity](#Cosine-Similarity)
    -   [OpenCV](#OpenCV)
    -   [Tkinter](#Tkinter)
-   [Design](#Design)
    -   [Software Design](#Software-Design)
    -   [System Workflow](#System-Workflow)
-   [Programs](#Programs)
    -   [Image Upload](#Image-Upload)
    -   [Image Preprocessing](#Image-Preprocessing)
    -   [Face Embedding](#Face-Embedding-Program)
    -   [Similarity Calculation](#Similarity-Calculation)
    -   [Graphical Interface](#Graphical-Interface)
-   [Installation](#Installation)
-   [Running the Program](#Running-the-Program)
-   [Result](#Result)
    -   [Initial Interface](#Initial-Interface)
    -   [Comparison of the Same Person at Different
        Ages](#Comparison-of-the-Same-Person-at-Different-Ages)
    -   [Comparison of Different
        People](#Comparison-of-Different-People)
    -   [Comparison of the Same Person](#Comparison-of-the-Same-Person)
    -   [Result Summary](#Result-Summary)
------------------------------------------------------------------------

## Introduction

Face recognition is a biometric technology that can be used to compare
and verify human faces. Compared with conventional identification
methods such as passwords or identification cards, face-based systems
can provide a contactless and convenient approach to identity
verification.

One of the important challenges in face recognition is that the
appearance of a person's face can change because of age, lighting,
facial expression, hairstyle, and image quality.

This project implements a **FaceNet-based face comparison system**.
Instead of directly classifying an image according to a person's
identity, FaceNet converts a face image into a numerical representation
called a **face embedding**.

Two face embeddings are then compared using **cosine similarity**. A
higher similarity value indicates that the two embeddings have a more
similar direction in the feature space.

The application provides a graphical interface developed using
**Tkinter**. Users can upload two face images and press the **START**
button to perform the comparison.

The main goal of this project is to demonstrate how deep learning-based
face embeddings can be used to compare two face images, including images
of the same person captured at different ages.

------------------------------------------------------------------------

## Literature

### Face Recognition

<p align="center">
  <img src="images/face.jpg" width="400">
</p>

Face recognition is a computer vision and biometric technique used to
determine whether two face images belong to the same person or to
identify a person from a collection of known faces.

A face recognition system generally involves several stages:

1.  Face detection
2.  Image preprocessing
3.  Feature extraction
4.  Feature comparison
5.  Similarity or identity decision

In this project, FaceNet is used for feature extraction, while cosine
similarity is used to compare the resulting embeddings.

------------------------------------------------------------------------

### FaceNet

FaceNet is a deep learning model introduced by Schroff, Kalenichenko,
and Philbin for face recognition, verification, and clustering.

The main concept of FaceNet is to transform a face image into a compact
numerical vector called an **embedding**. Images of the same person are
expected to produce embeddings that are closer to one another, while
images of different people tend to produce embeddings that are more
separated.

FaceNet is trained using a **triplet loss** approach involving:

-   Anchor image
-   Positive image
-   Negative image

The training objective is to make the embedding of the anchor closer to
the positive image and farther from the negative image.

In this project, a pretrained FaceNet model from the `keras-facenet`
package is used:

``` python
from keras_facenet import FaceNet

embedder = FaceNet()
```

The pretrained model is used directly for extracting face embeddings
rather than training a new FaceNet model from scratch.

------------------------------------------------------------------------

### TensorFlow and Keras

TensorFlow is an open-source framework developed for numerical
computation and machine learning.

Keras provides a high-level API for developing and using neural network
models.

In this project, the FaceNet implementation is accessed through the
`keras_facenet` package, while the underlying deep learning computation
is supported by the TensorFlow/Keras ecosystem.

The model receives preprocessed face images and generates embeddings
that are subsequently compared using cosine similarity.

------------------------------------------------------------------------

### Face Embedding

A face embedding is a numerical representation of facial characteristics
generated by a deep learning model.

Instead of comparing raw pixels directly, the system compares the
feature representations produced by FaceNet.

The process can be represented as:

``` text
Face Image
    │
    ▼
Preprocessing
    │
    ▼
FaceNet
    │
    ▼
Face Embedding
```

Two embeddings can then be compared to determine their similarity.

------------------------------------------------------------------------

### Cosine Similarity

Cosine similarity measures the similarity between two vectors based on
the cosine of the angle between them.

For two vectors `A` and `B`, cosine similarity can be expressed as:

``` text
cosine_similarity(A, B) =
        (A · B)
        ─────────────
        ||A|| ||B||
```

where:

-   `A` = embedding of the first image
-   `B` = embedding of the second image
-   `A · B` = dot product of the two embeddings
-   `||A||` and `||B||` = vector magnitudes

In the Python program, the calculation is performed using:

``` python
from sklearn.metrics.pairwise import cosine_similarity

sim = cosine_similarity([emb1], [emb2])[0][0]
percent = sim * 100
```

The resulting similarity is converted into a percentage for display in
the GUI.

------------------------------------------------------------------------

### OpenCV

OpenCV is an open-source computer vision library used for image
processing.

In the implemented program, OpenCV is used to:

-   Read image files
-   Convert BGR images to RGB
-   Resize images
-   Prepare images before FaceNet embedding extraction

The preprocessing function is:

``` python
def preprocess(self, image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (160, 160))
    return img
```

The face images supplied to FaceNet are therefore resized to **160 × 160
pixels**.

------------------------------------------------------------------------

### Tkinter

Tkinter is the standard Python library for creating graphical user
interfaces.

In this project, Tkinter is used to create the **Face Comparison**
application.

The interface provides:

-   Upload Photo 1
-   Upload Photo 2
-   Image previews
-   START button
-   Progress bar
-   Similarity result

The application window is configured with a size of:

``` text
800 × 600 pixels
```

------------------------------------------------------------------------

## Design

The project is a software-based face comparison system. The complete
processing pipeline is executed on a computer using Python.

### Software Design

The system consists of four main stages:

1.  **Input images**
2.  **Image preprocessing**
3.  **Face embedding extraction**
4.  **Similarity calculation**

The software components are:

  Component           Function
  ------------------- ------------------------------------------
  **Python**          Main programming language
  **Tkinter**         Graphical user interface
  **Pillow**          Image preview in GUI
  **OpenCV**          Image processing
  **NumPy**           Numerical array processing
  **Keras-FaceNet**   Face embedding extraction
  **Scikit-learn**    Cosine similarity calculation
  **Threading**       Runs comparison without blocking the GUI

------------------------------------------------------------------------

### System Workflow

``` text
              ┌───────────────────┐
              │   Upload Photo 1  │
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ Image Preprocessing│
              └─────────┬─────────┘
                        │
                        ▼
              ┌───────────────────┐
              │      FaceNet      │
              │ Embedding 1       │
              └─────────┬─────────┘
                        │
                        │
              ┌─────────▼─────────┐
              │ Cosine Similarity │
              └─────────▲─────────┘
                        │
              ┌─────────┴─────────┐
              │      FaceNet      │
              │ Embedding 2       │
              └─────────▲─────────┘
                        │
              ┌─────────┴─────────┐
              │ Image Preprocessing│
              └─────────▲─────────┘
                        │
              ┌─────────┴─────────┐
              │   Upload Photo 2  │
              └───────────────────┘
                        │
                        ▼
              ┌───────────────────┐
              │ Similarity Result │
              │       (%)         │
              └───────────────────┘
```

------------------------------------------------------------------------

## Programs

### Image Upload

The application allows users to select two image files using Tkinter's
file dialog.

Supported image formats are:

``` text
.jpg
.jpeg
.png
```

The selected images are displayed in the GUI before comparison.

The upload function uses:

``` python
path = filedialog.askopenfilename(
    filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
)
```

------------------------------------------------------------------------

### Image Preprocessing

Before the images are passed to FaceNet, they are processed using
OpenCV.

The steps are:

1.  Read the image.
2.  Convert BGR to RGB.
3.  Resize to 160 × 160 pixels.

``` python
def preprocess(self, image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (160, 160))
    return img
```

------------------------------------------------------------------------

### Face Embedding Program

The FaceNet model is initialized once when the application starts:

``` python
embedder = FaceNet()
```

The embeddings are generated as follows:

``` python
emb1 = embedder.embeddings([img1])[0]
emb2 = embedder.embeddings([img2])[0]
```

The resulting vectors represent the extracted facial features of the two
input images.

------------------------------------------------------------------------

### Similarity Calculation

The two embeddings are compared using cosine similarity:

``` python
sim = cosine_similarity([emb1], [emb2])[0][0]
percent = sim * 100
```

The similarity value is then passed to the GUI.

The application uses a display rule in which:

``` python
color = "green" if target_percent > 70 else "orange"
```

Therefore, results above 70% are displayed in green, while lower results
are displayed in orange.

> **Important:** The 70% value in the program is a GUI display
> threshold, not a formally validated biometric verification threshold.

------------------------------------------------------------------------

### Graphical Interface

The main application class is:

``` python
class FaceCompareApp:
```

The GUI contains two image upload sections:

``` text
┌─────────────────────┐     ┌─────────────────────┐
│    UPLOAD FOTO 1    │     │    UPLOAD FOTO 2    │
│                     │     │                     │
│     Image 1         │     │     Image 2         │
│                     │     │                     │
└─────────────────────┘     └─────────────────────┘

                 ┌───────────────┐
                 │     START     │
                 └───────────────┘

             ─────────────────────
                 Progress Bar

              Kemiripan wajah: XX%
```

A separate thread is used when the comparison begins:

``` python
thread = threading.Thread(target=self.compare_faces)
thread.start()
```

This prevents the image comparison process from blocking the main GUI
thread.

------------------------------------------------------------------------

## Installation

### Requirements

The project requires:

-   Python 3
-   Tkinter
-   OpenCV
-   NumPy
-   Pillow
-   Keras-FaceNet
-   TensorFlow
-   Scikit-learn

------------------------------------------------------------------------

### Install Dependencies

Install the required Python packages:

``` bash
pip install opencv-python
pip install numpy
pip install pillow
pip install keras-facenet
pip install tensorflow
pip install scikit-learn
```

Tkinter is normally included with Python on Windows. On Linux, it may
need to be installed through the operating system package manager.

------------------------------------------------------------------------

## Running the Program

### 1. Clone the Repository

``` bash
git clone https://github.com/your-username/Face-Comparison-FaceNet.git
```

Move into the project directory:

``` bash
cd Face-Comparison-FaceNet
```

### 2. Install Dependencies

``` bash
pip install -r requirements.txt
```

### 3. Run the Application

``` bash
python interface.py
```

The application window will appear.

### 4. Upload Two Images

Click:

``` text
UPLOAD FOTO 1
```

and select the first face image.

Then click:

``` text
UPLOAD FOTO 2
```

and select the second face image.

### 5. Start Comparison

Press:

``` text
START
```

The program will:

1.  Preprocess both images.
2.  Generate FaceNet embeddings.
3.  Calculate cosine similarity.
4.  Convert the result into a percentage.
5.  Display the similarity result.

------------------------------------------------------------------------

## Result

### Initial Interface

<p align="center">
  <img src="images/interface.png" width="400">
</p>

The initial interface provides two image upload areas and a START
button.

The interface is designed to make the comparison process simple: users
only need to select two images and start the comparison.

------------------------------------------------------------------------

### Comparison of the Same Person at Different Ages

<p align="center">
  <img src="images/usia.png" width="400">
</p>

The first experiment compares a childhood photograph with a photograph
of the same person at a later age.

The reported similarity result is:

``` text
83.14%
```

This indicates that the two images have a relatively high similarity
according to the FaceNet embedding representation and cosine similarity
calculation.

The result demonstrates that the system can produce a high similarity
value even when the person's appearance changes with age.

------------------------------------------------------------------------

### Comparison of Different People

<p align="center">
  <img src="images/beda.png" width="400">
</p>

The second experiment compares photographs belonging to different
individuals.

The reported similarity result is:

``` text
11.31%
```

The low similarity value indicates that the two face embeddings are
substantially different.

This result demonstrates the ability of the implemented
feature-comparison approach to distinguish the tested images of
different individuals.

------------------------------------------------------------------------

### Comparison of the Same Person

<p align="center">
  <img src="images/sama.png" width="400">
</p>

The third experiment compares two photographs of the same individual
captured at different times.

The reported similarity result is:

``` text
88.94%
```

The high similarity value indicates strong agreement between the two
face embeddings.

Changes in lighting, hairstyle, facial expression, or other visual
conditions may still occur, but the FaceNet representation can preserve
important facial characteristics.

------------------------------------------------------------------------

### Result Summary

  Experiment   Image Comparison                Cosine Similarity
  ------------ ----------------------------- -------------------
  **1**        Same person, different age             **83.14%**
  **2**        Different people                       **11.31%**
  **3**        Same person, different time            **88.94%**

The experimental results show a clear difference between the tested
same-person and different-person comparisons.

The same-person comparisons produced relatively high similarity values:

``` text
83.14%
88.94%
```

while the different-person comparison produced a much lower value:

``` text
11.31%
```

These results demonstrate the potential of FaceNet embeddings and cosine
similarity for face-image comparison.

> **Note:** These values represent similarity scores from the tested
> images. They should not be interpreted as a general accuracy
> percentage of a biometric authentication system because the experiment
> uses only a small number of image comparisons.

------------------------------------------------------------------------
