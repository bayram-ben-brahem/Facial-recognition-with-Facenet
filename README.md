# Face Recognition with FaceNet

A small end-to-end face recognition project: faces are detected with a Haar cascade, embedded with a pretrained FaceNet model, classified with an SVM, and served through a Streamlit web app.

**Live demo:** https://facial-recognition-with-facenet-srtym4hbdtm4cgwwjtcunj.streamlit.app/

## Pipeline

```
photos --> Haar face detection --> 160x160 crops --> FaceNet (512-d embedding) --> SVM --> name or "Unknown"
```

| Step | Notebook / file | Input | Output |
|---|---|---|---|
| 1. Data and face extraction | `face_dataset_phase1.ipynb` | `data/train/<person>/`, `data/test/<person>/` | `faces_dataset.npz` |
| 2. Embeddings | `face_embeddings_phase2.ipynb` | `faces_dataset.npz` | `faces_embeddings.npz` |
| 3. Classification | `face_classifier_phase3.ipynb` | `faces_embeddings.npz` | `face_classifier.joblib` |
| 4. Web app | `app.py` | `face_classifier.joblib` | Streamlit app |
| Optional: embedding benchmark | `lfw_verification_benchmark.ipynb` | LFW pairs | verification accuracy, ROC/AUC |

## Quick start (run the app)

The trained classifier (`face_classifier.joblib`) is included, so you can run the app without retraining.

```bash
git clone https://github.com/<username>/<repo>.git
cd <repo>
python -m venv .venv            # or use conda
# activate the environment, then:
python -m pip install -r requirements.txt
streamlit run app.py
```

Upload a photo (or use the camera) and adjust the confidence threshold in the sidebar. Python 3.12 was used for development.

## Reproduce the pipeline

**1. Get the data.** The project uses the "5 Celebrity Faces Dataset" from Kaggle (5 people, about 20 training and 5 validation images each). Download it and arrange it like this, using the validation split as the test set:

```
data/
├── train/
│   ├── person_a/
│   └── person_b/
└── test/
    ├── person_a/
    └── person_b/
```

The images are not included in this repository. Check the dataset's license on Kaggle before reusing it.

**2. Run the notebooks in order:** phase 1, then 2, then 3. Each notebook writes the file the next one reads, and phase 3 writes `face_classifier.joblib`.

## Method

- **Detection and crop:** OpenCV Haar cascade, largest face, resized to 160x160 (FaceNet's input size), converted to RGB.
- **Embedding:** each face is standardized (zero mean, unit variance per image), passed through FaceNet (`keras-facenet`) and L2-normalized:
$$\hat f(x) = \frac{f(x)}{\lVert f(x) \rVert_2}$$
- **Classifier:** a linear SVM on the 512-d embeddings, with probability estimates. Other classifiers (RBF SVM, k-NN, logistic regression, random forest) are compared in the phase 3 notebook.
- **Unknown faces:** a face whose top class probability is below a threshold (sidebar slider) is labeled "Unknown".
- The preprocessing in `app.py` must match the notebooks exactly (RGB order, crop size, standardization, normalization). Changing it in only one place silently lowers accuracy.

## Results

| Model | Test accuracy | 5-fold CV accuracy |
|---|---|---|
| SVM (linear) | 1.000 | 0.960 |
| SVM (RBF) | 1.000 | 0.960 |
| k-NN (k=3) | 1.000 | 0.970 |
| Logistic regression | 1.000 | 0.970 |
| Random forest | 1.000 | 0.960 |

The test set is tiny (about 25 images), so a single image changes accuracy by several percentage points. Cross-validation on train and test combined gives a steadier estimate.

## Limitations

- **Closed set:** the classifier only knows the people it was trained on. Anyone else is assigned to the closest known person unless the confidence threshold rejects them.
- **Small dataset:** results on 5 people say little about performance on large populations.
- **Haar cascade:** a frontal-face detector. It misses tilted, partly hidden or small faces; MTCNN would be more robust.
- **Static model:** adding a person means retraining (or refitting on stored embeddings). A nearest-neighbor gallery with a distance threshold would avoid retraining.
- **Not a security system:** do not use this to verify identity for access control or similar decisions.

## Responsible use

Face embeddings are biometric data. This project is for learning and demonstration. Only use photos of people who have consented, or of public figures, and do not enroll other people's faces in a public deployment. The saved SVM stores feature vectors derived from the training faces, so do not publish a model trained on private photos.

## Troubleshooting

| Problem | Fix |
|---|---|
| `keras_facenet` or `cv2` not found with conda | They are not conda packages. Use `python -m pip install keras-facenet "opencv-python-headless<5"`. |
| `module 'cv2' has no attribute 'CascadeClassifier'` | OpenCV 5.x does not provide the Haar cascade classifier. Install `opencv-python-headless<5`. |
| Keras / model loading error with `keras-facenet` | Install `tf-keras` and set `TF_USE_LEGACY_KERAS=1` before importing TensorFlow (already done in `app.py`). |
| A notebook cannot import a package you installed | The notebook kernel is a different environment. Install `ipykernel` in your environment and select that kernel. |
| `FileNotFoundError: face_classifier.joblib` | Run the phase 3 notebook and keep the file next to `app.py`. |
| Error when loading `face_classifier.joblib` | scikit-learn version mismatch. Use the version pinned in `requirements.txt`. |

## References

- F. Schroff, D. Kalenichenko, J. Philbin. *FaceNet: A Unified Embedding for Face Recognition and Clustering.* CVPR 2015.
- P. Viola, M. Jones. *Rapid Object Detection using a Boosted Cascade of Simple Features.* CVPR 2001.
- G. Huang, M. Ramesh, T. Berg, E. Learned-Miller. *Labeled Faces in the Wild.* 2007.
- [`keras-facenet`](https://pypi.org/project/keras-facenet/) package for the pretrained model.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
