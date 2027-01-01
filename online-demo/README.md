# Waste Sorter: online demo

Take a photo of one item, or of mixed trash, and find out what to sell, reuse, drop off or bin.

- **One item** uses our EfficientNet-B0 classifier: one answer for the whole photo.
- **Mixed trash** uses our YOLO11 nano detector: it draws a box around each item, asks about each
  material (is the glass broken? is the cardboard dirty?) and makes one sorting plan.

This is a light copy of our semester project, made to run on a small free server.
The full project, with the data, training, results and tests, is at
https://github.com/Maryamhammid/waste-sorter-ML-118

**What is different here**
- The trained EfficientNet-B0 is saved as an ONNX file, so the server does not need PyTorch.
  It picks the same material as the PyTorch model on all 379 TrashNet test photos.
- Big photos are made smaller first, to save memory.
- The page is made with Streamlit instead of Gradio, because Streamlit hosts it for free.

**Run it on a computer**, from the main project folder: `pip install -r online-demo/requirements.txt`,
then `python -m streamlit run online-demo/app.py`.

**Tests:** `cd online-demo`, then `python -m pytest`.

**Data for one item:** [TrashNet](https://github.com/garythung/trashnet) (MIT licence).

**Data for mixed trash:** [Garbage Classification 3](https://huggingface.co/datasets/keremberke/garbage-object-detection)
(CC BY 4.0), [Bower waste annotations](https://huggingface.co/datasets/BowerApp/bower-waste-annotations)
(MIT) and [TACO](http://tacodataset.org) (non-commercial use). The detector was trained with
[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0 licence).
