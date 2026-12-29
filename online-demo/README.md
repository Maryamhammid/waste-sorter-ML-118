# Waste Sorter: online demo

Take a photo of one item and find out whether to sell it, reuse it, drop it off or bin it.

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

**Data:** trained on [TrashNet](https://github.com/garythung/trashnet) (MIT licence).
