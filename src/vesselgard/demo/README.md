# Demo app

A small Gradio web app: drop an angiography frame (or click a validation example) and see what Study 1, 2 and 3 and their ensemble
mark as stenosis, at the thresholds chosen on the validation set, next to the expert annotation.
Research prototype trained on ARCADE. Not a medical device.

![Demo](../../../figures/demo/clinical_viewer_preview.png)

| File | Role |
|---|---|
| `app.py` | the web page (layout, buttons, display) |
| `engine.py` | loads the three nnU-Net models, applies the enhancement to new frames, predicts, applies the valset thresholds |
| `../enhancement.py` | the frozen enhancement recipe, copied verbatim from `notebooks/00_data_preprocessing.ipynb` |
| `requirements.txt`, `START_DEMO_WINDOWS.bat`, `start_demo_mac_linux.sh` | install and start the app on a laptop (Python 3.12) |

**Running it needs the trained weights**, which are not in this repository (about 1.1 GB per study). Notebook `50_demo` checks the app
on Kaggle (it reproduces nnU-Net's own validation predictions and the stored enhanced images) and builds an offline bundle with the
weights, the thresholds and a few validation frames. Unzip that bundle, then double-click `START_DEMO_WINDOWS.bat` (Windows) or run
`bash start_demo_mac_linux.sh` (Mac/Linux). The browser opens http://127.0.0.1:7860.
