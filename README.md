# Animal-CAM

A small Flask web app that shows *where* an image classifier looks. Upload an animal photo and it returns the photo
with a class activation map (CAM) heat-map on top, from a VGG16 network with DRS (Discriminative Region Suppression)
layers, written in PyTorch.

## How it works

1. `app.py` saves the upload to `static/uploads/` and calls `run_drs_cam`.
2. `model/model_loader.py` builds a 14-class VGG16 whose ReLUs are replaced by DRS modules (`delta = 0.5`). These
   suppress the most dominant activations so the map spreads over the whole object. It loads the trained weights
   from `model/weak_20.pth`.
3. The image is resized to 512×512 and normalised. The model predicts a class, and the `extra_relu3` feature map for
   that class becomes a JET-coloured heat-map blended 50/50 with the image.
4. The result is written to `static/outputs/` and shown on the result page.

## Run it

`model/weak_20.pth` is stored with [Git LFS](https://git-lfs.com), so fetch it first:

```bash
git lfs install && git lfs pull
pip install -r requirements.txt   # CPU builds of torch 2.1 / torchvision 0.16, Flask, OpenCV
python app.py                     # http://localhost:5000 (PORT to change)
```

Importing the model also downloads the ImageNet VGG16 weights from PyTorch once.

### Docker

```bash
docker build -t animal-cam .
docker run -p 5000:5000 animal-cam   # served by gunicorn
```

## Layout

| Path | What it is |
|------|------------|
| `app.py` | Flask routes: upload form and result |
| `model/model_loader.py` | DRS layers, the VGG16 model, and `run_drs_cam` |
| `templates/` | `upload.html`, `result.html` (plus unused `home.html` and `classify.html`) |
| `static/uploads`, `static/outputs` | Uploaded images and their CAM overlays |
| `.github/workflows/static.yml` | GitHub Pages deploy of the static files only (the Flask app needs a Python host) |
