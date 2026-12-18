# News article classification

![Article text to Class prediction](docs/project-cover.svg)

![TensorFlow](https://img.shields.io/badge/TensorFlow-fce5b2?style=flat) ![Keras](https://img.shields.io/badge/Keras-fce5b2?style=flat) ![Flask](https://img.shields.io/badge/Flask-fce5b2?style=flat)

This project assigns a topic to a news article. A training notebook explores a feedforward classifier, and a Flask endpoint exposes the saved model to a [Flutter client](https://github.com/bestekucuk/Text-Detection-Classification--MobileApp-WithFlutter).

[Training notebook](deeplearning.ipynb) · [Research report](Nlp_Report.pdf) · [Hugging Face Space](https://huggingface.co/spaces/bestekucuk/text_classfication)

## Architecture

```mermaid
flowchart LR
    A[Article text] --> B[Text vectorization]
    B --> C[Feedforward network]
    C --> D[Highest scoring class]
    D --> E[Topic lookup]
```

The [POST handler](app/resorces.py) reads a string named `text`. The [inference code](app/model.py) selects the highest scoring output and maps its index to a category. Keep the label map and the model from the same training run. Swapping one can silently return the wrong labels.

## Run the API

Use Python 3.11 in an isolated environment. The following is a suggested compatibility setup for the legacy Keras SavedModel. Only load model and pickle files from a source you trust.

```sh
python -m venv .venv
# Linux or macOS. On Windows PowerShell use .venv\Scripts\Activate.ps1
source .venv/bin/activate
python -m pip install flask flask-restx "tensorflow==2.15.*" pandas "numpy<2"
python -m flask --app app:create_app run
```

Run from the repository root so that the relative paths to `app/model_FNN` and `app/id_to_target (2).pkl` resolve. From another terminal, send a sample article.

```sh
curl -X POST http://127.0.0.1:5000/api/classify \
  -H 'Content-Type: application/json' \
  -d '{"text":"The team won the championship after extra time."}'
```

Check for `text` and `category` in the JSON response. The GET route returns placeholder values.

## Training evidence

![Training and validation accuracy from the saved notebook](docs/accuracy.png)

The saved run ends near 97% training accuracy and 61% validation accuracy. Validation plateaus while training improves, a pattern consistent with overfitting. These curves do not measure held-out test accuracy.

The notebook reads `TIL Dataset(Cleaned).csv` from Google Drive. Supply the CSV and adapt `path3` before training. The original project description mentions 871,909 articles and 26 categories. The [separately linked dataset](https://huggingface.co/datasets/valurank/News_Articles_Categorization) describes 3,722 articles across eight categories. Treat them as distinct sources. The original 61% figure was a project target.

[Original layer diagram](https://github.com/bestekucuk/Text-Classification-with-Feedforward-Neural-Networks/assets/73111871/94372364-ebde-464d-ae2f-514c2566ec19)

## Proposed next steps

- Record the exact dataset version and export the label map with each trained model.
- Add an API test that checks the returned category against a known sample.
