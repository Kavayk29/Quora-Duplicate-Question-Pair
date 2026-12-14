# Quora Duplicate Question Detection

Predicts whether two Quora questions ask the same thing, comparing classic machine learning on engineered features with an LSTM.

## Results

| Model | Evaluated on | Accuracy |
| --- | --- | --- |
| **Random Forest** | 20,000 held-out pairs | **79.95%** |
| XGBoost | 20,000 held-out pairs | 79.62% |
| LSTM with engineered features | validation set, final epoch | 76.08% |

The tree models beat the LSTM. The LSTM overfitted, reaching 87.7% accuracy on its training data. About 63% of held-out pairs are not duplicates, so always answering "not duplicate" would score about 63%.

## Approach

1. **Cleaning:** strip HTML and special characters, and normalise the text.
2. **Features:** question lengths, shared words, longest common substring and fuzzy-match scores, combined with 3,000 text-vector features.
3. **Models:** Random Forest, XGBoost, and an LSTM that takes both question sequences plus the engineered features.

## Files

```
code/ML_preprocessing_and_model_training.ipynb   features, Random Forest and XGBoost
code/dl_preprocessing_and_model_training.ipynb   LSTM
code/Streamlit_prediction.py                     Streamlit app for trying the model
dataset/                                         compressed training data
```

## Run it

```bash
pip install -r requirements.txt
```

Unzip the file in `dataset/`, then run the notebooks in `code/`. The trained models are not stored in this repo, so run the notebooks before using the Streamlit app.

**Built with:** Python, pandas, scikit-learn, XGBoost, TensorFlow/Keras, Streamlit
