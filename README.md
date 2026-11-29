# ECG Heartbeat Classifier (Conv1D + LSTM)

Binary ECG heartbeat classification (`Normal` vs. `Abnormal`) using a TensorFlow/Keras Conv1D + two-layer LSTM model, paired with an interactive Tkinter + Matplotlib desktop GUI for signal classification and ECG waveform visualization.

## Project Structure

- `train.py` — Reproducible training and evaluation pipeline that loads the MIT-BIH and PTB ECG datasets, trains the Conv1D + LSTM network with balanced class weights, saves `ecg_rnn_model.h5`, and writes `training_metrics.json`.
- `gui_app.py` — Tkinter desktop GUI for pasting 187-sample ECG sequences, loading built-in sample beats or `.csv`/`.txt` rows, running inference, displaying confidence/probability, and plotting both the input beat and a reference PQRST waveform on an ECG grid.
- `model_training.ipynb` — Exploratory notebook aligned with `train.py`.
- `tests/test_app.py` — Unit and model-inference tests (`unittest`).
- `requirements.txt` — Python dependencies.
- `docs/Presentation.pdf` — Project presentation slides.

## Dataset

Trained on the [ECG Heartbeat Categorization Dataset (Kaggle)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat), combining:

- `data/mitbih_train.csv` (87,554 samples)
- `data/mitbih_test.csv` (21,892 samples)
- `data/ptbdb_normal.csv` (4,046 samples)
- `data/ptbdb_abnormal.csv` (10,506 samples)

Each row contains 187 normalized heartbeat amplitude samples followed by a label (`0` = Normal, non-zero = Abnormal).

## Setup

```bash
pip install -r requirements.txt
```

## Training

Place the four dataset CSV files in `data/` and run:

```bash
python train.py --epochs 10 --batch-size 256 --lr 0.001
```

### Observed Validation Results (`training_metrics.json`)

Evaluated on a stratified 20% validation split (24,800 samples; 99,198 training samples):

- **Accuracy:** `95.25%` (`0.9525`)
- **Abnormal Precision:** `89.85%` (`0.8985`)
- **Abnormal Recall:** `90.11%` (`0.9011`)
- **Abnormal F1 Score:** `89.98%` (`0.8998`)
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[18329, 598], [581, 5292]]`

## Running the GUI

```bash
python gui_app.py
```

In the GUI you can:
1. Click **Load Normal Sample** or **Load Abnormal Sample** to test built-in 187-sample MIT-BIH beats.
2. Click **Load CSV / TXT...** to import a row from a CSV/TXT file (automatically handles 188-column Kaggle dataset rows by using the first 187 features and reporting the file label).
3. Paste any comma- or whitespace-separated ECG values and click **Classify & Plot ECG**.
4. Switch plot views between **Both** (input beat + synthetic reference), **Input**, and **Reference**.

## Running Tests

```bash
python -m unittest tests.test_app -v
```
