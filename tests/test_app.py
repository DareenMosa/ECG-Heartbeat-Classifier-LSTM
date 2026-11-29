"""Unit and integration tests for ECG Heartbeat Classifier."""

import os
import unittest
import numpy as np
from tensorflow.keras.models import load_model

import gui_app
from train import build_lstm_model

MODEL_PATH = gui_app.MODEL_PATH


class TestECGPreprocessingAndUIHelpers(unittest.TestCase):
    def test_parse_exact_187_samples(self):
        arr, count, note = gui_app.parse_ecg_input(gui_app.SAMPLE_NORMAL_ECG)
        self.assertEqual(arr.shape, (187,))
        self.assertEqual(arr.dtype, np.float32)
        self.assertEqual(count, 187)
        self.assertIn("187", note)

    def test_parse_pads_short_input(self):
        arr, count, note = gui_app.parse_ecg_input("0.1, 0.2, 0.3")
        self.assertEqual(arr.shape, (187,))
        self.assertEqual(count, 3)
        self.assertAlmostEqual(float(arr[0]), 0.1, places=5)
        self.assertEqual(float(arr[186]), 0.0)
        self.assertIn("Zero-padded", note)

    def test_parse_truncates_long_input(self):
        long_text = ",".join(["0.5"] * 200)
        arr, count, note = gui_app.parse_ecg_input(long_text)
        self.assertEqual(arr.shape, (187,))
        self.assertEqual(count, 200)
        self.assertIn("Truncated", note)

    def test_parse_rejects_empty_and_nan(self):
        with self.assertRaises(ValueError):
            gui_app.parse_ecg_input("   ")
        with self.assertRaises(ValueError):
            gui_app.parse_ecg_input("0.1, nan, 0.2")

    def test_build_ecg_figure_modes(self):
        sig, _, _ = gui_app.parse_ecg_input(gui_app.SAMPLE_NORMAL_ECG)
        for mode in ("both", "input", "reference"):
            fig = gui_app.build_ecg_figure(sig, "Normal", mode=mode)
            expected_axes = 2 if mode == "both" else 1
            self.assertEqual(len(fig.axes), expected_axes)

    def test_model_architecture(self):
        model = build_lstm_model(187)
        self.assertEqual(model.input_shape, (None, 187, 1))
        self.assertEqual(model.output_shape, (None, 1))


@unittest.skipUnless(os.path.exists(MODEL_PATH), "Trained model ecg_rnn_model.h5 not found")
class TestTrainedModelInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model(MODEL_PATH, compile=False)

    def test_normal_and_abnormal_samples(self):
        norm_sig, _, _ = gui_app.parse_ecg_input(gui_app.SAMPLE_NORMAL_ECG)
        abn_sig, _, _ = gui_app.parse_ecg_input(gui_app.SAMPLE_ABNORMAL_ECG)

        norm_label, norm_prob, norm_conf = gui_app.predict_ecg(self.model, norm_sig)
        abn_label, abn_prob, abn_conf = gui_app.predict_ecg(self.model, abn_sig)

        self.assertEqual(norm_label, "Normal")
        self.assertLess(norm_prob, gui_app.CLASSIFICATION_THRESHOLD)
        self.assertGreater(norm_conf, 0.5)

        self.assertEqual(abn_label, "Abnormal")
        self.assertGreaterEqual(abn_prob, gui_app.CLASSIFICATION_THRESHOLD)
        self.assertGreater(abn_conf, 0.5)


if __name__ == "__main__":
    unittest.main()
