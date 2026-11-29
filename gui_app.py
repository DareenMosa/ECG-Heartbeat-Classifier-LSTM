"""Tkinter GUI application for ECG Heartbeat Classification using LSTM."""

import os
import re
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "ecg_rnn_model.h5")
NUM_SAMPLES = 187
CLASSIFICATION_THRESHOLD = 0.5

# Authentic 187-sample heartbeat examples from the MIT-BIH test split
SAMPLE_NORMAL_ECG = (
    "1.0000,0.7583,0.1116,0.0000,0.0806,0.0785,0.0661,0.0496,0.0475,0.0351,"
    "0.0310,0.0289,0.0351,0.0269,0.0393,0.0351,0.0434,0.0475,0.0537,0.0537,"
    "0.0702,0.0723,0.0847,0.0971,0.1219,0.1322,0.1694,0.1963,0.2149,0.2355,"
    "0.2541,0.2645,0.2851,0.2727,0.2665,0.2397,0.2149,0.1736,0.1570,0.1240,"
    "0.1219,0.1074,0.1054,0.0971,0.1054,0.0992,0.1054,0.0992,0.1074,0.1074,"
    "0.1157,0.1116,0.1219,0.1116,0.1198,0.1116,0.1136,0.1116,0.1219,0.1054,"
    "0.1074,0.1012,0.1012,0.0868,0.0930,0.0847,0.0826,0.0785,0.0785,0.0702,"
    "0.0764,0.0682,0.0785,0.0702,0.0682,0.0682,0.0744,0.0723,0.0909,0.1012,"
    "0.1074,0.1054,0.1219,0.1157,0.1095,0.0971,0.1033,0.0971,0.0868,0.0723,"
    "0.0702,0.0537,0.0579,0.0496,0.0579,0.0517,0.0558,0.0537,0.0537,0.0000,"
    "0.0124,0.1880,0.6818,0.9752,0.6157,0.0413,0.0124,0.0868,0.0661,0.0661,"
    "0.0517,0.0393,0.0434,0.0331,0.0413,0.0351,0.0455,0.0413,0.0455,0.0434,"
    "0.0496,0.0475,0.0640,0.0682,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000"
)

SAMPLE_ABNORMAL_ECG = (
    "0.0000,0.0412,0.1124,0.1461,0.2022,0.3221,0.3633,0.4139,0.4270,0.4850,"
    "0.5112,0.5206,0.5487,0.5993,0.6067,0.6404,0.6648,0.7303,0.7809,0.8521,"
    "0.8970,0.9532,0.9700,1.0000,0.9925,0.9850,0.9438,0.8989,0.8240,0.7528,"
    "0.7116,0.6667,0.6030,0.5768,0.5974,0.6704,0.5955,0.5131,0.4232,0.2772,"
    "0.1199,0.0824,0.0225,0.0393,0.0543,0.0637,0.1985,0.3034,0.3558,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,"
    "0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000"
)


def parse_ecg_input(raw_text: str, expected_len: int = NUM_SAMPLES):
    """Parse comma- or whitespace-separated ECG values into a fixed-length float32 array."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise ValueError("Please enter comma-separated ECG values.")

    tokens = [tok for tok in re.split(r"[,\s;]+", cleaned) if tok]
    if not tokens:
        raise ValueError("No numeric values found.")

    values = np.array([float(tok) for tok in tokens], dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError("ECG values must be finite numbers (no NaN or Inf).")

    original_count = int(len(values))
    if original_count < expected_len:
        padded = np.zeros(expected_len, dtype=np.float32)
        padded[:original_count] = values
        note = f"Zero-padded from {original_count} to {expected_len} samples."
        return padded, original_count, note

    if original_count > expected_len:
        note = f"Truncated from {original_count} to {expected_len} samples."
        return values[:expected_len], original_count, note

    return values, original_count, f"Loaded {expected_len} samples."


def predict_ecg(model, signal: np.ndarray, threshold: float = CLASSIFICATION_THRESHOLD):
    """Run binary classification on a 187-sample ECG signal."""
    ecg_array = np.asarray(signal, dtype=np.float32).reshape((1, NUM_SAMPLES, 1))
    probability = float(model.predict(ecg_array, verbose=0)[0][0])
    label = "Normal" if probability < threshold else "Abnormal"
    confidence = (1.0 - probability) if label == "Normal" else probability
    return label, probability, confidence


def generate_normal_ecg(duration_sec: float = 2.0, fs: int = 360):
    """Generate a synthetic normal PQRST ECG waveform for reference visualization."""
    time = np.linspace(0, duration_sec, int(duration_sec * fs))
    ecg_wave = (
        0.6 * np.sin(2 * np.pi * 1.0 * time)
        + 1.5 * np.exp(-((time % 1.0) - 0.2) ** 2 / 0.002)
        - 2.5 * np.exp(-((time % 1.0) - 0.4) ** 2 / 0.0005)
        + 5.0 * np.exp(-((time % 1.0) - 0.42) ** 2 / 0.0001)
        - 1.5 * np.exp(-((time % 1.0) - 0.44) ** 2 / 0.0005)
        + 1.0 * np.exp(-((time % 1.0) - 0.6) ** 2 / 0.01)
    )
    return time, ecg_wave


def generate_abnormal_ecg(duration_sec: float = 2.0, fs: int = 360, seed: int = 42):
    """Generate a synthetic abnormal ECG waveform for reference visualization."""
    rng = np.random.default_rng(seed)
    time = np.linspace(0, duration_sec, int(duration_sec * fs))
    noise = 0.5 * rng.standard_normal(len(time))
    ecg_wave = (
        0.4 * np.sin(2 * np.pi * 0.8 * time)
        - 1.5 * np.exp(-((time % 1.1) - 0.35) ** 2 / 0.002)
        + 3.0 * np.exp(-((time % 1.1) - 0.39) ** 2 / 0.0003)
        - 2.0 * np.exp(-((time % 1.1) - 0.41) ** 2 / 0.0005)
        + 0.5 * np.exp(-((time % 1.1) - 0.55) ** 2 / 0.015)
        + noise
    )
    return time, ecg_wave


def _apply_ecg_grid(ax, x_max: float, y_min: float, y_max: float, x_major: float, x_minor: float, y_major: float, y_minor: float):
    """Style an axis with classic red ECG graph-paper major and minor grid lines."""
    ax.set_facecolor("#fffafa")
    ax.set_xticks(np.arange(0, x_max + x_minor * 0.5, x_minor), minor=True)
    ax.set_xticks(np.arange(0, x_max + x_major * 0.5, x_major), minor=False)
    ax.set_yticks(np.arange(y_min, y_max + y_minor * 0.5, y_minor), minor=True)
    ax.set_yticks(np.arange(y_min, y_max + y_major * 0.5, y_major), minor=False)
    ax.grid(which="major", color="#e57373", linestyle="-", linewidth=0.75)
    ax.grid(which="minor", color="#ffcdd2", linestyle="-", linewidth=0.35)
    ax.set_xlim([0, x_max])
    ax.set_ylim([y_min, y_max])


def build_ecg_figure(signal: np.ndarray, label: str, mode: str = "both") -> Figure:
    """Create a Matplotlib Figure visualizing the input beat and/or reference ECG."""
    if mode == "both":
        fig = Figure(figsize=(8.6, 3.3), dpi=100)
        axes = [fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)]
    else:
        fig = Figure(figsize=(8.6, 3.3), dpi=100)
        axes = [fig.add_subplot(1, 1, 1)]

    idx = 0
    if mode in ("both", "input"):
        ax = axes[idx]
        idx += 1
        x = np.arange(len(signal))
        line_color = "#1b5e20" if label == "Normal" else "#b71c1c"
        ax.plot(x, signal, color=line_color, linewidth=1.8)

        sig_min = float(np.min(signal))
        sig_max = float(np.max(signal))
        y_low = min(-0.1, np.floor((sig_min - 0.05) * 5) / 5)
        y_high = max(1.1, np.ceil((sig_max + 0.05) * 5) / 5)
        _apply_ecg_grid(
            ax,
            x_max=float(len(signal) - 1),
            y_min=y_low,
            y_max=y_high,
            x_major=25.0,
            x_minor=5.0,
            y_major=0.2,
            y_minor=0.04,
        )
        ax.set_title(f"Input Heartbeat Signal ({label})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Sample Index (0-186)", fontsize=9)
        ax.set_ylabel("Normalized Amplitude", fontsize=9)

    if mode in ("both", "reference"):
        ax = axes[idx]
        time, ref_wave = (
            generate_normal_ecg() if label == "Normal" else generate_abnormal_ecg()
        )
        ax.plot(time, ref_wave, color="#111111", linewidth=1.6)
        _apply_ecg_grid(
            ax,
            x_max=float(max(time)),
            y_min=-3.0,
            y_max=3.0,
            x_major=0.2,
            x_minor=0.04,
            y_major=1.0,
            y_minor=0.2,
        )
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.tick_params(left=False, bottom=False)
        ax.set_title(f"Reference {label} ECG Waveform", fontsize=11, fontweight="bold")

    fig.tight_layout(pad=1.4)
    return fig


class ECGClassifierApp:
    """Tkinter GUI for classifying 187-sample ECG signals and plotting waveforms."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("ECG Heartbeat Classifier (LSTM)")
        self.root.geometry("920x680")
        self.root.minsize(780, 580)

        self.model = None
        self.canvas = None
        self.last_signal = None
        self.last_label = None
        self.plot_mode = tk.StringVar(value="both")

        self._setup_style()
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._load_trained_model()
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def _setup_style(self):
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Header.TLabel", font=("Segoe UI", 15, "bold"))
        style.configure("Subheader.TLabel", font=("Segoe UI", 9), foreground="#555555")
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"))

    def _build_ui(self):
        container = ttk.Frame(self.root, padding=14)
        container.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            container,
            text="ECG Heartbeat Classifier",
            style="Header.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            container,
            text="Paste 187 comma-separated ECG amplitude values or load a sample / CSV row.",
            style="Subheader.TLabel",
        ).pack(anchor="w", pady=(0, 8))

        self.entry = scrolledtext.ScrolledText(
            container, height=5, wrap=tk.WORD, font=("Consolas", 9)
        )
        self.entry.pack(fill=tk.X, pady=(0, 8))

        controls = ttk.Frame(container)
        controls.pack(fill=tk.X, pady=(0, 8))

        ttk.Button(
            controls,
            text="Classify & Plot ECG",
            style="Primary.TButton",
            command=self.classify_signal,
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            controls,
            text="Load Normal Sample",
            command=lambda: self._load_preset(SAMPLE_NORMAL_ECG, "Normal"),
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            controls,
            text="Load Abnormal Sample",
            command=lambda: self._load_preset(SAMPLE_ABNORMAL_ECG, "Abnormal"),
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            controls,
            text="Load CSV / TXT...",
            command=self._load_from_file,
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(controls, text="Clear", command=self._clear_all).pack(side=tk.LEFT)

        mode_frame = ttk.Frame(controls)
        mode_frame.pack(side=tk.RIGHT)
        ttk.Label(mode_frame, text="View:").pack(side=tk.LEFT, padx=(0, 4))
        for text, val in (("Both", "both"), ("Input", "input"), ("Reference", "reference")):
            ttk.Radiobutton(
                mode_frame,
                text=text,
                value=val,
                variable=self.plot_mode,
                command=self._refresh_plot,
            ).pack(side=tk.LEFT, padx=2)

        self.result_label = tk.Label(
            container,
            text="Result: Ready",
            font=("Segoe UI", 14, "bold"),
            fg="#333333",
        )
        self.result_label.pack(pady=(4, 2))

        self.detail_label = ttk.Label(
            container,
            text="Enter a signal or click a sample button to begin.",
            style="Subheader.TLabel",
        )
        self.detail_label.pack(pady=(0, 8))

        self.plot_frame = ttk.LabelFrame(container, text="ECG Waveform Visualization", padding=6)
        self.plot_frame.pack(fill=tk.BOTH, expand=True)

        self.status_var = tk.StringVar(value="Initializing...")
        status_bar = ttk.Label(
            self.root,
            textvariable=self.status_var,
            relief=tk.SUNKEN,
            anchor="w",
            padding=(8, 3),
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _load_trained_model(self):
        if not os.path.exists(MODEL_PATH):
            self.status_var.set(f"Model missing: {MODEL_PATH}")
            messagebox.showerror(
                "Model Not Found",
                f"Could not find trained model at:\n{MODEL_PATH}\n\n"
                "Run 'python train.py' or model_training.ipynb first.",
            )
            return
        try:
            self.model = load_model(MODEL_PATH, compile=False)
            self.status_var.set(f"Model loaded: {os.path.basename(MODEL_PATH)}")
        except Exception as exc:
            self.status_var.set("Failed to load model.")
            messagebox.showerror("Model Load Error", f"Could not load model:\n{exc}")

    def _load_preset(self, sample_text: str, sample_name: str):
        self.entry.delete("1.0", tk.END)
        self.entry.insert("1.0", sample_text)
        self.status_var.set(f"Loaded built-in {sample_name} ECG sample (187 values).")
        if self.model is not None:
            self.classify_signal()

    def _load_from_file(self):
        file_path = filedialog.askopenfilename(
            title="Select ECG CSV or TXT File",
            filetypes=[("CSV / Text files", "*.csv *.txt"), ("All files", "*.*")],
        )
        if not file_path:
            return
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                first_line = ""
                for line in f:
                    if line.strip():
                        first_line = line.strip()
                        break
            if not first_line:
                raise ValueError("Selected file is empty.")

            tokens = [tok for tok in re.split(r"[,\s;]+", first_line) if tok]
            ground_truth_note = ""
            # Kaggle MIT-BIH / PTB rows contain 187 features + 1 trailing label column
            if len(tokens) == NUM_SAMPLES + 1:
                raw_label = float(tokens[-1])
                gt_name = "Normal" if raw_label == 0.0 else "Abnormal"
                tokens = tokens[:-1]
                ground_truth_note = f" | File label column: {gt_name} ({raw_label:g})"

            self.entry.delete("1.0", tk.END)
            self.entry.insert("1.0", ",".join(tokens))
            self.status_var.set(
                f"Loaded {len(tokens)} values from {os.path.basename(file_path)}{ground_truth_note}"
            )
            if self.model is not None:
                self.classify_signal()
        except Exception as exc:
            messagebox.showerror("File Load Error", f"Could not read ECG file:\n{exc}")

    def _clear_all(self):
        self.entry.delete("1.0", tk.END)
        self.last_signal = None
        self.last_label = None
        self.result_label.config(text="Result: Ready", fg="#333333")
        self.detail_label.config(text="Enter a signal or click a sample button to begin.")
        for widget in self.plot_frame.winfo_children():
            widget.destroy()
        self.canvas = None
        self.status_var.set("Cleared.")

    def classify_signal(self):
        if self.model is None:
            self._load_trained_model()
            if self.model is None:
                return

        try:
            signal, original_count, note = parse_ecg_input(self.entry.get("1.0", tk.END))
            label, probability, confidence = predict_ecg(self.model, signal)

            color = "#1b7f3b" if label == "Normal" else "#c62828"
            self.result_label.config(
                text=f"Result: {label} ({confidence * 100:.1f}% confidence)",
                fg=color,
            )
            self.detail_label.config(
                text=(
                    f"Abnormal probability: {probability:.4f} | "
                    f"Threshold: {CLASSIFICATION_THRESHOLD:.2f} | {note}"
                )
            )
            self.status_var.set(
                f"Classified {original_count} input samples -> {label} (p={probability:.4f})"
            )

            self.last_signal = signal
            self.last_label = label
            self._refresh_plot()

        except ValueError as ve:
            messagebox.showerror("Invalid Input", f"Invalid number format.\n{ve}")
        except Exception as exc:
            messagebox.showerror("Error", f"Unexpected error:\n{exc}")

    def _refresh_plot(self):
        if self.last_signal is None or self.last_label is None:
            return
        fig = build_ecg_figure(
            self.last_signal, self.last_label, mode=self.plot_mode.get()
        )
        for widget in self.plot_frame.winfo_children():
            widget.destroy()
        self.canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _on_close(self):
        self.root.quit()
        self.root.destroy()


def main():
    root = tk.Tk()
    ECGClassifierApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
