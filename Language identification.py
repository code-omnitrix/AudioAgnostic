
import os
import torch
import librosa
import numpy as np
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
from typing import Dict, Any, List
import csv

BASE_AUDIO_DIR= ".\\21 Oct 25\\21 Oct 25\\ps6_02"

# --- Configuration ---
FINAL_MODEL_PATH = "C:\\Users\\anshk\\Downloads\\6 Oct\\final model"
SAMPLING_RATE = 16000 # Must match the rate used during training (16000 Hz)
LANGUAGE_MAP = {'en': 0, 'hi': 1, 'pa': 2}
NUM_LABELS = len(LANGUAGE_MAP)
LABEL_LIST = list(LANGUAGE_MAP.keys())
ID2LABEL = {i: label for i, label in enumerate(LABEL_LIST)}
LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
# Load the feature extractor and model
try:
    # 1. Load the preprocessor (from preprocessor_config.json)
    loaded_feature_extractor = AutoFeatureExtractor.from_pretrained(FINAL_MODEL_PATH)
    
    # 2. Load the model (from config.json and model.safetensors)
    loaded_model = AutoModelForAudioClassification.from_pretrained(FINAL_MODEL_PATH)
    
    # Get the ID-to-Label mapping saved in the model's config
    ID2LABEL = loaded_model.config.id2label
    
    # Set the model to evaluation mode and move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded_model.to(device).eval()
    
    print(f"✅ Model successfully loaded and running on: {device.type.upper()}")
    print(f"   Prediction labels: {ID2LABEL}")

except Exception as e:
    print(f"❌ Error loading model from {FINAL_MODEL_PATH}: {e}")
    print("   Please ensure all saved files are present in the specified directory.")




device = 'cuda' if torch.cuda.is_available() else 'cpu'



def predict_language(audio_path: str) -> Dict[str, Any]:
    """
    Loads an audio file, preprocesses it, and predicts the spoken language.
    
    Args:
        audio_path (str): The full path to the new audio file (.wav, .mp3, etc.).
        
    Returns:
        Dict[str, Any]: The predicted label, confidence, or an error message.
    """
    # Check if the model was loaded successfully
    if 'loaded_model' not in globals():
        return {"error": "Model not loaded. Please run the loading section first."}
    
    try:
        # 1. Load Audio
        waveform, _ = librosa.load(audio_path, sr=SAMPLING_RATE)
        
        # 2. Preprocessing (Normalization and Tokenization)
        # The feature extractor prepares the raw audio array into a batch tensor
        inputs = loaded_feature_extractor(
            waveform, 
            sampling_rate=SAMPLING_RATE, 
            return_tensors="pt", 
            padding=True
        )
        
        # 3. Move Tensors to Device
        input_values = inputs.input_values.to(device)
        attention_mask = inputs.attention_mask.to(device) if 'attention_mask' in inputs else None
        
        # 4. Run Inference
        with torch.no_grad():
            outputs = loaded_model(input_values, attention_mask=attention_mask)
        
        # 5. Get Prediction (Logits -> Probabilities -> Class)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        predicted_id = torch.argmax(logits, dim=-1).item()
        
        # 6. Map ID to Label
        predicted_label = ID2LABEL[predicted_id]
        
        return {
            "prediction": predicted_label,
            "confidence": f"{probabilities[predicted_id]:.4f}",
            "all_probabilities": {ID2LABEL[i]: f"{prob:.4f}" for i, prob in enumerate(probabilities)}
        }

    except FileNotFoundError:
        return {"error": f"Audio file not found at: {audio_path}"}
    except Exception as e:
        return {"error": f"An error occurred during prediction: {e}"}

# --- Added: helper to predict from waveform (avoid reloading full file) ---
def predict_from_waveform(waveform: np.ndarray) -> Dict[str, Any]:
    """
    Predict language given a raw waveform (1D numpy array).
    Returns same dict shape as predict_language.
    """
    if 'loaded_model' not in globals():
        return {"error": "Model not loaded. Please run the loading section first."}
    try:
        inputs = loaded_feature_extractor(
            waveform,
            sampling_rate=SAMPLING_RATE,
            return_tensors="pt",
            padding=True
        )
        input_values = inputs.input_values.to(device)
        attention_mask = inputs.attention_mask.to(device) if 'attention_mask' in inputs else None
        with torch.no_grad():
            outputs = loaded_model(input_values, attention_mask=attention_mask)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        predicted_id = int(torch.argmax(logits, dim=-1).item())
        predicted_label = ID2LABEL[predicted_id]
        return {
            "prediction": predicted_label,
            "confidence": f"{probabilities[predicted_id]:.4f}",
            "all_probabilities": {ID2LABEL[i]: f"{prob:.4f}" for i, prob in enumerate(probabilities)}
        }
    except Exception as e:
        return {"error": f"An error occurred during prediction: {e}"}


# --- Added: process SD CSV and produce LID CSV ---
def _normalize_keys(row: dict) -> dict:
    """Return new dict with normalized keys (lowercase, no spaces/underscores)."""
    return {k.strip().lower().replace(" ", "").replace("_", ""): v for k, v in row.items()}

def _get_field(row: dict, candidates: List[str], default=None):
    """Try a list of candidate header names (normalized) and return found value."""
    nrow = _normalize_keys(row)
    for c in candidates:
        nc = c.strip().lower().replace(" ", "").replace("_", "")
        if nc in nrow:
            return nrow[nc]
    # fallback: return first column if nothing matches
    if len(row) > 0:
        return next(iter(row.values()))
    return default

def process_sd_to_lid(sd_csv_path: str, lid_csv_path: str, base_audio_dir: str = BASE_AUDIO_DIR):
    """
    Read SD CSV (audio file name, speaker, confidence, start TS, end TS),
    predict language for each timestamped segment, and write LID CSV.
    """
    if not os.path.isfile(sd_csv_path):
        print(f"SD file not found: {sd_csv_path}")
        return

    out_rows = []
    with open(sd_csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                # Robust extraction of fields
                audio_field = _get_field(row, ["Audio File Name", "audiofilename", "audio", "file"])
                start_field = _get_field(row, ["start TS", "startts", "start", "start_time", "startts"])
                end_field = _get_field(row, ["end TS", "endts", "end", "end_time", "endts"])
                # original values (non-normalized) for CSV writing
                audio_name = audio_field.strip() if audio_field is not None else ""
                start_ts_raw = start_field.strip() if start_field is not None else ""
                end_ts_raw = end_field.strip() if end_field is not None else ""

                # parse timestamps to float (assume seconds). If formatted differently, try converting.
                try:
                    start_ts = float(start_ts_raw)
                    end_ts = float(end_ts_raw)
                except Exception:
                    # try removing commas or milliseconds
                    start_ts = float(start_ts_raw.replace(',', '.')) if start_ts_raw else 0.0
                    end_ts = float(end_ts_raw.replace(',', '.')) if end_ts_raw else 0.0

                duration = max(0.0, end_ts - start_ts)

                audio_path = os.path.join(base_audio_dir, audio_name)
                if not os.path.isfile(audio_path):
                    # try as-is relative path
                    if not os.path.isfile(audio_name):
                        # write unknown result if audio missing
                        out_rows.append([audio_name, "unknown", "0.00", start_ts_raw, end_ts_raw])
                        continue
                    else:
                        audio_path = audio_name

                # load only the requested segment
                try:
                    waveform, _ = librosa.load(audio_path, sr=SAMPLING_RATE, offset=start_ts, duration=duration)
                except Exception as e:
                    # fallback: load full and slice
                    waveform_full, _ = librosa.load(audio_path, sr=SAMPLING_RATE)
                    s_idx = int(round(start_ts * SAMPLING_RATE))
                    e_idx = int(round(end_ts * SAMPLING_RATE))
                    waveform = waveform_full[s_idx:e_idx]

                if waveform.size == 0:
                    out_rows.append([audio_name, "unknown", "0.00", start_ts_raw, end_ts_raw])
                    continue

                pred = predict_from_waveform(waveform)
                if "error" in pred:
                    out_rows.append([audio_name, "unknown", "0.00", start_ts_raw, end_ts_raw])
                else:
                    lang = pred["prediction"]
                    # confidence returned as fraction string (0-1) in predict functions, convert to percentage
                    try:
                        conf_frac = float(pred["confidence"])
                        conf_pct = f"{conf_frac * 100:.2f}"
                    except Exception:
                        conf_pct = f"{float(pred['confidence']):.2f}" if pred.get("confidence") else "0.00"
                    out_rows.append([audio_name, lang, conf_pct, start_ts_raw, end_ts_raw])

            except Exception as e:
                # on unexpected per-row error, write unknown
                out_rows.append([row.get(next(iter(row.keys()))) if row else "", "unknown", "0.00", "", ""])

    # Write LID CSV
    header = ["Audio File Name", "language", "confidence score (in %)", "start TS", "end TS"]
    with open(lid_csv_path, "w", newline='', encoding='utf-8') as wf:
        writer = csv.writer(wf)
        writer.writerow(header)
        for r in out_rows:
            writer.writerow(r)

    print(f"LID CSV written: {lid_csv_path}")


if __name__ == "__main__":
    # Default SD and LID file names in the same directory as this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sd_path = os.path.join(script_dir, "SD_00.csv")
    lid_path = os.path.join(script_dir, "LID_02.csv")
    process_sd_to_lid(sd_path, lid_path, base_audio_dir=BASE_AUDIO_DIR)