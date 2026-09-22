import os
import re
import numpy as np
import scipy.io
from collections import defaultdict
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from paderborn_config import DATA_ROOT, WINDOW_SIZE, STEP_SIZE, BATCH_SIZE, EPOCHS, VAL_SPLIT, MODEL_PATH, NUM_CLASSES
from resnet_transformer_model import build_paderborn_model

# Pomocnicze funkcje ekstrakcji etykiet z Paderborn
def extract_label(fpath: str):
    full = fpath.upper().replace("\\", "/")
    parts = [p for p in full.split("/") if p]
    for part in parts:
        if re.fullmatch(r'K00[123456]', part): return 0 # Zdrowe
        if re.fullmatch(r'KI\d+', part): return 1      # Inner Race
        if re.fullmatch(r'K[AB]\d+', part): return 2   # Outer Race / Rolling element
    return None

def extract_rpm(fpath: str) -> float:
    # Przykładowe wyciąganie RPM z nazwy pliku Paderborn (np. N15 to 1500 RPM)
    upper = fpath.upper()
    if 'N09' in upper: return 900.0
    if 'N10' in upper: return 1000.0
    if 'N12' in upper: return 1200.0
    if 'N15' in upper: return 1500.0
    return 1500.0

def load_signal(fpath):
    """
    Niezawodnie wyciąga najdłuższy wektor numeryczny z dowolnego pliku .mat Paderborn,
    niezależnie od tego, jak nazywają się wewnętrzne struktury MATLABa.
    """
    try:
        mat = scipy.io.loadmat(fpath, struct_as_record=False, squeeze_me=True)
    except Exception as e:
        print(f"  [WARN] {fpath}: {e}")
        return None
        
    found = []
    
    def _collect_arrays(obj, depth=0):
        if depth > 15:
            return
        if isinstance(obj, np.ndarray):
            if obj.dtype.kind in ('O', 'V'): # Jeśli to struktura lub tablica obiektów
                for item in obj.ravel():
                    _collect_arrays(item, depth + 1)
            elif np.issubdtype(obj.dtype, np.number): # Jeśli to tablica liczb
                flat = obj.ravel()
                # Sygnały wibracji w Paderborn mają po 250k+ próbek
                if len(flat) > 50000:
                    found.append(flat.astype(np.float32))
        elif hasattr(obj, '_fieldnames'): # Struktura MATLABa
            for f in obj._fieldnames:
                try:
                    _collect_arrays(getattr(obj, f), depth + 1)
                except:
                    pass
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _collect_arrays(item, depth + 1)

    for k, v in mat.items():
        if not k.startswith('_'):
            _collect_arrays(v)
            
    return max(found, key=len) if found else None

def extract_stat_features(windows):
    feats = []
    for w in windows:
        mu = w.mean()
        sigma = w.std() + 1e-8
        rms = np.sqrt(np.mean(w**2))
        peak = np.max(np.abs(w))
        
        t_skew = np.mean(((w - mu)/sigma)**3)
        t_kurt = np.mean(((w - mu)/sigma)**4)
        t_crest = peak / (rms + 1e-8)
        
        fft_amp = np.abs(np.fft.rfft(w)) / len(w)
        psd = fft_amp**2
        psd_sum = psd.sum() + 1e-8
        
        feats.append([rms, peak, sigma, t_skew, t_kurt, t_crest, fft_amp.max(), psd_sum])
    return np.array(feats, dtype=np.float32)

def segment(signal):
    starts = range(0, len(signal) - WINDOW_SIZE + 1, STEP_SIZE)
    return np.array([signal[s:s+WINDOW_SIZE] for s in starts], dtype=np.float32)

def main():
    print("Odkrywanie plików Paderborn...")
    file_list = []
    for root, _, files in os.walk(DATA_ROOT):
        for fname in files:
            if fname.lower().endswith('.mat'):
                fpath = os.path.join(root, fname)
                lbl = extract_label(fpath)
                if lbl is not None:
                    rpm = extract_rpm(fpath)
                    file_list.append((fpath, lbl, rpm))
                    
    print(o:=f"Znaleziono {len(file_list)} pasujących plików.")
    
    vib_list, feat_list, rpm_list, lbl_list = [], [], [], []
    
    for fpath, label, rpm in file_list[:200]: # Ograniczamy na start do 200 plików dla szybszego testu
        sig = load_signal(fpath)
        if sig is None: continue
        wins = segment(sig)
        if len(wins) == 0: continue
        
        fts = extract_stat_features(wins)
        
        vib_list.append(wins)
        feat_list.append(fts)
        rpm_list.append(np.full(len(wins), rpm, dtype=np.float32))
        lbl_list.append(np.full(len(wins), label, dtype=np.int32))
        
    X_vib = np.concatenate(vib_list)[..., np.newaxis] # (N, 1024, 1)
    X_feat = np.concatenate(feat_list)
    X_rpm = np.concatenate(rpm_list).reshape(-1, 1)
    y = np.concatenate(lbl_list)
    
    print(f"Kształt danych wibracyjnych: {X_vib.shape}")
    
    # Split train/test
    Xv_tr, Xv_te, Xf_tr, Xf_te, Xr_tr, Xr_te, y_tr, y_te = train_test_split(
        X_vib, X_feat, X_rpm, y, test_size=0.2, stratify=y, random_state=42
    )
    
    # Skalowanie
    sc_v = StandardScaler()
    Xv_tr = sc_v.fit_transform(Xv_tr.reshape(len(Xv_tr), -1)).reshape(len(Xv_tr), WINDOW_SIZE, 1)
    Xv_te = sc_v.transform(Xv_te.reshape(len(Xv_te), -1)).reshape(len(Xv_te), WINDOW_SIZE, 1)
    
    sc_f = StandardScaler()
    Xf_tr = sc_f.fit_transform(Xf_tr)
    Xf_te = sc_f.transform(Xf_te)
    
    # Ważenie klas (zabezpieczenie przed niezbalansowaniem)
    cw = compute_class_weight('balanced', classes=np.unique(y_tr), y=y_tr)
    class_weights = dict(enumerate(cw))
    
    model = build_paderborn_model(n_stat_feats=X_feat.shape[1])
    
    print("Rozpoczynam trening hybrydowego modelu ResNet-Transformer...")
    history = model.fit(
        {"vibration": Xv_tr, "features": Xf_tr, "rpm": Xr_tr},
        to_categorical(y_tr, NUM_CLASSES),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=VAL_SPLIT,
        class_weight=class_weights,
        callbacks=[
            EarlyStopping(patience=10, restore_best_weights=True, monitor='val_accuracy'),
            ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor='val_accuracy')
        ],
        verbose=1
    )
    
    # Ewaluacja
    loss, acc = model.evaluate({"vibration": Xv_te, "features": Xf_te, "rpm": Xr_te}, to_categorical(y_te, NUM_CLASSES))
    print(f"\nSkuteczność (Accuracy) na zbiorze testowym Paderborn: {acc*100:.2f}%")

if __name__ == "__main__":
    main()