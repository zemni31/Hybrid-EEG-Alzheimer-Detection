#!/usr/bin/env python3
# ============================================
# EEG Alzheimer Detection - VERSION OPTIMISÉE (FIDÈLE À L'ARTICLE)
# Améliorations : nested CV, grid search, sélection features, CNN robuste
# ============================================

import os
import numpy as np
import pandas as pd
import mne
from scipy import signal
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ============================================
# CONFIGURATION
# ============================================
BANDS = {'delta': (0.5,4), 'theta': (4,8), 'alpha': (8,13), 'beta': (13,30)}
EPOCH_DURATION = 4.0          # secondes
N_PCA = 128
COHERENCE_PAIRS = [('F3','F4'),('C3','C4'),('P3','P4'),('O1','O2')]
N_HAND_SELECT = 80            # nombre de features handcrafted à conserver (sélection)

# ============================================
# CHARGEMENT ET PRÉTRAITEMENT (MNE)
# ============================================
def load_data(base_path, tsv_path):
    df = pd.read_csv(tsv_path, sep='\t')
    convert = {'A': 'AD', 'C': 'CN', 'F': 'FTD'}
    label_map = {row['participant_id']: convert.get(row['Group'], row['Group']) for _, row in df.iterrows()}
    
    raws, labels, subjects = [], [], []
    for sub in sorted(os.listdir(base_path)):
        if not sub.startswith("sub-"):
            continue
        eeg_folder = os.path.join(base_path, sub, "EEG")
        files = [f for f in os.listdir(eeg_folder) if f.endswith('.set')]
        if not files:
            continue
        try:
            raw = mne.io.read_raw_eeglab(os.path.join(eeg_folder, files[0]), preload=True, verbose=False)
            # Filtre passe-bande 0.5-45 Hz
            raw.filter(0.5, 45, fir_design='firwin', verbose=False)
            # Re-référencement : moyenne de toutes les électrodes (ou mastoïdes si disponibles)
            if 'A1' in raw.ch_names and 'A2' in raw.ch_names:
                raw.set_eeg_reference(['A1','A2'], verbose=False)
            else:
                raw.set_eeg_reference('average', verbose=False)
            # ICA simplifié pour artefact (optionnel mais recommandé)
            ica = mne.preprocessing.ICA(n_components=10, random_state=42)
            ica.fit(raw)
            ica.exclude = [0,1]  # on suppose que les 2 premières composantes sont des artefacts oculaires
            ica.apply(raw)
            raws.append(raw)
            labels.append(label_map[sub])
            subjects.append(sub)
        except Exception as e:
            print(f"Erreur {sub}: {e}")
    return raws, np.array(labels), np.array(subjects)

# ============================================
# EXTRACTION DES FEATURES HANDCRAFTED (PAR ÉPOQUE)
# ============================================
def extract_features(data, sfreq, ch_names):
    features = []
    f, psd = signal.welch(data, sfreq, axis=1, nperseg=min(1024, data.shape[1]))
    # Puissance spectrale par bande (moyenne sur les canaux)
    for low, high in BANDS.values():
        idx = (f >= low) & (f <= high)
        band_power = psd[:, idx].mean(axis=1)
        features.extend(band_power)
    # Entropie spectrale globale et alpha (par canal)
    for ch in range(data.shape[0]):
        p = psd[ch] / (np.sum(psd[ch]) + 1e-12)
        features.append(-np.sum(p * np.log2(p + 1e-12)))
        alpha_idx = (f >= 8) & (f <= 13)
        if np.any(alpha_idx):
            p_alpha = psd[ch, alpha_idx] / (np.sum(psd[ch, alpha_idx]) + 1e-12)
            features.append(-np.sum(p_alpha * np.log2(p_alpha + 1e-12)))
        else:
            features.append(0)
    # Paramètres de Hjorth (par canal)
    for ch in data:
        act = np.var(ch)
        grad = np.gradient(ch)
        mob = np.std(grad) / (np.sqrt(act) + 1e-12)
        grad2 = np.gradient(grad)
        comp = np.std(grad2) / (np.std(grad) + 1e-12)
        features.extend([act, mob, comp])
    # Cohérence alpha inter-hémisphérique
    for c1, c2 in COHERENCE_PAIRS:
        if c1 in ch_names and c2 in ch_names:
            i1, i2 = ch_names.index(c1), ch_names.index(c2)
            f_coh, coh = signal.coherence(data[i1], data[i2], sfreq)
            alpha_mask = (f_coh >= 8) & (f_coh <= 13)
            features.append(np.mean(coh[alpha_mask]) if np.any(alpha_mask) else 0)
        else:
            features.append(0)
    return np.array(features)

def build_epochs(raws, labels, subjects):
    X_hand, X_cnn, y, groups = [], [], [], []
    for i, raw in enumerate(raws):
        epochs = mne.make_fixed_length_epochs(raw, duration=EPOCH_DURATION, preload=True, verbose=False)
        data_all = epochs.get_data()  # (n_epochs, n_channels, n_times)
        sfreq = raw.info['sfreq']
        ch_names = raw.ch_names
        for ep_data in data_all:
            X_hand.append(extract_features(ep_data, sfreq, ch_names))
            X_cnn.append(ep_data.T)            # (temps, canaux)
            y.append(labels[i])
            groups.append(subjects[i])
        print(f"   {subjects[i]} → {data_all.shape[0]} époques")
    return np.array(X_hand), np.array(X_cnn), np.array(y), np.array(groups)

# ============================================
# CNN (ARCHITECTURE ARTICLE)
# ============================================
def build_cnn(input_shape, n_classes):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(64, 5, activation='relu')(inp)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(128, 3, activation='relu')(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(256, 3, activation='relu')(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Flatten()(x)
    emb = layers.Dense(128, activation='relu', name="embedding")(x)
    out = layers.Dense(n_classes, activation='softmax')(emb)
    return Model(inp, out)

# ============================================
# PIPELINE AVEC NESTED CV ET GRID SEARCH
# ============================================
def run_pipeline(base_path, tsv_path):
    np.random.seed(42)
    tf.random.set_seed(42)

    raws, labels, subjects = load_data(base_path, tsv_path)
    print(f"Nombre de sujets : {len(raws)}")
    print(f"Répartition : {np.unique(labels, return_counts=True)}")

    X_hand, X_cnn, y, groups = build_epochs(raws, labels, subjects)
    print(f"Shape handcrafted : {X_hand.shape}")
    print(f"Shape CNN input : {X_cnn.shape}")

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    n_classes = len(le.classes_)

    # GroupKFold externe (5 folds)
    outer_gkf = GroupKFold(n_splits=5)
    final_scores = []
    fold = 1

    for train_idx, test_idx in outer_gkf.split(X_hand, y_enc, groups):
        print(f"\n========== Outer Fold {fold}/5 ==========")
        Xh_tr, Xh_te = X_hand[train_idx], X_hand[test_idx]
        Xc_tr, Xc_te = X_cnn[train_idx], X_cnn[test_idx]
        y_tr, y_te = y_enc[train_idx], y_enc[test_idx]
        groups_tr = groups[train_idx]

        # ----- Sélection des features handcrafted (sur train uniquement) -----
        selector = SelectKBest(f_classif, k=min(N_HAND_SELECT, Xh_tr.shape[1]))
        Xh_tr_sel = selector.fit_transform(Xh_tr, y_tr)
        Xh_te_sel = selector.transform(Xh_te)
        print(f"   Handcrafted features : {Xh_tr.shape[1]} → {Xh_tr_sel.shape[1]}")

        # ----- Entraînement du CNN sur les données d'entraînement -----
        input_shape = (Xc_tr.shape[1], Xc_tr.shape[2])
        cnn = build_cnn(input_shape, n_classes)
        cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        cnn.fit(Xc_tr, tf.keras.utils.to_categorical(y_tr, n_classes),
                epochs=50, batch_size=32, validation_split=0.2,
                callbacks=[
                    EarlyStopping(patience=10, restore_best_weights=True),
                    ReduceLROnPlateau(patience=5, factor=0.5, verbose=0)
                ],
                verbose=0)

        # Extraction des embeddings deep
        extractor = Model(cnn.input, cnn.get_layer("embedding").output)
        deep_tr = extractor.predict(Xc_tr, verbose=0)
        deep_te = extractor.predict(Xc_te, verbose=0)

        # Fusion handcrafted + deep
        Xtr = np.hstack([Xh_tr_sel, deep_tr])
        Xte = np.hstack([Xh_te_sel, deep_te])

        # Normalisation + PCA (sur train)
        scaler = StandardScaler().fit(Xtr)
        Xtr = scaler.transform(Xtr)
        Xte = scaler.transform(Xte)

        pca = PCA(n_components=min(N_PCA, Xtr.shape[1]))
        Xtr = pca.fit_transform(Xtr)
        Xte = pca.transform(Xte)

        # SMOTE (k_neighbors adapté à la classe la plus petite)
        unique, counts = np.unique(y_tr, return_counts=True)
        min_class_samples = min(counts)
        k = min(5, min_class_samples - 1) if min_class_samples > 1 else 1
        # ===== SMOTE =====
        unique, counts = np.unique(y_tr, return_counts=True)
        min_class_samples = min(counts)
        k = min(5, min_class_samples - 1) if min_class_samples > 1 else 1
        smote = SMOTE(k_neighbors=k, random_state=42)
        Xtr_res, y_tr_res = smote.fit_resample(Xtr, y_tr)
        print(f"   Après SMOTE : {Xtr_res.shape[0]} échantillons")

        # ===== GridSearch sur SVM (StratifiedKFold, pas de groupes) =====
        param_grid = {'C': [0.1, 1, 10, 100], 'gamma': ['scale', 0.01, 0.001, 0.0001]}
        svm = SVC(kernel='rbf', class_weight='balanced', random_state=42)
        # Utilisation d'une CV simple (StratifiedKFold) car les groupes ne sont plus pertinents après SMOTE
        from sklearn.model_selection import StratifiedKFold
        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        grid = GridSearchCV(svm, param_grid, cv=inner_cv, scoring='accuracy', n_jobs=-1)
        grid.fit(Xtr_res, y_tr_res)   # ⚠️ plus de paramètre groups
        best_svm = grid.best_estimator_
        print(f"   Meilleurs paramètres : {grid.best_params_} (score interne = {grid.best_score_:.3f})")

        # Évaluation sur le test fold
        y_pred = best_svm.predict(Xte)
        acc = accuracy_score(y_te, y_pred)
        final_scores.append(acc)
        print(f"   Accuracy sur le test : {acc:.3f}")

        # Rapport détaillé pour ce fold (optionnel)
        print("   Rapport de classification :")
        print(classification_report(y_te, y_pred, target_names=le.classes_, zero_division=0))

        fold += 1

    print("\n" + "="*50)
    print("RÉSULTAT FINAL (5‑fold CV sujet‑wise)")
    print(f"Mean accuracy : {np.mean(final_scores):.3f} ± {np.std(final_scores):.3f}")
    print("="*50)

if __name__ == "__main__":
    BASE_PATH = r"C:\Users\MSI\Desktop\PPP_Features_Extraction\derivatives"
    TSV_PATH = r"C:\Users\MSI\Desktop\PPP_Features_Extraction\participants.tsv"
    run_pipeline(BASE_PATH, TSV_PATH)