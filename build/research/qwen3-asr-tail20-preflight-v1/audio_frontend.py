"""Only the original audio features consumed by AudioOnly; no tokenizer/request."""
import numpy as np


def extract(raw, feature_extractor):
    features = feature_extractor(raw.astype(np.float32) / np.float32(32768), sampling_rate=16000,
        padding=True, truncation=False, return_attention_mask=True, n_window=50, return_tensors='pt')
    return {'input_features': features['input_features'], 'input_features_mask': features['attention_mask']}
