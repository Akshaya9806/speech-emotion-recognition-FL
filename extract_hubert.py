# extract_hubert.py
# Step 2: Extract HuBERT-Large embeddings from audio → embeddings.npz

import torch
import numpy as np
import pandas as pd
import librosa
from transformers import HubertModel, Wav2Vec2FeatureExtractor
from tqdm import tqdm

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using device: {DEVICE}')

if DEVICE == 'cuda':
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')

# Load HuBERT model
print('Loading HuBERT-Large...')
extractor = Wav2Vec2FeatureExtractor.from_pretrained('facebook/hubert-large-ls960-ft')
model = HubertModel.from_pretrained('facebook/hubert-large-ls960-ft')
model = model.to(DEVICE).eval()
print('HuBERT loaded successfully!')

# Load dataset CSV
df = pd.read_csv('ravdess_6class.csv')

embeddings = []
labels = []
actors = []

with torch.no_grad():
    for _, row in tqdm(df.iterrows(), total=len(df), desc='Extracting HuBERT embeddings'):

        # Load audio using librosa (auto resampled to 16kHz)
        waveform, sr = librosa.load(row['path'], sr=16000)
        waveform = torch.tensor(waveform).unsqueeze(0)

        # Convert stereo to mono if needed
        if waveform.shape[0] > 1:
            waveform = waveform.mean(0, keepdim=True)

        waveform = waveform.squeeze().numpy()

        # Feature extraction
        inputs = extractor(
            waveform,
            sampling_rate=16000,
            return_tensors='pt',
            padding=True
        )

        input_values = inputs['input_values'].to(DEVICE)

        # Forward pass
        outputs = model(input_values)

        # Mean pooling
        embedding = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

        embeddings.append(embedding)
        labels.append(row['label'])
        actors.append(row['actor'])

# Convert to numpy arrays
X = np.array(embeddings)
y = np.array(labels)
a = np.array(actors)

# Save embeddings
np.savez('embeddings.npz', X=X, y=y, actors=a)

print(f'\nSaved embeddings.npz — X shape: {X.shape}')
print(f'Labels shape: {y.shape}, Actors shape: {a.shape}')