# src/train_recommender_vbpr.py
# This script handles image feature extraction and training the VBPR model.
# This version is modified to work on a smaller, manageable sample of the data.

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import requests
from io import BytesIO
import os
from tqdm import tqdm

# --- 1. Configuration ---
# File paths based on our project structure
PROCESSED_DATA_DIR = 'data/processed'
IMAGE_DIR = 'data/images'
OUTPUT_DIR = 'outputs/models'

INPUT_CSV = os.path.join(PROCESSED_DATA_DIR, 'merged_clothing_data.csv')
IMAGE_FEATURES_FILE = os.path.join(PROCESSED_DATA_DIR, 'image_features_sampled.pt') # New filename for sampled features
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, 'vbpr_model_sampled.pt')
USER_MAP_PATH = os.path.join(OUTPUT_DIR, 'user_map_sampled.pt')
ITEM_MAP_PATH = os.path.join(OUTPUT_DIR, 'item_map_sampled.pt')

# --- NEW: Data Sampling Configuration ---
# Set a sample size to speed up development and initial experiments.
# Set to None to use the full dataset.
SAMPLE_SIZE = 20000 # Let's work with 20,000 items first.

# Model Hyperparameters
LATENT_DIM = 64
LEARNING_RATE = 0.001
BATCH_SIZE = 1024
NUM_EPOCHS = 10

# Ensure output directories exist
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 2. Image Feature Extraction ---
def extract_image_features():
    """
    Downloads images, extracts features using a pre-trained ResNet-50,
    and saves them to a file. This version works on a sample of the data.
    """
    if os.path.exists(IMAGE_FEATURES_FILE):
        print("Sampled image features file already exists. Skipping extraction.")
        return

    print("Starting image feature extraction on a sample...")
    df = pd.read_csv(INPUT_CSV)
    
    # Get unique items and their image URLs
    unique_items = df[['asin', 'imageURLHighRes']].drop_duplicates().dropna()
    
    # --- MODIFICATION: Sample the unique items ---
    if SAMPLE_SIZE is not None and SAMPLE_SIZE < len(unique_items):
        print(f"Sampling down to {SAMPLE_SIZE} unique items from {len(unique_items)}.")
        unique_items = unique_items.sample(n=SAMPLE_SIZE, random_state=42) # random_state for reproducibility
    
    print(f"Processing {len(unique_items)} unique items with images.")

    # Load pre-trained ResNet-50
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1).to(device)
    resnet = nn.Sequential(*list(resnet.children())[:-1])
    resnet.eval()

    # Define image transformations
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    image_features = {}
    for _, row in tqdm(unique_items.iterrows(), total=len(unique_items), desc="Extracting Features"):
        asin = row['asin']
        try:
            url = eval(row['imageURLHighRes'])[0]
            response = requests.get(url, timeout=10)
            img = Image.open(BytesIO(response.content)).convert("RGB")
            img_t = transform(img).unsqueeze(0).to(device)
            
            with torch.no_grad():
                feature = resnet(img_t)
            
            image_features[asin] = feature.squeeze().cpu()
        except Exception:
            pass
    
    print(f"Successfully extracted features for {len(image_features)} items.")
    torch.save(image_features, IMAGE_FEATURES_FILE)
    print(f"Sampled image features saved to {IMAGE_FEATURES_FILE}")

# --- 3. Data Preparation and PyTorch Dataset ---
class BPRDataset(Dataset):
    """Bayesian Personalized Ranking (BPR) Dataset"""
    def __init__(self, df):
        self.df = df
        self.users = df['user_idx'].unique()
        self.user_items = df.groupby('user_idx')['item_idx'].apply(list)
        self.items = set(df['item_idx'].unique())

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        user_idx = self.df.iloc[idx]['user_idx']
        pos_item_idx = self.df.iloc[idx]['item_idx']
        
        # Negative sampling
        neg_item_idx = np.random.choice(list(self.items - set(self.user_items[user_idx])))
        
        return user_idx, pos_item_idx, neg_item_idx

# --- 4. VBPR Model Definition ---
class VBPR(nn.Module):
    def __init__(self, num_users, num_items, latent_dim, image_feature_dim=2048):
        super(VBPR, self).__init__()
        self.user_embedding = nn.Embedding(num_users, latent_dim)
        self.item_embedding = nn.Embedding(num_items, latent_dim)
        self.user_visual_pref = nn.Embedding(num_users, image_feature_dim)
        
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        nn.init.xavier_uniform_(self.user_visual_pref.weight)

    def forward(self, user_idx, item_idx, item_features):
        user_latent = self.user_embedding(user_idx)
        item_latent = self.item_embedding(item_idx)
        collab_score = torch.sum(user_latent * item_latent, dim=1)

        user_visual = self.user_visual_pref(user_idx)
        visual_score = torch.sum(user_visual * item_features, dim=1)
        
        return collab_score + visual_score

# --- 5. Main Training Function ---
def train_model():
    """
    Loads data, prepares it for training, and runs the training loop for the VBPR model.
    """
    print("Starting model training process on sampled data...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    df = pd.read_csv(INPUT_CSV)
    image_features = torch.load(IMAGE_FEATURES_FILE)
    
    # --- MODIFICATION: Filter the main dataframe to only include items for which we have features ---
    sampled_asins = image_features.keys()
    df = df[df['asin'].isin(sampled_asins)].copy()
    print(f"Filtered main dataframe to {len(df)} interactions corresponding to the sampled items.")

    # Create user and item mappings to integer indices
    user_map = {uid: i for i, uid in enumerate(df['reviewerID'].unique())}
    item_map = {iid: i for i, iid in enumerate(df['asin'].unique())}
    
    df['user_idx'] = df['reviewerID'].map(user_map)
    df['item_idx'] = df['asin'].map(item_map)
    
    # Prepare image features tensor, ordered by item_idx
    item_idx_to_asin = {v: k for k, v in item_map.items()}
    num_items = len(item_map)
    image_feature_dim = list(image_features.values())[0].shape[0]
    
    all_image_features = torch.zeros(num_items, image_feature_dim)
    for i in range(num_items):
        asin = item_idx_to_asin[i]
        all_image_features[i] = image_features[asin]
    all_image_features = all_image_features.to(device)

    # Create dataset and dataloader
    dataset = BPRDataset(df)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4 if torch.cuda.is_available() else 0)

    # Initialize model and optimizer
    num_users = len(user_map)
    model = VBPR(num_users, num_items, LATENT_DIM, image_feature_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training loop
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0
        for user_idx, pos_item_idx, neg_item_idx in tqdm(dataloader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}"):
            user_idx, pos_item_idx, neg_item_idx = user_idx.to(device), pos_item_idx.to(device), neg_item_idx.to(device)
            pos_item_features = all_image_features[pos_item_idx]
            neg_item_features = all_image_features[neg_item_idx]

            optimizer.zero_grad()
            pos_preds = model(user_idx, pos_item_idx, pos_item_features)
            neg_preds = model(user_idx, neg_item_idx, neg_item_features)
            loss = -torch.log(torch.sigmoid(pos_preds - neg_preds)).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Loss: {total_loss/len(dataloader):.4f}")

    # Save the model and mappings
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    torch.save(user_map, USER_MAP_PATH)
    torch.save(item_map, ITEM_MAP_PATH)
    print(f"Sampled model and mappings saved to {OUTPUT_DIR}")

# --- 6. Run the script ---
if __name__ == '__main__':
    # Step 1: Extract features. This will be skipped if the file exists.
    extract_image_features()
    
    # Step 2: Train the VBPR model.
    train_model()
