# src/generate_explanations.py
# This script encapsulates the entire explanation generation pipeline into a reusable function.
# MODIFIED: Now saves all generated artifacts to the 'outputs/explanations' directory.
# MODIFIED: Can now select a random user if no specific user_id is provided via command line.

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import os
import json
import asyncio
import aiohttp
import random
import argparse
from tqdm import tqdm
from dotenv import load_dotenv

# --- 1. Define Model Class ---
class VBPR(nn.Module):
    def __init__(self, num_users, num_items, latent_dim, image_feature_dim=2048):
        super(VBPR, self).__init__()
        self.user_embedding = nn.Embedding(num_users, latent_dim)
        self.item_embedding = nn.Embedding(num_items, latent_dim)
        self.user_visual_pref = nn.Embedding(num_users, image_feature_dim)
    def forward(self, user_idx, item_idx, item_features):
        user_latent = self.user_embedding(user_idx); item_latent = self.item_embedding(item_idx)
        collab_score = torch.sum(user_latent * item_latent, dim=1)
        user_visual = self.user_visual_pref(user_idx)
        visual_score = torch.sum(user_visual * item_features, dim=1)
        return collab_score + visual_score

# --- 2. Define Helper Functions ---
async def call_gemini_api(prompt: str) -> str:
    """
    Calls the Gemini API to get a response for a given prompt.
    Implements exponential backoff for retries.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return "Error: GOOGLE_API_KEY environment variable not set."

    api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash-latest:generateContent?key={api_key}"
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    headers = {'Content-Type': 'application/json'}
    max_retries = 5
    delay = 1.0
    
    async with aiohttp.ClientSession() as session:
        for attempt in range(max_retries):
            try:
                async with session.post(api_url, headers=headers, json=payload) as response:
                    response.raise_for_status()
                    result = await response.json()
                    if (result.get('candidates') and 
                        result['candidates'][0].get('content') and 
                        result['candidates'][0]['content'].get('parts')):
                        return result['candidates'][0]['content']['parts'][0]['text'].strip()
                    else:
                        return "Error: Received an unexpected response from the API."
            except aiohttp.ClientError as e:
                if attempt < max_retries - 1:
                    await asyncio.sleep(delay)
                    delay *= 2
                else:
                    return f"Error: Failed to connect to the API after multiple retries."
    return "Error: API call failed after all retries."

def build_prompt(user_profile, factual_asin, cf_asins, dossiers):
    """Builds the final prompt for the Gemini API."""
    prompt = "You are a professional and objective shopping consultant expert. Your task is to conduct an in-depth comparative analysis of the following items based on the user's personal preferences and generate a clear, logical recommendation explanation.\\n\\n"
    prompt += "[User Context]\\n"
    prompt += f"# User Profile:\\n{user_profile}\\n\\n"
    prompt += "[Item Dossiers for Analysis]\\n"
    fact_item = dossiers[factual_asin]
    prompt += f"# Item A (Recommended): {fact_item['attributes']['title']}\\n"
    prompt += f"- Brand: {fact_item['attributes']['brand']}\\n"
    prompt += f"- Visual Description: {fact_item['visual_description']}\\n"
    prompt += f"- User Consensus: {fact_item['review_summary']}\\n\\n"
    for i, cf_asin in enumerate(cf_asins):
        cf_item = dossiers[cf_asin]
        prompt += f"# Item {chr(66+i)} (Alternative): {cf_item['attributes']['title']}\\n"
        prompt += f"- Brand: {cf_item['attributes']['brand']}\\n"
        prompt += f"- Visual Description: {cf_item['visual_description']}\\n"
        prompt += f"- User Consensus: {cf_item['review_summary']}\\n\\n"
    prompt += "[Task Instruction]\\n"
    prompt += "# Task:\\n"
    prompt += "Please generate a comparative explanation for this user, clarifying why Item A is a more suitable choice than the alternatives. Structure your analysis around these aspects:\\n"
    prompt += "1. Comfort & Material Aspect: Analyze based on the user's profile.\\n"
    prompt += "2. Style & Use Case Aspect: Analyze based on the visual descriptions and user profile.\\n"
    prompt += "3. User Consensus Aspect: Conduct a trade-off analysis based on the summarized reviews."
    return prompt

# --- 3. Main Generation Function ---
async def generate_explanation_for_user(target_user_id_str: str = None):
    """
    The main function that runs the entire pipeline for a single user.
    If target_user_id_str is None, a random user will be selected.
    """
    print("--- Loading all data and models... ---")
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
    MODEL_DIR = os.path.join(BASE_DIR, 'outputs', 'models')
    
    INPUT_CSV = os.path.join(PROCESSED_DATA_DIR, 'merged_clothing_data.csv')
    IMAGE_FEATURES_FILE = os.path.join(PROCESSED_DATA_DIR, 'image_features_sampled.pt')
    MODEL_PATH = os.path.join(MODEL_DIR, 'vbpr_model_sampled.pt')
    USER_MAP_PATH = os.path.join(MODEL_DIR, 'user_map_sampled.pt')
    ITEM_MAP_PATH = os.path.join(MODEL_DIR, 'item_map_sampled.pt')

    df = pd.read_csv(INPUT_CSV)
    image_features_resnet = torch.load(IMAGE_FEATURES_FILE)
    user_map = torch.load(USER_MAP_PATH)
    item_map = torch.load(ITEM_MAP_PATH)
    idx_to_item = {v: k for k, v in item_map.items()}
    sampled_asins = image_features_resnet.keys()
    df_sampled = df[df['asin'].isin(sampled_asins)].copy()

    device = torch.device("cpu")
    num_users, num_items = len(user_map), len(item_map)
    image_feature_dim = list(image_features_resnet.values())[0].shape[0]
    model = VBPR(num_users, num_items, 64, image_feature_dim).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    all_image_features_resnet = torch.zeros(num_items, image_feature_dim).to(device)
    for i in range(num_items):
        asin = idx_to_item[i]
        if asin in image_features_resnet: all_image_features_resnet[i] = image_features_resnet[asin]
    print("--- Data loading complete. ---")

    # --- Select a user (either provided or random) ---
    if target_user_id_str is None:
        print("--- No user ID specified, selecting a random user... ---")
        user_ids = list(user_map.keys())
        target_user_id_str = random.choice(user_ids)
    
    print(f"--- Generating explanation for user: {target_user_id_str} ---")

    if target_user_id_str not in user_map:
        return {"error": f"User ID '{target_user_id_str}' not found in the trained model."}
    
    # --- Define and create user-specific output directory ---
    EXPLANATIONS_DIR = os.path.join(BASE_DIR, 'outputs', 'explanations', target_user_id_str)
    os.makedirs(EXPLANATIONS_DIR, exist_ok=True)
    print(f"--- Results will be saved to: {EXPLANATIONS_DIR} ---")
    
    target_user_idx = user_map[target_user_id_str]

    print("--- Stage 1: Generating Candidate Set... ---")
    with torch.no_grad():
        user_tensor = torch.tensor([target_user_idx] * num_items).to(device)
        item_tensor = torch.arange(num_items).to(device)
        scores = model(user_tensor, item_tensor, all_image_features_resnet)
        scores = scores.cpu().numpy()
    
    top_10_item_indices = np.argsort(scores)[::-1][:10]
    factual_item_asin = idx_to_item[top_10_item_indices[0]]
    counterfactual_items_asins = [idx_to_item[top_10_item_indices[1]], idx_to_item[top_10_item_indices[2]]]
    candidate_asins = [factual_item_asin] + counterfactual_items_asins
    print(f"Candidate set: {candidate_asins}")

    print("--- Stage 2: Extracting Multi-Source Information... ---")
    user_reviews = df_sampled[df_sampled['reviewerID'] == target_user_id_str]['reviewText'].dropna().tolist()
    user_reviews_text = ' '.join(user_reviews[:5])
    user_profile_prompt = f"Summarize the key preferences of a user based on these reviews they wrote...\\n\\n---\\n{user_reviews_text[:3000]}\\n---"
    user_profile = await call_gemini_api(user_profile_prompt)
    
    item_dossiers = {}
    full_dossier = {"user_profile": user_profile, "items": {}}
    for asin in tqdm(candidate_asins, desc="Extracting Item Dossiers"):
        item_info = {}
        item_data = df_sampled.loc[df_sampled['asin'] == asin].iloc[0]
        item_info['attributes'] = {'title': item_data.get('title', 'N/A'), 'brand': item_data.get('brand', 'N/A')}
        item_info['visual_description'] = f"A studio shot of {item_data.get('title', 'the item')}."
        item_reviews = df_sampled[df_sampled['asin'] == asin]['reviewText'].dropna().tolist()
        item_reviews_text = ' '.join(item_reviews[:10])
        review_prompt = f"Summarize the pros and cons for the item '{item_info['attributes']['title']}'...\\n\\n---\\n{item_reviews_text[:3000]}\\n---"
        item_info['review_summary'] = await call_gemini_api(review_prompt)
        full_dossier["items"][asin] = item_info
    
    dossiers_path = os.path.join(EXPLANATIONS_DIR, 'dossiers.json')
    with open(dossiers_path, 'w', encoding='utf-8') as f:
        json.dump(full_dossier, f, indent=4)
    print(f"Item dossiers saved to {dossiers_path}")

    print("--- Stage 3 & 4: Generating Final Explanation... ---")
    final_prompt = build_prompt(user_profile, factual_item_asin, counterfactual_items_asins, full_dossier["items"])
    
    prompt_path = os.path.join(EXPLANATIONS_DIR, 'prompt.txt')
    with open(prompt_path, 'w', encoding='utf-8') as f:
        f.write(final_prompt)
    print(f"Final prompt saved to {prompt_path}")

    final_explanation = await call_gemini_api(final_prompt)
    
    explanation_path = os.path.join(EXPLANATIONS_DIR, 'explanation.txt')
    with open(explanation_path, 'w', encoding='utf-8') as f:
        f.write(final_explanation)
    print(f"Final explanation saved to {explanation_path}")
    
    return {
        "user_id": target_user_id_str,
        "final_explanation": final_explanation,
        "files_saved": {
            "dossiers": dossiers_path,
            "prompt": prompt_path,
            "explanation": explanation_path
        }
    }

# --- Example of how to run this script ---
if __name__ == '__main__':
    # Load environment variables from .env file
    load_dotenv()
    
    # --- Set up argument parser ---
    parser = argparse.ArgumentParser(description="Generate a counterfactual explanation for a user.")
    parser.add_argument(
        "--user_id", 
        type=str, 
        default=None, 
        help="Specify a user ID to generate an explanation for. If not provided, a random user will be selected."
    )
    args = parser.parse_args()

    # --- Run the main async function ---
    results = asyncio.run(generate_explanation_for_user(target_user_id_str=args.user_id))
    
    print("\\n" + "="*50)
    print("   FINAL EXPLANATION   ")
    print("="*50 + "\\n")
    if "error" in results:
        print(results["error"])
    else:
        print(f"User ID: {results['user_id']}\\n")
        print(results["final_explanation"])
        print("\\n" + "="*50)
        print("   FILES SAVED   ")
        print("="*50 + "\\n")
        print(json.dumps(results["files_saved"], indent=4))