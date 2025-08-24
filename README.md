Counterfactual Comparative Explanations for Multimodal Recommender Systems
This project is a research implementation for the paper titled "A Multimodal Recommender System with Multi-Aspect Counterfactual Comparative Explanations". It introduces a novel framework that leverages Large Language Models (LLMs) to generate in-depth, multi-aspect, and personalized comparative explanations for recommendations.

Overview
Traditional recommender systems often act as "black boxes," providing recommendations without clear justification. While explainable recommendation (XRec) aims to solve this, most explanations are factual ("Why was A recommended?"). This project explores a more advanced form of explanation: counterfactual comparison ("Why was A recommended over the visually similar B and C?").

Our framework takes the top recommendations for a user, identifies relevant counterfactual alternatives, and uses an LLM to generate a comprehensive analysis that compares the items across multiple dimensions, such as material, use case, and public consensus from user reviews.

Features
End-to-End Pipeline: From raw data processing to final explanation generation.

Multimodal Fusion: Utilizes user interactions, item metadata, visual features from images, and textual data from reviews.

Counterfactual Candidate Selection: Intelligently selects relevant items for comparison using a base recommender (VBPR) and a vision model (CLIP).

LLM-Powered Reasoning: Leverages the power of LLMs (like Gemini) to perform complex, multi-aspect reasoning and generate human-like, persuasive explanations.

Modular & Reproducible: The code is structured to be clear, modular, and easy to reproduce.

Project Structure
.
├── README.md                # This file
├── .env                     # For storing your API key
├── data/
│   ├── raw/                 # Store original, unmodified data files here
│   ├── processed/           # Cleaned, merged, and processed data
│   └── images/              # Downloaded product images
│
├── notebooks/               # Jupyter notebooks for exploration and prototyping
│   ├── 01_data_exploration.ipynb
│   └── 02_explanation_generation.ipynb
│   ├── 03_prompt_generation.ipynb
│   └── 04_integrating_gemini.ipynb
│
├── src/                     # Source code for the main pipeline
│   ├── data_processing.py
│   ├── train_recommender.py
│   └── generate_explanations.py
│
└── outputs/                 # All generated artifacts from experiments
    ├── models/              # Trained model weights and mappings
    └── explanations/        # Saved explanation texts

Setup and Installation
Clone the repository:

git clone https://github.com/William-Zhou-7/Multimodal-Counterfactual-Explanation-Generator.git
cd Multimodal-Counterfactual-Explanation-Generator

Create a Python virtual environment (recommended):

python3 -m venv venv
source venv/bin/activate

Install the required dependencies:

pip install pandas numpy torch torchvision tqdm requests aiohttp python-dotenv
pip install git+https://github.com/openai/CLIP.git

Create an Environment File for your API Key:

In the root directory of the project, create a new file named .env.

Open the .env file and add your Google API Key in the following format:

GOOGLE_API_KEY="your_actual_api_key_here"

Note: The code is configured to automatically load this key for making API calls.

Usage: Step-by-Step Guide
Follow these steps to run the entire pipeline from start to finish.

Step 1: Data Preparation

Download the Amazon Review Data for your chosen category (e.g., "Clothing, Shoes and Jewelry").

You will need two files: the 5-core review file (e.g., Clothing_Shoes_and_Jewelry_5.json) and the corresponding metadata file (e.g., meta_Clothing_Shoes_and_Jewelry.json).

Place both .json files into the data/raw/ directory.

Step 2: Process Raw Data

Run the data processing script. This will merge the review and metadata, clean the dataset, and save the result to data/processed/.

python src/data_processing.py

Step 3: Train the Base Recommender Model

Run the training script. This will first perform a one-time image feature extraction on a sample of the data, and then train the VBPR model.

Note: The first run will be slow as it downloads images and extracts features. Subsequent runs will be much faster.

python src/train_recommender.py

This will save the trained model and necessary mapping files into the outputs/models/ directory.

Step 4: Generate Explanations

The easiest way to see the final result is to use the Jupyter Notebooks.

Launch Jupyter Notebook:

jupyter notebook

Open notebooks/04_integrating_gemini.ipynb .

Run the cells sequentially. The notebook will load all the trained artifacts and run the full pipeline for a sample user, ultimately calling the LLM to generate and display the final comparative explanation.

Alternatively, you can use the script in src/generate_explanations.py as a template for batch processing or integration into other applications.

Methodology Overview
The core of this project is a four-stage pipeline:

Counterfactual Candidate Generation: A base recommender (VBPR) generates a top recommendation (Factual Item). Then, CLIP is used to find visually similar items with low recommendation scores (Counterfactual Items).

Multi-Source Information Extraction: For the user and the candidate items, we extract a rich set of information, including a user profile from past reviews, item attributes, visual descriptions from a VLM, and a summary of user consensus from reviews via an LLM.

Prompt-based Reasoning: All extracted information is structured into a comprehensive prompt that instructs a powerful LLM to perform a comparative analysis.

Explanation Generation: The LLM processes the prompt and outputs the final, multi-aspect comparative explanation in natural language.

License
This project is licensed under the MIT License.