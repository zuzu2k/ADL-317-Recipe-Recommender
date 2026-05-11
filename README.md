# ADL 317: Recipe Recommender

## Problem Statement
This project was created to see how a transformer model could be used to save the age-old dilemma of my kitchen indecision.
I'm a huge fan of cooking and cuisine! But I tend to stick to pilau-style recipes, and I always lose an hour or more when I look for a different type of recipe that I'd want to cook.
This project solves that issue by selecting recipes based on the keywords it detects.

## Dataset
The dataset used is [RecipeNLG](https://recipenlg.cs.put.poznan.pl/), with over 2 million recipes aggregated from several websites.

## Methodology
My first attempt was to use a TF-IDF vectorizer as a baseline. The inverse weights would have proved to highlight each recipe's unique terms.
However, the TF-IDF vectorizer I used only output (surprise, surprise) vectors.

My new baseline became spaCy's Word2Vec model, with the improved model planned to BERT or some variant thereof.
My research led me to the BERT-like [GLiNER](https://github.com/urchade/GLiNER) models, which are excellent at named entity recognition and especially so with improper nouns.

## Results
RecipeNLG includes its own NER results.
Word2Vec's focus on proper nouns made it laughably bad in comparison to the included NER, and much of its output obsessed over numbers.
GLiNER in comparison achieved excellent outputs, recognizing all of the same entities as the included NER along with their measurements in each recipe.

GLiNER also achieved a dramatically better time. For the same 100,000 member sample of RecipeNLG, Word2Vec took near 3 hours to complete. In comparison, GLiNER took 42.5 minutes to complete.
In fairness, this was almost certainly because GLiNER, unlike Word2Vec, could be moved from CPU onto an AMD Radeon GPU.

## Setup Instructions
Use Python 3.14

```bash
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt
jupyter notebook name_here.ipynb
```

## MVP
**IMPORTANT:** MUST FIRST produce `cleaned_dataset.csv` from `01_eda.ipynb`!
After completing above setup:

```bash
streamlit run app.py
```