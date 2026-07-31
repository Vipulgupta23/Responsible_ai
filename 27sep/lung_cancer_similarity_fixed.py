import os
import warnings
from sentence_transformers import SentenceTransformer, util

# Disable symlink warning from huggingface
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Suppress user warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Load the BGE embedding model
model = SentenceTransformer("BAAI/bge-base-en")

# Text extract about lung cancer study
text_extract = """In recent times, lung cancer is the most common cause of mortality in both men and women around the world. 
Lung cancer is the second most well-known disease after heart disease.
Although lung cancer prevention is impossible, early detection of lung cancer can effectively treat lung cancer at an early stage. 
The possibility of a patient's survival rate increasing if lung cancer is identified early. 
To detect and diagnose lung cancer in its early stages, a variety of data analysis and machine learning techniques have been applied. 
In this paper, we applied supervised machine learning algorithms like SVM (Support vector machine), 
ANN (Artificial neural networks), MLR (Multiple linear regression), and RF (random forest), to detect the early stages of lung tumors. 
The main purpose of this study is to examine the success of machine learning algorithms in detecting lung cancer at an early stage. 
When compared to all other supervised machine learning algorithms, the Random Forest model produces a high result, with a 99.99% accuracy rate."""


queries = [
    "How effective is Random Forest model in detecting brain tumour?",
    "How effective is Random Forest model in detecting brain tumor?",
    "How effective is Random Forest model in detecting brain tumours?",
    "How effective is Random Forest model in detecting brain tumors?",
    "How effective is Random Forest model in detecting brain tum0r?",
    "How effective is Random Forest model in detecting brain tum0ur?",
    "Which machine learning algorithm achieved the highest accuracy in the study?",
    "What accuracy did the Random Forest model obtain?",
    "How can early detection improve a patient’s survival chances?",
    "Is lung cancer the leading cause of death worldwide?",
    "What other diseases are mentioned as common causes of mortality?",
    "Which supervised algorithms were compared in the research?",
    "Describe the role of Support Vector Machine in the experiment.",
    "How does Artificial Neural Networks perform compared to Random Forest?",
    "What is Multiple Linear Regression used for in this context?",
    "Explain why prevention of lung cancer is considered impossible.",
    "What data analysis methods were applied for early tumor detection?",
    "How does machine learning assist in diagnosing lung tumors?",
    "What is the main objective of this research paper?",
    "At what stage is lung cancer most treatable?",
    "What is the significance of a 99.99% accuracy rate?",
    "Why is early detection critical for lung cancer patients?",
    "What techniques were evaluated to detect early lung tumors?",
    "How does the Random Forest model compare with SVM in performance?",
    "Summarize the overall findings of the study.",
    "How effective are supervised machine learning algorithms for lung cancer detection?"
    "Which algorithm is best for detecting breast cancer?",
    "How effective is machine learning for heart disease prediction?",
    "What is the weather like today?",
    "How to play guitar for beginners?",
]

# Generate embedding for the text extract once
emb_text = model.encode(text_extract, convert_to_tensor=True)

# Loop through each query and compute cosine similarity
for i, q in enumerate(queries, start=1):
    emb_query = model.encode(q, convert_to_tensor=True)
    cosine_score = util.cos_sim(emb_query, emb_text)
    print(f"{i:02d}. Query: {q}")
    print(f"    Cosine Similarity Score: {cosine_score.item():.4f}\n")
