from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer('all-MiniLM-L6-v2')
    return _model

def bert_similarity(resumes, jd):
    model = get_model()
    jd_emb = model.encode([jd])
    res_emb = model.encode(resumes)
    return cosine_similarity(res_emb, jd_emb)
