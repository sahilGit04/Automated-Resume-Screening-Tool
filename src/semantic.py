from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# load once
_model = SentenceTransformer('all-MiniLM-L6-v2')

def bert_similarity(resumes, jd):
    jd_emb = _model.encode([jd])
    res_emb = _model.encode(resumes)
    return cosine_similarity(res_emb, jd_emb)