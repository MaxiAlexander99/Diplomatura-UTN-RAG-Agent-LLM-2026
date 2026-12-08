"""Une el ranking de BM25 y el de embeddings con RRF.

Un coseno vive entre 0 y 1. Un score de BM25 no tiene techo. RRF no los
suma: mira el puesto en cada lista. k = 60 evita que un primer puesto
aislado le gane a un documento que quedó bien en los dos.
"""

import re

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CORPUS = [
    {"id": "conn", "text": "Error crítico ERR_CONN_504: el gateway agotó la espera y cortó la conexión con el backend."},
    {"id": "auth", "text": "Error crítico ERR_AUTH_401: el token venció y la API rechaza la credencial del usuario."},
    {"id": "para", "text": "Se cayó el enlace. Los usuarios no pueden entrar porque el servidor dejó de responder."},
    {"id": "codigo", "text": "Procedimiento de guardia: ante ERR_504 se reinicia el gateway y se avisa a redes."},
    {"id": "plazo", "text": "Los trabajos se aceptan hasta 3 días después de la fecha límite. Al cuarto día la entrega vale cero."},
    {"id": "biblio", "text": "La biblioteca abre de lunes a viernes de 8 a 21. El préstamo de libros dura siete días."},
]
CONSULTAS = [
    "Resolver ERR_504",
    "se cortó la conexión con el servidor",
]


def tokens(texto):
    return re.findall(r"[a-z0-9_áéíóúñ]+", texto.lower())


class HybridSearchEngine:
    def __init__(self, corpus):
        self.corpus = corpus
        self.encoder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        self.bm25 = BM25Okapi([tokens(doc["text"]) for doc in corpus])
        textos = [doc["text"] for doc in corpus]
        self.embeddings = self.encoder.encode(textos, normalize_embeddings=True)

    def get_rankings(self, query):
        sparse_scores = self.bm25.get_scores(tokens(query))
        sparse_rank = np.argsort(sparse_scores)[::-1]
        q_emb = self.encoder.encode([query], normalize_embeddings=True)[0]
        dense_scores = np.dot(self.embeddings, q_emb)
        dense_rank = np.argsort(dense_scores)[::-1]
        return sparse_rank, dense_rank

    def reciprocal_rank_fusion(self, sparse_rank, dense_rank, k=60):
        rrf_scores = {}
        for rank_list in (sparse_rank, dense_rank):
            for rank, doc_idx in enumerate(rank_list, start=1):
                doc_id = self.corpus[int(doc_idx)]["id"]
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        return sorted(rrf_scores.items(), key=lambda par: par[1], reverse=True)


def mostrar(nombre, indices):
    ids = [CORPUS[int(i)]["id"] for i in indices[:3]]
    print(f"  {nombre}: {', '.join(ids)}")


engine = HybridSearchEngine(CORPUS)
for consulta in CONSULTAS:
    sparse, dense = engine.get_rankings(consulta)
    fusion = engine.reciprocal_rank_fusion(sparse, dense, k=60)
    print(f"Consulta: {consulta}")
    mostrar("BM25", sparse)
    mostrar("Denso", dense)
    top = ", ".join(f"{doc_id} ({score:.4f})" for doc_id, score in fusion[:3])
    print(f"  RRF k=60: {top}")
    print()
