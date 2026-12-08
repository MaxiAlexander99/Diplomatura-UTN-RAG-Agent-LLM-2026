"""Dos etapas: el bi-encoder propone y el cross-encoder reordena.

El bi-encoder compara vectores ya calculados y devuelve cinco candidatos.
Primero queda otra pregunta, parecida en la forma. El cross-encoder lee la
pregunta y cada candidato juntos, y el pasaje que dice el arreglo pasa al
primer puesto. El modelo es el de MS MARCO del temario.
"""

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

CORPUS = [
    {"id": "pregunta", "text": "¿Qué hago si el proxy devuelve un timeout 504?"},
    {"id": "sintoma", "text": "El timeout 504 del proxy se ve en el gateway cuando la página tarda y el usuario recibe un error."},
    {"id": "arreglo", "text": "Arreglo del timeout 504 en el proxy: en Nginx, suba proxy_read_timeout a 300 segundos y reinicie."},
    {"id": "falso", "text": "Un timeout 504 en el proxy se resuelve ampliando el disco del nodo y limpiando los logs viejos."},
    {"id": "definicion", "text": "proxy_read_timeout es una directiva de Nginx. Indica los segundos de espera de lectura del proxy."},
    {"id": "k8s", "text": "Para configurar el clúster de Kubernetes, utilice kubeadm init y una red de pods."},
    {"id": "red", "text": "La configuración de red requiere ajustar las interfaces en /etc/network/interfaces."},
]
CONSULTA = "¿Cómo arreglo el timeout 504 en mi proxy?"
TOP = 5

bi = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
cross = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
matriz = bi.encode([doc["text"] for doc in CORPUS], normalize_embeddings=True)
q = bi.encode([CONSULTA], normalize_embeddings=True)[0]
bi_scores = matriz @ q
top_idx = np.argsort(bi_scores)[::-1][:TOP]

print(f"Consulta: {CONSULTA}\n")
print("--- Etapa 1: bi-encoder (top 5) ---")
candidatos = []
for puesto, i in enumerate(top_idx, 1):
    doc = CORPUS[int(i)]
    candidatos.append(doc)
    print(f"  {puesto}. {bi_scores[i]:.3f}  {doc['id']:10}  {doc['text']}")

pares = [[CONSULTA, doc["text"]] for doc in candidatos]
cross_scores = np.asarray(cross.predict(pares, show_progress_bar=False))
orden = np.argsort(cross_scores)[::-1]

print("\n--- Etapa 2: cross-encoder ---")
for puesto, j in enumerate(orden, 1):
    doc = candidatos[int(j)]
    print(f"  {puesto}. {cross_scores[j]:7.3f}  {doc['id']:10}  {doc['text']}")
