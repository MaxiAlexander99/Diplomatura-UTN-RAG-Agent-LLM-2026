"""Se embebe un párrafo hipotético, no la pregunta.

El párrafo está escrito en el archivo: en producción lo genera un LLM.
Aunque invente el detalle, comparte forma y términos con el manual. Ese
vector queda más cerca del procedimiento que la pregunta.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

CORPUS = [
    {"id": "faq", "text": "¿Qué hago si el proxy devuelve un timeout 504?"},
    {"id": "fix", "text": "Para solucionar timeouts en Nginx, incremente proxy_read_timeout a 300 segundos en el bloque del proxy y reinicie el servicio."},
    {"id": "causa", "text": "El error 504 Gateway Timeout suele deberse a un Nginx mal configurado que no espera al backend."},
    {"id": "directiva", "text": "La directiva proxy_read_timeout de Nginx fija cuántos segundos el proxy espera la lectura del upstream."},
    {"id": "upstream", "text": "Cuando el backend tarda, el gateway corta la conexión. Conviene alargar la espera de lectura antes de reintentar."},
    {"id": "k8s", "text": "Para configurar el clúster de Kubernetes, utilice kubeadm init y una red de pods."},
    {"id": "red", "text": "La configuración de red requiere ajustar las interfaces en /etc/network/interfaces."},
]
CONSULTA = "¿Cómo arreglo el timeout 504 en mi proxy?"
HYDE = (
    "El timeout 504 del proxy se corrige en Nginx aumentando "
    "proxy_read_timeout para que el proxy espere la respuesta del backend."
)

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
matriz = model.encode([doc["text"] for doc in CORPUS], normalize_embeddings=True)
vectores = {
    "pregunta": model.encode([CONSULTA], normalize_embeddings=True)[0],
    "hyde": model.encode([HYDE], normalize_embeddings=True)[0],
}
fix = next(i for i, doc in enumerate(CORPUS) if doc["id"] == "fix")

print(f"Consulta: {CONSULTA}")
print(f"HyDE:     {HYDE}\n")
print(f"Coseno pregunta–procedimiento: {float(vectores['pregunta'] @ matriz[fix]):.3f}")
print(f"Coseno HyDE–procedimiento:     {float(vectores['hyde'] @ matriz[fix]):.3f}")
print()

for titulo, vector in (("la pregunta", vectores["pregunta"]), ("el HyDE", vectores["hyde"])):
    scores = matriz @ vector
    orden = np.argsort(scores)[::-1]
    print(f"Ranking con {titulo}:")
    for puesto, i in enumerate(orden, 1):
        doc = CORPUS[int(i)]
        print(f"  {puesto}. {scores[i]:.3f}  {doc['id']:10}  {doc['text']}")
    print()
