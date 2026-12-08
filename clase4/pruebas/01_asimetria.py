"""La pregunta queda cerca de otra pregunta, no del procedimiento.

Una consulta es corta y está en forma de pregunta. El manual es una
afirmación. El bi-encoder acerca las dos preguntas entre sí y deja más
lejos el párrafo que dice cómo subir proxy_read_timeout.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

CORPUS = [
    {"id": "faq", "text": "¿Qué hago si el proxy devuelve un timeout 504?"},
    {"id": "fix", "text": "Para solucionar timeouts en Nginx, incremente proxy_read_timeout a 300 segundos en el bloque del proxy y reinicie el servicio."},
    {"id": "causa", "text": "El error 504 Gateway Timeout suele deberse a un Nginx mal configurado que no espera al backend."},
    {"id": "directiva", "text": "La directiva proxy_read_timeout de Nginx fija cuántos segundos el proxy espera la lectura del upstream."},
    {"id": "k8s", "text": "Para configurar el clúster de Kubernetes, utilice kubeadm init y una red de pods."},
    {"id": "red", "text": "La configuración de red requiere ajustar las interfaces en /etc/network/interfaces."},
    {"id": "enterprise", "text": "El costo de la licencia Enterprise de la base de datos es de 2400 dólares por nodo al año e incluye soporte 24/7."},
]
CONSULTA = "¿Cómo arreglo el timeout 504 en mi proxy?"

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
textos = [doc["text"] for doc in CORPUS]
matriz = model.encode(textos, normalize_embeddings=True)
q = model.encode([CONSULTA], normalize_embeddings=True)[0]
scores = matriz @ q
orden = np.argsort(scores)[::-1]

print(f"Consulta: {CONSULTA}\n")
for puesto, i in enumerate(orden, 1):
    doc = CORPUS[int(i)]
    print(f"  {puesto}. {scores[i]:.3f}  {doc['id']:10}  {doc['text']}")

por_id = {doc["id"]: float(scores[i]) for i, doc in enumerate(CORPUS)}
print()
print(f"Coseno contra otra pregunta (faq):   {por_id['faq']:.3f}")
print(f"Coseno contra el procedimiento (fix): {por_id['fix']:.3f}")
