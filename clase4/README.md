# Clase 4 — Re-ranking y transformación

Cinco scripts en `pruebas/`. No hay servidor ni API key. El bi-encoder y el cross-encoder corren en la máquina. En el temario, un LLM reescribe la pregunta y redacta el párrafo HyDE. Acá esas frases están escritas en el archivo, para que el ranking se vea sin una credencial.

La consulta llega corta, a veces con un pronombre del chat, y en forma de pregunta. El manual afirma. Por eso el vecino más cercano suele ser otra pregunta. Reescribir, buscar con un párrafo hipotético y reordenar con un cross-encoder suben el pasaje que responde.

## Instalación

Hace falta Python 3.10 o más nuevo. Desde `clase4/pruebas`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

En Windows, el entorno se activa con `.venv\Scripts\activate`.

Qué instala cada paquete:

| Paquete | Para qué |
| --- | --- |
| `sentence-transformers` | El bi-encoder `paraphrase-multilingual-MiniLM-L12-v2` y el cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`. |
| `numpy` | Cosenos y el orden de cada ranking. |
| `pandas` | La tabla de `05_latencia.py`. |

`torch` entra como dependencia de `sentence-transformers`. `05_latencia.py` lo usa para esperar a la GPU o al MPS antes de parar el reloj.

La primera corrida necesita internet. `01`, `02` y `03` bajan el bi-encoder. `04` y `05` bajan además el cross-encoder. Después quedan en la caché de Hugging Face (`~/.cache/huggingface`).

## Cómo correr las pruebas

Con el entorno activado y el directorio de trabajo en `clase4/pruebas`:

```bash
python 01_asimetria.py
python 02_reescritura.py
python 03_hyde.py
python 04_two_stage.py
python 05_latencia.py
```

`05_latencia.py` es la corrida larga: embebe 200 pasajes y pasa el cross-encoder sobre 150 pares, dos veces (un calentado y la medición).

Los cosenos de abajo son los de la corrida de referencia del material, con estos dos modelos. Otra revisión puede mover el tercer decimal. El orden es el resultado de la prueba. Los milisegundos de `05` salen de la máquina que corre el script.

## Cómo leer un número

| Número | Dónde | Qué es |
| --- | --- | --- |
| Coseno, de 0 a 1 | `01`, `02`, `03` y la etapa 1 de `04` | Embeddings normalizados. Más alto, más cerca. Un 0,93 contra otro 0,72 es una brecha real, no un empate. |
| Logit del cross-encoder | Etapa 2 de `04` | Puede ser negativo. Ordena los candidatos. No es un coseno y no es una probabilidad. |
| `rerank_ms` | `05` | Tiempo de `predict` después de calentar, con el dispositivo ya sincronizado. |

## 01 — Asimetría pregunta / manual

`01_asimetria.py` busca `¿Cómo arreglo el timeout 504 en mi proxy?` contra siete textos y cierra con los dos cosenos que importan.

La cabeza del ranking, en la corrida de referencia:

| Puesto | Id | Coseno | Qué es |
| --- | --- | --- | --- |
| 1 | `faq` | 0,931 | “¿Qué hago si el proxy devuelve un timeout 504?” |
| 2 | `fix` | 0,723 | El procedimiento: subir `proxy_read_timeout` a 300 y reiniciar |
| 3 | `directiva` | 0,633 | Qué significa esa directiva |
| 4 | `causa` | 0,508 | Por qué aparece el 504 |

`k8s`, `red` y `enterprise` cierran la lista, con cosenos claramente más bajos: hablan de otra cosa.

`faq` gana porque comparte la forma. Las dos frases preguntan, son cortas y nombran proxy y timeout. `fix` es el pasaje que responde, y queda segundo: es una afirmación larga, con el detalle del manual. El bi-encoder codifica cada texto por su lado, así que acerca dos preguntas entre sí y deja más lejos la pregunta y el procedimiento. Ese hueco, 0,931 contra 0,723, es el que las pruebas siguientes tratan de cerrar.

## 02 — Reescritura y multi-query

`02_reescritura.py` tiene dos partes. Las frases reescritas están fijas en el archivo.

### La pregunta que depende del chat

El historial es: el usuario pide la licencia Enterprise, el asistente dice que incluye soporte 24/7 y clúster, y el usuario pregunta `¿Y cuánto cuesta?`.

**Consulta cruda.** El top 3 lo encabeza `curso` (0,639), el arancel de administración, que también está escrito como “¿Cuánto cuesta?”. `enterprise` queda segunda. `hora` (el estacionamiento a 5 dólares) puede aparecer en el top 3: la única señal de la frase es un precio. La pregunta, sola, no dice de qué costo habla.

**Consulta reescrita.** `¿Cuál es el costo de la licencia Enterprise de la base de datos?` pone `enterprise` primero, con coseno 0,861. La frase ya nombra el producto y el costo, y no necesita el turno anterior. El salto de 0,639 en el documento equivocado a 0,861 en el correcto es la reescritura funcionando: el embedding recibe el antecedente que el pronombre se había llevado.

### Tres formulaciones de la misma duda

Cada formulación aporta su top 3. La unión conserva el orden de aparición y descarta los repetidos. El coseno entre paréntesis es el de la formulación que trajo ese id por primera vez.

| Formulación | Consulta | Top 3 |
| --- | --- | --- |
| `original` | ¿Cómo arreglo el timeout 504 en mi proxy? | `faq` (0,931), `fix` (0,723), `directiva` (0,633) |
| `directiva` | subir la directiva proxy_read_timeout en Nginx | `directiva`, `fix`, `causa` |
| `gateway` | el gateway corta cuando el backend tarda en responder | `upstream`, `causa`, `fix` |

La unión queda: `faq`, `fix`, `directiva`, `causa`, `upstream`.

`faq`, `fix` y `directiva` entran con la pregunta original: es el mismo resultado de `01`. `causa` entra con `directiva`. `upstream` entra solo con `gateway`, porque esa formulación habla de la espera del backend y el pasaje también. Una sola búsqueda se habría quedado en los tres primeros. La unión es el contexto que vería el modelo, con los pasajes que las otras maneras de preguntar alcanzan.

## 03 — HyDE

`03_hyde.py` compara dos vectores de búsqueda contra el mismo corpus. La pregunta es la de `01`. El otro vector es este párrafo, escrito en el archivo. En producción lo escribiría un LLM:

> El timeout 504 del proxy se corrige en Nginx aumentando proxy_read_timeout para que el proxy espere la respuesta del backend.

El script imprime el coseno de cada vector contra `fix` y el ranking completo.

**Buscando con la pregunta.** Coseno contra el procedimiento: 0,723. Cabeza del ranking: `faq` 0,931, `fix` 0,723, `directiva` 0,633, `causa` 0,508. Es el mismo fenómeno de `01`. El primero es otra pregunta.

**Buscando con el HyDE.** Coseno contra el procedimiento: 0,876. Cabeza del ranking: `fix` 0,876, `directiva` 0,860, `faq` 0,796, `causa` 0,690.

`fix` pasa al puesto 1 y `faq` baja al 3. El párrafo hipotético afirma, nombra Nginx y `proxy_read_timeout`, y se parece al manual aunque invente un detalle. El bi-encoder recibe un texto con la forma del documento, y devuelve documentos parecidos a esa respuesta. La pregunta original no entra a esa búsqueda. `upstream`, `k8s` y `red` siguen más abajo en las dos listas.

## 04 — Embudo de dos etapas

`04_two_stage.py` hace las dos etapas sobre `¿Cómo arreglo el timeout 504 en mi proxy?`.

La etapa 1 es el bi-encoder. Recorre el corpus con un coseno y se queda con 5 candidatos. En la corrida de referencia:

| Puesto | Id | Qué es |
| --- | --- | --- |
| 1 | `pregunta` | Otra pregunta por el mismo timeout |
| 2 | `sintoma` | Cómo se ve el 504 en el gateway |
| 3 | `arreglo` | Subir `proxy_read_timeout` a 300 y reiniciar |
| 4 | `falso` | El mismo error, con un remedio que no corresponde: ampliar el disco y borrar logs |
| 5 | `definicion` | Qué mide la directiva, sin decir cómo arreglarla |

`k8s` y `red` no entran a los 5. El bi-encoder ya hizo de filtro grueso. Adentro del top 5, otra vez gana la otra pregunta, y el arreglo real va tercero. `falso` entra porque habla del timeout 504: el coseno no distingue un remedio cierto de uno inventado.

La etapa 2 arma el par `[CLS] pregunta [SEP] documento` y lo puntúa con `cross-encoder/ms-marco-MiniLM-L-6-v2`, el modelo de MS MARCO del temario. La atención cruza los tokens de la pregunta con los del pasaje. El orden de referencia:

| Puesto | Id | Desde el puesto |
| --- | --- | --- |
| 1 | `arreglo` | 3 |
| 2 | `sintoma` | 2 |
| 3 | `falso` | 4 |
| 4 | `pregunta` | 1 |
| 5 | `definicion` | 5 |

`arreglo` pasa al primero porque ese pasaje responde “cómo lo arreglo”. `pregunta` baja al cuarto: se parece, y no contesta. El número de esta etapa es un logit. Si sale negativo, igual puede ser el mejor de la lista; se lee el orden. `falso` puede seguir relativamente arriba: nombra el error correcto con un arreglo equivocado. El cross-encoder mejora el orden. No garantiza que el segundo puesto sea verdad.

Esta etapa es cara por candidato. Por eso solo ve los 5 que propuso la etapa 1. `05` mide qué pasa cuando ese puñado crece.

## 05 — Latencia del reordenado

`05_latencia.py` arma un pool con el bi-encoder sobre 200 pasajes de una línea y mide cuánto tarda el cross-encoder en reordenar K = 10, 50 y 150.

El reloj toma solo `predict`, después de un calentado con los 150. Antes de medir espera a que CUDA o MPS terminen, porque si no la GPU devuelve el control antes de acabar y el tiempo sale corto. La primera pasada del script, la del calentado, no figura en la tabla.

El SLA del asistente es 2.500 ms. HyDE reservaría unos 800 ms de LLM, que este script no llama. Quedan 1.700 ms para el reordenado. Una fila dice `entra: sí` cuando `rerank_ms` cabe en esos 1.700. Si dice `no`, ese K se pasa del SLA en cuanto también se paga el párrafo hipotético.

La corrida de referencia del material, con estos pasajes de una línea, dio 26 ms, 70 ms y 137 ms. Las tres entran. La tabla que imprime la máquina local es la que vale para esa máquina: el orden de magnitud se mantiene y el milisegundo cambia con el dispositivo.

Esos tiempos son de una línea por candidato. El corte de 50 a 100 candidatos del temario mira pasajes más largos, y cada par cuesta más. Con 150 líneas cortas todavía hay margen. Pasarle el índice entero al cross-encoder es lo que rompe los 2,5 s: el costo crece con K, y la etapa 1 existe para que K se quede en un puñado.
