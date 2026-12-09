# Clase 3 — Recuperación híbrida y filtrado

Cinco scripts en `pruebas/`. No hay servidor ni API key. El modelo denso corre en local y Qdrant usa una colección en memoria (`:memory:`).

La búsqueda por significado junta textos parecidos y pierde un código escrito tal cual. BM25 recupera ese código y se pierde la paráfrasis. RRF junta los dos rankings por puesto. El filtro decide si los K documentos que llegan al modelo son de la categoría pedida.

`01`, `02` y `03` comparten el mismo corpus de seis documentos, así que las tres salidas se leen una al lado de la otra. `05` agrega dos documentos y mide las tres vías. `04` usa otro corpus, con categoría.

## Instalación

Hace falta Python 3.10 o más nuevo. Desde `clase3/pruebas`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

En Windows, el entorno se activa con `.venv\Scripts\activate`.

Qué instala cada paquete:

| Paquete | Para qué |
| --- | --- |
| `sentence-transformers` | El modelo denso `paraphrase-multilingual-MiniLM-L12-v2`. |
| `rank-bm25` | Okapi BM25 en `02`, `03` y `05`. |
| `qdrant-client` | La colección en memoria y el filtro de payload de `04_filtrado.py`. |
| `numpy` | Cosenos y el orden de cada ranking. |
| `pandas` | La tabla de `05_benchmark.py`. |

La primera corrida de `01`, `03`, `04` o `05` necesita internet: baja el modelo multilingüe. Después queda en la caché de Hugging Face (`~/.cache/huggingface`). `02_bm25.py` no baja ningún modelo.

## Cómo correr las pruebas

Con el entorno activado y el directorio de trabajo en `clase3/pruebas`:

```bash
python 01_punto_ciego.py
python 02_bm25.py
python 03_hibrido_rrf.py
python 04_filtrado.py
python 05_benchmark.py
```

El orden no importa. La primera vez que aparece el modelo, esa corrida tarda más.

## Cómo leer un número

Cada script imprime una escala distinta. Comparar un coseno con un score de BM25 no dice nada: viven en escalas distintas, y por eso RRF ni los suma.

| Número | Dónde | Qué es |
| --- | --- | --- |
| Coseno, de 0 a 1 | `01`, la columna densa de `03` y `05` | Los embeddings van normalizados. El producto punto es el coseno. Más alto, más cerca en significado. |
| BM25, sin techo | `02`, `03`, `05` | Suma el peso de las palabras compartidas. Un 12 y un 0,8 no se leen como un coseno. |
| RRF, cerca de 0,03 | `03` y el híbrido de `05` | `1 / (60 + puesto)` en cada lista, sumados. El puesto 1 aporta `1/61 ≈ 0,0164`. El valor ordena; no es una similitud. |
| MRR@10 y NDCG@10 | `05` | Promedio, entre consultas, de qué tan arriba quedó el único documento relevante. |

## 01 — Punto ciego del embedding

`01_punto_ciego.py` rankea las seis frases solo por coseno. Hay dos consultas.

**Consulta `buscar ERR_CONN_504`.** El modelo no guarda el código como un identificador. `ERR_CONN_504` y `ERR_AUTH_401` son, para él, dos fallos críticos con la misma forma de frase, así que `conn` y `auth` quedan pegados. El documento que nombra el código exacto puede salir tercero. Un coseno alto de `auth` significa “se parece a un error”, no “encontré ese código”. `plazo` y `biblio` cierran la lista: hablan de entregas y de la biblioteca.

**Consulta `se cortó la conexión con el servidor`.** Acá la vía densa hace lo suyo. `para` (“Se cayó el enlace…”) sube aunque no comparte el verbo ni el código: es la misma caída dicha de otra manera. `conn` también queda arriba, porque describe ese corte. `auth` baja respecto de la consulta anterior: sigue siendo un fallo, pero de credenciales.

El resultado de la prueba es ese contraste. La misma lista, con la misma métrica, acierta la paráfrasis y confunde el identificador.

## 02 — BM25

`02_bm25.py` rankea las mismas dos consultas contando palabras. Al arrancar imprime `k1 = 1.5` y `b = 0.75`: son los valores de la librería. `k1` frena lo que suma repetir un término. `b` baja el score de un documento más largo que la media del corpus.

El tokenizador parte por palabras y deja el código entero: `ERR_CONN_504` pasa a `err_conn_504`. No se parte en `err`, `conn` y `504`.

**Consulta `buscar ERR_CONN_504`.** Solo `conn` contiene ese token. El resto queda en 0, porque “buscar” no aparece en ningún documento. El orden entre los ceros no importa. El resultado es `conn` primero, con score positivo: BM25 encuentra el código que el embedding confundió con `auth`.

**Consulta `se cortó la conexión con el servidor`.** El score lo mueven las palabras raras compartidas. `conn` tiene “cortó” y “conexión”, y queda primero. `para`, que es la frase que mejor cuenta la caída, dice “cayó” y “enlace”: comparte poco más que “servidor”, y queda detrás. “el”, “la” y “se” pesan poco.

Leído junto con `01`: cada vía acierta la consulta en la que la otra falla.

## 03 — Híbrido con RRF

`03_hibrido_rrf.py` arma las dos listas y las fusiona. Para cada consulta imprime el top 3 de BM25, el top 3 denso y el top 3 de RRF con `k = 60`.

El score fusionado de un documento es la suma de `1 / (60 + puesto)` en cada lista. Un primero en las dos aporta `1/61 + 1/61 ≈ 0,0328`. Un tercero en las dos aporta `1/63 + 1/63 ≈ 0,0317` y le gana a un primero en una sola lista que quedó en el puesto 500 de la otra (`1/61 + 1/560 ≈ 0,018`). Consistente en los dos motores pesa más que un primer puesto aislado. Con seis documentos las diferencias se ven chicas; el orden de la línea `RRF k=60` es lo que se lee.

**Consulta `Resolver ERR_504`.** BM25 pone `codigo` primero: el token es `err_504`. `conn` tiene `err_conn_504`, que es otro token, y no se lleva ese punto. El denso acerca varios textos de gateway (`codigo`, `conn`, `auth`). RRF sostiene a `codigo` arriba porque arranca primero en BM25 y sigue siendo pertinente en el denso.

**Consulta `se cortó la conexión con el servidor`.** BM25 sube `conn`. El denso sube `para`. RRF deja a los dos en el tope: la frase que comparte las palabras y la paráfrasis que no las comparte. Una sola vía se habría quedado con una de las dos.

## 04 — Pre-filtro y post-filtro

`04_filtrado.py` indexa 12 documentos en Qdrant: 8 de Infraestructura, todos sobre una caída de red, y 4 de Finanzas. La consulta es `se cortó la conexión del gateway`. Se piden K = 3 documentos de Finanzas. Qdrant en memoria busca exacto; el filtro de payload igual se aplica.

La salida tiene tres bloques.

**Top 10 global.** Los vecinos de una caída de red son de Infraestructura. De Finanzas, el único que menciona la caída es `f1` (“Finanzas anota la caída de conexión del gateway…”). `f2`, `f3` y `f4` hablan de asientos, cierre y presupuesto, y quedan fuera de esos 10. El coseno de este bloque es el de la colección entera: los de infraestructura salen más altos.

**Post-filtro.** De esos 10 se descartan los que no son de Finanzas. Queda 1 documento, `f1`. Se pidieron 3 y llega 1. El contexto que vería el modelo queda flaco, porque el filtro corrió después de haber gastado los cupos en la categoría vecina.

**Pre-filtro.** La búsqueda entra solo a `categoria = Finanzas` y devuelve 3 documentos, todos de Finanzas. `f1` va primero. `f2`, `f3` y `f4` completan el cupo con un coseno más bajo: son lo mejor que hay dentro de la categoría, no los vecinos globales. El score más bajo es el dato correcto. El resultado de la prueba es la cuenta: 1 después de filtrar, 3 filtrando antes.

## 05 — MRR@10 y NDCG@10

`05_benchmark.py` corre seis consultas sobre ocho documentos. Cada consulta tiene un solo relevante. Imprime el puesto de ese documento en denso, BM25 e híbrido, y cierra con el promedio de las dos métricas.

El corpus cabe en menos de 10, así que el corte `@10` no deja a nadie afuera. El puesto que se imprime es el de la lista entera. “Fuera del ranking” no aparece con estos datos.

Qué se espera en cada consulta:

| Consulta | Relevante | Qué tiene que pasar |
| --- | --- | --- |
| `ERR_CONN_504` | `conn` | BM25 e híbrido en el puesto 1. El denso lo mezcla con otros fallos y lo baja. |
| `Resolver ERR_504` | `codigo` | BM25 lo toma por el token `err_504`. El denso lo acerca a otros textos de gateway. |
| `token vencido ERR_AUTH_401` | `auth` | Las dos vías pueden acertar: el código es de BM25 y “token vencido” es del denso. |
| `se cortó la conexión con el servidor` | `para` | El denso la sube. BM25 prefiere `conn`, que sí dice “cortó la conexión”. |
| `¿cuántos días de retraso se aceptan en una entrega?` | `plazo` | El denso une “retraso” y “entrega” con “fecha límite” y “3 días”. BM25 se queda en las palabras sueltas: “días” también está en `biblio`. |
| `¿dónde se registra la amortización de un pasivo?` | `amort` | Las dos pueden acertar, porque “amortización” y “pasivo” están escritos en ese documento. |

**MRR@10** es el recíproco del puesto del acierto, promediado entre las seis. Puesto 1 vale 1. Puesto 2 vale 0,5. Puesto 3 vale 0,333. Puesto 4 vale 0,25.

**NDCG@10**, con un solo relevante, es `1 / log2(puesto + 1)`. Puesto 1 vale 1. Puesto 2 vale `1 / log2(3) ≈ 0,631`. Puesto 3 vale 0,5. Puesto 4 vale `1 / log2(5) ≈ 0,431`. Bajar un puesto descuenta menos que en el MRR, y el descuento se aplana.

Las dos filas de una consulta se pueden rehacer a mano. Si el denso dejó el relevante en el puesto 3, esa consulta aporta 0,333 al MRR y 0,5 al NDCG. La tabla es la media de esos seis aportes, redondeada a tres decimales.

En una consulta suelta el híbrido puede empatar con la vía que ya había acertado, o quedar un puesto detrás de ella: RRF premia a quien anda bien en las dos listas. En el promedio el híbrido queda por encima de la vía floja y, con estas seis, por encima de las dos. El denso se cae en las tres consultas con código. BM25 se cae en las paráfrasis. El híbrido cubre los dos grupos, y por eso sus dos promedios son los altos de la tabla.
