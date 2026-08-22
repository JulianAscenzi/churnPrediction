# Churn Prediction — Telco Customer Churn

Proyecto de Machine Learning end-to-end para predecir la fuga de clientes
(**churn**) de una empresa de telecomunicaciones, usando el dataset público
[**Telco Customer Churn**](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
de Kaggle.

El foco de este repo no es "el modelo más preciso posible", sino mostrar
**buenas prácticas de ingeniería** alrededor de un proyecto de ML: código
separado por responsabilidad, funciones testeadas, un pipeline
reproducible de entrenamiento/evaluación, y una API real para servir el
modelo — no solo un notebook con un `.fit()` y un `print(accuracy)`.

## Tabla de contenidos

1. [El problema de negocio: qué es churn y por qué importa](#el-problema-de-negocio-qué-es-churn-y-por-qué-importa)
2. [Estructura del proyecto](#estructura-del-proyecto)
3. [Instalación](#instalación)
4. [Descargar el dataset](#descargar-el-dataset)
5. [Cómo correr el proyecto paso a paso](#cómo-correr-el-proyecto-paso-a-paso)
6. [Qué significan las métricas obtenidas](#qué-significan-las-métricas-obtenidas)
7. [Decisiones de diseño](#decisiones-de-diseño)

---

## El problema de negocio: qué es churn y por qué importa

**Churn** (abandono / fuga de clientes) es la proporción de clientes que
dejan de usar un servicio en un período determinado. En este dataset, un
cliente "hace churn" cuando da de baja su servicio de telecomunicaciones
(internet, telefonía, streaming, etc.).

**Por qué importa predecirlo:**

- **Adquirir un cliente nuevo cuesta varias veces más que retener uno
  existente.** Si una empresa puede anticipar qué clientes tienen alto
  riesgo de irse, puede intervenir *antes* de que se vayan (descuentos,
  llamadas de retención, mejoras de plan) en vez de gastar ese
  presupuesto intentando reemplazarlos después.
- **No todos los clientes valen intervenir de la misma forma.** Un
  modelo que da una *probabilidad* de churn (no solo Sí/No) permite
  priorizar: contactar primero a los clientes de alto valor con alta
  probabilidad de irse, en vez de tratar a toda la base por igual.
- **Es una señal temprana de problemas de producto/precio.** Si el
  modelo identifica que el contrato "mes a mes" o los cargos mensuales
  altos empujan el churn, eso es información accionable para el negocio,
  más allá de la predicción en sí.

En este proyecto, el "cliente" es una fila del dataset Telco: cada fila
tiene datos demográficos (género, si es adulto mayor, si tiene pareja o
dependientes), datos de la cuenta (antigüedad, tipo de contrato, forma de
pago, cargos) y qué servicios contrató (teléfono, internet, seguridad
online, streaming, etc.).

## Estructura del proyecto

```
churn-prediction/
├── README.md
├── requirements.txt
├── pytest.ini              # config de pytest (ver nota en "Decisiones de diseño")
├── .gitignore
├── data/
│   ├── raw/                 # CSV original de Kaggle (no versionado, ver abajo)
│   └── processed/           # splits train/test ya preprocesados (los genera train.py)
├── notebooks/
│   └── 01_exploratory_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── data_processing.py   # carga, limpieza, encoding, escalado
│   ├── train.py              # entrena y guarda el modelo
│   ├── evaluate.py           # accuracy, precision, recall, F1, matriz de confusión
│   └── predict.py            # carga el modelo y predice sobre datos nuevos
├── models/                   # modelo entrenado (.joblib, no versionado)
├── api/
│   └── main.py                # API FastAPI (POST /predict)
└── tests/
    └── test_data_processing.py
```

## Instalación

Requiere Python 3.10+.

```bash
# 1. Clonar el repo y entrar a la carpeta
cd churn-prediction

# 2. Crear y activar un entorno virtual
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Instalar dependencias
pip install -r requirements.txt
```

## Descargar el dataset

Este repo **no incluye el dataset** (por eso `data/raw/` está vacío salvo
un `.gitkeep`): son datos de terceros con su propia licencia en Kaggle, y
no tiene sentido versionarlos dentro del repo de código. Elegí una de
estas dos formas de conseguirlo:

### Opción A — Descarga manual desde la web (más simple)

1. Entrá a <https://www.kaggle.com/datasets/blastchar/telco-customer-churn>
   (necesitás una cuenta gratuita de Kaggle).
2. Hacé clic en **Download** (botón arriba a la derecha).
3. Descomprimí el `.zip` descargado.
4. Copiá el archivo `WA_Fn-UseC_-Telco-Customer-Churn.csv` a la carpeta
   `data/raw/` del proyecto, **sin cambiarle el nombre** (los scripts
   apuntan a ese nombre por default).

### Opción B — Kaggle CLI (más cómoda si vas a repetir esto seguido)

1. Instalá el cliente: `pip install kaggle` (ya está en `requirements.txt`
   si preferís incluirlo de entrada).
2. Generá un token de API en tu cuenta de Kaggle: *Account → API → Create
   New Token*. Esto descarga un archivo `kaggle.json`.
3. Colocalo en `~/.kaggle/kaggle.json` (Linux/Mac) y dale permisos:
   `chmod 600 ~/.kaggle/kaggle.json`.
4. Descargá y descomprimí el dataset directo en `data/raw/`:

   ```bash
   kaggle datasets download -d blastchar/telco-customer-churn -p data/raw --unzip
   ```

Al terminar cualquiera de las dos opciones deberías tener:

```
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

## Cómo correr el proyecto paso a paso

Todos los comandos se corren desde la raíz del proyecto, con el entorno
virtual activado.

### 1. Explorar los datos (opcional pero recomendado)

```bash
jupyter lab notebooks/01_exploratory_analysis.ipynb
```

Corré todas las celdas para ver la distribución de variables, el
desbalance de `Churn` y las correlaciones (el notebook se entrega sin
outputs pre-cargados porque el dataset no viene incluido en el repo).

### 2. Entrenar el modelo

```bash
python -m src.train
```

Esto: carga `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`, limpia y
codifica los datos, separa train/test (80/20, estratificado por
`Churn`), entrena un `RandomForestClassifier`, imprime el reporte de
evaluación en consola, y guarda:

- `models/churn_model.joblib` — el modelo + preprocesamiento necesario para inferencia.
- `data/processed/train_set.joblib` y `data/processed/test_set.joblib` — splits ya procesados.

### 3. Evaluar el modelo (sin reentrenar)

```bash
python -m src.evaluate --plot
```

Carga el modelo y el test set ya guardados y muestra accuracy,
precision, recall, F1 y la matriz de confusión. `--plot` además guarda
`models/confusion_matrix.png`.

### 4. Predecir sobre un cliente nuevo (uso por script)

```bash
python -m src.predict
```

Corre un ejemplo de cliente hardcodeado en `src/predict.py`. Para usarlo
en tu propio código:

```python
from src.predict import predict_churn

resultado = predict_churn({
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 85.0, "TotalCharges": 425.0,
})
print(resultado)  # {'churn_prediction': 'Yes', 'churn_probability': 0.78}
```

### 5. Levantar la API

```bash
uvicorn api.main:app --reload
```

Con el servidor corriendo, probá el endpoint (necesita que ya exista
`models/churn_model.joblib`, es decir, haber corrido el paso 2 antes):

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 85.0, "TotalCharges": 425.0
  }'
```

Respuesta esperada:

```json
{"churn_prediction": "Yes", "churn_probability": 0.78}
```

También podés abrir <http://127.0.0.1:8000/docs> para la documentación
interactiva (Swagger UI) autogenerada por FastAPI, con un ejemplo de
request ya cargado y validación de inputs visible ahí mismo.

### 6. Correr los tests

```bash
pytest -v
```

Los tests de `tests/test_data_processing.py` usan DataFrames pequeños
armados a mano, **no** requieren el CSV real descargado.

## Qué significan las métricas obtenidas

`Churn` está desbalanceado: ~73% de los clientes NO se dan de baja y solo
~27% sí. Con ese desbalance, **accuracy sola no alcanza**: un modelo
inútil que prediga "No churn" para todos los clientes, sin mirar ni una
sola variable, ya obtiene ~73% de accuracy — y sin embargo no detecta ni
un solo cliente en riesgo real. Por eso `src/evaluate.py` reporta, además
de accuracy:

| Métrica | Qué mide | Qué significa en este negocio |
|---|---|---|
| **Accuracy** | % total de predicciones correctas (ambas clases juntas) | Métrica de referencia, pero engañosa sola por el desbalance de clases |
| **Precision** (clase Churn) | De los clientes que el modelo marcó como "se van a ir", ¿qué % realmente se fue? | Precision baja = se gastan recursos de retención (descuentos, llamadas) en clientes que de todas formas no se iban a ir |
| **Recall** (clase Churn) | De los clientes que realmente se fueron, ¿a qué % detectó el modelo? | Recall bajo = se pierden clientes que se podrían haber retenido si se los hubiera detectado a tiempo — el error más costoso en este negocio |
| **F1-score** | Media armónica entre precision y recall | Métrica única para balancear ambos tipos de error al comparar modelos |
| **Matriz de confusión** | Los 4 casos por separado: verdaderos/falsos positivos/negativos | Fuente de verdad de la que salen todas las métricas de arriba; permite ver el trade-off concreto entre "molestar a quien no se iba a ir" vs. "no detectar a quien sí se iba" |

En términos de negocio, un **falso negativo** (predecir "No churn" para
un cliente que en realidad se va) es generalmente el error más caro: es
un cliente que se pierde sin que nadie haya intentado retenerlo. Un
**falso positivo** (predecir "Churn" para alguien que no se iba a ir) es
más barato: en el peor caso, se le ofrece una promoción de retención a
alguien que no la necesitaba. Por eso, en este tipo de problema, suele
priorizarse **recall** sobre precision — y es también la razón de usar
`class_weight="balanced"` al entrenar (ver `src/train.py`).

## Decisiones de diseño

- **Funciones separadas en vez de un único `sklearn.Pipeline`** en
  `data_processing.py`: cada paso (cargar, limpiar, codificar, escalar)
  se puede testear y explicar de forma aislada. El "pegamento" entre
  training e inferencia se logra persistiendo, junto con el modelo, todo
  lo que hace falta para repetir el mismo preprocesamiento
  (`scaler`, `feature_columns`, `numeric_columns`) en un único artifact
  (`models/churn_model.joblib`), que cargan tanto `src/predict.py` como
  `api/main.py`.
- **`class_weight="balanced"`** en el `RandomForestClassifier` baseline,
  por el desbalance de clases explicado arriba.
- **`train_test_split(..., stratify=y)`**: sin estratificar, un split al
  azar podría dejar proporciones de churn distintas en train y test,
  sesgando tanto el entrenamiento como la evaluación.
- **`joblib` en vez de `pickle` "pelado"** para persistir el modelo: es
  lo recomendado por scikit-learn para objetos con arrays de numpy
  grandes (más eficiente), y sigue siendo compatible con `pickle.load`.
- **Pydantic con `Literal`** en `api/main.py` para los campos
  categóricos: valida no solo el tipo (`str`) sino que el valor sea
  exactamente uno de los que el modelo conoce, rechazando con un 422
  claro cualquier valor no reconocido (typos, mayúsculas distintas,
  etc.) en vez de dejar que se cuele silenciosamente.
- **`pytest.ini` con `pythonpath = .`**: no estaba en el árbol de
  carpetas original pedido, pero es necesario para que `pytest` (corrido
  desde cualquier IDE o terminal) pueda resolver `from src... import`
  sin depender de cómo se invoque el comando.
- **Ningún dato ni modelo se versiona en git** (`data/raw/`,
  `data/processed/`, `models/` quedan vacíos salvo un `.gitkeep`): son
  artefactos generados, no código fuente. Se regeneran corriendo el
  pipeline descripto arriba.
