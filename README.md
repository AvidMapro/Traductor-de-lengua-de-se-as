# Traductor de lengua de señas

MVP local en Python para reconocer señas estáticas a partir de landmarks de una mano. El prototipo inicial utiliza el alfabeto de American Sign Language (ASL); la adaptación a Lengua de Señas Ecuatoriana (LSEC) requiere un dataset propio y continúa como trabajo futuro.

## Alcance real

- Detecta manos y extrae landmarks con MediaPipe y OpenCV.
- Convierte las muestras en datos tabulares para entrenamiento.
- Entrena y evalúa un clasificador con scikit-learn.
- Realiza predicción local desde cámara y construye texto a partir de señas estáticas.
- Descarga el dataset ASL Alphabet mediante Kaggle.

El proyecto no traduce conversaciones ni señas dinámicas. ASL, LSA y LSEC son lenguas diferentes; un modelo entrenado con ASL no constituye un traductor de LSEC.

## Arquitectura

```text
Kaggle o captura local
        |
        v
imágenes -> detección de mano -> landmarks normalizados
        |
        v
dataset procesado -> entrenamiento -> evaluación
        |
        v
modelo local -> cámara -> predicción -> texto
```

La aplicación está separada en módulos para cámara, detección, extracción de características, predicción y construcción de texto. Los scripts cubren descarga, preprocesamiento, entrenamiento y evaluación.

## Tecnologías

- Python
- OpenCV
- MediaPipe
- NumPy y Pandas
- scikit-learn y joblib
- Kaggle API
- PowerShell como launcher en Windows

## Flujo principal

```text
download -> preprocess -> train -> evaluate -> start
```

```powershell
.\launcher.ps1 setup
.\launcher.ps1 smoke-test
.\launcher.ps1 download --dataset asl_alphabet
.\launcher.ps1 preprocess --dataset asl_alphabet
.\launcher.ps1 train --dataset asl_alphabet --mode static
.\launcher.ps1 evaluate --dataset asl_alphabet
.\launcher.ps1 start --dataset asl_alphabet
```

Los artefactos generados se guardan en `datasets/`, `models/` y `reports/`; estas carpetas no se versionan para evitar publicar datasets y modelos pesados.

## Datasets registrados

| Dataset | Lengua | Tipo | Estado |
| --- | --- | --- | --- |
| `asl_alphabet` | ASL | Imágenes estáticas | Compatible con el MVP |
| `sign_language_mnist` | ASL | Imágenes estáticas | Experimental; falta parser específico |
| `lsa64` | LSA | Video dinámico | Experimental; requiere pipeline temporal |
| `wlasl` | ASL | Video dinámico | Experimental; requiere pipeline temporal |
| `lsec_custom` | LSEC | Captura propia estática | Fase futura |

## Requisitos

- Windows con PowerShell para utilizar el launcher.
- Python 3.10, 3.11 o 3.12.
- Cámara local para `start` y `collect`.
- Cuenta y token de Kaggle para descargar ASL Alphabet.

MediaPipe puede no estar disponible para Python 3.13. El launcher intenta crear el entorno con una versión compatible.

## Configuración de Kaggle

Configura el token en la sesión sin guardarlo en el repositorio:

```powershell
$env:KAGGLE_API_TOKEN="TU_TOKEN_DE_KAGGLE"
```

También se admite `%USERPROFILE%\.kaggle\access_token`. El archivo heredado `kaggle.json` se mantiene como compatibilidad, pero nunca debe versionarse.

## Adaptación futura a LSEC

El registro `lsec_custom` permite capturar muestras locales por etiqueta:

```powershell
.\launcher.ps1 collect --dataset lsec --label hola
.\launcher.ps1 preprocess --dataset lsec
.\launcher.ps1 train --dataset lsec --mode static
.\launcher.ps1 evaluate --dataset lsec
.\launcher.ps1 start --dataset lsec
```

La calidad dependerá de un conjunto propio suficiente, representativo y correctamente etiquetado.

## Resultados y limitaciones

El repositorio no incluye modelos entrenados ni reportes de métricas, por lo que no se publica una cifra de exactitud. Las principales limitaciones actuales son:

- reconocimiento de una mano y señas estáticas;
- sensibilidad a iluminación, encuadre y oclusiones;
- ausencia de modelado temporal para palabras o gestos dinámicos;
- LSEC pendiente de recolección y validación con datos propios.

## Estructura

```text
app/          Detección, características, predicción y cámara
scripts/      Descarga, preprocesamiento, entrenamiento y evaluación
launcher.ps1  Orquestación en Windows
requirements.txt
```
