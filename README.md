# Traductor-de-lengua-de-senas

MVP local para reconocer senas a partir de landmarks de mano. PowerShell se usa solo como launcher/orquestador y Python contiene el nucleo de vision por computadora y machine learning.

## Alcance

- ASL Alphabet se usa como prototipo tecnico inicial con un dataset de Kaggle.
- Otros datasets quedan registrados para preparar integraciones futuras.
- LSEC queda separada como fase de adaptacion futura con un dataset propio.
- Este proyecto no traduce Lengua de Senas Ecuatoriana si solo fue entrenado con ASL.
- El modelo actual es estatico: clasifica una mano por frame usando landmarks de MediaPipe.

## Datasets registrados

| nombre interno | lengua | tipo | estado | entrenamiento recomendado |
| --- | --- | --- | --- | --- |
| `asl_alphabet` | American Sign Language (ASL) | `image_static` | `supported` | `static` |
| `sign_language_mnist` | American Sign Language (ASL) | `image_static` | `experimental` | `static` |
| `lsa64` | Lengua de Senas Argentina (LSA) | `video_dynamic` | `experimental` | `dynamic` |
| `wlasl` | American Sign Language (ASL) | `video_dynamic` | `experimental` | `dynamic` |
| `lsec_custom` | Lengua de Senas Ecuatoriana (LSEC) | `image_static` | `future` | `static` |

Aliases de compatibilidad:

- `asl` apunta a `asl_alphabet`.
- `lsec` apunta a `lsec_custom`.

ASL, LSA y LSEC no son equivalentes. WLASL es un dataset de ASL en video; LSA64 corresponde a Lengua de Senas Argentina; ninguno de estos datasets reemplaza datos reales de LSEC.

## Estructura

```text
sign-translator/
  launcher.ps1
  requirements.txt
  README.md
  app/
  scripts/
  datasets/
    asl/
      raw/
      processed/
    sign_language_mnist/
      raw/
      processed/
    lsa64/
      raw/
      processed/
    wlasl/
      raw/
      processed/
    lsec/
      raw/
      collected/
      processed/
  models/
  reports/
```

## Requisitos

- Windows con PowerShell.
- Python 3.10, 3.11 o 3.12 disponible con el launcher `py`.
- Camara local para `start` y `collect`.
- Cuenta de Kaggle si vas a usar `download-asl`.

MediaPipe puede no instalarse correctamente en Python 3.13. El launcher intenta crear el entorno virtual con Python 3.12, 3.11 o 3.10.

## Instalacion en Windows

Desde la carpeta del proyecto:

```powershell
.\launcher.ps1 setup
```

Si PowerShell bloquea scripts por `ExecutionPolicy`, habilita scripts locales para tu usuario una sola vez:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned -Force
```

Despues de eso puedes ejecutar normalmente:

```powershell
.\launcher.ps1 help
```

Alternativa temporal para una sola llamada:

```powershell
powershell -ExecutionPolicy Bypass -File .\launcher.ps1 setup
```

O solo para la sesion actual:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\launcher.ps1 setup
```

## Configurar Kaggle API

1. Entra a Kaggle.
2. Ve a `Account`.
3. En `API`, crea un API Token.
4. Kaggle entrega un token con formato `KGAT_...`.

Opcion recomendada para la sesion actual de PowerShell:

```powershell
$env:KAGGLE_API_TOKEN="KGAT_TU_TOKEN"
```

Opcion persistente por archivo:

```text
%USERPROFILE%\.kaggle\access_token
```

El archivo `access_token` debe contener solo el token `KGAT_...`, sin comillas.

Compatibilidad antigua:

Si ya tienes un archivo legacy, el proyecto todavia acepta:

```text
%USERPROFILE%\.kaggle\kaggle.json
```

El orden de deteccion es:

1. `KAGGLE_API_TOKEN`
2. `%USERPROFILE%\.kaggle\access_token`
3. `%USERPROFILE%\.kaggle\kaggle.json`

## Comandos

```powershell
.\launcher.ps1 help
.\launcher.ps1 setup
.\launcher.ps1 smoke-test
.\launcher.ps1 list-datasets
.\launcher.ps1 dataset-info --dataset asl_alphabet
.\launcher.ps1 download --dataset asl_alphabet
.\launcher.ps1 download-asl
.\launcher.ps1 preprocess --dataset asl_alphabet
.\launcher.ps1 train --dataset asl_alphabet --mode static
.\launcher.ps1 evaluate --dataset asl_alphabet
.\launcher.ps1 start --dataset asl_alphabet
.\launcher.ps1 collect --dataset lsec --label hola
.\launcher.ps1 start --dataset lsec
```

## Flujo recomendado ASL

1. Instala dependencias:

```powershell
.\launcher.ps1 setup
```

2. Verifica entorno:

```powershell
.\launcher.ps1 smoke-test
```

3. Descarga ASL:

```powershell
.\launcher.ps1 download --dataset asl_alphabet
```

4. Convierte imagenes y videos a landmarks:

```powershell
.\launcher.ps1 preprocess --dataset asl_alphabet
```

5. Entrena el modelo estatico:

```powershell
.\launcher.ps1 train --dataset asl_alphabet --mode static
```

6. Evalua:

```powershell
.\launcher.ps1 evaluate --dataset asl_alphabet
```

7. Ejecuta prediccion en vivo:

```powershell
.\launcher.ps1 start --dataset asl_alphabet
```

## Flujo futuro LSEC

Recolecta muestras propias por etiqueta:

```powershell
.\launcher.ps1 collect --dataset lsec --label hola
```

Luego:

```powershell
.\launcher.ps1 preprocess --dataset lsec
.\launcher.ps1 train --dataset lsec --mode static
.\launcher.ps1 start --dataset lsec
```

LSEC requiere datos propios suficientes y bien etiquetados. Las referencias del diccionario Gabriel Roman pueden orientar el etiquetado, pero no sustituyen un dataset entrenable.

## Salidas

- Landmarks procesados: `datasets/<dataset>/processed/`.
- Modelos entrenados: `models/<dataset>/static/`.
- Reportes de entrenamiento/evaluacion: `reports/`.

## Problemas comunes

- `No se encontro Python 3.10, 3.11 o 3.12`: instala una version compatible y verifica `py -0p`.
- `No se encontro el paquete 'kaggle'`: ejecuta `.\launcher.ps1 setup`.
- `No se pudo autenticar con Kaggle`: configura `KAGGLE_API_TOKEN` o `%USERPROFILE%\.kaggle\access_token`. `kaggle.json` se mantiene solo como compatibilidad antigua.
- `No existe el dataset ASL`: ejecuta `.\launcher.ps1 download --dataset asl_alphabet`.
- `Dataset no tiene downloader implementado`: el registro existe, pero falta implementar descarga/parser para ese dataset.
- `dataset de video`: `lsa64` y `wlasl` requieren pipeline dinamico; no se entrenan todavia con el modelo estatico actual.
- `El dataset procesado esta vacio`: no se detectaron manos o no hay archivos validos en `datasets/<dataset>/raw` o `datasets/<dataset>/collected`.
- `No existe un modelo entrenado`: ejecuta `.\launcher.ps1 train --dataset <asl|lsec> --mode static`.
- `No se pudo abrir la camara`: verifica permisos de Windows, conexion de camara y que otra aplicacion no la este usando.
- La prediccion no agrega texto: la clase debe repetirse varios frames y superar el umbral de confianza.
