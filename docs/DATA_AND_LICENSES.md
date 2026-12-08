# Data Provenance & Third-Party Licenses

This repository contains **only original software code, sanitized configuration templates, synthetic unit-test fixtures, and aggregate benchmark figures**. No raw medical imaging data, third-party copyrighted documents, or model weights are redistributed here.

## External Datasets & Standards (Acquire Directly From Upstream)

1. **CathAction Fluoroscopy Dataset**: Phantom and animal interventional X-ray sequences acquired directly from the official Hugging Face release. Subject to upstream dataset terms; does not represent human clinical patient cohorts.
2. **DICOM Standards (NEMA)**: `PS3.3`, `PS3.16`, and `PS3.17` are copyrighted by the National Electrical Manufacturers Association (NEMA) and publicly accessible via `https://dicom.nema.org/`. They are **not** Creative Commons or open-source licensed and are **not** bundled here.
3. **CIRSE / SIR Guidelines & Reviews (Europe PMC Open Access)**: Retrieved programmatically via the official Europe PMC `fullTextXML` REST API (`OPEN_ACCESS:Y AND HAS_FT:Y`) under explicit `CC BY 4.0` (6 articles) and `CC BY-NC 4.0` (1 review) licenses; raw texts are not redistributed here.
4. **Pretrained Weights**: `Qwen3.5-4B`, `Qwen3-Embedding-0.6B`, and `Qwen3-Reranker-0.6B` must be downloaded from their official upstream repositories under their respective model licenses and verified via `configs/model_registry.example.json`.

## Software License

All original source code in this repository is licensed under the **Apache License 2.0** (`LICENSE`).
