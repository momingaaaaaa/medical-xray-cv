"""Explainable chest X-ray pneumonia screening.

The package is split so that training, serving and explainability share one
single source of truth for preprocessing:

    config      runtime settings (env / .env)
    errors      typed exceptions mapped to HTTP status codes
    preprocess  image decoding + tensor transform (train == serve)
    data        manifest-backed dataset
    metrics     threshold selection and binary metrics
    explain     Grad-CAM rendering + deletion test
    model       ModelBundle: checkpoint loading, prediction, explanation
    train       reproducible training CLI
    evaluate    reproducible evaluation CLI
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
