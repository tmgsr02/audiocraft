"""Setup for the moshi_pretrain package."""

from setuptools import setup, find_packages

setup(
    name="moshi_pretrain",
    version="0.1.0",
    description=(
        "Pre-training pipeline for the Moshi speech-text foundation model "
        "(Kyutai Labs, arXiv:2410.00037)"
    ),
    author="Reimplementation",
    license="MIT",
    packages=find_packages(exclude=["tests*", "scripts*"]),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.1.0",
        "torchaudio>=2.1.0",
        "numpy>=1.24.0",
    ],
    extras_require={
        "wavlm": [
            "transformers>=4.35.0",
        ],
        "tokenizer": [
            "sentencepiece>=0.1.99",
        ],
        "dev": [
            "pytest>=7.0",
            "pytest-cov",
        ],
        "all": [
            "transformers>=4.35.0",
            "sentencepiece>=0.1.99",
            "pytest>=7.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "moshi-train-mimi=scripts.train_mimi_codec:main",
            "moshi-pretrain-stage1=scripts.pretrain_stage1_text:main",
            "moshi-pretrain-stage2=scripts.pretrain_stage2_audio:main",
            "moshi-pretrain-stage3=scripts.pretrain_stage3_dual_stream:main",
            "moshi-tokenise-audio=scripts.tokenise_audio:main",
        ],
    },
)
