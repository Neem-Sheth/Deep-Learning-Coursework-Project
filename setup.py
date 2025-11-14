from setuptools import setup, find_packages

setup(
    name="music-source-separation",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Advanced Music Source Separation using Hybrid BandSplit Transformers",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/music-source-separation",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Multimedia :: Sound/Audio :: Analysis",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.12.0",
        "torchaudio>=0.12.0",
        "numpy>=1.21.0",
        "librosa>=0.9.0",
        "soundfile>=0.10.0",
        "pyyaml>=6.0",
        "tqdm>=4.64.0",
        "tensorboard>=2.8.0",
        "matplotlib>=3.5.0",
        "scipy>=1.7.0",
        "musdb>=0.4.0",
        "stempeg>=0.2.3",
        "einops>=0.6.0",
        "wandb>=0.13.0",
        "omegaconf>=2.2.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.950",
        ]
    },
    entry_points={
        "console_scripts": [
            "mss-train=scripts.train:main",
            "mss-infer=scripts.inference:main",
            "mss-eval=scripts.evaluate:main",
        ],
    },
)