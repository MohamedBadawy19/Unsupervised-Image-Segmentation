# Unsupervised Image Segmentation

A desktop application for exploring classical image thresholding and unsupervised image-segmentation techniques. Developed as a Computer Vision course project, the application provides an interactive PySide6 interface for loading images, selecting an operation, tuning its parameters, and viewing the resulting output.

> The core algorithms are designed to be implemented from scratch. OpenCV is used only for image I/O and colour conversion, not as an implementation shortcut for the required thresholding or segmentation methods.

## Features

### Thresholding

- Iterative optimal thresholding
- Otsu thresholding
- Spectral (multi-level) thresholding
- Local thresholding

### Unsupervised segmentation

- K-means clustering
- Region growing
- Agglomerative clustering
- Mean-shift segmentation

## Interface

The application includes a dark-themed workspace with four selectable image panels. Load an image into any panel, select an operation from the sidebar, configure its parameters, choose the destination panel, and run it. Input and output histograms are displayed beneath the workspace using the project's from-scratch histogram function.

## Project structure

```text
.
├── core/                     # From-scratch algorithm implementations
│   ├── thresholding.py        # Optimal, Otsu, and spectral thresholding
│   ├── local_clustering.py    # Local thresholding, K-means, and mean shift
│   └── region_based.py        # Region growing and agglomerative clustering
├── gui/                      # PySide6 interface and operation dispatch
├── main.py                   # Application entry point
├── requirements.txt          # Python dependencies
└── TEAM_ROLES.md             # Contributor responsibilities and contracts
```

## Getting started

### Prerequisites

- Python 3.10 or newer
- `pip`

### Installation

```bash
git clone https://github.com/MohamedBadawy19/Unsupervised-Image-Segmentation.git
cd Unsupervised-Image-Segmentation
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies and launch the application:

```bash
pip install -r requirements.txt
python main.py
```

## Implementing an algorithm

Algorithm functions are intentionally provided as empty contracts in `core/`. Implement the assigned functions without changing their names or parameter lists; the GUI dispatcher already calls them.

- Input images are `numpy` `uint8` arrays in grayscale `(H, W)` or RGB `(H, W, 3)` format.
- Return a displayable `numpy` array, generally `uint8`.
- Keep algorithm logic inside `core/`; GUI files should contain presentation and dispatch logic only.

The ownership and exact function allocation are listed in [TEAM_ROLES.md](TEAM_ROLES.md).

## Contributing

1. Create a branch from `main`.
2. Implement or improve only the file(s) assigned to your role.
3. Test your implementation with grayscale and/or colour images as applicable.
4. Open a pull request with a concise explanation of the approach and results.

## License

This repository is intended for educational use. Add a formal license before reusing or distributing it outside the course context.

