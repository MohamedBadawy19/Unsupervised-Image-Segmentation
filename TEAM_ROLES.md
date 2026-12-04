# Team work allocation

Each contributor should edit only their assigned module in `core/`. Keep the
function names, parameters, and return type compatible with their docstrings;
the GUI already routes each operation to the correct function.

| Member | Responsibility | File to implement |
| --- | --- | --- |
| Member 1 | GUI, image loading, integration, and final testing | `gui/` and `main.py` |
| Member 2 | Optimal thresholding, Otsu thresholding, spectral thresholding; test on grayscale images | `core/thresholding.py` |
| Member 3 | Local thresholding, k-means, mean shift; test on grayscale and color images | `core/local_clustering.py` |
| Member 4 | Region growing and agglomerative segmentation; test on the provided images and compare/analyse results | `core/region_based.py` |

## Shared integration contract

- Input images are `numpy` uint8 arrays: grayscale `(H, W)` or RGB `(H, W, 3)`.
- Return a displayable `numpy` array (normally `uint8`) with the output image or mask.
- Do not rename functions or change their parameters without coordinating with Member 1.
- Work on a branch and open a pull request; Member 1 can run `python main.py` to integrate and test.

