import re
import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u
from loguru import logger as log
from pint.pint_matrix import CorrelationMatrix

class CorrelationMatrix(CorrelationMatrix):
    @staticmethod
    def load(values):
        """Helper function to rebuild a PINT CorrelationMatrix from the stored {"matrix": ..., "axis_labels": ...}."""

        # Return None if the input is empty or the matrix is not available
        if not values or len(values["matrix"]) == 0:
            return None  # not available (e.g., the fit failed, or MCMC)

        # Extract axis labels and build the label dictionary
        names = values["axis_labels"]
        labels = {name: (i, i + 1, u.dimensionless_unscaled) for i, name in enumerate(names)}

        return CorrelationMatrix(np.array(values["matrix"]), [labels, labels])  # symmetric: same labels on both axes

    @property
    def plain_text(self):
        return re.sub(r'\x1b\[[\d;]*m', '', self.prettyprint())

    def plot(self, ax=None, prec=3):
        # Get label
        labels = self.get_label_names(axis=0)

        # Remove offset from the list of labels if it exists
        if "Offset" in labels:
            labels.remove("Offset")

        if ax is None:
            _, ax = plt.subplots()
            
        matrix = self.get_label_matrix(labels).matrix
        n = len(labels)
        fontsize = max(4, min(10, 30 / n)) # shrink the text with the number of parameters so that the values do not overlap
        for i, j in zip(*np.tril_indices(n)):
            color = "k"
            facecolor = "white"
            weight = "light"
            if i != j:
                if abs(matrix[i, j]) < 0.5:
                    color = "k"
                    facecolor = "white"
                elif abs(matrix[i, j]) < 0.9:
                    color = "darkgreen"
                    facecolor = "white"
                    weight = "bold"
                elif abs(matrix[i, j]) < 0.99:
                    color = "goldenrod"
                    facecolor = "white"
                    weight = "bold"
                elif abs(matrix[i, j]) < 0.999:
                    color = "darkred"
                    facecolor = "white"
                    weight = "bold"
                else:
                    color = "white"
                    facecolor = "darkred"
                    weight = "bold"

            ax.text(
                j, i, 
                f"{matrix[i, j]:.{prec}f}", 
                ha="center", 
                va="center", 
                bbox=dict(facecolor=facecolor, edgecolor="none", pad=0.2 * fontsize),
                fontdict={
                    "weight": weight, 
                    "family": "monospace",
                    "color": color,
                    "size": fontsize
                }
            )

        # Grid lines between cells
        for k in range(n - 1):
            ax.axvline(k + 0.5, color="k", linestyle="--", alpha=0.25)
            ax.axhline(k + 0.5, color="k", linestyle="--", alpha=0.25)

        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, fontsize=min(10, fontsize + 1))
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels, fontsize=min(10, fontsize + 1), rotation=90)

        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(-0.5, n - 0.5)
        ax.invert_yaxis()

        return ax

class Fitter:
    """
    A shared base class for internal fitters implemented in the pipeline.
    """

    def verify_postfit_chi2r(self):
        """
        Verify the post-fit reduced chi-squared (CHI2R) value.
        Returns False and sets CHI2R to 0.0 if it is missing (None, e.g., an unfitted model from a parfile without CHI2R), NaN, or infinite.
        Returns True otherwise.
        """
        if self.model.CHI2R.value is None or not np.isfinite(self.model.CHI2R.value):
            self.model.CHI2R.value = 0.0 # set to 0.0 as a placeholder
            return False
        return True

    def get_correlation_matrix_values(self):
        """
        Shortcut to get the correlation matrix and its axis labels as a dictionary with keys 'matrix' and 'axis_labels'. 
        """

        # Check if the correlation matrix is available
        if not hasattr(self, "parameter_correlation_matrix") or self.parameter_correlation_matrix is None:
            if self.fitter_kind != "mcmc":
                log.warning("Correlation matrix is not available (e.g., not fitted). Returning dummy values.")

            # Return dummy values
            return {"matrix": [], "axis_labels": []}

        try:
            return {
                "matrix": self.parameter_correlation_matrix.matrix.tolist(),
                "axis_labels": self.parameter_correlation_matrix.get_label_names(axis=0)
            }
        except AttributeError:
            raise AttributeError("Correlation matrix is not available (e.g., not fitted).")