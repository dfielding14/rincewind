"""Fit the cloud wind to three published hydrogen measurements for J1416+1223."""

import numpy as np
from .chains import run_replicates
from .fit import Likelihood, default_bounds
from .steady import Wind, load_hosts


def main():
    host = load_hosts()["J1416+1223"]
    wind = Wind(host, law="fb22-low")
    likelihood = Likelihood(host, wind.predict)
    result = run_replicates(likelihood, default_bounds(host), seed=442, components=16)
    print("Measured peak, half-width [km/s], log10 column [cm^-2]")
    print(likelihood.value)
    print("16th, 50th, 84th percentiles of log10 hot and cool loading, log10 cloud mass, width")
    print(np.percentile(result["chain"], [16, 50, 84], axis=(0, 1)))
    print("Rank R-hat", result["rhat"])
    print("Bulk and tail ESS", result["ess_bulk"], result["ess_tail"])

    # A draw is a physically allowed state. Marginal medians might not be.
    draws = result["chain"].reshape(-1, 4)[::32]
    predicted = wind.predict(draws)
    print("Median predicted peak, half-width and log10 column")
    print(np.median(predicted[:, :3], axis=0))
    print("Median probability of intersecting a cloud")
    print(np.median(-np.expm1(-predicted[:, 3])))


if __name__ == "__main__":
    main()
