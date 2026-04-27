# Bayesian Component Degradation Model

Bayesian ML model predicting component degradation over time. Built with NumPyro (JAX-based MCMC).

## Files

- `Assessment_Part_B.ipynb` — full analysis, model dev, training
- `deployable.ipynb` — minimal inference notebook, loads trained samples + predicts
- `enhanced_model_samples.pkl` — pickled posterior samples from MCMC
- `predictions.csv` — output predictions
- `bml-component-data.csv` — feature data (**not included**, required at runtime)

## Model

Degradation form:

```
Y(t) = u_i * exp(-(v_i + w·x_i) * t / 100)
```

- `u_i`, `v_i` — component-level latent params
- `w` — global feature weights
- `x_i` — features [X1..X5] per component

## Setup

```bash
python -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```python
from deployable import model, predict
import jax.numpy as jnp

m = model('enhanced_model_samples.pkl', data_path='bml-component-data.csv')

# single day
mean, std = predict(index=55, day=30, model_obj=m)

# multiple days
days = jnp.array([5.0, 10.0, 15.0, 20.0])
mean, std = predict(index=45, day=days, model_obj=m)
```

Returns posterior mean + std of predicted degradation.

## Requirements

Python 3.10+. See `requirements.txt`.

## Notes

- `enhanced_model_samples.pkl` ~10MB — under GitHub 100MB cap, commits fine. For larger, use Git LFS.
- `bml-component-data.csv` not committed (data privacy). Place in repo root before running.
