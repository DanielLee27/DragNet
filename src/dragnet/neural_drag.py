"""Level 2: learn a correction to the atmospheric density INSIDE the integrator.

The idea (a "universal differential equation")
----------------------------------------------
Keep the physics we trust and put a neural network only where the physics is
uncertain. Here the uncertain part is the air density:

    rho(r, t) = rho_model(altitude) * exp( f_NN(space weather, altitude) )

rho_model is a simple textbook density profile. f_NN is a small network. With
f_NN = 0 the factor exp(0) = 1 and we have the plain model back; exp() keeps
the density positive whatever the network outputs.

How it is trained
-----------------
Nobody measures density directly. What we have is positions. So:
  1. integrate the orbit with the current network inside the drag term
     (propagator.py);
  2. compare the positions with the reference positions;
  3. backpropagate that position error through every RK4 step to the
     network's weights, and take a gradient step.

Twin experiment (what this file runs today)
-------------------------------------------
The reference positions are SIMULATED: we choose a "true" correction, generate
orbits with it, add measurement noise, and check that training recovers the
correction we chose. This proves the method and the code work when the model
is otherwise right. It is NOT a result about the real atmosphere. Fitting real
precise orbits needs a far better gravity model first (see propagator.py).

Run:  python -m dragnet.neural_drag
"""

from __future__ import annotations

import torch
from torch import nn

from dragnet import FIGURES_DIR
from dragnet import propagator as prop

# ---- Baseline density model ------------------------------------------------
# rho = RHO_REF * exp(-(altitude - 450 km) / SCALE_HEIGHT). The numbers are
# round, order-of-magnitude values for ~450 km at moderate solar activity.
# They are a placeholder for a real model such as NRLMSIS (pymsis).
RHO_REF_KG_M3 = 1.0e-12
REF_ALTITUDE_KM = 450.0
SCALE_HEIGHT_KM = 60.0

# ---- Twin-experiment settings ----------------------------------------------
BALLISTIC_M2_KG = 0.004  # C_D * A / m, a typical value for a compact satellite
DT_S = 60.0  # RK4 step
N_STEPS = 190  # 190 minutes: about two orbits
N_ARCS = 24  # orbit arcs, each with its own space weather
NOISE_M = 0.10  # measurement noise added to the simulated positions
SEED = 0


def altitude_km(r: torch.Tensor) -> torch.Tensor:
    """Height above a SPHERICAL Earth (good enough for this simple model)."""
    return torch.linalg.norm(r, dim=-1) - prop.EARTH_RADIUS_KM


def exponential_density(r: torch.Tensor) -> torch.Tensor:
    """The baseline model: density falls off exponentially with height."""
    return RHO_REF_KG_M3 * torch.exp(-(altitude_km(r) - REF_ALTITUDE_KM) / SCALE_HEIGHT_KM)


def scale_inputs(ap: torch.Tensor, f107: torch.Tensor) -> torch.Tensor:
    """Space weather -> two numbers of order 1 for the network.

    log(1 + Ap) because Ap is heavy-tailed (usually ~5, up to 400 in storms).
    """
    return torch.stack([torch.log1p(ap) / 3.0, (f107 - 150.0) / 100.0], dim=-1)


class DensityCorrection(nn.Module):
    """f_NN: (Ap, F10.7) -> log of the density correction factor."""

    def __init__(self, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        ).to(prop.DTYPE)
        # Start from "no correction": a zero last layer gives f_NN = 0, factor 1.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, ap: torch.Tensor, f107: torch.Tensor) -> torch.Tensor:
        return self.net(scale_inputs(ap, f107)).squeeze(-1)


def true_log_factor(ap: torch.Tensor, f107: torch.Tensor) -> torch.Tensor:
    """The correction we PRETEND nature has (twin experiment only).

    Density rises with geomagnetic activity and with solar flux. The shape is
    invented; the point is only that it is not what the network starts with.
    """
    return 0.25 * torch.log1p(ap / 8.0) + 0.5 * (f107 - 150.0) / 100.0


def make_density_fn(log_factor_fn, ap: torch.Tensor, f107: torch.Tensor):
    """Density function for the integrator: baseline times exp(log factor).

    ap and f107 hold one value per arc and stay constant along the arc.
    """

    def density(r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return exponential_density(r) * torch.exp(log_factor_fn(ap, f107))

    return density


def simulate(log_factor_fn, state0: torch.Tensor, ap: torch.Tensor, f107: torch.Tensor,
             n_steps: int = N_STEPS) -> torch.Tensor:
    """Positions [km] along every arc, shape (n_steps + 1, n_arcs, 3)."""
    dynamics = prop.make_dynamics(
        use_j2=True,
        density_fn=make_density_fn(log_factor_fn, ap, f107),
        ballistic_m2_kg=BALLISTIC_M2_KG,
    )
    return prop.propagate(dynamics, state0, DT_S, n_steps)[..., :3]


def make_twin_data(n_arcs: int = N_ARCS, seed: int = SEED, n_steps: int = N_STEPS):
    """Random space weather per arc and the simulated 'observed' positions."""
    generator = torch.Generator().manual_seed(seed)
    # Ap spread evenly in log space from 2 to 300; F10.7 from 70 to 250.
    ap = torch.exp(torch.rand(n_arcs, generator=generator, dtype=prop.DTYPE) * 5.0 + 0.7)
    f107 = 70.0 + 180.0 * torch.rand(n_arcs, generator=generator, dtype=prop.DTYPE)
    # Every arc starts from the same Swarm-like orbit (460 km, 87.4 degrees).
    state0 = prop.circular_orbit_state(460.0, 87.4).expand(n_arcs, 6).clone()

    with torch.no_grad():  # the "truth" needs no gradients
        truth = simulate(true_log_factor, state0, ap, f107, n_steps)
        noise = torch.randn(truth.shape, generator=generator, dtype=prop.DTYPE) * (NOISE_M / 1000.0)
    return state0, ap, f107, truth + noise


def position_loss_m2(predicted_km: torch.Tensor, observed_km: torch.Tensor) -> torch.Tensor:
    """Mean squared position difference in m^2 (metres keep the numbers ~1)."""
    return (((predicted_km - observed_km) * 1000.0) ** 2).sum(dim=-1).mean()


def train(model: DensityCorrection, state0, ap, f107, observed, n_iterations: int = 100,
          learning_rate: float = 0.03, verbose: bool = True) -> list[float]:
    """Fit the network by backpropagating through the RK4 integrator."""
    n_steps = observed.shape[0] - 1  # the observations define the arc length
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses = []
    for iteration in range(1, n_iterations + 1):
        predicted = simulate(model, state0, ap, f107, n_steps)  # forward: integrate the ODE
        loss = position_loss_m2(predicted, observed)
        optimizer.zero_grad()
        loss.backward()  # backward: through every RK4 step
        optimizer.step()
        losses.append(loss.item())
        if verbose and (iteration == 1 or iteration % 25 == 0):
            print(f"  iteration {iteration:3d}   position RMS {loss.item() ** 0.5:8.3f} m")
    return losses


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    torch.manual_seed(SEED)
    state0, ap, f107, observed = make_twin_data()
    model = DensityCorrection()

    print("TWIN EXPERIMENT (simulated truth, not real orbits)")
    print(f"{N_ARCS} arcs of {N_STEPS * DT_S / 60:.0f} min, noise {NOISE_M} m per axis")
    losses = train(model, state0, ap, f107, observed)

    # Compare learned and true density factors on the training arcs.
    with torch.no_grad():
        learned = torch.exp(model(ap, f107))
        true = torch.exp(true_log_factor(ap, f107))
    worst = float(((learned - true).abs() / true).max())
    print(f"\nDensity factor, true range {float(true.min()):.2f} .. {float(true.max()):.2f}")
    print(f"Largest relative error of the learned factor over the arcs: {100 * worst:.1f} %")

    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.semilogy([loss**0.5 for loss in losses])
    left.set_xlabel("training iteration")
    left.set_ylabel("position RMS misfit [m]")
    left.set_title("Fit to simulated positions")
    right.scatter(true.numpy(), learned.numpy(), c=torch.log10(ap).numpy(), cmap="viridis")
    limits = [0.9 * float(true.min()), 1.1 * float(true.max())]
    right.plot(limits, limits, "k--", linewidth=1, label="perfect recovery")
    right.set_xlabel("true density factor")
    right.set_ylabel("learned density factor")
    right.set_title("Recovered correction (colour: log10 Ap)")
    right.legend()
    figure.suptitle("TWIN EXPERIMENT, simulated truth: learning a density correction through RK4")
    figure.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / "level2_twin_experiment.png"
    figure.savefig(path, dpi=130)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
