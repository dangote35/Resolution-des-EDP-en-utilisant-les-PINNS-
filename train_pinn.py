"""
PINN pour la resolution de l'equation de Poisson parametrique 2D :
    -mu * Laplacien(u) = mu^2   sur [0,1] x [0,1]
    u = 0                       sur le bord (conditions de Dirichlet homogenes)

La solution exacte est connue analytiquement (serie de Fourier) et sert de
reference pour valider les derivees calculees par autograd, ainsi que pour
evaluer la qualite de la solution apprise par le reseau.
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import time

# --------------------------------------------------------------------------
# Chargement de la grille (obtenue avec FreeFem)
# --------------------------------------------------------------------------
points = np.loadtxt("data/points_10.txt")
x = points[:, 0]
y = points[:, 1]

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
device = torch.device("cpu")
torch.set_default_device(device)
torch.set_default_dtype(torch.double)
torch.manual_seed(0)


# --------------------------------------------------------------------------
# Fonction source et conditions aux bords
# --------------------------------------------------------------------------
def f(xy, mu):
    """Terme source du probleme de Poisson."""
    return mu ** 2


def g(xy, mu):
    """Condition de Dirichlet homogene sur le bord."""
    return torch.zeros((xy.shape[0], 1))


def ustar(xy, mu, M):
    """Solution exacte, developpee en serie de Fourier tronquee a l'ordre M."""
    u = 0.0
    for n in range(1, M, 2):
        for m in range(1, M, 2):
            coeff = 16 * mu / (n * m * (np.pi ** 4) * (n ** 2 + m ** 2))
            u += coeff * torch.sin(n * np.pi * xy[:, 0:1]) * torch.sin(m * np.pi * xy[:, 1:2])
    return u


# --------------------------------------------------------------------------
# Modele : reseau de neurones pour le probleme de Poisson 2D
# --------------------------------------------------------------------------
class Poisson_2D(torch.nn.Module):
    def __init__(self, dim_in, hidden_layers_sizes, dim_out, activation_function=torch.nn.Tanh()):
        super().__init__()
        sizes_layers = [dim_in] + hidden_layers_sizes + [dim_out]
        layers = []
        for i in range(len(sizes_layers) - 1):
            layers.append(torch.nn.Linear(sizes_layers[i], sizes_layers[i + 1]))
        self.layers = torch.nn.ModuleList(layers)
        self.activation_function = activation_function

    def forward(self, xy, mu):
        x = torch.cat((xy, mu), dim=-1)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.activation_function(x)
        return x


# --------------------------------------------------------------------------
# Derivees de la solution exacte (calcul analytique, pour validation)
# --------------------------------------------------------------------------
def dustardxy(xy, mu, M):
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    ux = torch.zeros_like(x)
    uy = torch.zeros_like(y)
    for m in range(1, M, 2):
        cos_m = torch.cos(m * np.pi * y)
        for n in range(1, M, 2):
            cos_n = torch.cos(n * np.pi * x)
            coeff_m = 16 * mu / (np.pi ** 3 * n * (m ** 2 + n ** 2))
            coeff_n = 16 * mu / (np.pi ** 3 * m * (m ** 2 + n ** 2))
            ux += coeff_n * cos_n * torch.sin(m * np.pi * y)
            uy += coeff_m * cos_m * torch.sin(n * np.pi * x)
    return ux, uy


def dustardx2(xy, mu, M):
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    uxx = torch.zeros_like(x)
    for m in range(1, M, 2):
        for n in range(1, M, 2):
            coeff = -16 * mu * n / (np.pi ** 2 * m * (m ** 2 + n ** 2))
            uxx += coeff * torch.sin(n * np.pi * x) * torch.sin(m * np.pi * y)
    return uxx


def dustardy2(xy, mu, M):
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    uyy = torch.zeros_like(y)
    for m in range(1, M, 2):
        for n in range(1, M, 2):
            coeff = -16 * mu * m / (torch.pi ** 2 * n * (m ** 2 + n ** 2))
            uyy += coeff * torch.sin(n * np.pi * x) * torch.sin(m * np.pi * y)
    return uyy


def diff_automatique(xy, mu, M):
    """Verifie que les derivees analytiques et autograd coincident."""
    xy.requires_grad_()
    mu.requires_grad_()
    u = ustar(xy, mu, M)
    u.requires_grad_()
    ux, uy = dustardxy(xy, mu, M)

    dudxy = torch.autograd.grad(u, xy, torch.ones_like(u), create_graph=True)[0]
    assert torch.allclose(ux, dudxy[:, 0:1])
    assert torch.allclose(uy, dudxy[:, 1:2])

    dudx, dudy = dudxy[:, 0:1], dudxy[:, 1:2]
    dudx2 = torch.autograd.grad(dudx, xy, torch.ones_like(dudx), create_graph=True)[0][:, 0:1]
    assert torch.allclose(dustardx2(xy, mu, M), dudx2)

    dudy2 = torch.autograd.grad(dudy, xy, torch.ones_like(dudy), create_graph=True)[0][:, 1:2]
    assert torch.allclose(dustardy2(xy, mu, M), dudy2)

    return dudx, dudy, dudx2, dudy2


# --------------------------------------------------------------------------
# Operateurs pour la formulation PINN
# --------------------------------------------------------------------------
def mu_laplacian(model, xy, mu):
    u = model(xy, mu)
    grad_u = torch.autograd.grad(u, xy, torch.ones_like(u), create_graph=True)[0]
    dudx, dudy = grad_u[:, 0:1], grad_u[:, 1:2]
    dudx2 = torch.autograd.grad(dudx, xy, torch.ones_like(dudx), create_graph=True)[0][:, 0:1]
    dudy2 = torch.autograd.grad(dudy, xy, torch.ones_like(dudy), create_graph=True)[0][:, 1:2]
    return -mu * (dudx2 + dudy2)


def mu_laplacian_bc(u, xy, mu):
    return u(xy, mu)


def omega(n):
    """Points aleatoires dans le domaine [0,1]x[0,1]."""
    xy = torch.rand((n, 2), requires_grad=True)
    return xy


def bord_omega(n):
    """Points aleatoires sur le bord du domaine."""
    n = n // 4
    x = torch.rand((n, 1))
    y = torch.rand((n, 1))
    bottom = torch.cat([x, torch.zeros_like(x)], dim=1)
    top = torch.cat([x, torch.ones_like(x)], dim=1)
    left = torch.cat([torch.zeros_like(y), y], dim=1)
    right = torch.cat([torch.ones_like(y), y], dim=1)

    xy = torch.cat([top, left, bottom, right], dim=0)
    xy.requires_grad_(True)
    return xy


def mu_omega(n, mu_parameter):
    """Tirage aleatoire de mu dans l'intervalle Gamma."""
    Gamma = mu_parameter
    mu = Gamma[0] + torch.rand((n, 1)) * (Gamma[1] - Gamma[0])
    mu.requires_grad_()
    return mu


# --------------------------------------------------------------------------
# Fonction de perte et entrainement
# --------------------------------------------------------------------------
def ltilde(model, func, xy, xy_bc, mu, mu_bc, w):
    res = mu_laplacian(model, xy, mu) - func(xy, mu)
    loss_pde = torch.mean(res ** 2, dim=0)
    res_bc = mu_laplacian_bc(model, xy_bc, mu_bc) - g(xy_bc, mu_bc)
    loss_bc = torch.mean(res_bc ** 2, dim=0)
    return loss_pde + w * loss_bc


def optimisation(model, func, m, n, epochs, mu_parameter, w):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    epoch = 0
    t0 = time.time()
    while epoch < epochs:
        xy = omega(m)
        mu = mu_omega(m, mu_parameter)
        xy_bc = bord_omega(n)
        mu_bc = mu_omega(n, mu_parameter)

        def closure():
            optimizer.zero_grad()
            loss_val = ltilde(model, func, xy, xy_bc, mu, mu_bc, w)
            loss_val.backward()
            return loss_val

        optimizer.step(closure)
        loss_val = closure()

        if epoch % 1000 == 0:
            print(f"epoch: {epoch}, loss: {loss_val.item():.3e}")
        epoch += 1

    t1 = time.time()
    print("Temps d'entrainement :", t1 - t0, "s")
    return model


# --------------------------------------------------------------------------
# Visualisation
# --------------------------------------------------------------------------
def plot_solution(u, fig, Gamma, n_visu=128):
    x = np.linspace(0, 1, n_visu)
    y = np.linspace(0, 1, n_visu)
    x, y = np.meshgrid(x, y)

    xy = np.stack((x, y), axis=-1).reshape((n_visu ** 2, 2))
    xy_tensor = torch.tensor(xy, dtype=torch.double)

    Gamma = np.array(Gamma)
    mu = np.mean(Gamma)
    mu_tensor = mu * torch.ones((n_visu ** 2, 1), dtype=torch.double)

    v = u(xy_tensor, mu_tensor)
    vv = v.detach().cpu().numpy().reshape((n_visu, n_visu))

    e = ustar(xy_tensor, mu_tensor, M=100)
    ee = e.detach().cpu().numpy().reshape((n_visu, n_visu))

    err = np.abs(vv - ee)

    def m_contour(data, axe, title):
        im = axe.contourf(x, y, data, 100, cmap="turbo")
        fig.colorbar(im, ax=axe)
        axe.set_title(title)
        axe.set_aspect("equal")

    axe1 = fig.add_subplot(1, 3, 1)
    m_contour(vv, axe1, "u_theta (PINN)")

    axe2 = fig.add_subplot(1, 3, 2)
    m_contour(ee, axe2, "u exact")

    axe3 = fig.add_subplot(1, 3, 3)
    m_contour(err, axe3, "erreur |u - u_theta|")


# --------------------------------------------------------------------------
# Script principal
# --------------------------------------------------------------------------
if __name__ == "__main__":
    n = 5000
    epochs = 20000
    w = 30
    mu_parameter = [0.5, 1]

    xy = torch.tensor(points)
    xy.requires_grad_(True)
    m = xy.shape[0]

    M = 100
    model = Poisson_2D(3, [32, 32, 16], 1, torch.tanh)
    u_theta1 = optimisation(model, f, m, n, epochs, mu_parameter, w)

    fig = plt.figure(figsize=(20, 10))
    plot_solution(u_theta1, fig, mu_parameter)
    plt.show()
