## Training Datasets

### Darcy Flow

Each file contains two main variables:

- ``thresh_a_data``: coefficient $a$, of the shape $10000\times 128\times 128$.
- ``thresh_p_data``: solution $u$, of the shape $10000\times 128\times 128$.

### Poisson Equation

Each file contains two main variables:

- ``f_data``: coefficient $a$, of the shape $10000\times 128\times 128$.
- ``phi_data``: solution $u$, of the shape $10000\times 128\times 128$.

### Helmholtz Equation

Each file contains two main variables:

- ``f_data``: coefficient $a$, of the shape $10000\times 128\times 128$.
- ``psi_data``: solution $u$, of the shape $10000\times 128\times 128$.

### Non-bounded Navier-Stokes Equation

Each file contains two main variables:

- ``a``: initial state $w_0$, of the shape $1000\times 128\times 128$.
- ``u``: solutions $w_{1:10}$​, of the shape $1000\times 128\times 128\times 10$.

We are interested in learning the mapping between $w_0$ and $w_{10}$.

### Bounded Navier-Stokes Equation

``cx`` and ``cy`` include the center of the 2D cylinder, ``r`` is the radius of the cylinder, and ``v0`` includes the initial velocity of the flow.

We are interested in studying the velocity ``v.npy`` in datasets of bounded Navier-Stokes equations, where $v=\sqrt{v_x^2+v_y^2}$. Each ``v.npy`` file is of the shape $1000\times 128\times 128\times 11$ for $v_{0:11}$. We are interested in learning the mapping between $v_4$ and $v_8$.

### Burgers' Equation

Each file contains two main variables:

- ``input``: initial state $u_0$, of the shape $10000\times 128$.
- ``output``: solution $u_{0:127}$, of the shape $10000\times 128\times 128$.