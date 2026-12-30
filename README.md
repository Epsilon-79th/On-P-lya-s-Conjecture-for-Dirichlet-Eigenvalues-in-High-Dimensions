# The deficit in Pólya’s Dirichlet conjecture

[Read the 20-page paper (PDF)](main.pdf) · [LaTeX source with technical appendices](main.tex)

Chenhao Jin, Yifan Wang and Hehu Xie · Working draft

Let $\lambda_k(\Omega)$ denote the Dirichlet eigenvalues of an open set $\Omega$ of finite positive measure in $\mathbb{R}^n$, counted with multiplicity. We write $\omega_n$ for the volume of the unit ball and define

$$
c_n=\inf_{\Omega,\,k\ge 1}
\frac{\lambda_k(\Omega)}{4\pi^2}
\left(\frac{\omega_n|\Omega|}{k}\right)^{2/n}.
$$

Pólya’s conjecture asserts that $c_n=1$.

## Uniform lower bound

For every integer $n\ge 2$ we obtain

$$
\boxed{c_n>0.95165639887095.}
$$

For $n\ge 25$ the bound improves to $c_n>0.990258974305$. Dimension three determines the uniform estimate.

| Dimension | Strict lower bound for general open sets |
|---:|---:|
| 2 | 0.95920646 |
| 3 | 0.95165639887095 |
| 4 | 0.951741902 |
| 5 | 0.951852241 |
| 6 | 0.95180036 |
| 11 | 0.965061043553 |
| 24 | 0.9897453994 |
| 25 | 0.990258974305 |

## Decay of the deficit

Let $x=n^{1/5}$ and $y=\max(n-6,0)$. The following bounds hold simultaneously for every $n\ge 2$.

$$
0\le 1-c_n<\min\left\lbrace
\frac{0.048343602}{1+y/18+y^2/280},
\frac{9.61}{(n-9)^2+9}
\right\rbrace .
$$

$$
1-c_n<\min\left\lbrace
\frac{e^{-0.09716x}}{n^{4/3}},
\frac{e^{-7x/41}}{n^{77/60}},
\frac{e^{-x/4}}{n}
\right\rbrace .
$$

The three exponential bounds also imply the intermediate powers $5/4$, $9/7$ and $13/10$ by geometric interpolation. For a short estimate with a single power of the dimension, $1-c_n<0.384328520917/n$.

Table 2 records direct bounds through dimension 88. The optimized comparison on the frequency ball first improves the table at dimension 75. Its simpler consequence, valid for $n\ge 64$, first improves it at dimension 76.

$$
1-c_n<\frac{299}{32n(n-0.78\sqrt{n}-11.52)}.
$$

The explicit estimates use a transverse Fourier multiplier for dimensions 2 through 10 and Gaussian compression from dimension 11 onwards. Summing over spectral crossings controls the dependence on the window width. The proof of the asymptotic bound below keeps the frequency multiplier fixed and integrates over a physical weight.

For some absolute constant $c>0$ and all sufficiently large $n$, the weighted commutator estimate gives

$$
1-c_n<\frac{2}{n}
\exp\left(-\frac{c\sqrt{n/2}}{(\log(n/2))^{3/2}}\right).
$$

## Right cylinders

For $\Omega=S\times(0,L)$, the base $S$ may be any open set of finite positive measure. Separation of variables and half-order Riesz means give the following stronger bounds for the eigenvalue ratio on this class of domains.

| Dimension | Strict lower bound for right cylinders |
|---:|---:|
| 3 | 0.9928541 |
| 4 | 0.9901837 |
| 5 | 0.9900614 |

## Reading and compiling the paper

The [paper](main.pdf) proves the main theorem in Sections 2–5. Section 6 tests the limitations of three particular multipliers on arbitrary trial spaces. Its upper bounds apply only to that method. Section 7 explains the weighted trace estimate and Section 8 treats right cylinders.

The finite estimates are computer-assisted. The [source](main.tex) includes the technical appendices with the support matrices, quadrature parameters, interval checks and the detailed operator estimates for Section 7. Both versions use the same source and bibliography.

- **Paper** — Run `pdflatex main.tex` twice.
- **Paper with technical appendices** — Change the line `\detailsfalse` near the top of the source to `\detailstrue` and compile twice.

Compilation typesets the recorded numerical results. It does not rerun the interval calculations.
