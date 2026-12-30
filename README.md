# Stretched exponential bounds for the deficit in Pólya’s Dirichlet conjecture

**Chenhao Jin, Yifan Wang and Hehu Xie** · Working paper

[Paper (PDF)](main.pdf) · [LaTeX source](main.tex) · [Numerical verification](verify_constants.py)

## Main result

Let $\lambda_k(\Omega)$ be the $k$th Dirichlet eigenvalue, counted with multiplicity, and let $\omega_n$ be the volume of the unit ball. For each $n\ge2$, define

$$
c_n=\inf_{\Omega,\,k\ge1}\frac{\lambda_k(\Omega)}{4\pi^2}
\left(\frac{\omega_n|\Omega|}{k}\right)^{2/n},
$$

where the infimum is over all open sets $\Omega\subset\mathbb R^n$ of finite positive measure and all positive indices. Theorem 1.1 gives

$$
0\le1-c_n<f(n)=\min_{(a,b,\gamma)\in\mathcal P}n^{-a}e^{-bn^\gamma}\le0.05634477
\qquad(n\ge2).
$$

In particular, $c_n>0.94365523$ for all $n\ge2$, and $c_n>0.95$ for $n=2$ and $n\ge7$. For $n\ge27$ we obtain $c_n>0.99$ with the explicit estimate

```math
1-c_n<\min\left\{0.01,\ n^{-4/3}e^{-n^{1/5}/12},\ \frac{12}{(n-9)^2}\right\}.
```

## Individual bounds

The values of $1-f(n)$ below are strict lower bounds for $c_n$.

| $n$ | Lower bound | $n$ | Lower bound | $n$ | Lower bound |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.95688170 | 5 | 0.94552898 | 8 | 0.95479939 |
| 3 | 0.94488608 | 6 | 0.94849548 | 9 | 0.95766580 |
| 4 | 0.94365523 | 7 | 0.95165324 | 10 | 0.96027821 |

## Reproducibility

The script includes all data. Run with Python 3.12 and NumPy 2.3.5.

```sh
python -m pip install numpy==2.3.5
python -B verify_constants.py
```

A successful run ends with `PASS all numerical certificates`. The option `--quick` checks the parameter comparisons using the stored bounds.

Build the paper with pdfLaTeX and BibTeX.

```sh
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
