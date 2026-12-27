# On Pólya’s Conjecture for Dirichlet Eigenvalues in High Dimensions

**Chenhao Jin, Yifan Wang, and Hehu Xie**

*The authors are listed in alphabetical order by surname.*

[Read the preprint (PDF)](main.pdf) · [LaTeX source](main.tex)

## Main results

We prove **two limsup-type upper bounds** on $1-c_n$ as $n\to\infty$. Here $c_n$ is the best constant in Pólya’s conjectured lower bound for individual Dirichlet eigenvalues. Both estimates are uniform over all open sets of finite positive measure and all eigenvalue indices.

For an open set $\Omega\subset\mathbb{R}^n$ of finite positive measure, let $\lambda_j(\Omega)$ be its $j$th Dirichlet eigenvalue, counted with multiplicity. We define

$$
c_n=\inf_{\Omega,\,j\ge1}\frac{\lambda_j(\Omega)}{4\pi^2\left(j/(\omega_n|\Omega|)\right)^{2/n}}.
$$

Here $\omega_n$ is the volume of the unit ball in $\mathbb{R}^n$. Pólya’s conjecture asserts that $c_n=1$ in every dimension.

**Explicit bound (Theorem 1.1).** A dimension-independent estimate for the derivative of the normalized heat trace gives

$$
\limsup_{n\to\infty} n^{3/2}(\log n)^{1/2}(1-c_n)
\le \frac{8\pi}{3}\sqrt{\frac{M}{2}}<7.93846,
\qquad M=\frac{26765}{14904}.
$$

**Stronger rate (Theorem 1.2).** A fourth-moment estimate for pairs of eigenvalues yields

$$
\limsup_{n\to\infty} n^{137/81}(\log n)^{25/81}(1-c_n)<\infty.
$$

In particular, $n^{3/2}(\log n)^b(1-c_n)\to 0$ for every fixed $b\in\mathbb{R}$.

## Author affiliations

- **Chenhao Jin** — SKLMS, Academy of Mathematics and Systems Science, Chinese Academy of Sciences, No. 55 Zhongguancun Donglu, Beijing 100190, China.
- **Yifan Wang** — School of Statistics and Mathematics, Central University of Finance and Economics, Beijing 102206, China.
- **Hehu Xie**
  - SKLMS, NCMIS, Institute of Computational Mathematics, Academy of Mathematics and Systems Science, Chinese Academy of Sciences, No. 55 Zhongguancun Donglu, Beijing 100190, China.
  - School of Mathematical Sciences, University of Chinese Academy of Sciences, Beijing 100049, China.

## Reproducibility

The manuscript uses `main.tex`, `preamble.tex` and `references.bib`. With a TeX distribution that includes pdfLaTeX, BibTeX and latexmk, the following command builds the PDF.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The following Python 3.8+ command checks the numerical bounds on the heat trace constant, the fourth-moment coefficients, the exponents and the Wang–Xie comparison using exact rational arithmetic. It requires only the standard library.

```sh
python -B verify_constants.py
```

These checks cover the scalar calculations. The analytic arguments are given in the paper.
