# Superpolynomial Convergence to Pólya’s Dirichlet Bound via Spectral Averaging

**Chenhao Jin, Yifan Wang, and Hehu Xie**

*The authors are listed in alphabetical order by surname.*

[Read the preprint (PDF)](main.pdf)

For an open set $\Omega\subset\mathbb{R}^n$ of finite positive measure, we denote its Dirichlet eigenvalues by $\lambda_k(\Omega)$, counted with multiplicity. We study the best constant in Pólya’s conjectured lower bound,

$$
c_n=\inf_{\Omega,\,k\ge1}\frac{\lambda_k(\Omega)}{4\pi^2}\left(\frac{\omega_n|\Omega|}{k}\right)^{2/n},
$$

where $\omega_n$ is the volume of the unit ball. The infimum runs over all such open sets and all positive indices.

## Main result

For all sufficiently large $n$, we have

$$
0\le 1-c_n\le 1-(1+n^{-\log n})^{-2/n}\le 2n^{-1-\log n}.
$$

Here $\log$ denotes the natural logarithm. In particular, $\lim_{n\to\infty}n^\alpha(1-c_n)=0$ for every fixed $\alpha>0$.

After normalizing $\lambda_k(\Omega)=n/2$, we compare the index $k$ with the volume predicted by Weyl’s law. We retain the loss in a trace bound for a compressed Fourier multiplier. A commutator identity and spectral averaging control the contribution of eigenvalue pairs across the threshold.

## Author affiliations

- **Chenhao Jin** — School of Mathematical Sciences, University of Science and Technology of China, Hefei, Anhui 230026, China.
- **Yifan Wang** — School of Statistics and Mathematics, Central University of Finance and Economics, Beijing 102206, China.
- **Hehu Xie**
  - SKLMS, NCMIS, Institute of Computational Mathematics, Academy of Mathematics and Systems Science, Chinese Academy of Sciences, No. 55 Zhongguancun Donglu, Beijing 100190, China.
  - School of Mathematical Sciences, University of Chinese Academy of Sciences, Beijing 100049, China.

## Building the paper

The files `main.tex`, `preamble.tex` and `references.bib` are sufficient to rebuild the paper. The compiled bibliography `main.bbl` is also included.

```sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```
