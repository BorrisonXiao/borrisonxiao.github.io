---
layout: interview_question
topic: linear-algebra
also_in: [calculus]
order: 2
title: "Vector and Matrix Differentiation"
difficulty: core
date: 2026-08-26 12:00:00
tags: [gradients, matrix calculus, quadratic forms, least squares]
summary: >-
  Differentiate scalar functions of a vector without dropping to indices.
  Includes the identity everyone is asked for - the gradient of x transpose A x
  is 2Ax when A is symmetric - proved two ways, then least squares and the
  normal equations fall straight out.
scripts:
  - /assets/js/interview/matrix-calculus.js
concepts:
  - name: Gradient
    url: https://en.wikipedia.org/wiki/Gradient
    note: >-
      For f from R^n to R, the vector of partial derivatives - and, more
      usefully, the vector that represents the best linear approximation to f
      near a point.
  - name: Matrix calculus and layout conventions
    url: https://en.wikipedia.org/wiki/Matrix_calculus
    note: >-
      The reason two textbooks give transposed answers to the same question.
      Fix a convention, say which one, and stay in it.
  - name: Jacobian matrix
    url: https://en.wikipedia.org/wiki/Jacobian_matrix_and_determinant
    note: >-
      What the derivative becomes when the output is a vector too. The gradient
      is the transpose of the Jacobian of a scalar-valued function.
  - name: Quadratic form
    url: https://en.wikipedia.org/wiki/Quadratic_form
    note: >-
      x^T A x. Only the symmetric part of A affects it, which is why the
      symmetric case is the one worth memorizing.
  - name: Linear least squares and the normal equations
    url: https://en.wikipedia.org/wiki/Linear_least_squares
    note: >-
      Setting one gradient to zero produces A^T A x = A^T b. This is the single
      most common use of everything on this page.
  - name: Hessian matrix
    url: https://en.wikipedia.org/wiki/Hessian_matrix
    note: >-
      The derivative of the gradient. Positive semidefinite everywhere means
      convex, which is what turns a stationary point into a minimum.
references:
  - text: >-
      Petersen & Pedersen, *The Matrix Cookbook* - the reference table for
      every identity of this kind. Free PDF, and worth skimming once end to end.
  - text: >-
      Boyd & Vandenberghe, *Convex Optimization* - Appendix A for the notation,
      Ch. 2-3 for why the Hessian's definiteness is the thing that matters.
  - text: >-
      Magnus & Neudecker, *Matrix Differential Calculus* - if you want the
      differential method developed properly rather than as a trick.
---

New to this, or just cold? Open the example first. Otherwise go straight to the problem.

<details class="q-example" id="example">
<summary class="q-example-summary"><span class="q-when-closed">Show a worked example first</span><span class="q-when-open">Hide the example</span></summary>
<div class="q-example-body" markdown="1">

### What the derivative even means here

For $f : \mathbb{R}^n \to \mathbb{R}$ there is no single "slope" — there are $n$ partial derivatives, and we stack them into the **gradient**:

$$
\nabla f(x) = \frac{\partial f}{\partial x}
= \begin{bmatrix}
\partial f/\partial x_1 \\ \vdots \\ \partial f/\partial x_n
\end{bmatrix} \in \mathbb{R}^n .
$$

<div class="q-callout q-callout-note" markdown="1">
<div class="q-callout-title"><i class="fas fa-circle-info"></i> Fix a layout convention and say so</div>

Half the confusion in this topic is that $\partial f/\partial x$ is a column vector in some books and a row vector in others. Here: **the gradient has the same shape as $x$** — a column. This is *denominator layout*. If an interviewer's answer is the transpose of yours, that is usually the whole disagreement.

</div>

The definition that makes everything else easy is not the list of partials. It is the **first-order expansion**: $\nabla f(x)$ is the unique vector for which

$$
f(x + \delta) = f(x) + \nabla f(x)^{\mathsf T}\delta + o(\lVert\delta\rVert) .
$$

In words: perturb $x$ a little, expand, and whatever multiplies $\delta$ *linearly* is the gradient. Everything quadratic or smaller in $\delta$ is discarded. This turns differentiation into algebra, and it never needs a single index.

### Worked example: $f(x) = a^{\mathsf T}x$

Perturb and expand:

$$
f(x+\delta) = a^{\mathsf T}(x+\delta) = \underbrace{a^{\mathsf T}x}_{f(x)} + \underbrace{a^{\mathsf T}\delta}_{\text{linear in }\delta} .
$$

There is nothing left over. Matching against $f(x) + \nabla f(x)^{\mathsf T}\delta$ gives $\nabla f(x)^{\mathsf T} = a^{\mathsf T}$, so

$$
\boxed{\;\nabla (a^{\mathsf T}x) = a\;}
$$

the exact analogue of $\frac{d}{dx}(ax) = a$. Check the shape before believing it: $f$ is scalar, $x \in \mathbb{R}^n$, so the gradient must be in $\mathbb{R}^n$ — and $a$ is. **Shape-checking catches most errors in this topic before the algebra does.**

The same two lines on $f(x) = x^{\mathsf T}x = \lVert x\rVert^2$:

$$
f(x+\delta) = (x+\delta)^{\mathsf T}(x+\delta)
= x^{\mathsf T}x + 2x^{\mathsf T}\delta + \underbrace{\delta^{\mathsf T}\delta}_{O(\lVert\delta\rVert^2)} ,
$$

so $\nabla\lVert x\rVert^2 = 2x$ — the analogue of $\frac{d}{dx}x^2 = 2x$. Note where $\delta^{\mathsf T}\delta$ went: it is quadratic, so it contributes nothing to the derivative.

### What a gradient looks like

<div class="viz" data-viz="quadratic-field">
  <div class="viz-head">
    <p class="viz-title">Interactive &middot; the gradient of a quadratic form</p>
    <p class="viz-sub">Contours of f(x) = x-transpose A x for an editable symmetric A. Drag the blue point: the orange gradient is always perpendicular to the contour through it and always points uphill. The readout compares the closed form 2Ax against a derivative computed numerically from f alone.</p>
  </div>
</div>

Two things the picture makes obvious. The gradient is **perpendicular to the level set** — moving along a contour does not change $f$, so the derivative in that direction is zero. And the contours of $x^{\mathsf T}Ax$ are ellipses whose axes are the **eigenvectors of $A$**, which is the same geometry as in the [eigenvalue and SVD question](/interview-prep/linear-algebra/eigenvalues-and-svd/), now doing a different job.

</div>
</details>

<div class="q-problem" markdown="1">
<div class="q-problem-label">Problem</div>

Throughout, $x, a, b \in \mathbb{R}^n$ and the gradient is a column vector of the same shape as $x$.

**Part 1.** Let $A \in \mathbb{R}^{n\times n}$ and $f(x) = x^{\mathsf T}Ax$.

(a) Show that $\nabla f(x) = (A + A^{\mathsf T})x$ for a general square $A$.

(b) Conclude that $\nabla f(x) = 2Ax$ when $A$ is symmetric, and explain why the symmetric case is the only one worth memorizing.

**Part 2.** Let $A \in \mathbb{R}^{m \times n}$, $b \in \mathbb{R}^m$, and $f(x) = \lVert Ax - b\rVert^2$. Find $\nabla f$, set it to zero, and say what equation you have derived.

**Part 3.** Two shape changes.

(c) For $g(x) = Ax$, what is $\partial g/\partial x$?

(d) For a matrix argument $X \in \mathbb{R}^{m\times n}$, find $\dfrac{\partial}{\partial X}\operatorname{tr}(B^{\mathsf T}X)$ and $\dfrac{\partial}{\partial X}\lVert X\rVert_F^2$.

**Part 4.** For symmetric $A$, find the Hessian $\nabla^2 f$ of $f(x) = \tfrac12 x^{\mathsf T}Ax$, and state the condition on $A$ under which the stationary point is a minimum rather than a saddle.

</div>

Work them on paper first — that is what the page is for.

<details class="q-solution" id="solution">
<summary class="q-solution-summary"><span class="q-when-closed">Show the solution</span><span class="q-when-open">Hide the solution</span></summary>
<div class="q-solution-body" markdown="1">

## The answers

| | $f$ | derivative |
|---|---|---|
| (a) | $x^{\mathsf T}Ax$, general $A$ | $(A + A^{\mathsf T})x$ |
| (b) | $x^{\mathsf T}Ax$, symmetric $A$ | $2Ax$ |
| 2 | $\lVert Ax-b\rVert^2$ | $2A^{\mathsf T}(Ax-b)$; zeroing it gives $A^{\mathsf T}Ax = A^{\mathsf T}b$ |
| (c) | $g(x) = Ax$ | $\partial g/\partial x = A$ (a Jacobian, not a gradient) |
| (d) | $\operatorname{tr}(B^{\mathsf T}X)$, $\lVert X\rVert_F^2$ | $B$ and $2X$ |
| 4 | $\tfrac12x^{\mathsf T}Ax$ | $\nabla^2 f = A$; a minimum iff $A \succeq 0$ |

## Part 1(a): the quadratic form

**By the differential method.** Perturb $x$ by $\delta$ and expand, keeping track of which terms are linear in $\delta$:

$$
f(x+\delta) = (x+\delta)^{\mathsf T}A(x+\delta)
= x^{\mathsf T}Ax
+ \underbrace{x^{\mathsf T}A\delta + \delta^{\mathsf T}Ax}_{\text{linear}}
+ \underbrace{\delta^{\mathsf T}A\delta}_{O(\lVert\delta\rVert^2)} .
$$

The two linear terms are both scalars, so each equals its own transpose — the move that makes this whole topic work. Using $\delta^{\mathsf T}Ax = (\delta^{\mathsf T}Ax)^{\mathsf T} = x^{\mathsf T}A^{\mathsf T}\delta$:

$$
x^{\mathsf T}A\delta + \delta^{\mathsf T}Ax
= x^{\mathsf T}A\delta + x^{\mathsf T}A^{\mathsf T}\delta
= \big((A + A^{\mathsf T})x\big)^{\mathsf T}\delta .
$$

Matching against $f(x) + \nabla f(x)^{\mathsf T}\delta$:

$$
\boxed{\;\nabla\big(x^{\mathsf T}Ax\big) = (A + A^{\mathsf T})\,x\;}
$$

**By components, as a check.** Write $f = \sum_i\sum_j x_i A_{ij} x_j$ and differentiate with respect to one coordinate $x_k$. A term survives only if it contains $x_k$, which happens when $i = k$ or when $j = k$:

$$
\frac{\partial f}{\partial x_k}
= \underbrace{\sum_j A_{kj}x_j}_{\text{from } i=k}
+ \underbrace{\sum_i x_i A_{ik}}_{\text{from } j=k}
= (Ax)_k + (A^{\mathsf T}x)_k .
$$

Stacking over $k$ gives the same answer. The $i = j = k$ term is picked up by both sums, which is correct: it is $A_{kk}x_k^2$, whose derivative is $2A_{kk}x_k$.

The index route is worth doing once to convince yourself, and then never again — it does not scale to anything harder, whereas the differential method is unchanged for matrix arguments.

## Part 1(b): the symmetric case

If $A^{\mathsf T} = A$ then $(A + A^{\mathsf T})x = 2Ax$:

$$
\boxed{\;A = A^{\mathsf T} \implies \nabla\big(x^{\mathsf T}Ax\big) = 2Ax\;}
$$

which is the matrix version of $\frac{d}{dx}(ax^2) = 2ax$, and the identity you are most likely to be asked for by name.

<div class="q-callout q-callout-insight" markdown="1">
<div class="q-callout-title"><i class="fas fa-lightbulb"></i> Why symmetric is the only case worth memorizing</div>

$x^{\mathsf T}Ax$ is a scalar, so it equals its transpose: $x^{\mathsf T}Ax = x^{\mathsf T}A^{\mathsf T}x$. Averaging the two,

$$
x^{\mathsf T}Ax = x^{\mathsf T}\!\left(\frac{A + A^{\mathsf T}}{2}\right)\!x .
$$

The antisymmetric part of $A$ contributes **nothing** to the quadratic form. So any quadratic form can be written with a symmetric matrix, and everyone does — which is why $2Ax$ is the version that gets quoted, and why "is $A$ symmetric?" is the first thing to ask when someone hands you $x^{\mathsf T}Ax$.

The general formula is the safety net: if $A$ is not symmetric and you answer $2Ax$, you are wrong by $(A - A^{\mathsf T})x$.

</div>

## Part 2: least squares, and where the normal equations come from

Expand the squared norm into inner products first:

$$
f(x) = \lVert Ax-b\rVert^2 = (Ax-b)^{\mathsf T}(Ax-b)
= x^{\mathsf T}\!\underbrace{A^{\mathsf T}A}_{\text{symmetric}}\!x - 2b^{\mathsf T}Ax + b^{\mathsf T}b .
$$

Now every piece is something already done. $A^{\mathsf T}A$ is symmetric — $(A^{\mathsf T}A)^{\mathsf T} = A^{\mathsf T}A$ — so the first term differentiates to $2A^{\mathsf T}Ax$ by part (b). The middle term is $-2(A^{\mathsf T}b)^{\mathsf T}x$, linear in $x$, so it contributes $-2A^{\mathsf T}b$. The last is constant. Hence

$$
\nabla f(x) = 2A^{\mathsf T}Ax - 2A^{\mathsf T}b = 2A^{\mathsf T}(Ax - b) .
$$

Setting $\nabla f = 0$:

$$
\boxed{\;A^{\mathsf T}A\,x = A^{\mathsf T}b\;}
$$

the **normal equations**. Two things worth saying out loud, because they are the follow-up questions:

- **Why this is a minimum, not just a stationary point.** The Hessian is $2A^{\mathsf T}A$, which is positive semidefinite for any $A$, since $v^{\mathsf T}A^{\mathsf T}Av = \lVert Av\rVert^2 \ge 0$. A convex function's stationary point is a global minimum.
- **What it means geometrically.** $A^{\mathsf T}(Ax - b) = 0$ says the residual $Ax - b$ is orthogonal to every column of $A$. The least-squares fit is the orthogonal projection of $b$ onto the column space of $A$, which is exactly what "closest point" should mean.

In practice you would not solve the normal equations numerically — forming $A^{\mathsf T}A$ squares the condition number, so QR or the SVD is used instead. But this is where the equation comes from.

## Part 3: when the shapes change

**(c) A vector-valued function.** For $g(x) = Ax$ with $A \in \mathbb{R}^{m\times n}$, the derivative is the **Jacobian**, the $m\times n$ matrix of all partials $\partial g_i/\partial x_j$. Since $g_i = \sum_j A_{ij}x_j$, we get $\partial g_i/\partial x_j = A_{ij}$, so

$$
\frac{\partial g}{\partial x} = A ,
$$

the analogue of $\frac{d}{dx}(ax) = a$ once more. Shape check: a function $\mathbb{R}^n \to \mathbb{R}^m$ has an $m\times n$ derivative, and $A$ is $m\times n$.

**(d) A matrix argument.** The same expansion works; the inner product just becomes the trace inner product $\langle B, X\rangle = \operatorname{tr}(B^{\mathsf T}X) = \sum_{ij}B_{ij}X_{ij}$, and the gradient has the same shape as $X$.

Since $\operatorname{tr}(B^{\mathsf T}X)$ is already linear in $X$, perturbing gives $\operatorname{tr}(B^{\mathsf T}(X+\Delta)) = \operatorname{tr}(B^{\mathsf T}X) + \operatorname{tr}(B^{\mathsf T}\Delta)$, so

$$
\frac{\partial}{\partial X}\operatorname{tr}(B^{\mathsf T}X) = B .
$$

And $\lVert X\rVert_F^2 = \operatorname{tr}(X^{\mathsf T}X) = \sum_{ij}X_{ij}^2$ is the matrix version of $x^{\mathsf T}x$, so

$$
\frac{\partial}{\partial X}\lVert X\rVert_F^2 = 2X .
$$

Both are the scalar rules with the shapes changed and nothing else.

## Part 4: the Hessian and what makes a minimum

For symmetric $A$ and $f(x) = \tfrac12 x^{\mathsf T}Ax$, part (b) gives $\nabla f(x) = Ax$ — the $\tfrac12$ is put there precisely to cancel the 2. The Hessian is the derivative of the gradient, and $\nabla f$ is the linear map $x \mapsto Ax$, whose derivative is $A$ by part (c):

$$
\nabla^2 f = A .
$$

So the stationary point $x = 0$ is:

- a **minimum** iff $A \succeq 0$ (all eigenvalues $\ge 0$), strict iff $A \succ 0$;
- a **maximum** iff $A \preceq 0$;
- a **saddle** if $A$ has eigenvalues of both signs.

You can see all three in the widget in the example by editing $A$. This is also the bridge to convexity: $f$ is convex exactly when $\nabla^2 f \succeq 0$ everywhere, which for a quadratic is a single condition on $A$ rather than a condition at every point.

## The identities worth having cold

| $f$ | $\nabla f$ | scalar analogue |
|---|---|---|
| $a^{\mathsf T}x$ | $a$ | $(ax)' = a$ |
| $x^{\mathsf T}x$ | $2x$ | $(x^2)' = 2x$ |
| $x^{\mathsf T}Ax$, symmetric $A$ | $2Ax$ | $(ax^2)' = 2ax$ |
| $x^{\mathsf T}Ax$, general $A$ | $(A+A^{\mathsf T})x$ | — |
| $\lVert Ax-b\rVert^2$ | $2A^{\mathsf T}(Ax-b)$ | chain rule |
| $\operatorname{tr}(B^{\mathsf T}X)$ | $B$ | $(ax)' = a$ |
| $\lVert X\rVert_F^2$ | $2X$ | $(x^2)' = 2x$ |

## The slips worth naming

- **Answering $2Ax$ for a non-symmetric $A$.** Ask whether $A$ is symmetric; if it is not, the answer is $(A+A^{\mathsf T})x$.
- **Losing a transpose.** Every intermediate here is a scalar, and a scalar equals its transpose — that is the licence to turn $\delta^{\mathsf T}Ax$ into $x^{\mathsf T}A^{\mathsf T}\delta$. Forgetting it is where the wrong-transpose answers come from.
- **Not shape-checking.** A gradient with respect to $x \in \mathbb{R}^n$ is in $\mathbb{R}^n$; a Jacobian of $\mathbb{R}^n\to\mathbb{R}^m$ is $m\times n$. If your answer cannot even be multiplied, stop.
- **Keeping the second-order term.** $\delta^{\mathsf T}A\delta$ is quadratic and contributes nothing to a first derivative — though it is exactly what the Hessian sees.
- **Mixing layout conventions mid-problem**, so a row vector meets a column vector and the shapes stop working.
- **Reaching for indices.** Fine as a check on a $2\times2$; hopeless once $X$ is a matrix.

</div>
</details>

## More practice

<details class="q-reveal">
<summary>Drill 1 &mdash; gradient of $f(x) = (a^{\mathsf T}x)(b^{\mathsf T}x)$</summary>
<div class="q-reveal-body" markdown="1">

A product of two scalars, so the ordinary product rule applies once each factor is differentiated:

$$
f(x+\delta) = (a^{\mathsf T}x + a^{\mathsf T}\delta)(b^{\mathsf T}x + b^{\mathsf T}\delta)
= f(x) + \underbrace{(b^{\mathsf T}x)\,a^{\mathsf T}\delta + (a^{\mathsf T}x)\,b^{\mathsf T}\delta}_{\text{linear}} + O(\lVert\delta\rVert^2) ,
$$

$$
\nabla f(x) = (b^{\mathsf T}x)\,a + (a^{\mathsf T}x)\,b .
$$

Note that $(b^{\mathsf T}x)$ and $(a^{\mathsf T}x)$ are scalars, so this is a combination of the vectors $a$ and $b$ — the shape is right. Sanity check with $b = a$: it collapses to $2(a^{\mathsf T}x)a$, which is what $\nabla(a^{\mathsf T}x)^2$ should be.

</div>
</details>

<details class="q-reveal">
<summary>Drill 2 &mdash; ridge regression: minimize $\tfrac12\lVert y - Xw\rVert^2 + \tfrac{\lambda}{2}\lVert w\rVert^2$</summary>
<div class="q-reveal-body" markdown="1">

Differentiate term by term. The first is Part 2 with a $\tfrac12$ out front and the sign of the residual flipped, the second is $\tfrac{\lambda}{2}\lVert w\rVert^2$ with gradient $\lambda w$:

$$
\nabla_w = X^{\mathsf T}(Xw - y) + \lambda w = (X^{\mathsf T}X + \lambda I)w - X^{\mathsf T}y .
$$

Setting it to zero,

$$
w^\star = (X^{\mathsf T}X + \lambda I)^{-1}X^{\mathsf T}y .
$$

The $\lambda I$ is doing real work: $X^{\mathsf T}X$ may be singular when the features are collinear or $n > m$, but adding $\lambda I$ shifts every eigenvalue up by $\lambda$, so for $\lambda > 0$ the matrix is positive definite and always invertible. That is the whole of why ridge regression is numerically better behaved than ordinary least squares — you can read it straight off the eigenvalues.

</div>
</details>

<details class="q-reveal">
<summary>Drill 3 &mdash; stationary points of the Rayleigh quotient $r(x) = \dfrac{x^{\mathsf T}Ax}{x^{\mathsf T}x}$, symmetric $A$</summary>
<div class="q-reveal-body" markdown="1">

Quotient rule, with $\nabla(x^{\mathsf T}Ax) = 2Ax$ and $\nabla(x^{\mathsf T}x) = 2x$:

$$
\nabla r(x)
= \frac{2Ax\,(x^{\mathsf T}x) - (x^{\mathsf T}Ax)\,2x}{(x^{\mathsf T}x)^2}
= \frac{2}{x^{\mathsf T}x}\Big(Ax - r(x)\,x\Big).
$$

Now set it to zero. The prefactor is never zero for $x \ne 0$, so

$$
\nabla r(x) = 0
\quad\Longleftrightarrow\quad
Ax = r(x)\,x .
$$

**The stationary points of the Rayleigh quotient are exactly the eigenvectors of $A$, and the value there is the corresponding eigenvalue.** So the largest and smallest eigenvalues are the maximum and minimum of $r$ — which is the variational characterisation behind PCA, behind power iteration, and behind the fact that $\lVert A\rVert_2 = \sigma_1$ in the [eigenvalue and SVD question](/interview-prep/linear-algebra/eigenvalues-and-svd/). One gradient computation, and the whole eigenvalue problem turns into an optimization problem.

</div>
</details>
