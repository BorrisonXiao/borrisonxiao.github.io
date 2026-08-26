/* ==========================================================================
 * Visualization for the vector/matrix differentiation question.
 *
 *   data-viz="quadratic-field"  contours of f(x) = x^T A x for an editable
 *                               symmetric A, the gradient at a draggable
 *                               point, and a live check of the closed form
 *                               2Ax against a numerical derivative
 *
 * The Markdown supplies the .viz-head; this file appends the .viz-body.
 * ========================================================================== */
(function () {
    'use strict';

    var TAU = Math.PI * 2;

    var C = {
        bg: '#fdfdfe',
        grid: '#edf0f3',
        axis: '#98a2ad',
        tick: '#a9b2bb',
        text: '#6c757d',
        contour: '#9db8dc',
        contourNeg: '#e0aebf',
        zero: '#8a949e',
        field: '#c3ccd5',
        grad: '#e8590c',
        tangent: '#0e9f6e',
        point: '#0d6efd',
        eig: '#d6336c'
    };

    var SANS = '"Lato", system-ui, sans-serif';

    function el(tag, cls, html) {
        var e = document.createElement(tag);
        if (cls) e.className = cls;
        if (html !== undefined && html !== null) e.innerHTML = html;
        return e;
    }

    function fmt(x, n) {
        if (n === undefined) n = 3;
        if (!isFinite(x)) return '--';
        var s = x.toFixed(n);
        if (/^-0(\.0*)?$/.test(s)) s = s.slice(1);
        return s;
    }

    function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }

    /* --------------------------------------------------------- canvas setup */

    var widgets = [];

    function fitCanvas(canvas, cssW, cssH) {
        var dpr = window.devicePixelRatio || 1;
        canvas.style.width = '100%';
        canvas.style.height = cssH + 'px';
        canvas.width = Math.max(1, Math.round(cssW * dpr));
        canvas.height = Math.max(1, Math.round(cssH * dpr));
        var ctx = canvas.getContext('2d');
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        return ctx;
    }

    function measure(canvas) {
        var p = canvas.parentNode;
        return (p && p.clientWidth) || 520;
    }

    function debounce(fn, ms) {
        var t = null;
        return function () { clearTimeout(t); t = setTimeout(fn, ms); };
    }

    window.addEventListener('resize', debounce(function () {
        widgets.forEach(function (w) { w.resize(); w.draw(); });
    }, 120));

    /* ------------------------------------------------------------ UI pieces */

    function button(label, onClick) {
        var b = el('button', 'viz-btn', label);
        b.type = 'button';
        b.addEventListener('click', function () { onClick(b); });
        return b;
    }

    function readoutField(parent, key) {
        var f = el('div', 'viz-field');
        f.appendChild(el('span', 'viz-field-key', key));
        var v = el('span', 'viz-field-val', '--');
        f.appendChild(v);
        parent.appendChild(f);
        return v;
    }

    function legend(items) {
        var l = el('div', 'viz-legend');
        items.forEach(function (it) {
            var s = el('span');
            var sw = el('span', 'viz-swatch');
            sw.style.background = it[0];
            s.appendChild(sw);
            s.appendChild(document.createTextNode(it[1]));
            l.appendChild(s);
        });
        return l;
    }

    /* Editor for a symmetric 2x2: three free entries, the off-diagonal mirrored. */
    function symEditor(M, onChange) {
        var wrap = el('div', 'viz-matrix');
        wrap.appendChild(el('span', 'viz-matrix-label', 'A ='));
        var grid = el('div', 'viz-matrix-grid');
        var cells = [['a', false], ['b', false], ['b', true], ['c', false]];
        var inputs = {};
        cells.forEach(function (spec) {
            var key = spec[0], mirrored = spec[1];
            var inp = document.createElement('input');
            inp.type = 'number';
            inp.step = '0.5';
            inp.value = M[key];
            inp.setAttribute('aria-label', 'matrix entry ' + key);
            inp.addEventListener('input', function () {
                var v = parseFloat(inp.value);
                M[key] = isFinite(v) ? v : 0;
                /* keep the two off-diagonal boxes showing the same number */
                if (inputs.b) inputs.b.value = M.b;
                if (inputs.bMirror) inputs.bMirror.value = M.b;
                onChange();
            });
            if (key === 'b') inputs[mirrored ? 'bMirror' : 'b'] = inp;
            else inputs[key] = inp;
            grid.appendChild(inp);
        });
        wrap.appendChild(grid);
        wrap.appendChild(el('span', 'viz-matrix-note', 'symmetric'));
        return { node: wrap, inputs: inputs };
    }

    var PRESETS = [
        { label: 'I', m: { a: 1, b: 0, c: 1 } },
        { label: '[[2,0],[0,1]]', m: { a: 2, b: 0, c: 1 } },
        { label: '[[2,1],[1,2]]', m: { a: 2, b: 1, c: 2 } },
        { label: '[[1,0.9],[0.9,1]]', m: { a: 1, b: 0.9, c: 1 } },
        { label: '[[1,0],[0,-1]] saddle', m: { a: 1, b: 0, c: -1 } }
    ];

    /* ---------------------------------------------------------- the widget */

    function QuadraticField(root) {
        var self = this;
        this.M = { a: 2, b: 1, c: 2 };
        this.x = [1.1, 0.5];
        this.showField = true;

        var body = el('div', 'viz-body');
        var wrap = el('div', 'viz-canvas-wrap');
        wrap.style.maxWidth = '520px';
        wrap.style.margin = '0 auto';
        var canvas = document.createElement('canvas');
        canvas.setAttribute('role', 'img');
        canvas.setAttribute('aria-label',
            'Contours of a quadratic form with the gradient drawn at a draggable point.');
        wrap.appendChild(canvas);
        body.appendChild(wrap);
        this.canvas = canvas;

        var row1 = el('div', 'viz-controls');
        row1.appendChild(el('span', 'viz-label', 'try'));
        PRESETS.forEach(function (p) {
            row1.appendChild(button(p.label, function () {
                self.M.a = p.m.a; self.M.b = p.m.b; self.M.c = p.m.c;
                self.ed.inputs.a.value = p.m.a;
                self.ed.inputs.c.value = p.m.c;
                self.ed.inputs.b.value = p.m.b;
                self.ed.inputs.bMirror.value = p.m.b;
                self.draw();
            }));
        });
        body.appendChild(row1);

        var row2 = el('div', 'viz-controls');
        this.ed = symEditor(this.M, function () { self.draw(); });
        row2.appendChild(this.ed.node);
        row2.appendChild(button('gradient field', function (b) {
            self.showField = !self.showField;
            b.classList.toggle('is-active', !self.showField);
            self.draw();
        }));
        body.appendChild(row2);

        var ro = el('div', 'viz-readout');
        this.f = {
            at: readoutField(ro, 'the point x'),
            val: readoutField(ro, 'f(x) = xᵀAx'),
            closed: readoutField(ro, 'closed form  ∇f = 2Ax'),
            numeric: readoutField(ro, 'numerical derivative'),
            agree: readoutField(ro, 'largest disagreement'),
            eig: readoutField(ro, 'eigenvalues of A')
        };
        body.appendChild(ro);

        this.note = el('div', 'viz-warn');
        this.note.hidden = true;
        body.appendChild(this.note);

        body.appendChild(legend([
            [C.contour, 'level sets of f'], [C.grad, '∇f  (points uphill)'],
            [C.tangent, 'the contour through x'], [C.eig, 'eigenvector directions of A']
        ]));
        body.appendChild(el('p', 'viz-note',
            'Drag the blue point. The orange gradient is always perpendicular to ' +
            'the level set it sits on, and always points towards larger f. The ' +
            'numerical derivative is recomputed from f alone by finite differences ' +
            'and never uses the formula, so the two rows agreeing is a real check ' +
            'on ∇(xᵀAx) = 2Ax rather than a restatement of it.'));

        root.appendChild(body);

        canvas.tabIndex = 0;
        var dragging = false;
        function setFromEvent(e) {
            var r = canvas.getBoundingClientRect();
            self.x = [self.toWx(e.clientX - r.left), self.toWy(e.clientY - r.top)];
            self.draw();
        }
        canvas.addEventListener('pointerdown', function (e) {
            dragging = true; canvas.setPointerCapture(e.pointerId);
            setFromEvent(e); e.preventDefault();
        });
        canvas.addEventListener('pointermove', function (e) {
            if (dragging) { setFromEvent(e); e.preventDefault(); }
        });
        function stop() { dragging = false; }
        canvas.addEventListener('pointerup', stop);
        canvas.addEventListener('pointercancel', stop);
        canvas.addEventListener('keydown', function (e) {
            var s = e.shiftKey ? 0.25 : 0.05;
            if (e.key === 'ArrowLeft') self.x[0] -= s;
            else if (e.key === 'ArrowRight') self.x[0] += s;
            else if (e.key === 'ArrowUp') self.x[1] += s;
            else if (e.key === 'ArrowDown') self.x[1] -= s;
            else return;
            e.preventDefault();
            self.draw();
        });
    }

    QuadraticField.prototype.resize = function () {
        var w = measure(this.canvas);
        var h = Math.round(clamp(w * 0.92, 280, 440));
        this.ctx = fitCanvas(this.canvas, w, h);
        this.w = w; this.h = h;
        this.cx = w / 2; this.cy = h / 2;
        this.half = 2.6;
        this.k = Math.min(w, h) / (2 * this.half);
    };

    QuadraticField.prototype.X = function (x) { return this.cx + x * this.k; };
    QuadraticField.prototype.Y = function (y) { return this.cy - y * this.k; };
    QuadraticField.prototype.toWx = function (px) { return (px - this.cx) / this.k; };
    QuadraticField.prototype.toWy = function (py) { return (this.cy - py) / this.k; };

    QuadraticField.prototype.fval = function (x, y) {
        var M = this.M;
        return M.a * x * x + 2 * M.b * x * y + M.c * y * y;
    };

    /* the closed form under test */
    QuadraticField.prototype.gradClosed = function (x, y) {
        var M = this.M;
        return [2 * (M.a * x + M.b * y), 2 * (M.b * x + M.c * y)];
    };

    /* central differences on f, using no knowledge of the formula */
    QuadraticField.prototype.gradNumeric = function (x, y) {
        var h = 1e-5, self = this;
        return [
            (self.fval(x + h, y) - self.fval(x - h, y)) / (2 * h),
            (self.fval(x, y + h) - self.fval(x, y - h)) / (2 * h)
        ];
    };

    QuadraticField.prototype.eig = function () {
        var M = this.M;
        var tr = M.a + M.c;
        var d = Math.sqrt(Math.max(0, (M.a - M.c) * (M.a - M.c) / 4 + M.b * M.b));
        var l1 = tr / 2 + d, l2 = tr / 2 - d;
        var v1;
        if (Math.abs(M.b) > 1e-12) {
            var n = Math.hypot(M.b, l1 - M.a);
            v1 = [M.b / n, (l1 - M.a) / n];
        } else v1 = M.a >= M.c ? [1, 0] : [0, 1];
        return { l1: l1, l2: l2, v1: v1, v2: [-v1[1], v1[0]] };
    };

    QuadraticField.prototype.frame = function () {
        var ctx = this.ctx, i;
        ctx.clearRect(0, 0, this.w, this.h);
        ctx.fillStyle = C.bg;
        ctx.fillRect(0, 0, this.w, this.h);
        ctx.lineWidth = 1;
        ctx.strokeStyle = C.grid;
        ctx.beginPath();
        for (i = -2; i <= 2; i++) {
            var px = Math.round(this.X(i)) + 0.5;
            ctx.moveTo(px, 0); ctx.lineTo(px, this.h);
            var py = Math.round(this.Y(i)) + 0.5;
            ctx.moveTo(0, py); ctx.lineTo(this.w, py);
        }
        ctx.stroke();
        ctx.strokeStyle = C.axis;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(0, Math.round(this.cy) + 0.5); ctx.lineTo(this.w, Math.round(this.cy) + 0.5);
        ctx.moveTo(Math.round(this.cx) + 0.5, 0); ctx.lineTo(Math.round(this.cx) + 0.5, this.h);
        ctx.stroke();
        ctx.fillStyle = C.tick;
        ctx.font = '10px ' + SANS;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        for (i = -2; i <= 2; i++) {
            if (i === 0) continue;
            ctx.fillText(String(i), this.X(i), this.cy + 4);
        }
    };

    /* Marching squares over a cached grid: one pass of f, many levels. */
    QuadraticField.prototype.contours = function () {
        var N = 96, self = this, ctx = this.ctx;
        var lo = -this.half, hi = this.half, step = (hi - lo) / N;
        var vals = new Float64Array((N + 1) * (N + 1));
        var min = Infinity, max = -Infinity, i, j, v;
        for (j = 0; j <= N; j++) {
            for (i = 0; i <= N; i++) {
                v = this.fval(lo + i * step, lo + j * step);
                vals[j * (N + 1) + i] = v;
                if (v < min) min = v;
                if (v > max) max = v;
            }
        }
        if (!(max > min)) return;

        var levels = [];
        for (var t = 1; t <= 9; t++) levels.push(min + (max - min) * t / 10);
        /* make sure the zero level is drawn when the form is indefinite */
        if (min < 0 && max > 0) levels.push(0);

        levels.forEach(function (level) {
            var isZero = Math.abs(level) < 1e-12;
            ctx.strokeStyle = isZero ? C.zero : (level < 0 ? C.contourNeg : C.contour);
            ctx.lineWidth = isZero ? 1.4 : 1;
            ctx.beginPath();
            for (var jj = 0; jj < N; jj++) {
                for (var ii = 0; ii < N; ii++) {
                    var x0 = lo + ii * step, y0 = lo + jj * step;
                    var x1 = x0 + step, y1 = y0 + step;
                    var v00 = vals[jj * (N + 1) + ii], v10 = vals[jj * (N + 1) + ii + 1];
                    var v11 = vals[(jj + 1) * (N + 1) + ii + 1], v01 = vals[(jj + 1) * (N + 1) + ii];
                    var pts = [];
                    function cross(xa, ya, va, xb, yb, vb) {
                        if ((va > level) === (vb > level)) return;
                        var s = (level - va) / (vb - va);
                        pts.push([xa + s * (xb - xa), ya + s * (yb - ya)]);
                    }
                    cross(x0, y0, v00, x1, y0, v10);
                    cross(x1, y0, v10, x1, y1, v11);
                    cross(x1, y1, v11, x0, y1, v01);
                    cross(x0, y1, v01, x0, y0, v00);
                    for (var q = 0; q + 1 < pts.length; q += 2) {
                        ctx.moveTo(self.X(pts[q][0]), self.Y(pts[q][1]));
                        ctx.lineTo(self.X(pts[q + 1][0]), self.Y(pts[q + 1][1]));
                    }
                }
            }
            ctx.stroke();
        });
    };

    QuadraticField.prototype.arrow = function (x0, y0, x1, y1, color, width) {
        var ctx = this.ctx;
        var ax = this.X(x0), ay = this.Y(y0), bx = this.X(x1), by = this.Y(y1);
        var dx = bx - ax, dy = by - ay, len = Math.hypot(dx, dy);
        if (len < 1.5) return;
        ctx.strokeStyle = color; ctx.fillStyle = color;
        ctx.lineWidth = width || 2;
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
        var ah = Math.min(8, len * 0.35), ux = dx / len, uy = dy / len;
        ctx.beginPath();
        ctx.moveTo(bx, by);
        ctx.lineTo(bx - ah * ux + ah * 0.45 * uy, by - ah * uy - ah * 0.45 * ux);
        ctx.lineTo(bx - ah * ux - ah * 0.45 * uy, by - ah * uy + ah * 0.45 * ux);
        ctx.closePath(); ctx.fill();
    };

    QuadraticField.prototype.draw = function () {
        var ctx = this.ctx;
        this.frame();
        this.contours();

        var e = this.eig(), t = this.half * 3, self = this;
        ctx.save();
        ctx.setLineDash([5, 4]);
        ctx.strokeStyle = C.eig;
        ctx.lineWidth = 1.1;
        [e.v1, e.v2].forEach(function (v) {
            ctx.beginPath();
            ctx.moveTo(self.X(-v[0] * t), self.Y(-v[1] * t));
            ctx.lineTo(self.X(v[0] * t), self.Y(v[1] * t));
            ctx.stroke();
        });
        ctx.restore();

        if (this.showField) {
            var n = 9, span = this.half * 1.7;
            for (var i = 0; i < n; i++) {
                for (var j = 0; j < n; j++) {
                    var gx = -span / 2 + span * i / (n - 1);
                    var gy = -span / 2 + span * j / (n - 1);
                    var g = this.gradClosed(gx, gy);
                    var gl = Math.hypot(g[0], g[1]);
                    if (gl < 1e-9) continue;
                    var s = 0.22 / gl;
                    this.arrow(gx, gy, gx + g[0] * s, gy + g[1] * s, C.field, 1);
                }
            }
        }

        var x = this.x[0], y = this.x[1];
        var g = this.gradClosed(x, y);
        var gn = this.gradNumeric(x, y);
        var glen = Math.hypot(g[0], g[1]);

        if (glen > 1e-9) {
            /* the level set through x is perpendicular to the gradient there */
            var tx = -g[1] / glen, ty = g[0] / glen;
            ctx.save();
            ctx.setLineDash([4, 3]);
            ctx.strokeStyle = C.tangent;
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.moveTo(this.X(x - tx * 0.9), this.Y(y - ty * 0.9));
            ctx.lineTo(this.X(x + tx * 0.9), this.Y(y + ty * 0.9));
            ctx.stroke();
            ctx.restore();
            var sc = Math.min(1.0, 1.1 / glen);
            this.arrow(x, y, x + g[0] * sc, y + g[1] * sc, C.grad, 2.4);
        }

        ctx.beginPath();
        ctx.arc(this.X(x), this.Y(y), 6, 0, TAU);
        ctx.fillStyle = C.point; ctx.fill();
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();

        var diff = Math.max(Math.abs(g[0] - gn[0]), Math.abs(g[1] - gn[1]));
        this.f.at.textContent = '(' + fmt(x, 3) + ', ' + fmt(y, 3) + ')';
        this.f.val.textContent = fmt(this.fval(x, y), 4);
        this.f.closed.textContent = '(' + fmt(g[0], 4) + ', ' + fmt(g[1], 4) + ')';
        this.f.numeric.textContent = '(' + fmt(gn[0], 4) + ', ' + fmt(gn[1], 4) + ')';
        this.f.agree.textContent = diff < 1e-4 ? fmt(diff, 8) + '   (they agree)' : fmt(diff, 8);
        this.f.eig.textContent = fmt(e.l1, 3) + ',  ' + fmt(e.l2, 3) +
            (e.l1 > 0 && e.l2 > 0 ? '   positive definite'
             : (e.l1 < 0 && e.l2 < 0 ? '   negative definite'
                : (e.l1 * e.l2 < 0 ? '   indefinite' : '   semidefinite')));

        if (e.l1 * e.l2 < 0) {
            this.note.hidden = false;
            this.note.innerHTML = '<strong>Indefinite A.</strong> The level sets are ' +
                'hyperbolas and the origin is a saddle, not a minimum — the gradient ' +
                'still vanishes there, which is why a vanishing gradient alone never ' +
                'proves you have found a minimum. The Hessian here is 2A, and its ' +
                'eigenvalues have opposite signs.';
        } else if (e.l1 > 0 && e.l2 > 0) {
            this.note.hidden = true;
        } else {
            this.note.hidden = false;
            this.note.innerHTML = '<strong>A is not positive definite.</strong> ' +
                'f has no strict minimum: along an eigenvector with a non-positive ' +
                'eigenvalue the function never turns back up.';
        }
    };


    /* ================================================================ boot */

    function init() {
        Array.prototype.forEach.call(document.querySelectorAll('[data-viz]'), function (node) {
            if (node.getAttribute('data-viz') !== 'quadratic-field') return;
            var w = null;
            try { w = new QuadraticField(node); }
            catch (err) {
                if (window.console) console.error('viz init failed', err);
                return;
            }
            widgets.push(w);
            w.resize();
            w.draw();
        });
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
