/* =====================================================================
   Small figures and widgets for Lecture 8 (SAC and TRPO). No dependencies.

   <div class="w8-gauss" data-mode="explore|kl"></div>
       explore: one Gaussian policy N(μ, σ²); density, entropy H = ½ log(2πeσ²).
       kl:      π_old = N(μ0, σ0²) and π_new = N(μ0 + Δμ, σ0²); same Δμ, different σ0 → KL = Δμ²/(2σ0²).
   <div class="w8-soft" data-q="1,1.8,2,0" data-alpha="1"></div>
       soft greedy policy p*(a) ∝ exp(Q(a)/α) for a finite action set, with a log-scale α slider.
   <div class="w8-boltz" data-alpha="0.5" data-show="q|fit"></div>
       continuous action a ∈ [−1, 1], two-mode Q(a); Boltzmann density exp(Q/α)/Z and the
       Gaussian that minimises KL(Gaussian ‖ Boltzmann) (what the SAC actor loss does).
   <div class="w8-surrogate"></div>   true J, surrogate L (tangent at θ_old) and lower bound L − C·KL.
   <div class="w8-trust"></div>       linearised objective, KL ellipse, F⁻¹g vs g.
   <div class="w8-traj"></div>        trajectories of π_old and of a nearby / a far-away π′.
   ===================================================================== */
(function () {
  const C = { ink: "#1b1d1a", soft: "#4a4f47", faint: "#8a9086", grid: "#e4e4dc", green: "#2f5a24", green2: "#6f9a3c", orange: "#b5541c", blue: "#2b5b84" };
  const tex = (el) => window.RLDeck && RLDeck.typeset(el);
  const f = (x, d = 2) => (Math.abs(x) < 5e-13 ? 0 : x).toFixed(d);
  const stop = (el) => ["click", "mousedown", "keydown", "pointerdown"].forEach((e) => el.addEventListener(e, (ev) => ev.stopPropagation()));

  function slider(host, label, min, max, step, val, fmt, fn) {
    const l = document.createElement("label"); l.className = "w8-slider";
    l.innerHTML = `<span>${label} = <b></b></span><input type="range" min="${min}" max="${max}" step="${step}" value="${val}">`;
    const i = l.querySelector("input"), b = l.querySelector("b");
    const upd = () => { b.textContent = fmt(+i.value); fn(+i.value); };
    i.oninput = upd; host.appendChild(l); b.textContent = fmt(+val);
    return { input: i, set: (v) => { i.value = v; upd(); } };
  }
  function button(host, label, fn) { const b = document.createElement("button"); b.textContent = label; b.onclick = () => fn(b); host.appendChild(b); return b; }
  function axes(W, H, m, xr, yr, xt, yt, xlab, ylab) {
    const X = (x) => m.l + (W - m.l - m.r) * (x - xr[0]) / (xr[1] - xr[0]);
    const Y = (y) => H - m.b - (H - m.t - m.b) * (y - yr[0]) / (yr[1] - yr[0]);
    let s = "";
    yt.forEach((v) => { s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="${C.grid}"/><text x="${m.l - 6}" y="${Y(v) + 5}" font-size="14" text-anchor="end" fill="${C.faint}">${v}</text>`; });
    xt.forEach((v) => { s += `<text x="${X(v)}" y="${H - m.b + 18}" font-size="14" text-anchor="middle" fill="${C.faint}">${v}</text>`; });
    s += `<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}" stroke="${C.soft}"/>`;
    if (xlab) s += `<text x="${(m.l + W - m.r) / 2}" y="${H - 4}" font-size="16" text-anchor="middle" fill="${C.soft}">${xlab}</text>`;
    if (ylab) s += `<text x="${m.l}" y="${m.t - 8}" font-size="16" fill="${C.soft}">${ylab}</text>`;
    return { X, Y, s };
  }
  const poly = (pts, X, Y) => pts.map(([x, y]) => `${f(X(x), 1)},${f(Y(y), 1)}`).join(" ");
  const N = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
  const lin = (a, b, n) => Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));

  // ------------------------------------------------------------ Gaussian policies: density, entropy, KL
  class Gauss {
    constructor(root) {
      this.root = root; this.mode = root.dataset.mode || "explore";
      this.mu = 0; this.sig = 1; this.dmu = 1; this.sig0 = 1;
      root.classList.add("w8"); root.innerHTML = `<div class="w8-row"><div class="w8-plot"></div><div class="w8-side"><div class="w8-ctl"></div><div class="w8-info"></div></div></div>`;
      this.plot = root.querySelector(".w8-plot"); this.info = root.querySelector(".w8-info");
      const ctl = root.querySelector(".w8-ctl");
      if (this.mode === "explore") {
        slider(ctl, "mean μ", -2, 2, 0.05, 0, (v) => f(v), (v) => { this.mu = v; this.draw(); });
        slider(ctl, "std σ", 0.1, 2, 0.01, 1, (v) => f(v), (v) => { this.sig = v; this.draw(); });
      } else {
        slider(ctl, "mean shift Δμ", 0, 2, 0.05, 1, (v) => f(v), (v) => { this.dmu = v; this.draw(); });
        slider(ctl, "std σ (both)", 0.1, 2, 0.01, 1, (v) => f(v), (v) => { this.sig0 = v; this.draw(); });
      }
      stop(root); this.draw();
    }
    draw() {
      const W = 560, H = this.mode === "kl" ? 200 : 270, m = { l: 44, r: 12, t: 26, b: 42 }, xs = lin(-4, 4, 321);
      const ymax = this.mode === "explore" ? 4 : 2;
      const A = axes(W, H, m, [-4, 4], [0, ymax], [-4, -2, 0, 2, 4], this.mode === "explore" ? [0, 1, 2, 3, 4] : [0, 1, 2], "action a", "density π(a|s)");
      let s = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;display:block">` + A.s;
      const Yc = (y) => A.Y(Math.min(y, ymax));
      let h;
      if (this.mode === "explore") {
        const pk = N(this.mu, this.mu, this.sig);
        s += `<polygon points="${A.X(-4)},${A.Y(0)} ${poly(xs.map((x) => [x, Math.min(N(x, this.mu, this.sig), ymax)]), A.X, A.Y)} ${A.X(4)},${A.Y(0)}" fill="${C.green}" fill-opacity=".18" stroke="${C.green}" stroke-width="3"/>`;
        s += `<line x1="${A.X(0)}" x2="${A.X(4)}" y1="${A.Y(1)}" y2="${A.Y(1)}" stroke="${C.orange}" stroke-dasharray="5 4"/><text x="${A.X(4) - 4}" y="${A.Y(1) - 6}" font-size="14" text-anchor="end" fill="${C.orange}">density 1</text>`;
        const H_ = 0.5 * Math.log(2 * Math.PI * Math.E * this.sig ** 2);
        h = `<div>$\\pi(\\cdot|s) = \\mathcal N(${f(this.mu)},\\, ${f(this.sig)}^2)$</div>` +
          `<div>peak density $= ${f(pk)}$ ${pk > 1 ? `<span class="orange">&gt; 1: a density, not a probability</span>` : ""}</div>` +
          `<div style="margin-top:6px">entropy $\\mathcal H = \\tfrac12 \\log(2\\pi e \\sigma^2) = ${f(H_)}$</div>` +
          `<div class="muted small">${H_ < 0 ? "negative: differential entropy can be < 0" : "grows with σ, independent of μ"}</div>`;
      } else {
        const m0 = -this.dmu / 2, m1 = this.dmu / 2, sg = this.sig0;
        [[m0, C.blue, "π_old"], [m1, C.green, "π_new"]].forEach(([mu, c, l]) => {
          s += `<polyline points="${poly(xs.map((x) => [x, Math.min(N(x, mu, sg), ymax)]), A.X, A.Y)}" fill="none" stroke="${c}" stroke-width="3"/>`;
          s += `<text x="${A.X(mu)}" y="${Yc(N(mu, mu, sg)) - 8}" font-size="15" font-weight="700" text-anchor="middle" fill="${c}">${l}</text>`;
        });
        const kl = this.dmu ** 2 / (2 * sg ** 2);
        h = `<div>$D_{\\rm KL}(\\pi_{\\rm old}\\Vert\\pi_{\\rm new}) = \\Delta\\mu^2/(2\\sigma^2) =$ <b>${kl > 99 ? kl.toExponential(1) : f(kl)}</b></div>` +
          `<div class="muted small">same Δμ, smaller σ → much larger change of behaviour</div>`;
      }
      this.plot.innerHTML = s + "</svg>"; this.info.innerHTML = h; tex(this.info);
    }
  }

  // ------------------------------------------------------------ soft greedy policy for a finite action set
  class Soft {
    constructor(root) {
      this.root = root; this.Q = (root.dataset.q || "1,1.8,2,0").split(",").map(Number);
      this.alpha = parseFloat(root.dataset.alpha || "1");
      root.classList.add("w8"); root.innerHTML = `<div class="w8-row"><div class="w8-plot"></div><div class="w8-side"><div class="w8-ctl"></div><div class="w8-info"></div></div></div>`;
      this.plot = root.querySelector(".w8-plot"); this.info = root.querySelector(".w8-info");
      const ctl = root.querySelector(".w8-ctl");
      this.sl = slider(ctl, "temperature α", -2, 1.5, 0.01, Math.log10(this.alpha), (v) => f(Math.pow(10, v), Math.pow(10, v) < 0.1 ? 3 : 2), (v) => { this.alpha = Math.pow(10, v); this.draw(); });
      const bar = document.createElement("div"); bar.className = "w8-btns"; ctl.appendChild(bar);
      [0.01, 0.1, 0.5, 1, 10].forEach((a) => button(bar, `α = ${a}`, () => this.sl.set(Math.log10(a))));
      stop(root); this.draw();
    }
    draw() {
      const Q = this.Q, a = this.alpha, mx = Math.max(...Q), e = Q.map((q) => Math.exp((q - mx) / a)), Z = e.reduce((x, y) => x + y), p = e.map((x) => x / Z);
      const soft = mx + a * Math.log(Z), H = -p.reduce((t, x) => t + (x > 0 ? x * Math.log(x) : 0), 0);
      const W = 520, Hh = 280, m = { l: 44, r: 12, t: 26, b: 46 }, n = Q.length, bw = (W - m.l - m.r) / n;
      const A = axes(W, Hh, m, [0, n], [0, 1], [], [0, 0.25, 0.5, 0.75, 1], "", "p*(a)");
      let s = `<svg viewBox="0 0 ${W} ${Hh}" style="width:100%;max-width:${W}px;height:auto;display:block">` + A.s;
      p.forEach((pi, i) => {
        const x = m.l + i * bw + bw * 0.18, w = bw * 0.64, y = A.Y(pi);
        s += `<rect x="${x}" y="${y}" width="${w}" height="${A.Y(0) - y}" rx="4" fill="${Q[i] === mx ? C.green : C.green2}" opacity="${Q[i] === mx ? 1 : 0.75}"/>`;
        s += `<text x="${x + w / 2}" y="${y - 6}" font-size="15" text-anchor="middle" fill="${C.ink}">${f(pi)}</text>`;
        s += `<text x="${x + w / 2}" y="${Hh - m.b + 18}" font-size="15" text-anchor="middle" fill="${C.soft}">a${i + 1}</text><text x="${x + w / 2}" y="${Hh - m.b + 36}" font-size="14" text-anchor="middle" fill="${C.faint}">Q = ${Q[i]}</text>`;
      });
      this.plot.innerHTML = s + "</svg>";
      this.info.innerHTML = `<div>$p^\\star(a) = e^{Q(a)/\\alpha} / \\textstyle\\sum_b e^{Q(b)/\\alpha}$</div>` +
        `<div style="margin-top:6px">entropy $\\mathcal H(p^\\star) = ${f(H)}$ <span class="muted">(max $\\log ${n} = ${f(Math.log(n))}$)</span></div>` +
        `<div>soft max $\\alpha \\log \\sum_a e^{Q(a)/\\alpha} = ${f(soft)}$</div><div class="muted">$\\max_a Q(a) = ${f(mx)}$, average $= ${f(Q.reduce((x, y) => x + y) / n)}$</div>`;
      tex(this.info);
    }
  }

  // ------------------------------------------------------------ Boltzmann density vs Gaussian actor (continuous action)
  const Qc = (a) => 1.6 * Math.exp(-(((a + 0.45) / 0.18) ** 2)) + 2.0 * Math.exp(-(((a - 0.5) / 0.12) ** 2)) - 0.6 * a * a;
  class Boltz {
    constructor(root) {
      this.root = root; this.alpha = parseFloat(root.dataset.alpha || "0.3"); this.show = root.dataset.show || "fit";
      root.classList.add("w8"); root.innerHTML = `<div class="w8-row"><div class="w8-plot"></div><div class="w8-side"><div class="w8-ctl"></div><div class="w8-info"></div></div></div>`;
      this.plot = root.querySelector(".w8-plot"); this.info = root.querySelector(".w8-info");
      this.as = lin(-1, 1, 401); this.da = this.as[1] - this.as[0];
      if (this.show === "fit") {
        slider(root.querySelector(".w8-ctl"), "temperature α", -1.5, 0.5, 0.01, Math.log10(this.alpha), (v) => f(Math.pow(10, v)), (v) => { this.alpha = Math.pow(10, v); this.draw(); });
        const bb = document.createElement("div"); bb.className = "w8-btns"; root.querySelector(".w8-ctl").appendChild(bb);
        this.showQ = false; this.qBtn = button(bb, "show Q(s, ·)", () => { this.showQ = !this.showQ; this.draw(); });
      } else root.querySelector(".w8-side").style.display = "none";
      stop(root); this.draw();
    }
    // Gaussian on [−1,1] (truncated, renormalised) minimising KL(q ‖ p*) = E_q[log q − Q/α] + log Z, by grid search
    fit(lp) {
      let best = null;
      for (let mu = -0.96; mu <= 0.961; mu += 0.02) for (let ls = -3.5; ls <= 0.5; ls += 0.06) {
        const sg = Math.exp(ls); let Zq = 0; const q = this.as.map((a) => { const v = N(a, mu, sg); Zq += v * this.da; return v; });
        let kl = 0; q.forEach((v, i) => { const qq = v / Zq; if (qq > 1e-300) kl += qq * (Math.log(qq) - lp[i]) * this.da; });
        if (!best || kl < best.kl) best = { mu, sg, kl, q: q.map((v) => v / Zq) };
      }
      return best;
    }
    draw() {
      const a = this.alpha, Qv = this.as.map(Qc), mx = Math.max(...Qv);
      const W = 560, H = this.show === "fit" ? 300 : 250;
      if (this.show === "q") {
        const m = { l: 44, r: 12, t: 26, b: 42 }, A = axes(W, H, m, [-1, 1], [-1, 2.5], [-1, -0.5, 0, 0.5, 1], [-1, 0, 1, 2], "action a", "Q(s, a)");
        let s = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;display:block">` + A.s + `<polyline points="${poly(this.as.map((x, i) => [x, Qv[i]]), A.X, A.Y)}" fill="none" stroke="${C.blue}" stroke-width="3"/>`;
        s += `<text x="${A.X(-0.45)}" y="${A.Y(1.55) - 10}" font-size="15" text-anchor="middle" fill="${C.blue}">good</text><text x="${A.X(0.5)}" y="${A.Y(1.85) - 10}" font-size="15" text-anchor="middle" fill="${C.blue}">slightly better</text>`;
        this.plot.innerHTML = s + "</svg>"; return;
      }
      let Z = 0; const w = Qv.map((q) => { const v = Math.exp((q - mx) / a); Z += v * this.da; return v; }), p = w.map((v) => v / Z);
      const lp = p.map((v) => Math.log(Math.max(v, 1e-300)));
      const g = this.fit(lp), ymax = Math.max(4, Math.ceil(Math.max(...p, ...g.q)));
      const tk = Math.max(1, Math.ceil(ymax / 5)), m = { l: 44, r: 40, t: 66, b: 42 }, A = axes(W, H, m, [-1, 1], [0, ymax], [-1, -0.5, 0, 0.5, 1], lin(0, ymax, ymax + 1).filter((v) => v % tk === 0), "action a", "density");
      const cl = (y) => Math.min(y, ymax);
      let s = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;display:block">` + A.s;
      s += `<polygon points="${A.X(-1)},${A.Y(0)} ${poly(this.as.map((x, i) => [x, cl(p[i])]), A.X, A.Y)} ${A.X(1)},${A.Y(0)}" fill="${C.blue}" fill-opacity=".15" stroke="${C.blue}" stroke-width="2.5"/>`;
      s += `<polyline points="${poly(this.as.map((x, i) => [x, cl(g.q[i])]), A.X, A.Y)}" fill="none" stroke="${C.green}" stroke-width="3.5"/>`;
      if (this.showQ) { // the raw critic on a right-hand axis
        const qy = (q) => A.Y(ymax * (q + 1) / 3.5);
        [-1, 0, 1, 2].forEach((q) => { s += `<text x="${W - m.r + 6}" y="${qy(q) + 5}" font-size="13" fill="${C.orange}">${q}</text>`; });
        s += `<text x="${W - m.r + 2}" y="${m.t - 8}" font-size="15" fill="${C.orange}">Q</text>`;
        s += `<polyline points="${this.as.map((x, i) => `${f(A.X(x), 1)},${f(qy(Qv[i]), 1)}`).join(" ")}" fill="none" stroke="${C.orange}" stroke-width="2.5" stroke-dasharray="7 4"/>`;
      }
      s += `<rect x="${W - 270}" y="2" width="14" height="14" fill="${C.blue}" fill-opacity=".3" stroke="${C.blue}"/><text x="${W - 250}" y="14" font-size="15" fill="${C.ink}">Boltzmann p* ∝ exp(Q/α)</text>`;
      s += `<line x1="${W - 270}" x2="${W - 256}" y1="28" y2="28" stroke="${C.green}" stroke-width="3.5"/><text x="${W - 250}" y="33" font-size="15" fill="${C.ink}">best Gaussian actor</text>`;
      if (this.showQ) s += `<line x1="${W - 270}" x2="${W - 256}" y1="46" y2="46" stroke="${C.orange}" stroke-width="2.5" stroke-dasharray="7 4"/><text x="${W - 250}" y="51" font-size="15" fill="${C.ink}">Q(s, a), right axis</text>`;
      this.plot.innerHTML = s + "</svg>";
      this.qBtn.classList.toggle("on", this.showQ);
      let mass = 0; this.as.forEach((x, i) => { if (x < 0) mass += p[i] * this.da; });
      const e10 = (mx / a + Math.log(Z)) / Math.LN10, ex = Math.floor(e10), zs = e10 < 4 ? f(Math.pow(10, e10)) : `${f(Math.pow(10, e10 - ex))} \\times 10^{${ex}}`;
      this.info.innerHTML = `<div>$Z(s) = \\int_{-1}^{1} e^{Q(s,b)/\\alpha}\\,db \\approx ${zs}$ <span class="muted small">(numerical, 401-point grid)</span></div>` +
        `<div>$p^\\star$ mass on the left mode: ${f(100 * mass, 0)}%</div>` +
        `<div>best Gaussian: $\\mu = ${f(g.mu)}$, $\\sigma = ${f(g.sg)}$, $D_{\\rm KL}(\\pi_\\theta \\Vert p^\\star) = ${f(g.kl)}$</div>`;
      tex(this.info);
    }
  }

  // ------------------------------------------------------------ static sketches
  function surrogate(root) {
    const W = 620, H = 330, m = { l: 30, r: 16, t: 20, b: 40 }, t0 = 0.0, xs = lin(-1, 1.6, 300);
    const J = (t) => 1 + 0.9 * t - 0.75 * t * t + 0.12 * Math.sin(5 * t) * t * t;   // true objective
    const dJ = (t) => (J(t + 1e-5) - J(t - 1e-5)) / 2e-5;
    const L = (t) => J(t0) + dJ(t0) * (t - t0) - 0.1 * (t - t0) ** 2;               // surrogate: same value and slope at θ_old
    const Cc = 0.9, M = (t) => L(t) - Cc * (t - t0) ** 2;                            // lower bound  L − C·KL, KL ≈ (θ−θ_old)²
    const A = axes(W, H, m, [-1, 1.6], [-0.2, 1.8], [], [], "policy parameter θ", "");
    let s = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;display:block">` + A.s;
    let tb = xs[0]; xs.forEach((t) => { if (M(t) > M(tb)) tb = t; });
    s += `<polyline points="${poly(xs.map((t) => [t, J(t)]), A.X, A.Y)}" fill="none" stroke="${C.ink}" stroke-width="3"/>`;
    s += `<polyline points="${poly(xs.map((t) => [t, L(t)]), A.X, A.Y)}" fill="none" stroke="${C.blue}" stroke-width="3" stroke-dasharray="8 5"/>`;
    s += `<line x1="${A.X(t0)}" x2="${A.X(t0)}" y1="${A.Y(-0.2)}" y2="${A.Y(J(t0))}" stroke="${C.faint}" stroke-dasharray="3 3"/><circle cx="${A.X(t0)}" cy="${A.Y(J(t0))}" r="6" fill="#fff" stroke="${C.ink}" stroke-width="2.5"/>`;
    s += `<text x="${A.X(t0)}" y="${H - m.b + 18}" font-size="16" text-anchor="middle" fill="${C.ink}">θ_old</text>`;
    s += `<line x1="40" x2="70" y1="22" y2="22" stroke="${C.ink}" stroke-width="3"/><text x="78" y="27" font-size="16" fill="${C.ink}" font-weight="700">true J(θ)</text>`;
    s += `<line x1="40" x2="70" y1="46" y2="46" stroke="${C.blue}" stroke-width="3" stroke-dasharray="8 5"/><text x="78" y="51" font-size="16" fill="${C.blue}" font-weight="700">surrogate L(θ)</text>`;
    s += `<g class="fragment"><polyline points="${poly(xs.filter((t) => M(t) > -0.2).map((t) => [t, M(t)]), A.X, A.Y)}" fill="none" stroke="${C.green}" stroke-width="3"/><line x1="40" x2="70" y1="70" y2="70" stroke="${C.green}" stroke-width="3"/><text x="78" y="75" font-size="16" fill="${C.green}" font-weight="700">lower bound L(θ) − C·KL</text>`;
    s += `<line x1="${A.X(tb)}" x2="${A.X(tb)}" y1="${A.Y(-0.2)}" y2="${A.Y(J(tb))}" stroke="${C.green}" stroke-dasharray="3 3"/><circle cx="${A.X(tb)}" cy="${A.Y(M(tb))}" r="5.5" fill="${C.green}"/><circle cx="${A.X(tb)}" cy="${A.Y(J(tb))}" r="5.5" fill="${C.ink}"/>`;
    s += `<text x="${A.X(tb)}" y="${H - m.b + 18}" font-size="16" text-anchor="middle" fill="${C.green}">θ_new</text></g>`;
    root.innerHTML = s + "</svg>";
  }
  function trust(root) {
    const W = 520, H = 400, cx = 230, cy = 230, sc = 105;
    // F = R diag(1/a², 1/b²) Rᵀ scaled; ellipse {Δ: ½ΔᵀFΔ ≤ δ}: semi-axes a, b along angle φ
    const a = 1.5, b = 0.55, ph = -0.5, g = [1, 0.75];
    const Ft = [[Math.cos(ph) ** 2 / a ** 2 + Math.sin(ph) ** 2 / b ** 2, Math.cos(ph) * Math.sin(ph) * (1 / a ** 2 - 1 / b ** 2)], [0, 0]];
    Ft[1][0] = Ft[0][1]; Ft[1][1] = Math.sin(ph) ** 2 / a ** 2 + Math.cos(ph) ** 2 / b ** 2;
    const det = Ft[0][0] * Ft[1][1] - Ft[0][1] ** 2, Fi = [[Ft[1][1] / det, -Ft[0][1] / det], [-Ft[0][1] / det, Ft[0][0] / det]];
    const ng = [Fi[0][0] * g[0] + Fi[0][1] * g[1], Fi[1][0] * g[0] + Fi[1][1] * g[1]];
    const k = 1 / Math.sqrt(g[0] * ng[0] + g[1] * ng[1]), ds = [k * ng[0], k * ng[1]];      // boundary point (δ normalised)
    const ge = Math.hypot(...g), ge1 = [g[0] / ge, g[1] / ge];
    const ke = 1 / Math.sqrt(ge1[0] * (Ft[0][0] * ge1[0] + Ft[0][1] * ge1[1]) + ge1[1] * (Ft[1][0] * ge1[0] + Ft[1][1] * ge1[1])), de = [ke * ge1[0], ke * ge1[1]];
    const P = (v) => [cx + sc * v[0], cy - sc * v[1]];
    let s = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;display:block"><defs><marker id="w8a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="${C.ink}"/></marker><marker id="w8b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="${C.green}"/></marker><marker id="w8c" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="${C.faint}"/></marker></defs>`;
    // level lines of the linear objective gᵀΔ
    for (let c = -2; c <= 3; c++) { const n = [g[0] / ge, g[1] / ge], o = [n[0] * c * 0.6, n[1] * c * 0.6], t = [-n[1], n[0]], p1 = P([o[0] - 3 * t[0], o[1] - 3 * t[1]]), p2 = P([o[0] + 3 * t[0], o[1] + 3 * t[1]]);
      s += `<line x1="${p1[0]}" y1="${p1[1]}" x2="${p2[0]}" y2="${p2[1]}" stroke="${C.grid}" stroke-width="1.5"/>`; }
    s += `<ellipse cx="${cx}" cy="${cy}" rx="${a * sc * Math.SQRT2 / Math.SQRT2}" ry="${b * sc}" transform="rotate(${-ph * 180 / Math.PI} ${cx} ${cy})" fill="${C.blue}" fill-opacity=".12" stroke="${C.blue}" stroke-width="2.5"/>`;
    const pe = P(de), pg = P([ge1[0] * 1.6, ge1[1] * 1.6]), pn = P(ds);
    s += `<line x1="${cx}" y1="${cy}" x2="${pg[0]}" y2="${pg[1]}" stroke="${C.faint}" stroke-width="3" marker-end="url(#w8c)"/><text x="${pg[0] + 6}" y="${pg[1] - 4}" font-size="17" fill="${C.soft}" font-weight="700">g</text>`;
    s += `<circle cx="${pe[0]}" cy="${pe[1]}" r="5" fill="#fff" stroke="${C.faint}" stroke-width="2"/>`;
    s += `<line x1="${cx}" y1="${cy}" x2="${pn[0]}" y2="${pn[1]}" stroke="${C.green}" stroke-width="4" marker-end="url(#w8b)"/><text x="${pn[0] + 8}" y="${pn[1] + 18}" font-size="17" fill="${C.green}" font-weight="700">Δ* ∝ F⁻¹g</text>`;
    s += `<circle cx="${cx}" cy="${cy}" r="5" fill="${C.ink}"/><text x="${cx - 10}" y="${cy + 22}" font-size="16" text-anchor="end" fill="${C.ink}">θ_old</text>`;
    s += `<text x="16" y="${H - 34}" font-size="15" fill="${C.blue}">ellipse: ½ ΔᵀFΔ ≤ δ  (policies within KL δ)</text><text x="16" y="${H - 12}" font-size="15" fill="${C.faint}">grey lines: level sets of gᵀΔ (linearised surrogate)</text>`;
    root.innerHTML = s + "</svg>";
  }
  function traj(root) {
    const W = 560, H = 250; let s = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;display:block">`;
    const r = (k) => { let x = Math.sin(k * 12.9898) * 43758.5453; return x - Math.floor(x); };
    const path = (seed, drift, c, w, op, dash) => { let y = 125, d = `M30,${y}`; for (let i = 1; i <= 25; i++) { y += (r(seed * 100 + i) - 0.5) * 18 + drift * i * 0.35; d += ` L${30 + i * 20},${Math.max(12, Math.min(H - 12, y)).toFixed(1)}`; } return `<path d="${d}" fill="none" stroke="${c}" stroke-width="${w}" opacity="${op}" ${dash ? 'stroke-dasharray="5 4"' : ""}/>`; };
    for (let k = 0; k < 5; k++) s += path(k + 1, 0, C.blue, 2.2, 0.8);
    s += `<g class="fragment">`; for (let k = 0; k < 5; k++) s += path(k + 11, 0.12, C.green, 2.2, 0.85, true); s += `</g>`;
    s += `<g class="fragment">`; for (let k = 0; k < 5; k++) s += path(k + 21, k % 2 ? 1.1 : -1.1, C.orange, 2.2, 0.85, true); s += `</g>`;
    s += `<circle cx="30" cy="125" r="6" fill="${C.ink}"/><text x="24" y="150" font-size="15" text-anchor="middle" fill="${C.ink}">s₀</text><text x="${W - 4}" y="${H - 4}" font-size="15" text-anchor="end" fill="${C.faint}">time →</text>`;
    s += `<text x="40" y="20" font-size="15" fill="${C.blue}" font-weight="700">π (data)</text><text class="fragment" x="160" y="20" font-size="15" fill="${C.green}" font-weight="700">π′ close to π</text><text class="fragment" x="310" y="20" font-size="15" fill="${C.orange}" font-weight="700">π′ far from π</text>`;
    root.innerHTML = s + "</svg>";
  }


  // ------------------------------------------------------------ the cart-pole actor: mu_theta(s) and pi_theta(.|s)
  // Real SAC actors from the notebook (balance task), exported in assets/l8-cartpole-actor.js.
  class CPActor {
    constructor(root) {
      this.root = root; this.P = window.L8_CARTPOLE_ACTORS; if (!this.P) { root.textContent = "(actor file missing)"; return; }
      this.keys = Object.keys(this.P); this.k = root.dataset.snapshot || this.keys[this.keys.length - 1]; this.th = parseFloat(root.dataset.theta || "0");
      root.classList.add("w8"); root.innerHTML = `<div class="w8-cp"><div class="w8-cp-left"><div class="w8-cp-cart"></div><div class="w8-ctl"></div><div class="w8-btns"></div></div><div class="w8-cp-mu"></div><div class="w8-cp-pi"></div></div>`;
      this.cart = root.querySelector(".w8-cp-cart"); this.muEl = root.querySelector(".w8-cp-mu"); this.piEl = root.querySelector(".w8-cp-pi");
      slider(root.querySelector(".w8-ctl"), "angle θ", -20, 20, 0.5, this.th, (v) => `${f(v, 1)}°`, (v) => { this.th = v; this.draw(); });
      const bb = root.querySelector(".w8-btns"); const lab = document.createElement("span"); lab.textContent = "SAC steps:"; lab.style.cssText = "font-size:15px;align-self:center"; bb.appendChild(lab);
      this.btn = {}; this.keys.forEach((k) => { this.btn[k] = button(bb, `${+k / 1000}k`, () => { this.k = k; this.draw(); }); });
      stop(root); this.draw();
    }
    net(thDeg) { // returns [mu, sigma] for s = (0, 0, th, 0)
      const t = thDeg * Math.PI / 180; let x = [0, 0, Math.cos(t), Math.sin(t), 0];
      const L = this.P[this.k];
      L.forEach(([W, b], i) => { const y = b.slice(); for (let j = 0; j < y.length; j++) { let a = y[j]; for (let r = 0; r < x.length; r++) a += x[r] * W[r][j]; y[j] = i < L.length - 1 ? Math.max(0, a) : a; } x = y; });
      return [x[0], Math.exp(-10 + 12 / (1 + Math.exp(-x[1])))];
    }
    draw() {
      Object.entries(this.btn).forEach(([k, b]) => b.classList.toggle("on", k === this.k));
      const [mu, sg] = this.net(this.th), am = Math.tanh(mu);
      // cart-pole at the selected state, with the mean force
      { const W = 300, H = 170, cx = 150, y0 = 128, L = 92, t = this.th * Math.PI / 180, px = cx + L * Math.sin(t), py = y0 - 12 - L * Math.cos(t);
        let s = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;display:block"><defs><marker id="cpm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="${C.orange}"/></marker></defs>`;
        s += `<line x1="10" x2="${W - 10}" y1="${y0 + 14}" y2="${y0 + 14}" stroke="${C.ink}" stroke-width="2"/>`;
        s += `<line x1="${cx}" x2="${cx}" y1="${y0 - 12}" y2="${y0 - 12 - L - 6}" stroke="${C.faint}" stroke-dasharray="3 3"/>`;
        s += `<rect x="${cx - 30}" y="${y0 - 12}" width="60" height="26" rx="3" fill="${C.blue}"/>`;
        s += `<line x1="${cx}" y1="${y0 - 12}" x2="${px}" y2="${py}" stroke="${C.orange}" stroke-width="7" stroke-linecap="round"/>`;
        const fl = 90 * Math.abs(am), sgn = Math.sign(am) || 1, xe = cx - sgn * 34, xs = xe - sgn * fl;
        if (fl > 3) s += `<line x1="${xs}" y1="${y0 + 1}" x2="${xe}" y2="${y0 + 1}" stroke="${C.orange}" stroke-width="4" marker-end="url(#cpm)"/><text x="${(xs + xe) / 2}" y="${y0 - 8}" font-size="14" text-anchor="middle" fill="${C.orange}">F = 10 tanh μ</text>`;
        s += `<text x="12" y="22" font-size="16" fill="${C.ink}" font-style="italic">θ = ${f(this.th, 1)}°</text>`;
        this.cart.innerHTML = s + "</svg>"; }
      // mean action and ±σ band as a function of θ
      { const W = 400, H = 350, m = { l: 46, r: 12, t: 26, b: 44 }, ths = lin(-20, 20, 161);
        const A = axes(W, H, m, [-20, 20], [-1, 1], [-20, -12, 0, 12, 20], [-1, -0.5, 0, 0.5, 1], "angle θ (degrees)", "action a");
        let s = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;display:block">`;
        [[-20, -12], [12, 20]].forEach(([a, b]) => { s += `<rect x="${A.X(a)}" y="${m.t}" width="${A.X(b) - A.X(a)}" height="${H - m.t - m.b}" fill="${C.grid}" opacity=".6"/>`; });
        s += A.s;
        const v = ths.map((t) => this.net(t));
        const up = ths.map((t, i) => [t, Math.tanh(v[i][0] + v[i][1])]), lo = ths.map((t, i) => [t, Math.tanh(v[i][0] - v[i][1])]).reverse();
        s += `<polygon points="${poly(up.concat(lo), A.X, A.Y)}" fill="${C.green}" opacity=".18"/>`;
        s += `<polyline points="${poly(ths.map((t, i) => [t, Math.tanh(v[i][0])]), A.X, A.Y)}" fill="none" stroke="${C.green}" stroke-width="3.5"/>`;
        s += `<line x1="${A.X(this.th)}" x2="${A.X(this.th)}" y1="${m.t}" y2="${H - m.b}" stroke="${C.ink}" stroke-dasharray="4 3"/><circle cx="${A.X(this.th)}" cy="${A.Y(am)}" r="6" fill="${C.green}" stroke="#fff" stroke-width="2"/>`;
        s += `<text x="${A.X(-16)}" y="${A.Y(0.85)}" font-size="16" fill="${C.green}" font-weight="700">tanh μ_θ(s)</text><text x="${A.X(-16)}" y="${A.Y(0.85) + 20}" font-size="14" fill="${C.green}" opacity=".8">± σ_θ(s)</text>`;
        this.muEl.innerHTML = s + "</svg>"; }
      // density of the squashed Gaussian at the selected state
      { const W = 340, H = 350, m = { l: 40, r: 12, t: 26, b: 44 }, as = lin(-0.995, 0.995, 400);
        const dens = as.map((a) => { const z = 0.5 * Math.log((1 + a) / (1 - a)); return N(z, mu, sg) / (1 - a * a); });
        const ymax = Math.min(6, Math.max(1.5, Math.ceil(Math.max(...dens) * 1.1)));
        const A = axes(W, H, m, [-1, 1], [0, ymax], [-1, -0.5, 0, 0.5, 1], lin(0, ymax, ymax + 1), "action a", "π_θ(a | s)");
        let s = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;display:block">` + A.s;
        s += `<polygon points="${A.X(-0.995)},${A.Y(0)} ${poly(as.map((a, i) => [a, Math.min(dens[i], ymax)]), A.X, A.Y)} ${A.X(0.995)},${A.Y(0)}" fill="${C.green}" fill-opacity=".2" stroke="${C.green}" stroke-width="3"/>`;
        s += `<line x1="${A.X(am)}" x2="${A.X(am)}" y1="${m.t}" y2="${H - m.b}" stroke="${C.green}" stroke-dasharray="4 3"/>`;
        if (Math.max(...dens) > ymax) s += `<text x="${W - m.r}" y="${m.t - 8}" font-size="13" text-anchor="end" fill="${C.faint}">peak off scale</text>`;
        this.piEl.innerHTML = s + "</svg>"; }
    }
  }


  // ------------------------------------------------------------ weaknesses slide: two small figures
  function cpNet(L, thDeg) { // cart-pole actor at s = (0, 0, th, 0): [mu, sigma]
    const t = thDeg * Math.PI / 180; let x = [0, 0, Math.cos(t), Math.sin(t), 0];
    L.forEach(([W, b], i) => { const y = b.slice(); for (let j = 0; j < y.length; j++) { let a = y[j]; for (let r = 0; r < x.length; r++) a += x[r] * W[r][j]; y[j] = i < L.length - 1 ? Math.max(0, a) : a; } x = y; });
    return [x[0], Math.exp(-10 + 12 / (1 + Math.exp(-x[1])))];
  }
  const sqDens = (a, mu, sg) => { const z = 0.5 * Math.log((1 + a) / (1 - a)); return N(z, mu, sg) / (1 - a * a); };
  function localGrad(root) { // the gradient is a tangent: a direction, not a safe step length
    const W = 300, H = 170, m = { l: 14, r: 10, t: 12, b: 26 }, xs = lin(-1, 2.2, 200);
    const J = (t) => 1.2 - 0.9 * (t - 0.6) ** 2, t0 = -0.2, g = -1.8 * (t0 - 0.6), t1 = t0 + 1.25 * g;
    const A = axes(W, H, m, [-1, 2.2], [-1.2, 1.4], [], [], "", "");
    let s = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;display:block"><defs><marker id="lgA" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="${C.orange}"/></marker></defs>` + A.s;
    s += `<polyline points="${poly(xs.map((t) => [t, J(t)]), A.X, A.Y)}" fill="none" stroke="${C.ink}" stroke-width="2.5"/>`;
    s += `<polyline points="${poly([[-0.9, J(t0) + g * (-0.9 - t0)], [0.75, J(t0) + g * (0.75 - t0)]], A.X, A.Y)}" fill="none" stroke="${C.blue}" stroke-width="2" stroke-dasharray="6 4"/>`;
    s += `<circle cx="${A.X(t0)}" cy="${A.Y(J(t0))}" r="5" fill="#fff" stroke="${C.ink}" stroke-width="2"/><circle cx="${A.X(t1)}" cy="${A.Y(J(t1))}" r="5" fill="${C.orange}"/>`;
    s += `<line x1="${A.X(t0)}" y1="${A.Y(-1.05)}" x2="${A.X(t1)}" y2="${A.Y(-1.05)}" stroke="${C.orange}" stroke-width="2.5" marker-end="url(#lgA)"/>`;
    s += `<text x="${A.X(t0)}" y="${H - 6}" font-size="13" text-anchor="middle" fill="${C.ink}">θ_k</text><text x="${A.X(t1)}" y="${H - 6}" font-size="13" text-anchor="middle" fill="${C.orange}">θ_k + α∇J</text>`;
    s += `<text x="${A.X(1.95)}" y="${A.Y(J(1.95)) - 8}" font-size="13" text-anchor="start" fill="${C.ink}">J(θ)</text><text x="${A.X(-0.85)}" y="${A.Y(J(t0) + g * (-0.85 - t0)) + 16}" font-size="12" fill="${C.blue}">tangent</text>`;
    root.innerHTML = s + "</svg>";
  }
  function reuse(root) { // a batch from an old policy, seen by the current one (real cart-pole actors)
    const P = window.L8_CARTPOLE_ACTORS; if (!P) return;
    const th = parseFloat(root.dataset.theta || "3"), [m0, s0] = cpNet(P["2000"], th), [m1, s1] = cpNet(P["20000"], th);
    const W = 330, H = 175, m = { l: 14, r: 10, t: 22, b: 38 }, as = lin(-0.995, 0.995, 300);
    const d0 = as.map((a) => sqDens(a, m0, s0)), d1 = as.map((a) => sqDens(a, m1, s1)), ymax = Math.min(4, Math.max(...d0, ...d1) * 1.05);
    const A = axes(W, H, m, [-1, 1], [0, ymax], [-1, 0, 1], [], "action a", "");
    let s = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;display:block">` + A.s;
    s += `<polygon points="${A.X(-0.995)},${A.Y(0)} ${poly(as.map((a, i) => [a, Math.min(d1[i], ymax)]), A.X, A.Y)} ${A.X(0.995)},${A.Y(0)}" fill="${C.green}" fill-opacity=".18" stroke="${C.green}" stroke-width="2.5"/>`;
    s += `<polyline points="${poly(as.map((a, i) => [a, d0[i]]), A.X, A.Y)}" fill="none" stroke="${C.blue}" stroke-width="2.5" stroke-dasharray="6 4"/>`;
    let u = 12345; const rnd = () => { u = (u * 1103515245 + 12345) % 2147483648; return u / 2147483648; };
    for (let i = 0; i < 24; i++) { const e = Math.sqrt(-2 * Math.log(Math.max(1e-9, rnd()))) * Math.cos(2 * Math.PI * rnd()), a = Math.tanh(m0 + s0 * e);
      s += `<circle cx="${A.X(a)}" cy="${A.Y(0) + 9}" r="3.2" fill="${C.blue}" opacity=".75"/>`; }
    s += `<text x="${W - m.r}" y="14" font-size="13" text-anchor="end" fill="${C.green}" font-weight="700">current π (20k steps)</text>`;
    s += `<text x="${m.l}" y="14" font-size="13" fill="${C.blue}" font-weight="700">batch from old π (2k)</text>`;
    root.innerHTML = s + "</svg>";
  }


  // ------------------------------------------------------------ two kinds of regularisation, as a drawing
  function twoReg(root) {
    const side = root.dataset.side;   // "sac" | "trpo"
    const W = 500, H = 270, m = { l: 20, r: 14, t: 16, b: 36 }, xs = lin(0, 1, 300);
    const J = (x) => 2.0 * Math.exp(-(((x - 0.28) / 0.08) ** 2)) + 1.55 * Math.exp(-(((x - 0.7) / 0.18) ** 2));
    const A = axes(W, H, m, [0, 1], [0, 3.3], [], [], "", "");
    let s = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;display:block"><defs><marker id="trA${side}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="${C.blue}"/></marker></defs>` + A.s;
    s += `<text x="${m.l}" y="${H - 8}" font-size="14" fill="${C.faint}">← more deterministic</text><text x="${W - m.r}" y="${H - 8}" font-size="14" text-anchor="end" fill="${C.faint}">more random →</text><text x="${W / 2}" y="${H - 8}" font-size="15" text-anchor="middle" fill="${C.soft}">policy</text>`;
    s += `<polyline points="${poly(xs.map((x) => [x, J(x)]), A.X, A.Y)}" fill="none" stroke="${C.ink}" stroke-width="3"/>`;
    let xb = 0; xs.forEach((x) => { if (J(x) > J(xb)) xb = x; });
    s += `<circle cx="${A.X(xb)}" cy="${A.Y(J(xb))}" r="6" fill="${C.ink}"/><text x="${A.X(xb) - 10}" y="${A.Y(J(xb)) - 6}" font-size="16" text-anchor="end" fill="${C.ink}" font-weight="700">J</text>`;
    if (side === "sac") {
      const Ja = (x) => J(x) + 1.15 * x;
      let xa = 0; xs.forEach((x) => { if (Ja(x) > Ja(xa)) xa = x; });
      s += `<polyline points="${poly(xs.map((x) => [x, Ja(x)]), A.X, A.Y)}" fill="none" stroke="${C.green}" stroke-width="3.5"/>`;
      s += `<circle cx="${A.X(xa)}" cy="${A.Y(Ja(xa))}" r="7" fill="${C.green}"/><text x="${A.X(xa)}" y="${A.Y(Ja(xa)) - 14}" font-size="16" text-anchor="middle" fill="${C.green}" font-weight="700">J_α = J + α·entropy</text>`;
      s += `<line x1="${A.X(xb) + 8}" y1="${A.Y(J(xb)) + 10}" x2="${A.X(xa) - 12}" y2="${A.Y(Ja(xa)) + 6}" stroke="${C.green}" stroke-width="2" stroke-dasharray="5 4" marker-end="url(#trA${side})"/>`;
      s += `<text x="${(A.X(xb) + A.X(xa)) / 2}" y="${(A.Y(J(xb)) + A.Y(Ja(xa))) / 2 + 2}" font-size="14" text-anchor="middle" fill="${C.green}" transform="rotate(-7 ${(A.X(xb) + A.X(xa)) / 2} ${(A.Y(J(xb)) + A.Y(Ja(xa))) / 2})" dy="-6">the optimum moves</text>`;
    } else {
      const r = 0.05; let x = 0.1; const steps = [x];
      for (let k = 0; k < 12; k++) { let best = x; lin(Math.max(0, x - r), Math.min(1, x + r), 80).forEach((z) => { if (J(z) > J(best)) best = z; }); if (Math.abs(best - x) < 1e-3) break; x = best; steps.push(x); }
      steps.slice(0, -1).forEach((x) => { s += `<line x1="${A.X(Math.max(0, x - r))}" x2="${A.X(x + r)}" y1="${A.Y(J(x))}" y2="${A.Y(J(x))}" stroke="${C.blue}" stroke-width="6" opacity=".25" stroke-linecap="round"/>`; });
      for (let k = 0; k < steps.length - 1; k++) s += `<line x1="${A.X(steps[k])}" y1="${A.Y(J(steps[k]))}" x2="${A.X(steps[k + 1])}" y2="${A.Y(J(steps[k + 1]))}" stroke="${C.blue}" stroke-width="2.5" marker-end="url(#trA${side})"/>`;
      steps.forEach((x) => { s += `<circle cx="${A.X(x)}" cy="${A.Y(J(x))}" r="4" fill="#fff" stroke="${C.blue}" stroke-width="2"/>`; });
      s += `<text x="${A.X(steps[0]) - 4}" y="${A.Y(J(steps[0])) - 8}" font-size="15" text-anchor="end" fill="${C.blue}">π₀</text>`;
      s += `<text x="${A.X(0.42)}" y="${A.Y(2.6)}" font-size="15" fill="${C.blue}">each step: KL(π_k ‖ π_k+1) ≤ δ</text><text x="${A.X(0.42)}" y="${A.Y(2.6) + 20}" font-size="14" fill="${C.faint}">bars: the trust regions</text>`;
    }
    root.innerHTML = s + "</svg>";
  }
  const css = `.w8 { font-family: var(--font-text); }
    .w8-row { display: flex; flex-wrap: wrap; gap: 6px 32px; align-items: flex-start; }
    .w8-plot { flex: 1 1 420px; min-width: 0; }
    .w8-side { flex: 1 1 240px; min-width: 0; font-size: 18px; }
    .w8-ctl { display: flex; flex-direction: column; gap: 4px; margin-bottom: 6px; }
    .w8-wide .w8-ctl { flex-direction: row; flex-wrap: wrap; gap: 4px 24px; }
    .w8-slider { display: flex; align-items: center; gap: 10px; font-size: 18px; }
    .w8-slider span { min-width: 170px; }
    .w8-slider input { width: 180px; accent-color: var(--accent); }
    .w8-btns { display: flex; flex-wrap: wrap; gap: 6px; }
    .w8 button { font: 600 15px var(--font-text); padding: 4px 10px; border-radius: 8px; border: 1.5px solid var(--accent); background: #fff; color: var(--accent); cursor: pointer; }
    .w8 button:hover { background: var(--accent-bg); }
    .w8-info > div { margin: 2px 0; }
    .w8 svg text { font-family: var(--font-text); }
    .w8-cp { display: grid; grid-template-columns: 300px minmax(0,400px) minmax(0,340px); gap: 26px; align-items: start; }
    .w8-cp-left .w8-slider span { min-width: 110px; white-space: nowrap; }
    .w8-cp-left .w8-slider input { width: 150px; }
    .w8 button.on { background: var(--accent); color: #fff; }
    .w8-cp-left .w8-btns { margin-top: 6px; }`;
  const st = document.createElement("style"); st.textContent = css; document.head.appendChild(st);
  document.querySelectorAll(".w8-gauss").forEach((d) => new Gauss(d));
  document.querySelectorAll(".w8-soft").forEach((d) => new Soft(d));
  document.querySelectorAll(".w8-boltz").forEach((d) => new Boltz(d));
  document.querySelectorAll(".w8-surrogate").forEach(surrogate);
  document.querySelectorAll(".w8-trust").forEach(trust);
  document.querySelectorAll(".w8-traj").forEach(traj);
  document.querySelectorAll(".w8-tworeg").forEach(twoReg);
  document.querySelectorAll(".w8-localgrad").forEach(localGrad);
  document.querySelectorAll(".w8-reuse").forEach(reuse);
  document.querySelectorAll(".w8-cpactor").forEach((d) => new CPActor(d));
})();
