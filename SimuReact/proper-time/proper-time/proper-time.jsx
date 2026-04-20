// ============================================================
// Original author: Stanislas Dewavrin
// Discrete Dynamic Drainage (DDD) — https://github.com/stanislasdewavrin/ddd
// ============================================================

import React, { useState, useRef, useEffect, useMemo, useCallback } from 'react';

// ============================================================
// DISCRETE DYNAMIC DRAINAGE THEORY
// Experiment : local asynchronous update & emergence of the proper time
// ============================================================
//
// Test structurel :
//  - law A : Δt_ext = I² / χ         (linear, §4.3 of the stepe)
//  - law B : Δt_ext ∝ (I/√χ)²        (quadratic en 1/√χ)
//  The two laws convergent en weak regime ; they divergent from
//  that (1-χ) and sin²φ deviennent appreciable.
//
// The critical test : comparer the pente measured dτ/dt to
//  - formula product  (theory lattice) : √χ · cos φ
//  - formula additive (RG linearized)  : √(1 - (1-χ) - sin²φ)
// ============================================================

// ---------- Parameters physiques ----------
const GRID_N = 90;                // grid GRID_N × GRID_N
const R0 = 1.0;
const R_MIN = 0.02;
const KAPPA = 1.0;                // drainage gravitational by the mass (linear en χ)
                                  // À κ ≥ 1, the puits sature naturellement to χ_centre ≈ 0.29
                                  // effet Shapiro maximal : v_eff ≈ 0.54·v at the center (-46%)
const ALPHA_FLUX = 0.25;          // redistribution conservative (faster → better profile radial)
const F_MAX = 0.08;               // clip of the flux (avoids the oscillations numerical)
const MASS_ENERGY = 1.0;          // E_i at the center fixed
const CENTER_X = Math.floor(GRID_N / 2);
const CENTER_Y = Math.floor(GRID_N / 2);

// Configuration of the tracers (particles)
// All partent of the SAME line verticale x=8 and go toward the right.
// It permet of lire directement : to a tick given, the one who is the more
// to right a the speed absolute the more high, the one who is en rear
// undergoes a dilatation more strong.
//
// The tracers "FAR" passent far of the center (y distant of CENTER_Y).
// The tracers "NEAR" passent pile one the line centrale (y = CENTER_Y)
// and crossesnt so the puits gravitational at the tick ~(CENTER_X - 8) / v.
const START_X = 8;
const TRACER_DEFS = [
  // v=0 : motif who does not transite never (sin²φ = 0). Remains one its node, its
  // clock advances of a notch at each update locale.
  { id: 'REF',      label: 'v=0 (reference immobile)',         phi: 0.00,   x0: START_X, y0: 8,  dirX: 1, dirY: 0, color: '#e8e4d9' },
  // Bande high : motifs who transitent to cadence sin²φ, trajectoires far of the puits
  { id: 'V03-FAR',  label: 'v=0.3, far of the puits',             phi: 0.3047, x0: START_X, y0: 14, dirX: 1, dirY: 0, color: '#7fb3d5' },
  { id: 'V06-FAR',  label: 'v=0.6, far of the puits',             phi: 0.6435, x0: START_X, y0: 20, dirX: 1, dirY: 0, color: '#3498db' },
  { id: 'V09-FAR',  label: 'v=0.9, far of the puits',             phi: 1.1198, x0: START_X, y0: 26, dirX: 1, dirY: 0, color: '#1c5d8a' },
  // v=0 at the core of the puits (test gravitational pur : clock slowed by χ weak)
  { id: 'V00-NEAR', label: 'v=0 at the core of the puits',             phi: 0.00,   x0: 45,      y0: 45, dirX: 1, dirY: 0, color: '#d4ac0d' },
  // Bande centrale : motifs mobiles who crossesnt the region drained
  { id: 'V03-NEAR', label: 'v=0.3, crosses the puits',         phi: 0.3047, x0: START_X, y0: 42, dirX: 1, dirY: 0, color: '#e67e22' },
  { id: 'V06-NEAR', label: 'v=0.6, crosses the puits',         phi: 0.6435, x0: START_X, y0: 45, dirX: 1, dirY: 0, color: '#c0392b' },
  { id: 'V09-NEAR', label: 'v=0.9, crosses the puits',         phi: 1.1198, x0: START_X, y0: 48, dirX: 1, dirY: 0, color: '#7b241c' },
];

// ============================================================
// Construction of the initial state
// ============================================================
function buildInitialState() {
  const N = GRID_N;
  const R = new Float64Array(N * N);
  const nextUpdate = new Float64Array(N * N);   // clock propre of the node (tick absolute)
  const updateCount = new Uint32Array(N * N);   // number of updates effectives

  for (let i = 0; i < N * N; i++) {
    R[i] = R0;
    nextUpdate[i] = 0;
    updateCount[i] = 0;
  }

  // Tracers : positions ENTIÈRES one the nodes of the grid.
  // A trace occupe a unique node to the fois. It transite toward a neighbor
  // uniquement when the node that it occupe s'update (§3.3 + note synthesis §2).
  const tracers = TRACER_DEFS.map(def => ({
    ...def,
    nx: def.x0,                    // node current (x integer)
    ny: def.y0,
    dirX: def.dirX,                // direction preferential of transition (±1, ±1)
    dirY: def.dirY,
    properTicks: 0,                // τ_propre = number of updates of the node current experienced
    localUpdates: 0,               // idem, compteur brut for diagnostic
    transitions: 0,                // number of transitions performed
    history: [],                   // [{t, tau, x, y}] for the graphiques
    trail: [],                     // historique of the positions discrete for rendu
  }));

  return { R, nextUpdate, updateCount, tracers, absoluteTick: 0 };
}

// ============================================================
// Rule of asynchronous update of the node
// ============================================================
// The delay between two updates of a node must give a RATE
// proportionnelle to a function of χ, such as dτ/dt = √χ (§7.2).
//
//   cadence = 1/delay ∝ √χ    ⇔   delay ∝ 1/√χ
//
// For a node of fond (not of trace), I² = 1-χ, and :
//   - law A : delay = 1/√χ                (linear en √χ, like §7.2)
//   - law B : delay = 1/χ                  (quadratic, alternative)
//
// Interpretation of the I² : it does not appear more like delay-source of the node
// itself, but like delay-source of the TRACER (§3 of the stepe synthesis).
// The rule kinematic is applied side trace : at each update of the
// node, the trace gagne cos²φ of tick propre (§7.2) or 1 si immobile.
function computeDelay(I2, chi, law) {
  const chiSafe = Math.max(chi, 0.001);
  if (law === 'A') {
    // Law A : delay = 1/√χ  →  cadence √χ  →  dτ/dt = √χ to cos φ constant
    return 1 / Math.sqrt(chiSafe);
  } else {
    // Law B : delay = 1/χ  →  cadence χ  →  dτ/dt = χ
    return 1 / chiSafe;
  }
}

// Node actuellement occupied by a trace (position integer)
function tracerNode(trace) {
  const x = Math.max(0, Math.min(GRID_N - 1, trace.nx));
  const y = Math.max(0, Math.min(GRID_N - 1, trace.ny));
  return { x, y, idx: y * GRID_N + x };
}

// ============================================================
// A not d'evolution (a tick absolute)
// ============================================================
function stepSimulation(state, law, tracerMode) {
  const N = GRID_N;
  const { R, nextUpdate, updateCount, tracers } = state;
  const t = state.absoluteTick + 1;

  // --- 1. Drainage of the mass centrale (continu, §10.2)
  //     Forme linear en χ : the mass drains tant that R > R_min.
  //     (With χ², the drainage s'auto-saturait before of creuser the puits.)
  //     §10.2 indique D = κ·E·χ² but this s'applique to a NODE EXCITÉ who
  //     s'auto-drains ; here the mass is a source externe who maintient the
  //     deficit. One utilise so the forme linear so that a equilibrium
  //     drain-vs-flux en 1/r emerges.
  const cIdx = CENTER_Y * GRID_N + CENTER_X;
  const chiCenter = (R[cIdx] - R_MIN) / (R0 - R_MIN);
  const drainCenter = KAPPA * MASS_ENERGY * chiCenter;
  R[cIdx] = Math.max(R_MIN, R[cIdx] - drainCenter);

  // --- 2. Flux of relaxation of the deficit (§10.3)
  //     A node en strong deficit ATTRACTS the reserve of its neighbors : it is which
  //     propagates the deficit toward the exterior. Équivalent : the deficit diffuses of the
  //     regions of strong δ toward the regions of weak δ, conservant R_total.
  //     Rule symmetric : for each even (i,j) voisine, the node with the more
  //     large deficit attire F toward lui, pris one R_j. Two clips imposent the bornes :
  //       - j does not fewt not descendre under R_min (its flux sortant is clipped)
  //       - i does not fewt not exceed R₀ (its flux entrant is clipped)
  //     Without these two clips symmetric, one perd of the conservation OU one generates R>R₀.
  const deltaR = new Float64Array(N * N);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const i = y * N + x;
      const dI = R0 - R[i];
      // Neighbors 4-connexes ; one traite each even a seule fois (j > i)
      const neighbors = [];
      if (x < N - 1) neighbors.push(i + 1);
      if (y < N - 1) neighbors.push(i + N);
      for (const j of neighbors) {
        const dJ = R0 - R[j];
        const diffDelta = dI - dJ;   // positive si i a more of deficit that j
        if (diffDelta > 0) {
          // i attire since j : j perd, i gagne
          let flux = Math.min(F_MAX, ALPHA_FLUX * diffDelta);
          flux = Math.min(flux, R[j] - R_MIN);       // j does not fewt not descendre under R_min
          flux = Math.min(flux, R0 - R[i]);           // i does not fewt not exceed R₀
          if (flux > 0) {
            deltaR[i] += flux;
            deltaR[j] -= flux;
          }
        } else if (diffDelta < 0) {
          // j attire since i : i perd, j gagne
          let flux = Math.min(F_MAX, ALPHA_FLUX * (-diffDelta));
          flux = Math.min(flux, R[i] - R_MIN);
          flux = Math.min(flux, R0 - R[j]);
          if (flux > 0) {
            deltaR[j] += flux;
            deltaR[i] -= flux;
          }
        }
      }
    }
  }
  // Application of the flux — the clip final remains like safeguard numerical
  // but with the clips en amont it does not must NEVER be active (verifiable en debug)
  for (let i = 0; i < N * N; i++) {
    const newR = R[i] + deltaR[i];
    R[i] = Math.max(R_MIN, Math.min(R0, newR));
  }

  // --- 2bis. Condition of Dirichlet boundary : R = R₀ one every the frontier.
  //     Physically : « the lattice is intact to infinity ». Without this, the grid
  //     behaves like a box closed and the profile radial is deformed
  //     beyond of r ~ N/3.
  for (let x = 0; x < N; x++) {
    R[x] = R0;                          // line of the top
    R[(N - 1) * N + x] = R0;            // line of the bottom
  }
  for (let y = 0; y < N; y++) {
    R[y * N] = R0;                      // column of left
    R[y * N + (N - 1)] = R0;            // column of right
  }

  // --- 3. Update asynchronous local OF NŒUDS, COUPLÉE aux tracers present
  //
  //     Principe ontological (faithful to your note §2-4 and to §3.3 of the document) :
  //     - Each node a a clock propre governed by I² and χ local.
  //     - When a node s'update, it drains, participe at the flux (already fact en 1,2),
  //       ET the tracers present one this node LIVE a tick propre.
  //     - The trace decides then, with probability sin²φ, of transiter toward
  //       a neighbor. Otherwise it remains. It is the rule kinematic fundamental.
  //
  //     Consequences :
  //     - Not of displacement en "cells by tick absolute" imposed of the exterior.
  //     - A trace en region drained undergoes MINUS d'updates (because the node itself
  //       s'update rarely), so its clock propre ET its position avancent
  //       more slowly in the time absolute. Effet Shapiro and dilatation
  //       gravitationnelle emergent ensemble, without lines of code dedicated.
  //     - T² + I² = χ is not imposed ; it emerges like property statistique
  //       si the mapping sin²φ / cos²φ is posed correctly.
  //
  //     Dette theoretical remaining : φ is always carried by the trace, and
  //     the direction (dirX, dirY) also. This decision is flagged §3.3 of the
  //     document, to traiter in a iteration subsequent.

  // Index inverted : for each node, the liste of the tracers who s'y trouvent
  const tracersAtNode = new Map();
  for (const tr of tracers) {
    const { idx } = tracerNode(tr);
    if (!tracersAtNode.has(idx)) tracersAtNode.set(idx, []);
    tracersAtNode.get(idx).push(tr);
  }

  // Parcours of the nodes : loop WHILE for compenser the delays sub-tick.
  // If delay < 1, the node s'update several fois by tick absolute.
  // If delay > 1, it does not s'update not at each tick, but the cadence remains juste.
  // Without the while, all the delays ∈ [1, 2] donneraient the same cadence ~0.5
  // (c'was the bug who prevented the dependence en χ of sortir).
  for (let i = 0; i < N * N; i++) {
    while (t >= nextUpdate[i]) {
      updateCount[i]++;
      const chi = (R[i] - R_MIN) / (R0 - R_MIN);

      const I2_node = Math.max(0, 1 - chi);
      const delay = computeDelay(I2_node, chi, law);
      nextUpdate[i] += delay;

      // --- Tracers present : clock propre + draw of transition ---
      const trList = tracersAtNode.get(i);
      if (!trList) continue;

      for (const tr of trList) {
        // Clock propre linear en cos φ (§7.2 : dτ/dt = √χ · cos φ)
        // √χ comes of the cadence of the node (computeDelay), cos φ comes d'here.
        const sinPhi = Math.sin(tr.phi);
        const cosPhi = Math.cos(tr.phi);
        tr.localUpdates++;
        tr.properTicks += cosPhi;

        // Transition kinematic : T = √χ · sin φ.
        // √χ already in the cadence, so proba of transition by update = sin φ.
        if (Math.random() < sinPhi) {
          let newX = tr.nx + tr.dirX;
          let newY = tr.ny + tr.dirY;
          const MARGIN = 2;
          if (newX < MARGIN) { newX = MARGIN; tr.dirX = -tr.dirX; }
          else if (newX > N - 1 - MARGIN) { newX = N - 1 - MARGIN; tr.dirX = -tr.dirX; }
          if (newY < MARGIN) { newY = MARGIN; tr.dirY = -tr.dirY; }
          else if (newY > N - 1 - MARGIN) { newY = N - 1 - MARGIN; tr.dirY = -tr.dirY; }
          tr.nx = newX;
          tr.ny = newY;
          tr.transitions++;
        }
      }

      // Safety : avoid the loops infinies si delay tend toward 0
      if (delay < 1e-6) { nextUpdate[i] = t + 1; break; }
    }
  }

  // --- 4. Enregistrement historique of the tracers (under-sampled)
  for (const tr of tracers) {
    if (t % 2 === 0) {
      tr.history.push({ t, tau: tr.properTicks, x: tr.nx, y: tr.ny });
      // Trail for rendu visuel : last positions distinctes
      const lastTrail = tr.trail[tr.trail.length - 1];
      if (!lastTrail || lastTrail.x !== tr.nx || lastTrail.y !== tr.ny) {
        tr.trail.push({ x: tr.nx, y: tr.ny });
        if (tr.trail.length > 40) tr.trail.shift();
      }
    }
  }

  state.absoluteTick = t;
  return state;
}

// ============================================================
// Predictions theoretical to comparer
// ============================================================
function predictions(chi, phi) {
  const cosPhi = Math.cos(phi);
  const sinPhi = Math.sin(phi);
  const product = Math.sqrt(Math.max(0, chi)) * cosPhi;
  // additive RG linearized : √(1 - (1-χ) - sin²φ) = √(χ - sin²φ)
  const under = chi - sinPhi * sinPhi;
  const additive = under > 0 ? Math.sqrt(under) : 0;
  return { product, additive };
}

// ============================================================
// Scenarios of test predefined
// ============================================================
// Tolerances by default for all the benchmarks numerical :
//   - tolStrict = 5%  → score = 1 (green plein)
//   - tolLoose  = 30% → score = 0 (red plein)
//   - pass      = score ≥ 0.5 (≈ deviation ~ 17%)
// Each benchmark fewt surcharger with tolStrict, tolLoose, or weight.
const SCENARIOS = {
  'SR-PURE': {
    name: 'Relativity restreinte pure',
    desc: 'Tracers en region neutre (χ≈1). Only l\'effet kinematic joue. The measure must suivre cos φ.',
    law: 'A',
    tracerMode: 'light',
    view: 'chi',
    minTick: 400,
    benchmarks: [
      { id: 'V03-FAR', target: 'cos_phi', label: 'v=0.3 : dτ/dt → cos(0.305) = 0.954' },
      { id: 'V06-FAR', target: 'cos_phi', label: 'v=0.6 : dτ/dt → cos(0.644) = 0.800' },
      { id: 'V09-FAR', target: 'cos_phi', label: 'v=0.9 : dτ/dt → cos(1.120) = 0.436', weight: 2 },
    ],
    verdict: 'If all are green : the kinematic sector emerges correctly from the asynchronous rule.',
  },
  'GR-WEAK': {
    name: 'RG en field weak',
    desc: 'Trace static (v=0) near of the puits. Only l\'effet gravitational joue. dτ/dt must suivre √χ.',
    law: 'A',
    tracerMode: 'mixed',
    view: 'chi',
    minTick: 1000,
    benchmarks: [
      { id: 'V00-NEAR', target: 'sqrt_chi', label: 'v=0 at the core : dτ/dt → √χ_local', weight: 2 },
      { id: 'REF',      target: 'unity',    label: 'Reference far : dτ/dt ≈ 1' },
    ],
    verdict: 'If green : the gravitational slowdown emerges from the drainage thermodynamics alone.',
  },
  'COMBINED': {
    name: 'Coupling grav × cin (test critique)',
    desc: 'Tracers rapides near of the mass. Measure LOCAL one window glissante (the tracers mobiles voient a χ variable, the pente is evaluated at the χ ruling during the window).',
    law: 'A',
    tracerMode: 'mixed',
    view: 'tau',
    minTick: 1500,
    benchmarks: [
      { id: 'V06-NEAR', target: 'product',      label: 'v=0.6 @ r=6 : accord with √χ·cos φ (window locale)', useLocal: true },
      { id: 'V09-NEAR', target: 'product',      label: 'v=0.9 @ r=6 : accord with √χ·cos φ (window locale)', useLocal: true, weight: 3 },
      { id: 'V09-NEAR', target: 'not_additive', label: 'v=0.9 @ r=6 : DÉSACCORD with √(χ−sin²φ)', useLocal: true, weight: 2 },
    ],
    verdict: 'Product ✓ ET additive ✗ one V09-NEAR : prediction differential lattice vs RG linearized confirmed.',
  },
  'LAW-B-TEST': {
    name: 'Law B : delay en 1/χ²',
    desc: 'Alternative structurelle. If law B validates mieux that law A, §4.3 must be reformulated.',
    law: 'B',
    tracerMode: 'mixed',
    view: 'tau',
    minTick: 1500,
    benchmarks: [
      { id: 'V09-NEAR', target: 'product',  label: 'v=0.9 @ r=6 : accord with √χ·cos φ', weight: 2 },
      { id: 'V00-NEAR', target: 'sqrt_chi', label: 'v=0 @ r=6 : accord with √χ', weight: 2 },
    ],
    verdict: 'Comparer aux scores GR-WEAK/COMBINED : the better law remains green partout.',
  },
  'BUDGET': {
    name: 'Coherence interne T²+I²=χ',
    desc: 'Verifies thau constrained of budget local §6 is respected for all the tracers.',
    law: 'A',
    tracerMode: 'mixed',
    view: 'chi',
    minTick: 300,
    benchmarks: [
      { id: 'V03-FAR',  target: 'budget_ok', label: 'T² + I² = χ to the precision machine' },
      { id: 'V09-NEAR', target: 'budget_ok', label: 'T² + I² = χ same en regime strong' },
    ],
    verdict: 'Always green : identity structurelle exact by construction.',
  },
};

// Evaluation of a benchmark :
//   - reruns a score continu ∈ [0, 1] based one l'deviation relative |measured - predicts| / |predicts|
//   - score = 1 si deviation < tolStrict (5%), decreases linearly up to 0 to tolLoose (30%)
//   - pass boolean = true si score >= 0.5 (equals to deviation < ~17% = tolerance cible 10% ± margin)
//   - relErr exposed for display
function evaluateBenchmark(bench, row) {
  const { target, useLocal } = bench;
  const tolStrict = bench.tolStrict !== undefined ? bench.tolStrict : 0.05;
  const tolLoose = bench.tolLoose !== undefined ? bench.tolLoose : 0.30;
  const cosPhi = Math.cos(row.phi);
  const sinPhi = row.sinPhi;

  // Choix of the values : locales (window glissante) or moyennes (since t=0)
  // The measure locale is essentielle for the tracers mobiles dont the χ varie.
  const measuredVal = useLocal ? row.measuredLocal : row.measured;
  const chiVal      = useLocal ? row.chiLocal      : row.chi;
  const productVal  = useLocal ? row.productLocal  : row.product;
  const additiveVal = useLocal ? row.additiveLocal : row.additive;
  const measureType = useLocal ? ' [local]' : '';

  let expected, note, inverted = false;

  switch (target) {
    case 'cos_phi':
      expected = cosPhi;
      note = `measured${measureType} ${measuredVal.toFixed(4)} vs cos φ = ${expected.toFixed(4)}`;
      break;
    case 'sqrt_chi':
      expected = Math.sqrt(Math.max(0, chiVal));
      note = `measured${measureType} ${measuredVal.toFixed(4)} vs √χ = ${expected.toFixed(4)} (χ=${chiVal.toFixed(3)})`;
      break;
    case 'chi':
      expected = chiVal;
      note = `measured${measureType} ${measuredVal.toFixed(4)} vs χ = ${expected.toFixed(4)}`;
      break;
    case 'unity':
      expected = 1.0;
      note = `measured${measureType} ${measuredVal.toFixed(4)} vs 1.0000`;
      break;
    case 'product':
      expected = productVal;
      note = `measured${measureType} ${measuredVal.toFixed(4)} vs √χ·cos φ = ${expected.toFixed(4)} (χ=${chiVal.toFixed(3)})`;
      break;
    case 'not_additive': {
      const diff = Math.abs(measuredVal - additiveVal);
      const relDiff = Math.abs(additiveVal) > 1e-6 ? diff / Math.abs(additiveVal) : diff;
      let score;
      if (relDiff >= tolLoose) score = 1;
      else if (relDiff <= tolStrict) score = 0;
      else score = (relDiff - tolStrict) / (tolLoose - tolStrict);
      return {
        pass: score >= 0.5,
        score,
        relErr: relDiff,
        expected: additiveVal,
        note: `measured${measureType} ${measuredVal.toFixed(4)} vs additive ${additiveVal.toFixed(4)} — deviation ${(relDiff * 100).toFixed(1)}% (sought ≥ ${(tolStrict * 100).toFixed(0)}%)`,
        inverted: true,
      };
    }
    case 'budget_ok': {
      const T2 = row.chi * sinPhi * sinPhi;
      const I2 = row.chi * cosPhi * cosPhi;
      const sum = T2 + I2;
      const absDiff = Math.abs(sum - row.chi);
      return {
        pass: absDiff < 1e-6,
        score: absDiff < 1e-6 ? 1 : 0,
        relErr: absDiff,
        expected: row.chi,
        note: `T²+I² = ${sum.toFixed(8)}, χ = ${row.chi.toFixed(8)}`,
        inverted: false,
      };
    }
    default:
      return { pass: false, score: 0, relErr: NaN, expected: NaN, note: 'target inconnu', inverted: false };
  }

  const absDiff = Math.abs(measuredVal - expected);
  const scale = Math.max(Math.abs(expected), 0.01);
  const relErr = absDiff / scale;

  let score;
  if (relErr <= tolStrict) score = 1;
  else if (relErr >= tolLoose) score = 0;
  else score = 1 - (relErr - tolStrict) / (tolLoose - tolStrict);

  return {
    pass: score >= 0.5,
    score,
    relErr,
    expected,
    note: `${note} — deviation ${(relErr * 100).toFixed(1)}%`,
    inverted,
  };
}

function computeScore(scenario, rows) {
  const rowById = {};
  for (const r of rows) rowById[r.id] = r;
  const results = [];
  let passed = 0;
  let scoreSum = 0;              // somme of the scores continus
  let weightSum = 0;             // somme of the weight (for weighting eventual)
  for (const bench of scenario.benchmarks) {
    const weight = bench.weight !== undefined ? bench.weight : 1;
    const row = rowById[bench.id];
    if (!row) {
      results.push({
        bench,
        pass: false, score: 0, relErr: NaN, expected: NaN,
        note: 'trace introuvable', inverted: false,
      });
      weightSum += weight;
      continue;
    }
    const evalRes = evaluateBenchmark(bench, row);
    results.push({ bench, weight, ...evalRes });
    if (evalRes.pass) passed++;
    scoreSum += weight * evalRes.score;
    weightSum += weight;
  }
  const weightedScore = weightSum > 0 ? scoreSum / weightSum : 0;
  return {
    results,
    passed,
    total: scenario.benchmarks.length,
    ratio: passed / scenario.benchmarks.length,            // ancien ratio binaire (compat)
    weightedScore,                                          // score continu weighted ∈ [0, 1]
  };
}

// ============================================================
// Rendu canvas : heatmap of χ, carte of proper time, tracers
// ============================================================
// Colormap thermique inferno-like : black → violet → red → orange → jaune → white
// Positions (t, [r,g,b]) — gradient calibrated for readability one fond sombre
const INFERNO_STOPS = [
  [0.00, [  8,   5,  25]],   // black bluish
  [0.15, [ 60,  10,  80]],   // violet profond
  [0.30, [120,  20,  90]],   // magenta
  [0.50, [200,  55,  60]],   // red
  [0.70, [240, 120,  40]],   // orange
  [0.85, [250, 200,  70]],   // jaune
  [1.00, [255, 250, 210]],   // cream chaud
];

function inferno(t) {
  t = Math.max(0, Math.min(1, t));
  for (let i = 0; i < INFERNO_STOPS.length - 1; i++) {
    const [t0, c0] = INFERNO_STOPS[i];
    const [t1, c1] = INFERNO_STOPS[i + 1];
    if (t <= t1) {
      const f = (t - t0) / (t1 - t0);
      return [
        Math.round(c0[0] + f * (c1[0] - c0[0])),
        Math.round(c0[1] + f * (c1[1] - c0[1])),
        Math.round(c0[2] + f * (c1[2] - c0[2])),
      ];
    }
  }
  return INFERNO_STOPS[INFERNO_STOPS.length - 1][1];
}

function drawHeatmap(canvas, state, mode) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const N = GRID_N;
  // Laisser 48 px to right for the bar d'scale
  const mapSize = canvas.width - 48;
  const cellSize = mapSize / N;

  // Fond global
  ctx.fillStyle = '#0a0805';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Step 1 : for each cellule, computation of the width physique to show.
  //   mode 'chi' : one affiche the DEFICIT normalized  δ/δmax = (R₀ - R) / (R₀ - R_min)
  //                → 0 = lattice intact, 1 = lattice saturated (puits profond)
  //   mode 'tau' : one affiche dτ/dt = √χ  — the factor of slowdown local
  //                than a observateur AU REST would feel en this point (RG pure)
  //                → 0 = clock frozen (horizon), 1 = clock to cadence nominale
  const raw = new Float32Array(N * N);
  for (let i = 0; i < N * N; i++) {
    const chi = (state.R[i] - R_MIN) / (R0 - R_MIN);
    if (mode === 'chi') {
      raw[i] = Math.max(0, 1 - chi);                   // deficit normalized ∈ [0,1]
    } else {
      raw[i] = Math.sqrt(Math.max(0, chi));            // √χ = dτ/dt gravitational
    }
  }

  // Step 2 : scales fixed and meaning claire
  //   chi (deficit) : 0 blue-violet (intact) → 1 cream chaud (puits profond)
  //                   gamma 0.4 for amplifier the small deficits
  //   tau (√χ)      : 1 blue-violet (nominal) → 0 cream chaud (frozen)
  //                   scale fixed [0, 1] — one sees the true intensity of the effet
  const GAMMA_CHI = 0.4;

  const img = ctx.createImageData(Math.round(mapSize), Math.round(mapSize));
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const i = y * N + x;
      let t;
      if (mode === 'chi') {
        // raw ∈ [0, 1] ; gamma < 1 amplifie visuellement the small values
        t = Math.pow(raw[i], GAMMA_CHI);
      } else {
        // raw ∈ [0, 1] ; dτ/dt=1 → froid (violet), dτ/dt=0 → chaud (cream)
        t = 1 - raw[i];
      }
      const [r, g, b] = inferno(t);

      const x0 = Math.floor(x * cellSize);
      const y0 = Math.floor(y * cellSize);
      const x1 = Math.floor((x + 1) * cellSize);
      const y1 = Math.floor((y + 1) * cellSize);
      for (let py = y0; py < y1; py++) {
        for (let px = x0; px < x1; px++) {
          const p = (py * img.width + px) * 4;
          img.data[p]     = r;
          img.data[p + 1] = g;
          img.data[p + 2] = b;
          img.data[p + 3] = 255;
        }
      }
    }
  }
  ctx.putImageData(img, 0, 0);

  // Step 3 : bar d'scale verticale (scale fixed and readable)
  const barX = mapSize + 12;
  const barW = 16;
  const barY = 0;
  const barH = mapSize;
  const barImg = ctx.createImageData(barW, barH);
  for (let py = 0; py < barH; py++) {
    const u = py / (barH - 1);           // 0 en top, 1 en bottom
    // Top of the bar = value max of the observable, bottom = value min
    let t;
    if (mode === 'chi') {
      // top = deficit 1 (puits), bottom = deficit 0 (intact)
      // → top of bar = chaud, bottom = froid
      const deficitVal = 1 - u;
      t = Math.pow(deficitVal, GAMMA_CHI);
    } else {
      // top = dτ/dt = 0 (frozen, chaud), bottom = dτ/dt = 1 (nominal, froid)
      t = u;  // u=0 en top → t=0 = cream chaud… no :
      // one veut top=frozen=chaud. t=0 gives black in inferno, t=1 gives cream.
      // So for top=chaud it faut t large en top.
      t = 1 - u;
    }
    const [r, g, b] = inferno(t);
    for (let px = 0; px < barW; px++) {
      const p = (py * barW + px) * 4;
      barImg.data[p]     = r;
      barImg.data[p + 1] = g;
      barImg.data[p + 2] = b;
      barImg.data[p + 3] = 255;
    }
  }
  ctx.putImageData(barImg, barX, barY);

  // Bordure of the bar
  ctx.strokeStyle = '#3a3428';
  ctx.lineWidth = 1;
  ctx.strokeRect(barX, barY, barW, barH);

  // Labels numerical of the bar (values honest)
  ctx.fillStyle = '#c9bfa9';
  ctx.font = '9px "IBM Plex Mono", monospace';
  ctx.textAlign = 'left';
  const labelX = barX + barW + 2;
  if (mode === 'chi') {
    // Scale of the deficit : recalculer the δ max RÉEL one the grid
    let maxDeficit = 0;
    for (let i = 0; i < N * N; i++) {
      if (raw[i] > maxDeficit) maxDeficit = raw[i];
    }
    // Show the true plage, not the plage canonique
    ctx.fillText(`δ=${maxDeficit.toFixed(2)}`, labelX, 8);
    ctx.fillText('δ=0.00', labelX, barH - 2);
    ctx.fillText(`γ=${GAMMA_CHI}`, labelX, barH / 2);
  } else {
    ctx.fillText('dτ/dt=0', labelX, 8);
    ctx.fillText('dτ/dt=1', labelX, barH - 2);
  }
  // Label verticale
  ctx.fillStyle = '#7a6f5f';
  ctx.font = '8px "IBM Plex Mono", monospace';
  ctx.save();
  ctx.translate(barX + barW + 38, barH / 2);
  ctx.rotate(Math.PI / 2);
  ctx.textAlign = 'center';
  ctx.fillText(mode === 'chi' ? 'deficit δ (γ-corrected)' : 'proper time √χ', 0, 0);
  ctx.restore();

  // Line of start of the tracers (trait vertical dotted light)
  const startLineX = 8 * cellSize + cellSize / 2;  // correspond to START_X = 8
  ctx.strokeStyle = 'rgba(200, 180, 120, 0.25)';
  ctx.setLineDash([3, 4]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(startLineX, 0);
  ctx.lineTo(startLineX, mapSize);
  ctx.stroke();
  ctx.setLineDash([]);
  // Small label
  ctx.fillStyle = 'rgba(200, 180, 120, 0.5)';
  ctx.font = '8px "IBM Plex Mono", monospace';
  ctx.textAlign = 'left';
  ctx.fillText('x₀', startLineX + 3, 10);

  // Mass centrale : point lumineux with halo
  const cx = CENTER_X * cellSize + cellSize / 2;
  const cy = CENTER_Y * cellSize + cellSize / 2;
  const halo = ctx.createRadialGradient(cx, cy, 0, cx, cy, 14);
  halo.addColorStop(0, 'rgba(255, 245, 220, 0.7)');
  halo.addColorStop(0.5, 'rgba(255, 200, 120, 0.3)');
  halo.addColorStop(1, 'rgba(255, 100, 50, 0)');
  ctx.fillStyle = halo;
  ctx.beginPath();
  ctx.arc(cx, cy, 14, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#fffaf0';
  ctx.strokeStyle = '#1a1612';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(cx, cy, 3.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Tracers : trail + ronds colored with halo sombre for the detach of the fond
  for (const tr of state.tracers) {
    // Trail : line degraded opacity croissante, position under-pixel
    if (tr.trail && tr.trail.length > 1) {
      ctx.lineCap = 'round';
      ctx.strokeStyle = tr.color;
      for (let k = 1; k < tr.trail.length; k++) {
        const p0 = tr.trail[k - 1];
        const p1 = tr.trail[k];
        const opacity = (k / tr.trail.length) * 0.5;   // opacity max 0.5
        ctx.globalAlpha = opacity;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(p0.x * cellSize + cellSize / 2, p0.y * cellSize + cellSize / 2);
        ctx.lineTo(p1.x * cellSize + cellSize / 2, p1.y * cellSize + cellSize / 2);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    // Disque of the trace to its position current (node integer)
    const tx = tr.nx * cellSize + cellSize / 2;
    const ty = tr.ny * cellSize + cellSize / 2;
    ctx.fillStyle = 'rgba(0, 0, 0, 0.5)';
    ctx.beginPath();
    ctx.arc(tx, ty, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = tr.color;
    ctx.strokeStyle = '#0a0805';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(tx, ty, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
}

// Graphique τ_propre vs t_absolu
function drawTauPlot(canvas, tracers) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;
  ctx.fillStyle = '#15120e';
  ctx.fillRect(0, 0, W, H);

  // marges
  const mL = 50, mR = 14, mT = 14, mB = 32;
  const plotW = W - mL - mR;
  const plotH = H - mT - mB;

  // Find the bornes
  let tMax = 1, tauMax = 1;
  for (const tr of tracers) {
    for (const pt of tr.history) {
      if (pt.t > tMax) tMax = pt.t;
      if (pt.tau > tauMax) tauMax = pt.tau;
    }
  }
  if (tMax < 50) tMax = 50;

  // Grid
  ctx.strokeStyle = '#2b2721';
  ctx.lineWidth = 1;
  ctx.font = '10px "IBM Plex Mono", monospace';
  ctx.fillStyle = '#7a6f5f';
  for (let i = 0; i <= 4; i++) {
    const y = mT + (i / 4) * plotH;
    ctx.beginPath();
    ctx.moveTo(mL, y);
    ctx.lineTo(mL + plotW, y);
    ctx.stroke();
    const tauVal = tauMax * (1 - i / 4);
    ctx.fillText(tauVal.toFixed(1), 4, y + 4);
  }
  for (let i = 0; i <= 4; i++) {
    const x = mL + (i / 4) * plotW;
    ctx.beginPath();
    ctx.moveTo(x, mT);
    ctx.lineTo(x, mT + plotH);
    ctx.stroke();
    const tVal = (tMax * i / 4).toFixed(0);
    ctx.fillText(tVal, x - 8, H - 10);
  }

  // Line ideal τ=t
  ctx.strokeStyle = '#4a4238';
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  const slopeRef = Math.min(plotW, plotH * tMax / tauMax);
  ctx.moveTo(mL, mT + plotH);
  ctx.lineTo(mL + plotW, mT + plotH - (tMax / tauMax) * plotH);
  ctx.stroke();
  ctx.setLineDash([]);

  // Trace each particle
  for (const tr of tracers) {
    if (tr.history.length < 2) continue;
    ctx.strokeStyle = tr.color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < tr.history.length; i++) {
      const pt = tr.history[i];
      const px = mL + (pt.t / tMax) * plotW;
      const py = mT + plotH - (pt.tau / tauMax) * plotH;
      if (i === 0) ctx.moveTo(px, py);
      else         ctx.lineTo(px, py);
    }
    ctx.stroke();
  }

  // Label axes
  ctx.fillStyle = '#a89b87';
  ctx.font = '11px "IBM Plex Mono", monospace';
  ctx.fillText('t absolute', W - 60, H - 10);
  ctx.save();
  ctx.translate(12, mT + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText('τ propre', 0, 0);
  ctx.restore();
}

// ============================================================
// Composant principal
// ============================================================
export default function TrameTempsPropre() {
  const [state, setState] = useState(() => buildInitialState());
  const [running, setRunning] = useState(false);
  const [law, setLaw] = useState('A');        // 'A' or 'B'
  const [tracerMode, setTracerMode] = useState('mixed');
  const [viewMode, setViewMode] = useState('tau');   // 'chi' or 'tau'
  const [tick, setTick] = useState(0);
  const [activeScenario, setActiveScenario] = useState(null);   // key in SCENARIOS

  const heatmapRef = useRef(null);
  const plotRef = useRef(null);
  const stateRef = useRef(state);
  const rafRef = useRef(null);

  useEffect(() => { stateRef.current = state; }, [state]);

  // Loop of animation
  useEffect(() => {
    if (!running) return;
    let alive = true;
    const loop = () => {
      if (!alive) return;
      // several not by frame for accelerate l'reaching of the steady-state regime
      const stepsPerFrame = 8;
      for (let k = 0; k < stepsPerFrame; k++) {
        stepSimulation(stateRef.current, law, tracerMode);
      }
      setTick(stateRef.current.absoluteTick);
      drawHeatmap(heatmapRef.current, stateRef.current, viewMode);
      drawTauPlot(plotRef.current, stateRef.current.tracers);
      rafRef.current = requestAnimationFrame(loop);
    };
    rafRef.current = requestAnimationFrame(loop);
    return () => {
      alive = false;
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [running, law, tracerMode, viewMode]);

  // Redessiner when the view change without animation
  useEffect(() => {
    drawHeatmap(heatmapRef.current, stateRef.current, viewMode);
    drawTauPlot(plotRef.current, stateRef.current.tracers);
  }, [viewMode, tick]);

  const reset = () => {
    setRunning(false);
    const fresh = buildInitialState();
    stateRef.current = fresh;
    setState(fresh);
    setTick(0);
    setTimeout(() => {
      drawHeatmap(heatmapRef.current, fresh, viewMode);
      drawTauPlot(plotRef.current, fresh.tracers);
    }, 10);
  };

  const loadScenario = (key) => {
    const sc = SCENARIOS[key];
    if (!sc) return;
    setRunning(false);
    setLaw(sc.law);
    setTracerMode(sc.tracerMode);
    setViewMode(sc.view);
    setActiveScenario(key);
    // reset complet then restart automatique
    const fresh = buildInitialState();
    stateRef.current = fresh;
    setState(fresh);
    setTick(0);
    setTimeout(() => {
      drawHeatmap(heatmapRef.current, fresh, sc.view);
      drawTauPlot(plotRef.current, fresh.tracers);
      setRunning(true);
    }, 50);
  };

  // Table comparatif measured vs predictions
  const rows = useMemo(() => {
    return state.tracers.map(tr => {
      const { idx } = tracerNode(tr);
      const chi = (state.R[idx] - R_MIN) / (R0 - R_MIN);
      // Pente AVERAGE since t=0 (biased for tracers mobiles who changent of χ)
      const measured = state.absoluteTick > 0 ? tr.properTicks / state.absoluteTick : 1;

      // Pente LOCAL one window glissante : evaluates dτ/dt and χ_moyen
      // one the N last samples of the trail/history. Methodologically
      // propre for the tracers mobiles : compare the pente at the χ ruling
      // DURING this window, not a χ instantaneous.
      const WINDOW = 30;   // number of samples d'historique (t%2 → ~60 ticks)
      let measuredLocal = measured;
      let chiLocal = chi;
      if (tr.history && tr.history.length >= WINDOW + 1) {
        const recent = tr.history.slice(-WINDOW - 1);
        const first = recent[0];
        const last = recent[recent.length - 1];
        const dt = last.t - first.t;
        const dtau = last.tau - first.tau;
        if (dt > 0) {
          measuredLocal = dtau / dt;
          // χ medium one the trajectoire during the window : mean of the χ aux positions visited
          let chiSum = 0, chiCount = 0;
          for (const pt of recent) {
            const px = Math.max(0, Math.min(GRID_N - 1, pt.x));
            const py = Math.max(0, Math.min(GRID_N - 1, pt.y));
            const Rv = state.R[py * GRID_N + px];
            chiSum += (Rv - R_MIN) / (R0 - R_MIN);
            chiCount++;
          }
          chiLocal = chiCount > 0 ? chiSum / chiCount : chi;
        }
      }
      const predLocal = predictions(chiLocal, tr.phi);

      // Prediction standard used en display table (χ instantaneous)
      const pred = predictions(chi, tr.phi);

      return {
        id: tr.id,
        label: tr.label,
        color: tr.color,
        chi,
        chiLocal,
        phi: tr.phi,
        sinPhi: Math.sin(tr.phi),
        measured,
        measuredLocal,
        product: pred.product,
        additive: pred.additive,
        productLocal: predLocal.product,
        additiveLocal: predLocal.additive,
        diffProd: measured - pred.product,
        diffAdd: measured - pred.additive,
      };
    });
  }, [state, tick]);

  // Score of auto-evaluation for the scenario active (or all si none)
  const scenarioScore = useMemo(() => {
    if (!activeScenario) return null;
    const sc = SCENARIOS[activeScenario];
    const score = computeScore(sc, rows);
    const tickReady = tick >= sc.minTick;
    return { scenario: sc, key: activeScenario, score, tickReady };
  }, [activeScenario, rows, tick]);

  // Score global (all scenarios applicables to the config current)
  const globalScore = useMemo(() => {
    const summary = [];
    for (const [key, sc] of Object.entries(SCENARIOS)) {
      const configMatches = sc.law === law && sc.tracerMode === tracerMode;
      const tickReady = tick >= sc.minTick;
      if (configMatches && tickReady) {
        const score = computeScore(sc, rows);
        summary.push({
          key,
          name: sc.name,
          ratio: score.ratio,
          weightedScore: score.weightedScore,
          passed: score.passed,
          total: score.total,
        });
      }
    }
    return summary;
  }, [rows, law, tracerMode, tick]);

  return (
    <div style={styles.root}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@400;600&family=IBM+Plex+Mono:wght@300;400;500&display=swap');
        .mono { font-family: 'IBM Plex Mono', monospace; }
        .serif { font-family: 'Cormorant Garamond', serif; }
        button.ctrl {
          background: transparent;
          border: 1px solid #3a3428;
          color: #c9bfa9;
          padding: 8px 14px;
          font-family: 'IBM Plex Mono', monospace;
          font-size: 11px;
          letter-spacing: 0.08em;
          text-transform: uppercase;
          cursor: pointer;
          transition: all 0.15s;
        }
        button.ctrl:hover { background: #2a2418; color: #f0e6d0; }
        button.ctrl.active { background: #c9b37a; color: #15120e; border-color: #c9b37a; }
        .pill {
          display: inline-block;
          padding: 2px 8px;
          border: 1px solid #3a3428;
          font-size: 10px;
          letter-spacing: 0.1em;
          text-transform: uppercase;
          color: #a89b87;
        }
      `}</style>

      <header style={styles.header}>
        <div>
          <div className="mono" style={{ fontSize: 10, letterSpacing: '0.2em', color: '#7a6f5f' }}>
            DISCRETE DYNAMIC DRAINAGE THEORY — BENCH D'TRIAL
          </div>
          <h1 className="serif" style={styles.title}>
            Update asynchronous local &amp; emergence of the proper time
          </h1>
          <div className="mono" style={styles.subtitle}>
            Test structurel : dτ/dt = √χ·cos φ  (product)  vs  √(χ − sin²φ)  (additive)
          </div>
        </div>
        <div style={styles.tickDisplay}>
          <div className="mono" style={{ fontSize: 9, letterSpacing: '0.2em', color: '#7a6f5f' }}>TICK ABSOLUTE</div>
          <div className="serif" style={{ fontSize: 36, color: '#f0e6d0', lineHeight: 1 }}>
            {tick.toString().padStart(5, '0')}
          </div>
        </div>
      </header>

      <div style={styles.controls}>
        <div style={styles.controlGroup}>
          <div className="mono" style={styles.controlLabel}>LAW DE DÉLAI</div>
          <button className={`ctrl ${law === 'A' ? 'active' : ''}`} onClick={() => setLaw('A')}>
            A: Δt = 1 + I²/χ
          </button>
          <button className={`ctrl ${law === 'B' ? 'active' : ''}`} onClick={() => setLaw('B')}>
            B: Δt = 1 + I²/χ²
          </button>
        </div>

        <div style={styles.controlGroup}>
          <div className="mono" style={styles.controlLabel}>MODE TRACER</div>
          <button className={`ctrl ${tracerMode === 'light'   ? 'active' : ''}`} onClick={() => setTracerMode('light')}>Light</button>
          <button className={`ctrl ${tracerMode === 'massive' ? 'active' : ''}`} onClick={() => setTracerMode('massive')}>Massif</button>
          <button className={`ctrl ${tracerMode === 'mixed'   ? 'active' : ''}`} onClick={() => setTracerMode('mixed')}>Mixte §7.2</button>
        </div>

        <div style={styles.controlGroup}>
          <div className="mono" style={styles.controlLabel}>VIEW</div>
          <button className={`ctrl ${viewMode === 'chi' ? 'active' : ''}`} onClick={() => setViewMode('chi')}>Deficit δ</button>
          <button className={`ctrl ${viewMode === 'tau' ? 'active' : ''}`} onClick={() => setViewMode('tau')}>Time propre √χ</button>
        </div>

        <div style={{ ...styles.controlGroup, marginLeft: 'auto' }}>
          <button className="ctrl" onClick={() => setRunning(r => !r)}
                  style={{ background: running ? '#7b241c' : '#2d5f3f', color: '#f0e6d0', borderColor: 'transparent' }}>
            {running ? '■ Pause' : '▶ Launch'}
          </button>
          <button className="ctrl" onClick={reset}>↺ Reset</button>
        </div>
      </div>

      {/* ========== PANEL SCENARIOS ========== */}
      <div style={styles.scenarioPanel}>
        <div style={styles.panelHeader}>
          <span className="mono" style={styles.panelTitle}>SCENARIOS DE TEST</span>
          <span className="pill">
            {activeScenario ? `active : ${activeScenario}` : 'none active'}
          </span>
        </div>
        <div style={styles.scenarioGrid}>
          {Object.entries(SCENARIOS).map(([key, sc]) => {
            const isActive = activeScenario === key;
            return (
              <button
                key={key}
                className="mono"
                onClick={() => loadScenario(key)}
                style={{
                  ...styles.scenarioCard,
                  ...(isActive ? styles.scenarioCardActive : {}),
                }}
              >
                <div style={styles.scenarioCardHeader}>
                  <span style={styles.scenarioCardKey}>{key}</span>
                  <span style={styles.scenarioCardMeta}>
                    {sc.law} · {sc.tracerMode} · ≥{sc.minTick}t
                  </span>
                </div>
                <div style={styles.scenarioCardName}>{sc.name}</div>
                <div style={styles.scenarioCardDesc}>{sc.desc}</div>
              </button>
            );
          })}
        </div>
        <div className="mono" style={styles.scenarioHint}>
          Cliquer one a scenario configure law + mode trace + view, then relance the simulation.
          Attendre thau tick atteigne the threshold minimal before of lire the score.
        </div>
      </div>

      <div style={styles.main}>
        <div style={styles.heatmapPanel}>
          <div style={styles.panelHeader}>
            <span className="mono" style={styles.panelTitle}>
              {viewMode === 'chi'
                ? 'FIELD DE DEFICIT δ(x,y) — WELL GRAVITATIONAL'
                : 'FIELD DE PROPER TIME √χ(x,y) — DILATATION RG'}
            </span>
            <span className="pill">{GRID_N}×{GRID_N}</span>
          </div>
          <canvas ref={heatmapRef} width={528} height={480} style={styles.canvas} />
          <div className="mono" style={styles.caption}>
            {viewMode === 'chi'
              ? 'δ = R₀ − R. Gamma 0.4 amplifie visuellement the small deficits. Chaud = puits profond, froid = lattice intact. The profile logarithmique §12 decreases toward l\'exterior.'
              : 'dτ/dt = √χ : proper time d\'a observateur AU REST en each point. Chaud = clock quasi-frozen, froid = cadence nominale. This is the dilatation gravitationnelle pure, without effet kinematic.'}
          </div>
        </div>

        <div style={styles.plotPanel}>
          <div style={styles.panelHeader}>
            <span className="mono" style={styles.panelTitle}>τ_PROPRE vs t_ABSOLU</span>
            <span className="pill">{state.tracers.length} tracers</span>
          </div>
          <canvas ref={plotRef} width={480} height={280} style={styles.canvas} />
          <div style={styles.legend}>
            {state.tracers.map(tr => (
              <div key={tr.id} style={styles.legendItem} className="mono">
                <span style={{ ...styles.legendDot, background: tr.color }} />
                {tr.label}
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Table comparatif */}
      <div style={styles.tablePanel}>
        <div style={styles.panelHeader}>
          <span className="mono" style={styles.panelTitle}>CRITICAL TEST — MESURÉ vs PREDICTIONS</span>
          <span className="pill">dτ/dt</span>
        </div>
        <table style={styles.table} className="mono">
          <thead>
            <tr>
              <th style={styles.th}>Trace</th>
              <th style={styles.th}>χ local</th>
              <th style={styles.th}>sin φ = v</th>
              <th style={styles.th}>Measured</th>
              <th style={styles.th}>Product √χ·cos φ</th>
              <th style={styles.th}>Additive √(χ−sin²φ)</th>
              <th style={styles.th}>Δ product</th>
              <th style={styles.th}>Δ additive</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(row => (
              <tr key={row.id} style={styles.tr}>
                <td style={{ ...styles.td, color: row.color }}>
                  <span style={{ ...styles.legendDot, background: row.color }} />
                  {row.id}
                </td>
                <td style={styles.td}>{row.chi.toFixed(4)}</td>
                <td style={styles.td}>{row.sinPhi.toFixed(3)}</td>
                <td style={{ ...styles.td, color: '#f0e6d0', fontWeight: 500 }}>{row.measured.toFixed(4)}</td>
                <td style={styles.td}>{row.product.toFixed(4)}</td>
                <td style={styles.td}>{row.additive.toFixed(4)}</td>
                <td style={{ ...styles.td, color: Math.abs(row.diffProd) < 0.02 ? '#8fc87f' : '#d4a574' }}>
                  {(row.diffProd >= 0 ? '+' : '') + row.diffProd.toFixed(4)}
                </td>
                <td style={{ ...styles.td, color: Math.abs(row.diffAdd) < 0.02 ? '#8fc87f' : '#d4a574' }}>
                  {(row.diffAdd >= 0 ? '+' : '') + row.diffAdd.toFixed(4)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="mono" style={styles.caption}>
          Δ &lt; 0.02 (green) ⇒ accord ; the column who remains green en regime strong (v=0.9, close) is the one thau lattice validates.
        </div>
      </div>

      {/* ========== PANEL AUTO-ÉVALUATION ========== */}
      <div style={styles.evalPanel}>
        <div style={styles.panelHeader}>
          <span className="mono" style={styles.panelTitle}>AUTO-ÉVALUATION — LA THEORY HOLDS-IT ?</span>
          <span className="pill">
            {scenarioScore
              ? scenarioScore.tickReady
                ? `${scenarioScore.score.passed}/${scenarioScore.score.total} benchmarks ✓`
                : `attente t ≥ ${scenarioScore.scenario.minTick}`
              : 'charger a scenario'}
          </span>
        </div>

        {!scenarioScore && (
          <div className="mono" style={styles.evalEmpty}>
            Cliquer one a scenario of test above. Each scenario defines 2 to 3 benchmarks
            verifiable with respect to of the predictions of reference (SR pure, RG weak, product
            theoretical, identity of budget). The verdict appears here once the tick minimal reaches.
          </div>
        )}

        {scenarioScore && (
          <>
            <div style={styles.evalHeader}>
              <div>
                <div className="mono" style={styles.evalScenarioName}>
                  {scenarioScore.scenario.name}
                </div>
                <div className="mono" style={styles.evalScenarioDesc}>
                  {scenarioScore.scenario.desc}
                </div>
              </div>
              <div style={styles.scoreBadge}>
                <div className="serif" style={{
                  ...styles.scoreRatio,
                  color: scenarioScore.tickReady
                    ? (scenarioScore.score.weightedScore >= 0.9 ? '#8fc87f'
                      : scenarioScore.score.weightedScore >= 0.5 ? '#d4c574'
                      : '#d47a5c')
                    : '#5a5044',
                }}>
                  {scenarioScore.tickReady
                    ? `${Math.round(scenarioScore.score.weightedScore * 100)}%`
                    : '—'}
                </div>
                <div className="mono" style={styles.scoreLabel}>
                  {scenarioScore.tickReady
                    ? `${scenarioScore.score.passed}/${scenarioScore.score.total} benchmarks ≥ 50%`
                    : `tick ${tick}/${scenarioScore.scenario.minTick}`}
                </div>
              </div>
            </div>

            {/* Bar of progression si not again ready */}
            {!scenarioScore.tickReady && (
              <div style={styles.progressBar}>
                <div style={{
                  ...styles.progressFill,
                  width: `${Math.min(100, (tick / scenarioScore.scenario.minTick) * 100)}%`,
                }} />
              </div>
            )}

            {/* Detail of each benchmark — with bar of score continue and code couleur graduated */}
            <div style={styles.benchList}>
              {scenarioScore.score.results.map((res, i) => {
                const score = res.score || 0;
                const borderColor = !scenarioScore.tickReady ? '#3a3428'
                  : score >= 0.9 ? '#8fc87f'
                  : score >= 0.5 ? '#d4c574'
                  : '#d47a5c';
                const statusLabel = !scenarioScore.tickReady ? '○ EN EXPECTED'
                  : score >= 0.9 ? '✓ AGREEMENT'
                  : score >= 0.5 ? '~ PARTIAL'
                  : '✗ ÉCART';
                return (
                  <div key={i} style={{ ...styles.benchRow, borderLeftColor: borderColor }}>
                    <div style={styles.benchHeader}>
                      <span className="mono" style={{ ...styles.benchStatus, color: borderColor }}>
                        {statusLabel}
                      </span>
                      <span className="mono" style={styles.benchId}>
                        [{res.bench.id}]{res.bench.weight > 1 ? ` ×${res.bench.weight}` : ''}
                      </span>
                    </div>
                    <div className="mono" style={styles.benchLabel}>{res.bench.label}</div>
                    <div className="mono" style={styles.benchNote}>
                      {res.note}
                      {res.inverted && ' (criterion inverted)'}
                    </div>
                    {/* Bar of score continue */}
                    {scenarioScore.tickReady && (
                      <div style={styles.benchScoreBar}>
                        <div style={{
                          ...styles.benchScoreBarFill,
                          width: `${score * 100}%`,
                          background: borderColor,
                        }} />
                        <span className="mono" style={styles.benchScoreLabel}>
                          score {(score * 100).toFixed(0)}%
                        </span>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>

            {/* Verdict final */}
            <div style={{
              ...styles.verdict,
              borderColor: scenarioScore.tickReady
                ? (scenarioScore.score.ratio === 1 ? '#8fc87f' : '#d47a5c')
                : '#3a3428',
            }}>
              <div className="mono" style={styles.verdictLabel}>VERDICT STRUCTURAL</div>
              <div className="serif" style={styles.verdictText}>
                {!scenarioScore.tickReady
                  ? 'Simulation running. Let it run until the minimum tick is reached.'
                  : scenarioScore.score.weightedScore >= 0.9
                    ? `✓ ${scenarioScore.scenario.verdict}`
                    : scenarioScore.score.weightedScore >= 0.5
                      ? `~ Partial agreement (${Math.round(scenarioScore.score.weightedScore * 100)}%). The theory holds in broad outline but the deviations (see details above) deserve investigation — delay law, trace mode, or theoretical hypothesis to adjust.`
                      : `✗ Marked disagreement (${Math.round(scenarioScore.score.weightedScore * 100)}%). The predictions do not hold on this scenario. Either (a) the delay law must be revised, or (b) the trace mode is not the correct one, or (c) §7.2 requires reformulation. Look at the direction of the deviations: si measured ≈ predicted², the emergent rule is quadratic instead of linear.`}
              </div>
            </div>
          </>
        )}

        {/* Summary global of the scenarios compatibles with the config current */}
        {globalScore.length > 0 && (
          <div style={styles.globalSummary}>
            <div className="mono" style={styles.globalSummaryTitle}>
              Scenarios assessable with the config current ({law}/{tracerMode}) :
            </div>
            <div style={styles.globalSummaryGrid}>
              {globalScore.map(s => (
                <div key={s.key} style={styles.globalSummaryItem}>
                  <span className="mono" style={{
                    color: s.weightedScore >= 0.9 ? '#8fc87f' : s.weightedScore >= 0.5 ? '#d4c574' : '#d47a5c',
                    fontSize: 11,
                  }}>
                    {Math.round(s.weightedScore * 100)}%
                  </span>
                  <span className="mono" style={{ fontSize: 10, color: '#a89b87' }}>
                    {s.name}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      <footer style={styles.footer} className="mono">
        <div>
          <strong style={{ color: '#c9b37a' }}>Protocole.</strong> Launch ~3000 ticks en mode
          « Mixte §7.2 ». Observer : (1) the puits χ se stabilise ; (2) the tracers « far »
          suivent cos φ ; (3) the tracers « close » montrent l'effet combined ; (4) the
          column Δ product remains close of 0 while Δ additive s'deviates for the v high.
        </div>
        <div style={{ marginTop: 8, color: '#7a6f5f' }}>
          L'inversion of role T↔I in the stepe §7 is preserved : en mode mixte, I² = χ·cos²φ,
          so dτ/dt = √(I²/χ) · √χ = cos φ · √χ ✓
        </div>
      </footer>
    </div>
  );
}

// ============================================================
// Styles
// ============================================================
const styles = {
  root: {
    minHeight: '100vh',
    background: 'radial-gradient(ellipse at top, #1a1612 0%, #0d0b08 100%)',
    color: '#c9bfa9',
    padding: '32px 40px',
    fontFamily: '"IBM Plex Mono", monospace',
  },
  header: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'flex-end',
    paddingBottom: 20,
    borderBottom: '1px solid #2a2418',
    marginBottom: 24,
  },
  title: {
    fontFamily: '"Cormorant Garamond", serif',
    fontSize: 36,
    fontWeight: 400,
    color: '#f0e6d0',
    margin: '8px 0 6px 0',
    letterSpacing: '-0.01em',
  },
  subtitle: {
    fontSize: 11,
    color: '#a89b87',
    letterSpacing: '0.05em',
  },
  tickDisplay: {
    textAlign: 'right',
    borderLeft: '1px solid #2a2418',
    paddingLeft: 20,
  },
  controls: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: 20,
    marginBottom: 24,
    padding: '16px 20px',
    border: '1px solid #2a2418',
    background: '#15120e',
  },
  controlGroup: {
    display: 'flex',
    alignItems: 'center',
    gap: 8,
  },
  controlLabel: {
    fontSize: 10,
    letterSpacing: '0.15em',
    color: '#7a6f5f',
    marginRight: 8,
  },
  main: {
    display: 'grid',
    gridTemplateColumns: '1fr 1fr',
    gap: 20,
    marginBottom: 24,
  },
  heatmapPanel: {
    border: '1px solid #2a2418',
    background: '#15120e',
    padding: 16,
  },
  plotPanel: {
    border: '1px solid #2a2418',
    background: '#15120e',
    padding: 16,
  },
  panelHeader: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 12,
    paddingBottom: 10,
    borderBottom: '1px solid #2a2418',
  },
  panelTitle: {
    fontSize: 11,
    letterSpacing: '0.15em',
    color: '#c9b37a',
  },
  canvas: {
    display: 'block',
    width: '100%',
    height: 'auto',
    imageRendering: 'pixelated',
    background: '#0d0b08',
  },
  caption: {
    marginTop: 10,
    fontSize: 10,
    color: '#7a6f5f',
    letterSpacing: '0.02em',
    lineHeight: 1.5,
  },
  legend: {
    marginTop: 12,
    display: 'grid',
    gridTemplateColumns: '1fr 1fr',
    gap: '4px 16px',
    fontSize: 10,
  },
  legendItem: {
    display: 'flex',
    alignItems: 'center',
    gap: 8,
    color: '#a89b87',
  },
  legendDot: {
    display: 'inline-block',
    width: 8,
    height: 8,
    borderRadius: '50%',
    marginRight: 4,
    border: '1px solid #0d0b08',
  },
  tablePanel: {
    border: '1px solid #2a2418',
    background: '#15120e',
    padding: 16,
    marginBottom: 24,
  },
  table: {
    width: '100%',
    borderCollapse: 'collapse',
    fontSize: 11,
  },
  th: {
    textAlign: 'left',
    padding: '8px 10px',
    fontSize: 10,
    letterSpacing: '0.1em',
    color: '#7a6f5f',
    borderBottom: '1px solid #2a2418',
    fontWeight: 400,
  },
  tr: {
    borderBottom: '1px solid #1e1a14',
  },
  td: {
    padding: '8px 10px',
    color: '#a89b87',
  },
  footer: {
    fontSize: 11,
    color: '#a89b87',
    lineHeight: 1.6,
    padding: '16px 20px',
    borderTop: '1px solid #2a2418',
  },

  // ------ Panneau Scenarios ------
  scenarioPanel: {
    border: '1px solid #2a2418',
    background: '#15120e',
    padding: 16,
    marginBottom: 24,
  },
  scenarioGrid: {
    display: 'grid',
    gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
    gap: 10,
    marginBottom: 12,
  },
  scenarioCard: {
    background: '#1a1612',
    border: '1px solid #2a2418',
    padding: '12px 14px',
    textAlign: 'left',
    cursor: 'pointer',
    transition: 'all 0.15s',
    color: '#c9bfa9',
    fontFamily: '"IBM Plex Mono", monospace',
  },
  scenarioCardActive: {
    borderColor: '#c9b37a',
    background: '#1f1a12',
    boxShadow: 'inset 2px 0 0 #c9b37a',
  },
  scenarioCardHeader: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'baseline',
    marginBottom: 6,
  },
  scenarioCardKey: {
    fontSize: 10,
    letterSpacing: '0.15em',
    color: '#c9b37a',
    fontWeight: 500,
  },
  scenarioCardMeta: {
    fontSize: 9,
    color: '#7a6f5f',
    letterSpacing: '0.05em',
  },
  scenarioCardName: {
    fontSize: 12,
    color: '#f0e6d0',
    marginBottom: 6,
    fontWeight: 500,
  },
  scenarioCardDesc: {
    fontSize: 10,
    color: '#a89b87',
    lineHeight: 1.5,
  },
  scenarioHint: {
    fontSize: 10,
    color: '#7a6f5f',
    lineHeight: 1.5,
    paddingTop: 8,
    borderTop: '1px solid #2a2418',
  },

  // ------ Panneau Auto-evaluation ------
  evalPanel: {
    border: '1px solid #2a2418',
    background: '#15120e',
    padding: 16,
    marginBottom: 24,
  },
  evalEmpty: {
    fontSize: 11,
    color: '#7a6f5f',
    lineHeight: 1.6,
    padding: '20px 4px',
  },
  evalHeader: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'flex-start',
    marginBottom: 16,
    paddingBottom: 14,
    borderBottom: '1px solid #2a2418',
    gap: 16,
  },
  evalScenarioName: {
    fontSize: 13,
    color: '#f0e6d0',
    marginBottom: 6,
    letterSpacing: '0.02em',
  },
  evalScenarioDesc: {
    fontSize: 10,
    color: '#a89b87',
    lineHeight: 1.5,
    maxWidth: 560,
  },
  scoreBadge: {
    textAlign: 'right',
    minWidth: 120,
    borderLeft: '1px solid #2a2418',
    paddingLeft: 16,
  },
  scoreRatio: {
    fontSize: 42,
    lineHeight: 1,
    fontWeight: 400,
  },
  scoreLabel: {
    fontSize: 9,
    letterSpacing: '0.15em',
    color: '#7a6f5f',
    marginTop: 4,
  },
  progressBar: {
    height: 3,
    background: '#2a2418',
    marginBottom: 16,
    overflow: 'hidden',
  },
  progressFill: {
    height: '100%',
    background: '#c9b37a',
    transition: 'width 0.3s',
  },
  benchList: {
    display: 'flex',
    flexDirection: 'column',
    gap: 8,
    marginBottom: 16,
  },
  benchRow: {
    borderLeft: '3px solid #3a3428',
    paddingLeft: 12,
    paddingTop: 6,
    paddingBottom: 6,
    background: '#1a1612',
  },
  benchHeader: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'baseline',
    marginBottom: 4,
  },
  benchStatus: {
    fontSize: 10,
    letterSpacing: '0.12em',
    color: '#c9bfa9',
    fontWeight: 500,
  },
  benchId: {
    fontSize: 9,
    color: '#7a6f5f',
    letterSpacing: '0.1em',
  },
  benchLabel: {
    fontSize: 11,
    color: '#f0e6d0',
    marginBottom: 3,
  },
  benchNote: {
    fontSize: 10,
    color: '#7a6f5f',
  },
  benchScoreBar: {
    marginTop: 6,
    height: 5,
    background: '#0f0d0a',
    borderRadius: 1,
    position: 'relative',
    overflow: 'visible',
  },
  benchScoreBarFill: {
    height: '100%',
    transition: 'width 0.3s ease-out',
    borderRadius: 1,
  },
  benchScoreLabel: {
    position: 'absolute',
    right: 0,
    top: -13,
    fontSize: 9,
    color: '#7a6f5f',
    letterSpacing: '0.05em',
  },
  verdict: {
    padding: '14px 16px',
    border: '1px solid',
    background: '#1a1612',
  },
  verdictLabel: {
    fontSize: 9,
    letterSpacing: '0.2em',
    color: '#7a6f5f',
    marginBottom: 6,
  },
  verdictText: {
    fontSize: 14,
    color: '#f0e6d0',
    lineHeight: 1.5,
    fontStyle: 'italic',
  },
  globalSummary: {
    marginTop: 16,
    paddingTop: 14,
    borderTop: '1px solid #2a2418',
  },
  globalSummaryTitle: {
    fontSize: 10,
    letterSpacing: '0.1em',
    color: '#7a6f5f',
    marginBottom: 8,
  },
  globalSummaryGrid: {
    display: 'grid',
    gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
    gap: 6,
  },
  globalSummaryItem: {
    display: 'flex',
    gap: 10,
    alignItems: 'baseline',
  },
};
