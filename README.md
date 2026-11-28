# RFQ Simulator

A desktop program to design and optimize a 4-vane Radio-Frequency Quadrupole
(RFQ) linac, with a GUI for the cell parameters, vane shapes, field maps,
electrostatic solves and multiparticle beam dynamics. It's set up for heavy
ions (mercury presets), but any ion works.

![Vane profiles](docs/screenshot_vanes.png)

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Python 3.10 or newer. `pyamg` is optional (`pip install pyamg`) and makes the 3D solves faster; the app falls back to SciPy solvers without it.

Run the tests with `pip install pytest && python -m pytest tests`.

## Workflow

1. **Ion / beam**: pick a species preset (Hg-202 1+/2+/4+/8+, natural Hg,
   proton, ...) or choose *Custom* and enter the mass and charge. Then set the
   input and target output energy (keV/u), current, and emittance.
2. **RF structure**: number of cells, frequency, intervane voltage, the allowed
   surface field (multiple of Kilpatrick), vane tip radius ρ/r0, and the
   largest allowed modulation.
3. **Generate design** builds the cell table. The accelerator modulation is
   root-solved so the last cell reaches W_out. If W_out can't be reached, the
   Summary tab says so and suggests what to change.
4. **2D vane-tip solve**: a finite-difference solve of the real vane cross-section.
   It gives the peak-field factor κ (used from then on in the sparking estimate)
   and the multipoles (A01, A03, A05).
5. **Track beam**: runs a multiparticle simulation with space charge, giving
   transmission, the accelerated fraction, envelopes, emittance, and phase space.
6. **Match input**: finds the input Twiss α, β.
7. **Optimize design**: Nelder-Mead (fast, local) or differential evolution
   (global, slower). It searches over r0, final φs, section lengths, the shaper
   end point and the buncher ramp to maximize the accelerated transmission,
   subject to the Kilpatrick limit. The input match runs before and after.
8. **3D cell solve / Apply 3D A-correction**: a finite-difference Laplace solve of
   single modulated cells with the actual vane geometry. The real accelerating
   efficiency is lower than the two-term model predicts (typically 0.6 to 0.9 of
   it for circular-tip vanes). Applying the correction rescales A in the
   dynamics, so the design compensates with a higher modulation. Re-optimize
   afterwards.
9. **Export**: writes the cell table CSV, the vane-tip profile CSV (z,
   horizontal tip, vertical tip in mm, which is the machining curve), and a
   full JSON design. **Save/Load** stores the project inputs.

## Physics model (summary)

* Fields: the two-term potential
  U = V/2 [X (r/a)² cos 2θ + A I0(kr) cos kz], with A = (m²−1)/(m² I0(ka)+I0(mka))
  and X = 1 − A I0(ka). The vane tips are its ±V/2 equipotentials. The
  transverse tip shape is circular with radius ρ.
* Design laws: constant r0 (so the focusing strength B is constant). There are
  four sections: radial matcher, shaper, gentle buncher, and accelerator.
  Energy gain per cell is ΔW = q(π/4)AV cos φs. Cell length is βλ/2 with a
  φs-change correction. Tracking confirms the reference particle stays within
  about 1° of the design phase.
* Sparking: the Kilpatrick criterion with E_s ≈ κ·V/r0·(r0/a)^½.
* Tracking: z-stepped leapfrog in the time-dependent fields, including RF
  defocusing. Space charge uses an rms-equivalent uniform ellipsoid with bunch
  charge I/f. Losses are hard-edge on the vane tips.
* Not modelled: entrance and exit fringe fields, image charges, higher
  multipoles in the dynamics, RF magnetic fields, and the RF cavity itself
  (the voltage is taken as given and flat). Use this to pre-design. Validate a
  final design with a dedicated code (PARMTEQ, TOUTATIS, TraceWin) and a
  3D RF model.

## Notes for heavy ions (Hg)

The default example is Hg-202 8+, 2 to 30 keV/u, 27 MHz, 60 kV, 200 cells. That gives a 4.7 m RFQ with r0 = 7.2 mm, σt0 ≈ 38°/period and a peak field of 1.6× Kilpatrick. It tracks with 100% transmission before optimization.

With a small charge-to-mass ratio (Hg 4+: q/A ≈ 0.02), the transverse focusing
B = qVλ²/(mc²r0²) is weak at fields the Kilpatrick limit allows. The Summary
tab warns when σt0 is below about 20°/period. The levers are a higher charge
state, a higher frequency (shorter cells, but a lower W_in acceptance), a lower
voltage with a smaller r0, or a higher bravery factor.

## Layout

```
main.py              GUI launcher
rfq/physics.py       constants, species, two-term coefficients, Kilpatrick, phase advances
rfq/design.py        cell-by-cell design generator
rfq/vanes.py         vane-tip profiles (equipotential solve)
rfq/tracking.py      multiparticle tracking with space charge
rfq/optimize.py      input matching + design optimizer
rfq/fieldsolve.py    2D cross-section and 3D single-cell electrostatic solvers
rfq/gui.py           PySide6 + matplotlib GUI
tests/test_core.py   physics sanity checks
```

## License

MIT. See [LICENSE](LICENSE).
